"""Anime Mirror: webcam -> StreamDiffusion -> web viewer, OBS virtual camera and (optionally) a desktop window.

Run:      python -m anime_mirror                 (opens http://localhost:8765 in your browser)
Options:  --window          also open the desktop preview window
          --no-virtualcam   don't send to the OBS virtual camera
          --no-hotkeys      don't register global hotkeys (Ctrl+Alt+...)
          --no-server       no web viewer (requires --window)
          --preset NAME     start with this preset
          --port N          web viewer port
Prebuild: python -m anime_mirror --prebuild      (download models + build TensorRT engines for every preset)
Stop:     the "Stop app" button in the viewer, q in the desktop window, or Ctrl+C here.
"""

from __future__ import annotations

import argparse
import gc
import sys
import time
import webbrowser

from anime_mirror.config import apply_privacy_env, load_config


def prebuild(cfg) -> int:
    """Download every preset's model and build its TensorRT engine now, instead of mid-session."""
    import torch

    from anime_mirror.pipeline import MirrorPipeline

    failures = 0
    for name in cfg.presets:
        print(f"\n==> {name}")
        try:
            pipe = MirrorPipeline(cfg, preset_name=name, controlnet=False)
            print(f"    ready ({pipe.acceleration})")
            del pipe
        except Exception as e:
            failures += 1
            print(f"    FAILED: {type(e).__name__}: {e}")
        gc.collect()
        torch.cuda.empty_cache()
    if any(p.base == "sd15" for p in cfg.presets.values()):
        from anime_mirror.controlnet import load_controlnet

        print(f"\n==> ControlNet {cfg.controlnet.model_id}")
        try:
            load_controlnet(cfg.controlnet.model_id, str(cfg.resolve_path(cfg.model.cache_dir)), use_xformers=False)
            print("    downloaded")
        except Exception as e:
            failures += 1
            print(f"    FAILED: {type(e).__name__}: {e}")
    return 1 if failures else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Anime Mirror")
    ap.add_argument("--config", help="path to config.yaml (default: project config.yaml)")
    ap.add_argument("--preset", help="start with this preset instead of active_preset")
    ap.add_argument("--window", action="store_true", help="also open the desktop preview window")
    ap.add_argument("--no-server", action="store_true", help="don't start the web viewer")
    ap.add_argument("--no-virtualcam", action="store_true", help="don't send to the virtual camera")
    ap.add_argument("--no-browser", action="store_true", help="don't open the viewer in a browser")
    ap.add_argument("--no-hotkeys", action="store_true", help="don't register global hotkeys")
    ap.add_argument("--port", type=int, help="web viewer port")
    ap.add_argument("--prebuild", action="store_true", help="download models and build engines for all presets, then exit")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    if args.preset:
        if args.preset not in cfg.presets:
            print(f"ERROR: unknown preset '{args.preset}'. Choose from: {', '.join(cfg.presets)}")
            return 2
        cfg.active_preset = args.preset
    if args.no_virtualcam:
        cfg.virtualcam.enabled = False
    if args.no_server:
        cfg.server.enabled = False
    if args.port:
        cfg.server.port = args.port
    show_window = args.window or cfg.preview.window
    if not cfg.server.enabled and not show_window:
        print("ERROR: nothing to show. Enable server.enabled or pass --window.")
        return 2
    apply_privacy_env(cfg)  # before diffusers/transformers are imported

    from anime_mirror.hardware import detect_gpu, recommend

    gpu = detect_gpu()
    rec = recommend(gpu)
    if not rec.supported:
        for r in rec.reasons:
            print(f"ERROR: {r}")
        return 1
    print(f"GPU: {gpu.name}, {gpu.vram_total_mb / 1024:.1f} GB VRAM, driver {gpu.driver_version}")

    if args.prebuild:
        return prebuild(cfg)

    from anime_mirror.engine import MirrorEngine

    engine = MirrorEngine(cfg)
    server = None
    if cfg.server.enabled:
        from anime_mirror.server.app import ServerThread, create_app

        server = ServerThread(create_app(engine, cfg.server.port, cfg.server.jpeg_quality,
                                         captures_dir=cfg.resolve_path(cfg.recording.dir)),
                              cfg.server.host, cfg.server.port)
        if not server.start():
            print(f"ERROR: the web viewer couldn't start on port {cfg.server.port} (in use?). "
                  "Use --port or change server.port.")
            return 1
        print(f"Web viewer: {server.url}")
        if cfg.server.open_browser and not args.no_browser:
            webbrowser.open(server.url)

    engine.start()
    hotkeys = None
    if cfg.hotkeys.enabled and not args.no_hotkeys:
        try:
            from anime_mirror.hotkeys import Hotkeys

            hotkeys = Hotkeys(cfg, engine)
            engine.hotkeys_info = [{"keys": k, "action": d} for k, d in hotkeys.registered]
            print("Global hotkeys: " + ", ".join(f"{k} = {d}" for k, d in hotkeys.registered))
        except Exception as e:
            print(f"Global hotkeys unavailable: {e}")
    try:
        if show_window:
            from anime_mirror.window import run_window

            run_window(engine, cfg)
        else:
            print("Running. Stop with the 'Stop app' button in the viewer or Ctrl+C here.")
            while engine.alive:
                engine.service_main_thread()  # the webcam is opened here, on the main thread
                time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    finally:
        if hotkeys is not None:
            hotkeys.close()
        engine.stop()
        engine.join(timeout=15)
        if server is not None:
            server.stop()

    for line in engine.summary_lines():
        print(line)
    if engine.error:
        print(f"ERROR: {engine.error}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
