"""Measure real fps / latency / VRAM for each acceleration mode x resolution, then recommend settings.

Run:  python scripts/benchmark.py
      python scripts/benchmark.py --modes xformers --resolutions 512      (quick run)

Each combination runs in its own subprocess, so a failed TensorRT build or an out-of-memory
error in one run can't poison the next. Results go to benchmark_results.json.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from anime_mirror.config import apply_privacy_env, load_config  # noqa: E402
from anime_mirror.metrics import choose_best, percentile  # noqa: E402

RESULT_PREFIX = "RESULT_JSON:"


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


# ---------------- worker (one mode x resolution) ----------------

def run_worker(config_path, mode: str, resolution: int, frames: int, preset: str, controlnet: bool,
               cuda_graph=None) -> dict:
    cfg = load_config(config_path)
    cfg.generation.width = cfg.generation.height = resolution
    if cuda_graph is not None:
        cfg.acceleration.cuda_graph = cuda_graph
    if os.environ.get("ANIME_MIRROR_ALL_TACTICS") == "1":  # experiment switch, see README "Performance tuning"
        cfg.acceleration.all_tactics = True
    apply_privacy_env(cfg)

    from anime_mirror.capture import Camera
    from anime_mirror.metrics import VramMonitor
    from anime_mirror.pipeline import MirrorPipeline

    result = {"mode": mode, "resolution": resolution, "preset": preset, "steps": cfg.presets[preset].steps,
              "controlnet": controlnet, "cuda_graph": cfg.acceleration.cuda_graph, "ok": False}
    cam = Camera(cfg.camera)
    try:
        vram = VramMonitor()
        t = time.perf_counter()
        # Load (and possibly build engines) before opening the camera, so it isn't on for minutes doing nothing.
        pipe = MirrorPipeline(cfg, preset_name=preset, acceleration=mode, allow_fallback=False,
                              controlnet=controlnet, log=log)
        result["load_s"] = round(time.perf_counter() - t, 1)
        cam.start()
        first = cam.wait_newer(0, timeout=5.0)
        if first is None:
            raise RuntimeError("camera sent no frames")
        if controlnet and not pipe.controlnet_enabled:
            raise RuntimeError(f"preset '{preset}' can't use ControlNet (needs base: sd15)")
        pipe.set_similarity_filter(False)  # skipped frames would inflate fps
        pipe.set_temporal_blend(0.0)
        pipe.warmup(first, cfg.preview.warmup_frames)

        proc, lat = [], []
        last_id = -1
        started = time.perf_counter()
        for _ in range(frames):
            f = cam.latest()  # don't wait for the camera: measure the pipeline, not the webcam
            a = time.perf_counter()
            res = pipe.process(f)
            b = time.perf_counter()
            proc.append(b - a)
            if f.id != last_id:  # only fresh frames give a meaningful capture->output latency
                lat.append(b - res.source_ts)
                last_id = f.id
            vram.sample()
        elapsed = time.perf_counter() - started
        vram.sample(force=True)
        result.update(
            ok=True,
            fps=round(frames / elapsed, 2),
            process_p50_ms=round(percentile(proc, 50) * 1000, 1),
            process_p95_ms=round(percentile(proc, 95) * 1000, 1),
            latency_p50_ms=round(percentile(lat, 50) * 1000, 1),
            latency_p95_ms=round(percentile(lat, 95) * 1000, 1),
            peak_vram_mb=round(vram.peak_mb),
        )
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"
    finally:
        cam.stop()
    return result


# ---------------- orchestrator ----------------

def run_one(config_path, mode: str, res: int, frames: int, timeout_s: int, preset: str, controlnet: bool,
            cuda_graph=None) -> dict:
    cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "--worker",
           "--mode", mode, "--resolution", str(res), "--frames", str(frames), "--preset", preset]
    if controlnet:
        cmd.append("--controlnet")
    if cuda_graph is not None:
        cmd += ["--cuda-graph", "on" if cuda_graph else "off"]
    if config_path:
        cmd += ["--config", str(config_path)]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=str(ROOT),
                            encoding="utf-8", errors="replace")
    timer = threading.Timer(timeout_s, proc.kill)
    timer.start()
    result = None
    try:
        for line in proc.stdout:
            if line.startswith(RESULT_PREFIX):
                result = json.loads(line[len(RESULT_PREFIX):])
            else:
                print("    " + line.rstrip(), flush=True)  # show engine-build progress etc.
        proc.wait()
    finally:
        timed_out = not timer.is_alive() and proc.returncode not in (0, None) and result is None
        timer.cancel()
    if result is None:
        reason = f"timed out after {timeout_s}s" if timed_out else f"worker exited with code {proc.returncode}"
        result = {"mode": mode, "resolution": res, "ok": False, "error": reason}
    return result


def print_table(results) -> None:
    print("\n  mode      res   fps    process p50/p95   latency p50/p95   peak VRAM   note")
    print("  " + "-" * 86)
    for r in results:
        if r.get("ok"):
            print(f"  {r['mode']:<9} {r['resolution']:<5} {r['fps']:<6.1f} "
                  f"{r['process_p50_ms']:>6.0f}/{r['process_p95_ms']:<6.0f} ms   "
                  f"{r['latency_p50_ms']:>6.0f}/{r['latency_p95_ms']:<6.0f} ms   "
                  f"{r['peak_vram_mb'] / 1024:>5.1f} GB")
        else:
            print(f"  {r['mode']:<9} {r['resolution']:<5} {'-':<6} {'':38} {'':11} FAILED: {r.get('error', '?')[:60]}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--modes", nargs="+", choices=["tensorrt", "xformers", "none"])
    ap.add_argument("--resolutions", nargs="+", type=int)
    ap.add_argument("--frames", type=int)
    ap.add_argument("--preset", help="preset to benchmark (default: active_preset)")
    ap.add_argument("--controlnet", action="store_true", help="benchmark with ControlNet on (xformers only)")
    ap.add_argument("--cuda-graph", choices=["on", "off"], help="override acceleration.cuda_graph")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--mode", help=argparse.SUPPRESS)
    ap.add_argument("--resolution", type=int, help=argparse.SUPPRESS)
    args = ap.parse_args()

    graph = None if args.cuda_graph is None else args.cuda_graph == "on"
    if args.worker:
        res = run_worker(args.config, args.mode, args.resolution, args.frames, args.preset, args.controlnet, graph)
        print(RESULT_PREFIX + json.dumps(res), flush=True)
        return 0 if res["ok"] else 1

    cfg = load_config(args.config)
    b = cfg.benchmark
    preset = args.preset or cfg.active_preset
    if preset not in cfg.presets:
        print(f"Unknown preset '{preset}'. Choose from: {', '.join(cfg.presets)}")
        return 2
    modes = args.modes or b.modes
    if args.controlnet:
        modes = ["xformers"]  # ControlNet can't run inside TensorRT engines
    resolutions = args.resolutions or b.resolutions
    frames = args.frames or b.frames
    bad = [r for r in resolutions if r % 64 or not 256 <= r <= 1024]
    if bad:
        print(f"Resolutions must be multiples of 64 between 256 and 1024: {bad}")
        return 2

    print(f"Benchmark: preset '{preset}' ({cfg.presets[preset].steps} step(s)"
          f"{', ControlNet on' if args.controlnet else ''}), modes {modes}, resolutions {resolutions}, "
          f"{frames} frames each, target {b.target_fps:g} fps")
    print("Keep your face in front of the camera. First TensorRT runs build engines (can take a long time).\n")

    results = []
    for mode in modes:
        for res in resolutions:
            print(f"==> {mode} @ {res}x{res}", flush=True)
            r = run_one(args.config, mode, res, frames, b.worker_timeout_s, preset, args.controlnet, graph)
            results.append(r)
            print(f"    {'%.1f fps' % r['fps'] if r.get('ok') else 'FAILED: ' + r.get('error', '?')}\n", flush=True)

    print_table(results)
    out_path = ROOT / "benchmark_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    best, met = choose_best(results, b.target_fps)
    print()
    if best is None:
        print("No configuration ran successfully. See the errors above and the README troubleshooting section.")
        return 1
    if met:
        print(f"PASS: {best['fps']:.1f} fps at {best['resolution']}x{best['resolution']} with {best['mode']} "
              f"(target {b.target_fps:g} fps).")
    else:
        print(f"Target {b.target_fps:g} fps not reached. Best achievable on this GPU: {best['fps']:.1f} fps "
              f"at {best['resolution']}x{best['resolution']} with {best['mode']}.")
    print("\nTo use it, set these in config.yaml:")
    print(f"  generation:\n    width: {best['resolution']}\n    height: {best['resolution']}")
    print(f"  acceleration:\n    mode: {best['mode']}")
    print(f"\nFull results: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
