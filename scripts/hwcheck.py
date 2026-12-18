"""Phase 1 hardware check: GPU, VRAM, driver, CUDA, software stack, webcam -> recommended settings.

Run:  python scripts/hwcheck.py            (add --no-camera to skip the webcam test)
Exit code 1 if there is no usable NVIDIA GPU.
"""

from __future__ import annotations

import argparse
import importlib.metadata as md
import importlib.util
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from anime_mirror.config import apply_privacy_env, load_config  # noqa: E402
from anime_mirror.hardware import detect_gpus, recommend  # noqa: E402

OK, WARN, BAD = "[ OK ]", "[WARN]", "[FAIL]"


def _ver(pkg: str):
    try:
        return md.version(pkg)
    except md.PackageNotFoundError:
        return None


def check_software() -> None:
    print("\nSoftware")
    py = sys.version_info
    mark = OK if (py.major, py.minor) == (3, 10) else WARN
    print(f"  {mark} Python {py.major}.{py.minor}.{py.micro}" + ("" if mark == OK else "  (StreamDiffusion needs 3.10)"))

    try:
        import torch

        if torch.cuda.is_available():
            print(f"  {OK} torch {torch.__version__}, CUDA runtime {torch.version.cuda}, sees {torch.cuda.get_device_name(0)}")
        else:
            print(f"  {BAD} torch {torch.__version__} is installed but cannot use CUDA (CPU-only build?). See README step 3.")
    except ImportError:
        print(f"  {BAD} torch not installed (README step 3)")

    for pkg, expect, hint in [
        ("xformers", None, "needed for the non-TensorRT path"),
        ("diffusers", "0.24.0", "StreamDiffusion requires exactly 0.24.0"),
        ("huggingface_hub", None, ""),
        ("opencv-contrib-python", None, "required by MediaPipe; replaces opencv-python"),
        ("mediapipe", None, "face framing + background replacement"),
        ("pyvirtualcam", None, "virtual camera"),
        ("nvidia-ml-py", None, "VRAM readout"),
    ]:
        v = _ver(pkg)
        if v is None:
            print(f"  {BAD} {pkg} not installed  ({hint})" if hint else f"  {BAD} {pkg} not installed")
        elif expect and v != expect:
            print(f"  {WARN} {pkg} {v}  ({hint})")
        else:
            print(f"  {OK} {pkg} {v}")

    if importlib.util.find_spec("streamdiffusion") is None:
        print(f"  {BAD} streamdiffusion not installed (pip install -r requirements.txt)")
    else:
        print(f"  {OK} streamdiffusion {_ver('streamdiffusion') or ''}".rstrip())

    trt = _ver("tensorrt")
    if trt:
        try:
            import tensorrt  # noqa: F401

            print(f"  {OK} tensorrt {trt}")
        except Exception as e:  # installed but DLLs missing etc.
            print(f"  {WARN} tensorrt {trt} installed but fails to import: {e}")
    else:
        print(f"  {WARN} tensorrt not installed: will run with xformers (about half the fps). README step 5.")


def check_camera(cfg) -> None:
    print("\nWebcam")
    from anime_mirror.capture import Camera

    cam = Camera(cfg.camera)
    try:
        cam.start()
        first = cam.wait_newer(0, timeout=5.0)
        if first is None:
            print(f"  {BAD} camera {cfg.camera.index} opened but sent no frames")
            return
        t0, last, n = time.perf_counter(), first.id, 0
        while time.perf_counter() - t0 < 2.0:
            f = cam.wait_newer(last, timeout=1.0)
            if f:
                last, n = f.id, n + 1
        fps = n / (time.perf_counter() - t0)
        w, h = cam.actual_size
        mark = OK if fps >= 24 else WARN
        print(f"  {mark} camera {cfg.camera.index}: {w}x{h} at {fps:.0f} fps")
        if fps < 24:
            print("         Low camera fps caps everything downstream. More light helps (webcams slow down in the dark).")
    except RuntimeError as e:
        print(f"  {BAD} {e}")
    finally:
        cam.stop()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-camera", action="store_true")
    ap.add_argument("--config")
    args = ap.parse_args()
    cfg = load_config(args.config)
    apply_privacy_env(cfg)

    print("Anime Mirror: hardware check\n")
    gpus = detect_gpus()
    if not gpus:
        rec = recommend(None)
        print(f"{BAD} {rec.reasons[0]}")
        print("       Checked NVML and nvidia-smi. If you do have an NVIDIA GPU, install the latest NVIDIA driver.")
        return 1

    gpu = gpus[0]
    print("GPU")
    print(f"  Name               {gpu.name}")
    print(f"  VRAM               {gpu.vram_total_mb / 1024:.1f} GB")
    print(f"  Driver             {gpu.driver_version}")
    print(f"  Driver CUDA (max)  {gpu.cuda_driver_version or 'unknown'}")
    cc = gpu.compute_capability
    print(f"  Compute capability {f'{cc[0]}.{cc[1]}' if cc else 'unknown'}")
    if len(gpus) > 1:
        print(f"  ({len(gpus)} NVIDIA GPUs found; using the first)")

    rec = recommend(gpu)
    if not rec.supported:
        for r in rec.reasons:
            print(f"\n{BAD} {r}")
        return 1

    check_software()
    if not args.no_camera:
        check_camera(cfg)

    lo, hi = rec.est_fps_tensorrt
    xlo, xhi = rec.est_fps_xformers
    print(f"\nRecommendation (tier: {rec.tier})")
    print(f"  resolution   {rec.resolution}x{rec.resolution}")
    print(f"  steps        {rec.steps}")
    print(f"  acceleration {rec.acceleration}")
    if lo:
        print(f"  est. fps     {lo}-{hi} with TensorRT, {xlo}-{xhi} with xformers")
    else:
        print(f"  est. fps     {xlo}-{xhi} with xformers")
    for n in rec.notes:
        print(f"  - {n}")
    print("\n  These are rough estimates. Measure your real numbers with:  python scripts/benchmark.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
