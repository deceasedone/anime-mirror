"""GPU detection (NVML, falling back to nvidia-smi) and tier-based recommendations.

Nothing here imports torch, so `scripts/hwcheck.py` works before PyTorch is installed.
"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

MIN_VRAM_MB = 4096


@dataclass(frozen=True)
class GpuInfo:
    name: str
    vram_total_mb: int
    driver_version: str
    cuda_driver_version: Optional[str] = None  # highest CUDA the driver supports, e.g. "12.9"
    compute_capability: Optional[Tuple[int, int]] = None

    @property
    def is_laptop(self) -> bool:
        n = self.name.lower()
        return "laptop" in n or "mobile" in n or "max-q" in n


@dataclass
class Recommendation:
    supported: bool
    tier: str
    resolution: int = 512
    steps: int = 1
    acceleration: str = "tensorrt"
    est_fps_tensorrt: Tuple[int, int] = (0, 0)
    est_fps_xformers: Tuple[int, int] = (0, 0)
    reasons: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)


# Rough desktop estimates for SD-Turbo, 1 step, TAESD, 512x512 img2img.
# Laptop GPUs are scaled down. These are starting points; scripts/benchmark.py measures the truth.
_TIERS = {
    "entry": {"trt": (15, 25), "xf": (7, 12), "steps": 1},
    "mid": {"trt": (30, 50), "xf": (15, 25), "steps": 1},
    "high": {"trt": (60, 100), "xf": (30, 45), "steps": 2},
}
_LAPTOP_FACTOR = 0.7


def _scale(r: Tuple[int, int], f: float) -> Tuple[int, int]:
    return (max(1, int(r[0] * f)), max(1, int(r[1] * f)))


def recommend(gpu: Optional[GpuInfo]) -> Recommendation:
    if gpu is None:
        return Recommendation(
            supported=False,
            tier="none",
            reasons=[
                "No NVIDIA GPU detected. Anime Mirror needs an NVIDIA GPU with CUDA; "
                "there is no CPU, AMD, Intel or Apple fallback."
            ],
        )
    if gpu.vram_total_mb < MIN_VRAM_MB:
        return Recommendation(
            supported=False,
            tier="insufficient",
            reasons=[
                f"{gpu.name} has {gpu.vram_total_mb / 1024:.1f} GB VRAM; at least "
                f"{MIN_VRAM_MB / 1024:.0f} GB is needed to hold SD-Turbo in fp16."
            ],
        )

    vram_gb = gpu.vram_total_mb / 1024
    if vram_gb < 7.5:
        tier = "entry"
    elif vram_gb < 15.5:
        tier = "mid"
    else:
        tier = "high"
    t = _TIERS[tier]
    trt, xf = t["trt"], t["xf"]
    notes: List[str] = []

    if gpu.is_laptop:
        trt, xf = _scale(trt, _LAPTOP_FACTOR), _scale(xf, _LAPTOP_FACTOR)
        notes.append("Laptop GPU: keep it plugged in and use the Windows 'Best performance' power mode.")

    acceleration = "tensorrt"
    resolution = 512
    cc = gpu.compute_capability
    if cc is not None and cc < (7, 5):
        acceleration = "xformers"
        resolution = 384
        trt, xf = (0, 0), _scale(xf, 0.5)
        notes.append(
            f"Compute capability {cc[0]}.{cc[1]} has no fast fp16 tensor cores and is poorly supported "
            "by recent TensorRT; expect low fps."
        )

    if tier == "entry":
        notes.append(
            "6 GB-class GPU: the first TensorRT engine build is VRAM- and RAM-heavy. "
            "Close browsers and games while it builds."
        )
        if trt[0] < 15:
            notes.append("15 fps at 512 is borderline; 448 or 384 should clear it. Run scripts/benchmark.py.")

    return Recommendation(
        supported=True,
        tier=tier,
        resolution=resolution,
        steps=t["steps"],
        acceleration=acceleration,
        est_fps_tensorrt=trt,
        est_fps_xformers=xf,
        notes=notes,
    )


def _decode(v) -> str:
    return v.decode() if isinstance(v, bytes) else str(v)


def _detect_nvml() -> Optional[List[GpuInfo]]:
    try:
        import pynvml
    except ImportError:
        return None
    try:
        pynvml.nvmlInit()
    except Exception:
        return None
    try:
        driver = _decode(pynvml.nvmlSystemGetDriverVersion())
        cuda = None
        try:
            v = pynvml.nvmlSystemGetCudaDriverVersion_v2()
            cuda = f"{v // 1000}.{(v % 1000) // 10}"
        except Exception:
            pass
        gpus = []
        for i in range(pynvml.nvmlDeviceGetCount()):
            h = pynvml.nvmlDeviceGetHandleByIndex(i)
            cc = None
            try:
                cc = tuple(pynvml.nvmlDeviceGetCudaComputeCapability(h))
            except Exception:
                pass
            gpus.append(
                GpuInfo(
                    name=_decode(pynvml.nvmlDeviceGetName(h)),
                    vram_total_mb=int(pynvml.nvmlDeviceGetMemoryInfo(h).total // (1024 * 1024)),
                    driver_version=driver,
                    cuda_driver_version=cuda,
                    compute_capability=cc,
                )
            )
        return gpus
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass


def _detect_smi() -> Optional[List[GpuInfo]]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run(
            [exe, "--query-gpu=name,memory.total,driver_version,compute_cap", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15, check=True,
        ).stdout
    except Exception:
        return None
    gpus = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        cc = None
        if len(parts) >= 4 and "." in parts[3]:
            major, minor = parts[3].split(".", 1)
            cc = (int(major), int(minor))
        gpus.append(GpuInfo(name=parts[0], vram_total_mb=int(float(parts[1])), driver_version=parts[2], compute_capability=cc))
    return gpus


def detect_gpus() -> List[GpuInfo]:
    for detector in (_detect_nvml, _detect_smi):
        found = detector()
        if found:
            return found
    return []


def detect_gpu() -> Optional[GpuInfo]:
    """The GPU we will run on (CUDA device 0 = first NVML device)."""
    gpus = detect_gpus()
    return gpus[0] if gpus else None
