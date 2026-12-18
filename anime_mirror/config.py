"""Load and validate config.yaml (the single source of every tunable)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Literal, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from anime_mirror import PROJECT_ROOT

DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"

# StreamDiffusion schedules over 50 LCM timesteps; t_index 0 = pure noise, 49 = almost the input.
NUM_INFERENCE_STEPS = 50

AccelerationMode = Literal["tensorrt", "xformers", "none"]


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid")  # typos in config.yaml become errors, not silent no-ops


class CameraConfig(_Section):
    index: int = Field(0, ge=0)
    backend: Literal["dshow", "msmf", "any"] = "dshow"
    capture_width: int = Field(1280, gt=0)
    capture_height: int = Field(720, gt=0)
    capture_fps: int = Field(30, gt=0)
    mirror: bool = True


class PresetConfig(_Section):
    model_config = ConfigDict(extra="forbid", protected_namespaces=())  # allow the `model_id` field name

    model_id: str
    base: Literal["sd15", "sd21"]
    prompt: str
    negative_prompt: str = ""  # only used when generation.cfg_type is not "none"
    strength: float = Field(gt=0.0, le=1.0)
    steps: int = Field(1, ge=1, le=4)
    use_lcm_lora: bool = False
    lcm_lora_id: str = "latent-consistency/lcm-lora-sdv1-5"

    @property
    def is_turbo(self) -> bool:
        return "turbo" in self.model_id.lower()

    @model_validator(mode="after")
    def _check(self) -> "PresetConfig":
        t_index_list(self.strength, self.steps)  # raises a clear error if impossible
        if not self.is_turbo and not self.use_lcm_lora:
            raise ValueError(
                f"{self.model_id}: non-Turbo models need use_lcm_lora: true to run in 1-4 steps"
            )
        if self.use_lcm_lora and self.base != "sd15":
            raise ValueError("the default LCM-LoRA (lcm-lora-sdv1-5) only works with base: sd15")
        return self

    @property
    def t_index_list(self) -> List[int]:
        return t_index_list(self.strength, self.steps)


class ModelConfig(_Section):
    use_tiny_vae: bool = True
    tiny_vae_id: str = "madebyollin/taesd"
    cache_dir: str = "models"


class GenerationConfig(_Section):
    width: int = 512
    height: int = 512
    seed: int = 2
    cfg_type: Literal["none", "self", "full", "initialize"] = "none"
    guidance_scale: float = Field(1.0, ge=1.0)

    @field_validator("width", "height")
    @classmethod
    def _valid_size(cls, v: int) -> int:
        if v % 64 != 0 or not 256 <= v <= 1024:
            raise ValueError(f"must be a multiple of 64 between 256 and 1024, got {v}")
        return v


class FlickerConfig(_Section):
    similarity_filter: bool = True
    similarity_threshold: float = Field(0.98, ge=0.5, lt=1.0)
    similarity_max_skip: int = Field(10, ge=1)
    temporal_blend: float = Field(0.25, ge=0.0, le=0.95)


class ControlNetConfig(_Section):
    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    enabled: bool = False
    model_id: str = "lllyasviel/control_v11p_sd15_lineart"
    conditioning_scale: float = Field(0.6, ge=0.0, le=2.0)
    line_sigma: float = Field(1.0, gt=0.0)
    line_gain: float = Field(10.0, gt=0.0)


class FramingConfig(_Section):
    enabled: bool = True
    face_fraction: float = Field(0.45, gt=0.1, le=0.9)  # how much of the crop height your face takes
    smoothing: float = Field(0.25, gt=0.0, le=1.0)      # 1 = follow instantly, lower = glide
    lost_frames: int = Field(15, ge=1)                  # frames to hold the crop after losing the face


class BackgroundConfig(_Section):
    enabled: bool = False
    scene: str = "cherry_blossoms"
    dir: str = "backgrounds"                 # generated scenes are cached in <dir>/generated
    model_id: str = "Lykon/AnyLoRA"          # used once by scripts/make_backgrounds.py
    mask_smoothing: float = Field(0.5, ge=0.0, lt=1.0)  # temporal smoothing of the person mask
    feather: int = Field(7, ge=0, le=51)     # edge softness in pixels (at the generation size)
    scenes: Dict[str, str] = {
        "cherry_blossoms": "anime background, cherry blossom park, pink petals, soft sunlight, no people",
        "classroom": "anime background, empty school classroom, afternoon light through windows, no people",
        "city_night": "anime background, city street at night, neon signs, rain reflections, no people",
        "sky": "anime background, blue sky with big white clouds, summer, no people",
    }


class HotkeysConfig(_Section):
    enabled: bool = True
    preset_prefix: str = "ctrl+alt"           # + 1..9 selects a preset
    background: str = "ctrl+alt+b"            # cycle background: off -> scenes -> off
    framing: str = "ctrl+alt+f"
    virtualcam: str = "ctrl+alt+v"            # privacy switch: stop/start sending to the call
    screenshot: str = "ctrl+alt+s"
    record: str = "ctrl+alt+r"


class RecordingConfig(_Section):
    dir: str = "recordings"
    max_seconds: int = Field(300, ge=1, le=3600)   # recordings stop by themselves after this long
    view: Literal["anime", "side_by_side", "call"] = "anime"


class AccelerationConfig(_Section):
    mode: AccelerationMode = "tensorrt"
    fallback_to_xformers: bool = True
    engine_dir: str = "engines"
    cuda_graph: bool = False
    all_tactics: bool = False


class PreviewConfig(_Section):
    window: bool = False
    window_title: str = "Anime Mirror"
    show_stats: bool = True
    ab_view: bool = False
    warmup_frames: int = Field(10, ge=0)


LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")


class ServerConfig(_Section):
    enabled: bool = True
    host: str = "127.0.0.1"
    port: int = Field(8765, ge=1024, le=65535)
    open_browser: bool = True
    jpeg_quality: int = Field(80, ge=30, le=100)

    @field_validator("host")
    @classmethod
    def _loopback_only(cls, v: str) -> str:
        if v not in LOOPBACK_HOSTS:
            raise ValueError(f"server.host must be a loopback address {LOOPBACK_HOSTS} so frames never leave this machine")
        return v


class VirtualCamConfig(_Section):
    enabled: bool = True
    backend: Literal["obs", "unitycapture", "auto"] = "obs"
    width: int = Field(1280, ge=320)
    height: int = Field(720, ge=240)
    fps: int = Field(30, ge=5, le=60)
    unmirror: bool = True


class BenchmarkConfig(_Section):
    resolutions: List[int] = [512, 448, 384]
    modes: List[AccelerationMode] = ["tensorrt", "xformers"]
    frames: int = Field(200, ge=10)
    target_fps: float = Field(15, gt=0)
    worker_timeout_s: int = Field(3600, gt=0)


class PrivacyConfig(_Section):
    offline: bool = False


class AppConfig(_Section):
    camera: CameraConfig = CameraConfig()
    active_preset: str
    presets: Dict[str, PresetConfig]
    model: ModelConfig = ModelConfig()
    generation: GenerationConfig = GenerationConfig()
    flicker: FlickerConfig = FlickerConfig()
    controlnet: ControlNetConfig = ControlNetConfig()
    framing: FramingConfig = FramingConfig()
    background: BackgroundConfig = BackgroundConfig()
    hotkeys: HotkeysConfig = HotkeysConfig()
    recording: RecordingConfig = RecordingConfig()
    acceleration: AccelerationConfig = AccelerationConfig()
    preview: PreviewConfig = PreviewConfig()
    server: ServerConfig = ServerConfig()
    virtualcam: VirtualCamConfig = VirtualCamConfig()
    benchmark: BenchmarkConfig = BenchmarkConfig()
    privacy: PrivacyConfig = PrivacyConfig()

    @model_validator(mode="after")
    def _check_presets(self) -> "AppConfig":
        if not self.presets:
            raise ValueError("define at least one preset")
        if self.active_preset not in self.presets:
            raise ValueError(f"active_preset '{self.active_preset}' is not one of {list(self.presets)}")
        return self

    @property
    def preset(self) -> PresetConfig:
        return self.presets[self.active_preset]

    def resolve_path(self, p: str) -> Path:
        path = Path(p)
        return path if path.is_absolute() else PROJECT_ROOT / path


def t_index_list(strength: float, steps: int, total: int = NUM_INFERENCE_STEPS) -> List[int]:
    """Map denoise strength (0-1] and a step count to StreamDiffusion's t_index_list.

    strength 1.0 starts from pure noise (index 0); strength 0.1 starts near the input (index 45).
    Extra steps are spread evenly between the start index and the end of the schedule.
    """
    if not 0.0 < strength <= 1.0:
        raise ValueError(f"strength must be in (0, 1], got {strength}")
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    start = min(max(int(round((1.0 - strength) * total)), 0), total - 1)
    span = (total - 1) - start
    indices = [start + int(round(i * span / steps)) for i in range(steps)]
    if len(set(indices)) != len(indices):
        raise ValueError(
            f"strength {strength} is too low for {steps} steps (indices {indices} repeat); "
            "raise strength or lower steps"
        )
    return indices


def clamp_strength(strength: float, steps: int) -> float:
    """Nearest valid strength for `steps` (slider values can be too low for multi-step schedules)."""
    s = min(max(round(strength, 2), 0.01), 1.0)
    while s < 1.0:
        try:
            t_index_list(s, steps)
            return s
        except ValueError:
            s = round(s + 0.01, 2)
    return 1.0


def load_config(path: Optional[os.PathLike] = None) -> AppConfig:
    cfg_path = Path(path) if path else DEFAULT_CONFIG_PATH
    with open(cfg_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return AppConfig.model_validate(raw)


def apply_privacy_env(cfg: AppConfig) -> None:
    """Must run before importing diffusers/transformers/huggingface_hub."""
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["DISABLE_TELEMETRY"] = "1"
    os.environ["DO_NOT_TRACK"] = "1"
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    if cfg.privacy.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"] = "1"
