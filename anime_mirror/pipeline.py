"""StreamDiffusion img2img wrapper: model + preset loading, acceleration, live controls, per-frame inference."""

from __future__ import annotations

import gc
import re
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Deque, Optional, Tuple

import cv2
import numpy as np

from anime_mirror.capture import Frame, center_crop_resize
from anime_mirror.config import NUM_INFERENCE_STEPS, AppConfig, PresetConfig, clamp_strength, t_index_list
from anime_mirror.controlnet import ControlledUNet, lineart_from_bgr, load_controlnet
from anime_mirror.temporal import TemporalBlender


@dataclass
class FrameResult:
    image: np.ndarray        # anime output, BGR uint8
    source_image: np.ndarray # the cropped webcam frame this output was made from, BGR uint8
    source_ts: float         # capture time of that frame (for end-to-end latency)
    process_ms: float        # time spent in process()


class MirrorPipeline:
    """Webcam frame in, anime frame out.

    With N denoising steps, StreamDiffusion's denoising batch makes each output correspond to
    the input from N-1 calls earlier; `process` returns that source frame and its capture time.
    """

    def __init__(
        self,
        cfg: AppConfig,
        preset_name: Optional[str] = None,
        acceleration: Optional[str] = None,
        allow_fallback: Optional[bool] = None,
        controlnet: Optional[bool] = None,
        log: Callable[[str], None] = print,
    ):
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError(
                "PyTorch cannot see a CUDA GPU. Install the CUDA build of torch (see README step 3)."
            )
        self.torch = torch
        self.cfg = cfg
        self.log = log
        self.width, self.height = cfg.generation.width, cfg.generation.height
        self.cache_dir = str(cfg.resolve_path(cfg.model.cache_dir))

        self.preset_name = preset_name or cfg.active_preset
        self.preset: PresetConfig = cfg.presets[self.preset_name]
        self.strength = self.preset.strength
        self.t_index_list = self.preset.t_index_list
        self.steps = len(self.t_index_list)

        want_cn = cfg.controlnet.enabled if controlnet is None else controlnet
        if want_cn and self.preset.base != "sd15":
            log(f"[pipeline] ControlNet lineart needs an SD 1.5 preset; '{self.preset_name}' is {self.preset.base}. Leaving it off.")
            want_cn = False
        self.controlnet_enabled = want_cn
        self._controlled_unet: Optional[ControlledUNet] = None
        self._raw_unet = None

        self.requested_acceleration = acceleration or cfg.acceleration.mode
        mode = self.requested_acceleration
        if want_cn and mode == "tensorrt":
            log("[pipeline] ControlNet can't run inside TensorRT engines; using xformers while it is on.")
            mode = "xformers"
        if allow_fallback is None:
            allow_fallback = cfg.acceleration.fallback_to_xformers

        self.fallback_reason: Optional[str] = None
        try:
            self.stream = self._build(mode)
            self.acceleration = mode
        except Exception as e:
            if mode != "tensorrt" or not allow_fallback:
                raise
            # A failed TensorRT build leaves the stream half-converted, so rebuild from scratch.
            self.fallback_reason = f"{type(e).__name__}: {e}"
            log(f"[pipeline] TensorRT unavailable ({self.fallback_reason}). Falling back to xformers.")
            self.stream = None
            gc.collect()
            torch.cuda.empty_cache()
            self.stream = self._build("xformers")
            self.acceleration = "xformers"

        self.blender = TemporalBlender(cfg.flicker.temporal_blend)
        self.similarity_filter = False
        self.set_similarity_filter(cfg.flicker.similarity_filter)
        self._pending: Deque[Tuple[float, np.ndarray, Optional[np.ndarray]]] = deque(maxlen=self.steps)

    # ---------- setup ----------

    def _load_sd(self):
        torch = self.torch
        from diffusers import StableDiffusionPipeline

        kw = dict(torch_dtype=torch.float16, cache_dir=self.cache_dir, safety_checker=None, requires_safety_checker=False)
        try:
            pipe = StableDiffusionPipeline.from_pretrained(self.preset.model_id, variant="fp16", **kw)
        except (OSError, ValueError):
            pipe = StableDiffusionPipeline.from_pretrained(self.preset.model_id, **kw)
        return pipe.to("cuda")

    def engine_dir(self, unet_batch: int, trt_version: str) -> Path:
        p = self.preset
        slug = re.sub(r"[^A-Za-z0-9._-]+", "__", p.model_id)
        name = (
            f"{slug}--lcm-{p.use_lcm_lora}--{self.width}x{self.height}--steps{self.steps}"
            f"--cfg-{self.cfg.generation.cfg_type}--taesd-{self.cfg.model.use_tiny_vae}"
            f"--batch{unet_batch}--trt{trt_version}"
            + ("--alltactics" if self.cfg.acceleration.all_tactics else "")
        )
        return self.cfg.resolve_path(self.cfg.acceleration.engine_dir) / name

    def _build(self, mode: str):
        torch = self.torch
        cfg, p = self.cfg, self.preset

        trt_version = ""
        if mode == "tensorrt":
            import tensorrt  # fail fast, before spending time loading the model

            from anime_mirror import trt_compat

            trt_version = tensorrt.__version__
            trt_compat.apply()  # StreamDiffusion targets TensorRT 8/9; adapt it to 10+
        if mode == "xformers":
            import xformers  # noqa: F401  (clear ImportError if missing)

        from diffusers import AutoencoderTiny
        from streamdiffusion import StreamDiffusion

        self.log(f"[pipeline] Loading {p.model_id} for preset '{self.preset_name}' ({mode}) ...")
        pipe = self._load_sd()
        stream = StreamDiffusion(
            pipe,
            t_index_list=self.t_index_list,
            torch_dtype=torch.float16,
            width=self.width,
            height=self.height,
            do_add_noise=True,
            use_denoising_batch=True,
            frame_buffer_size=1,
            cfg_type=cfg.generation.cfg_type,
        )

        if p.use_lcm_lora:
            # Fused into the UNet weights, so it is baked into TensorRT engines too.
            stream.load_lcm_lora(p.lcm_lora_id, cache_dir=self.cache_dir)
            stream.fuse_lora()

        if cfg.model.use_tiny_vae:
            tiny = AutoencoderTiny.from_pretrained(
                cfg.model.tiny_vae_id, torch_dtype=torch.float16, cache_dir=self.cache_dir
            ).to(device=pipe.device, dtype=torch.float16)
            stream.vae = tiny
            pipe.vae = tiny  # drop the full VAE so it doesn't sit in VRAM
            gc.collect()
            torch.cuda.empty_cache()

        if mode == "xformers":
            pipe.enable_xformers_memory_efficient_attention()
        elif mode == "tensorrt":
            from anime_mirror import trt_compat

            unet_batch = stream.trt_unet_batch_size
            engine_dir = self.engine_dir(unet_batch, trt_version)
            if not (engine_dir / "unet.engine").exists():
                self.log(
                    f"[pipeline] Building TensorRT engines in {engine_dir}\n"
                    "           This happens once per model/resolution/steps and can take 5-20 minutes."
                )
            engine_dir.mkdir(parents=True, exist_ok=True)
            # Engines are static-shape: they only work at the resolution they were built for.
            stream = trt_compat.accelerate(stream, str(engine_dir), self.height, self.width,
                                           use_cuda_graph=cfg.acceleration.cuda_graph,
                                           all_tactics=cfg.acceleration.all_tactics)
        elif mode != "none":
            raise ValueError(f"unknown acceleration mode {mode!r}")

        if self.controlnet_enabled:
            self._attach_controlnet(stream, use_xformers=(mode == "xformers"))

        self._prepare(stream)
        return stream

    def _attach_controlnet(self, stream, use_xformers: bool) -> None:
        cn_cfg = self.cfg.controlnet
        if self._controlled_unet is None:
            self.log(f"[pipeline] Loading ControlNet {cn_cfg.model_id} ...")
            cn = load_controlnet(cn_cfg.model_id, self.cache_dir, use_xformers)
            self._raw_unet = stream.unet
            self._controlled_unet = ControlledUNet(stream.unet, cn, cn_cfg.conditioning_scale)
        stream.unet = self._controlled_unet

    def _prepare(self, stream, keep_buffer: bool = False) -> None:
        """(Re)compute prompt embeddings and the timestep schedule. Cheap (~10-50 ms)."""
        gen = self.cfg.generation
        old = getattr(stream, "x_t_latent_buffer", None) if keep_buffer else None
        stream.t_list = list(self.t_index_list)
        stream.prepare(
            prompt=self.preset.prompt,
            negative_prompt=self.preset.negative_prompt,
            num_inference_steps=NUM_INFERENCE_STEPS,
            guidance_scale=gen.guidance_scale,
            delta=1.0,
            generator=self.torch.Generator(),
            seed=gen.seed,
        )
        # Keep in-flight latents so a slider move doesn't flash a black frame with multi-step presets.
        new = stream.x_t_latent_buffer
        if old is not None and new is not None and old.shape == new.shape:
            stream.x_t_latent_buffer = old

    # ---------- live controls ----------

    def set_strength(self, strength: float) -> float:
        """Apply a new denoise strength without reloading. Returns the value actually used."""
        s = clamp_strength(strength, self.steps)
        new_list = t_index_list(s, self.steps)
        self.strength = s
        if new_list != self.t_index_list:
            self.t_index_list = new_list
            self._prepare(self.stream, keep_buffer=True)
        return s

    def set_temporal_blend(self, alpha: float) -> float:
        self.blender.set_alpha(alpha)
        return self.blender.alpha

    def set_similarity_filter(self, on: bool) -> None:
        f = self.cfg.flicker
        if on:
            self.stream.enable_similar_image_filter(f.similarity_threshold, f.similarity_max_skip)
        else:
            self.stream.disable_similar_image_filter()
        self.similarity_filter = on

    def can_switch_in_place(self, preset: PresetConfig) -> bool:
        p = self.preset
        return (
            preset.model_id == p.model_id
            and preset.steps == p.steps
            and preset.use_lcm_lora == p.use_lcm_lora
            and preset.lcm_lora_id == p.lcm_lora_id
        )

    def switch_preset_in_place(self, name: str) -> None:
        """Change prompt/strength for a preset that shares this model and step count."""
        preset = self.cfg.presets[name]
        if not self.can_switch_in_place(preset):
            raise ValueError(f"preset '{name}' needs a reload")
        self.preset_name, self.preset = name, preset
        self.strength = preset.strength
        self.t_index_list = preset.t_index_list
        self._prepare(self.stream, keep_buffer=True)
        self.blender.reset()

    def set_controlnet(self, on: bool) -> bool:
        """Toggle ControlNet without reloading where possible. Returns False if a reload is needed
        (TensorRT engines can't take ControlNet inputs, and turning it off should restore TensorRT)."""
        if on == self.controlnet_enabled:
            return True
        if on and self.preset.base != "sd15":
            raise ValueError(f"ControlNet lineart needs an SD 1.5 preset; '{self.preset_name}' is {self.preset.base}")
        if self.acceleration == "tensorrt":
            return False
        if not on and self.requested_acceleration == "tensorrt" and self.fallback_reason is None:
            return False  # we're on xformers only because of ControlNet: reload to get TensorRT back
        if on:
            self.controlnet_enabled = True
            self._attach_controlnet(self.stream, use_xformers=(self.acceleration == "xformers"))
        else:
            self.stream.unet = self._raw_unet
            self.controlnet_enabled = False
        return True

    # ---------- per frame ----------

    def _to_tensor(self, bgr: np.ndarray):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        t = self.torch.from_numpy(rgb).to("cuda", non_blocking=True)
        return t.permute(2, 0, 1).unsqueeze(0).to(self.torch.float16).div_(255.0)  # [1,3,H,W] in [0,1]

    def process(self, frame: Frame, box=None, background=None) -> FrameResult:
        """`box`: face-framing crop (cx, cy, side) or None for the center crop.
        `background`: a BackgroundReplacer with a scene set, or None."""
        torch = self.torch
        t0 = time.perf_counter()
        crop = center_crop_resize(frame.image, self.width, self.height, self.cfg.camera.mirror, box=box)
        mask = None
        model_input = crop
        if background is not None:
            mask = background.mask(crop)
            model_input = background.apply(crop, mask)  # the model sees you in front of the scene
        with torch.no_grad():
            if self.controlnet_enabled:
                cn = self.cfg.controlnet
                self._controlled_unet.cond = self._to_tensor(lineart_from_bgr(model_input, cn.line_sigma, cn.line_gain))
            out = self.stream(self._to_tensor(model_input))             # [1,3,H,W] in [-1,1]
            img = (out[0].float() * 0.5 + 0.5).clamp(0, 1)              # new tensor; never mutate stream's copy
            img = self.blender(img)
            rgb = (img * 255).round().to(torch.uint8).permute(1, 2, 0).contiguous().cpu().numpy()
        self._pending.append((frame.timestamp, crop, mask))
        src_ts, src_img, src_mask = self._pending[0]
        image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        if background is not None and src_mask is not None:
            image = background.apply(image, src_mask)  # clean scene behind you: no background flicker
        return FrameResult(
            image=image,
            source_image=src_img,
            source_ts=src_ts,
            process_ms=(time.perf_counter() - t0) * 1000,
        )

    def render_still(self, bgr: np.ndarray, box=None, background=None) -> np.ndarray:
        """Render one webcam image to a finished output (for the comparison grid).

        The similarity filter would just return the previous output for a repeated frame and
        blending would mix in old frames, so both are paused. The same frame is run steps+2 times
        so the multi-step denoising batch is filled with this image only.
        """
        filt, alpha = self.similarity_filter, self.blender.alpha
        self.set_similarity_filter(False)
        self.blender.set_alpha(0.0)
        frame = Frame(0, bgr, time.perf_counter())
        res = None
        try:
            for _ in range(self.steps + 2):
                res = self.process(frame, box=box, background=background)
        finally:
            self.set_similarity_filter(filt)
            self.blender.set_alpha(alpha)
            self.blender.reset()
        return res.image

    def warmup(self, frame: Frame, n: int) -> None:
        for _ in range(max(n, self.steps)):
            self.process(frame)
        self.blender.reset()
