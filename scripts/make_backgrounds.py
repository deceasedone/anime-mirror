"""Generate the anime background scenes once, on your own GPU (no downloads besides the model you already have).

Run:  python scripts/make_backgrounds.py            (skips scenes that already exist)
      python scripts/make_backgrounds.py --force    (regenerate all)
Scenes and their prompts are in config.yaml -> background.scenes. Output: backgrounds/generated/<name>.png
Run it while Anime Mirror is NOT running (both need the GPU memory).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from anime_mirror.config import apply_privacy_env, load_config  # noqa: E402

NEGATIVE = "people, person, girl, boy, face, text, watermark, lowres, blurry"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    cfg = load_config(args.config)
    apply_privacy_env(cfg)
    b, g = cfg.background, cfg.generation
    out_dir = cfg.resolve_path(b.dir) / "generated"
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = {n: p for n, p in b.scenes.items() if args.force or not (out_dir / f"{n}.png").exists()}
    if not todo:
        print(f"All {len(b.scenes)} scenes already exist in {out_dir}. Use --force to regenerate.")
        return 0

    import torch
    from diffusers import LCMScheduler, StableDiffusionPipeline

    cache = str(cfg.resolve_path(cfg.model.cache_dir))
    print(f"Loading {b.model_id} + LCM-LoRA ...")
    kw = dict(torch_dtype=torch.float16, cache_dir=cache, safety_checker=None, requires_safety_checker=False)
    try:
        pipe = StableDiffusionPipeline.from_pretrained(b.model_id, variant="fp16", **kw)
    except (OSError, ValueError):
        pipe = StableDiffusionPipeline.from_pretrained(b.model_id, **kw)
    pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
    pipe.load_lora_weights("latent-consistency/lcm-lora-sdv1-5", cache_dir=cache)
    pipe.fuse_lora()
    pipe = pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)

    for i, (name, prompt) in enumerate(todo.items(), 1):
        gen = torch.Generator("cuda").manual_seed(args.seed + i)
        img = pipe(prompt + ", masterpiece, best quality, detailed background", negative_prompt=NEGATIVE,
                   num_inference_steps=args.steps, guidance_scale=1.5, width=g.width, height=g.height,
                   generator=gen).images[0]
        path = out_dir / f"{name}.png"
        img.save(path)
        print(f"  [{i}/{len(todo)}] {name}: {path}")
    print("Done. Pick a scene in the control panel (Background) or press Ctrl+Alt+B.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
