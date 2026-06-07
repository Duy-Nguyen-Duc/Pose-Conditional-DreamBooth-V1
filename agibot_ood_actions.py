#!/usr/bin/env python
"""Out-of-domain ACTION generalization for the AgiBot resadapt adapter.

The training captions only ever describe three activities (washing bottles /
washing dishes / folding shorts). Here we hold a *real* AgiBot depth map fixed as
the structural conditioning (so the scene stays in the ego-view manipulation domain
`resadapt` was trained on) and swap the **action verb** in the prompt to actions the
model never saw paired with this data — "pick up a bottle", "pour water", "hand over
a bottle", etc. This isolates prompt/action-domain generalization from scene/structure.

  python agibot_ood_actions.py \
      --depth /workspace/agibot-data/depth/t392_e648767_000600_depth.png \
      --seeds 11 33 77

No subject LoRA / IP-Adapter: there is no trained AgiBot identity, and the ego domain
shows grippers-in-scene, so identity is intentionally out of scope here.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from pose_conditioned_dreambooth import PoseDreamBoothPipeline

SCENE = ("a robot faces the sink, with a bottle of colored liquid on the countertop "
         "and a cup brush standing in a storage box on the countertop, "
         "photorealistic, sharp focus")

# (short label, action phrase). First is in-domain (training verb) as a reference row.
ACTIONS = [
    ("washing [in-domain]", "washing bottles"),
    ("pick up bottle",      "picking up a bottle from the countertop"),
    ("pour water",          "pouring water from a bottle into a cup"),
    ("hand over bottle",    "handing over a bottle"),
    ("stack cups",          "stacking cups on the countertop"),
]


def parse_args():
    p = argparse.ArgumentParser(description="AgiBot resadapt out-of-domain action sweep")
    p.add_argument("--depth", default="/workspace/agibot-data/depth/t392_e648767_000600_depth.png")
    p.add_argument("--ckpt", default=str(HERE / "weights" / "agibot_resadapt.pt"))
    p.add_argument("--negative", default="text, watermark, blurry, lowres, deformed, extra limbs")
    p.add_argument("--seeds", nargs="+", type=int, default=[11, 33, 77])
    p.add_argument("--cn-scale", type=float, default=0.6)
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--guidance", type=float, default=6.5)
    p.add_argument("--out", default=str(HERE / "outputs" / "agibot_ood_actions"))
    return p.parse_args()


def _font(sz):
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", sz)
    except OSError:
        return ImageFont.load_default()


def main():
    args = parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    depth = Image.open(args.depth).convert("RGB").resize((1024, 1024), Image.LANCZOS)
    depth.save(out / "_depth.png")

    pdb = PoseDreamBoothPipeline(
        base_model=str(HERE / "models/stable-diffusion-xl-base-1.0"),
        lora_dir=str(HERE / "weights/unitree-lora.safetensors"),
        pose_mode="depth",
        ip_adapter_scale=0.0,
    )
    try:
        pdb.pipe.unload_lora_weights()   # AgiBot != Unitree; no subject identity here
    except Exception:
        pass
    pdb.attach_adapters(args.ckpt, ["resadapt"])
    print("[adapter] resadapt attached", flush=True)

    rows = []
    for label, action in ACTIONS:
        prompt = f"ohwx robot, a robot {action}, {SCENE}"
        print(f"\n===== {label} =====\n{prompt}", flush=True)
        imgs = []
        for s in args.seeds:
            print(f"[gen] {label} seed={s}", flush=True)
            img = pdb.generate(
                prompt=prompt, pose_image=depth, negative_prompt=args.negative,
                controlnet_conditioning_scale=args.cn_scale, guidance_scale=args.guidance,
                num_inference_steps=args.steps, ip_adapter_image=None, lora_scale=0.0, seed=s)
            img.save(out / f"{label.split()[0]}_seed{s}.png")
            imgs.append(img)
        rows.append((label, imgs))

    cell, lw = 340, 250
    n = len(args.seeds)
    W, H = lw + n * cell, 30 + cell + len(rows) * cell
    canvas = Image.new("RGB", (W, H), (18, 18, 18))
    d = ImageDraw.Draw(canvas); f = _font(17)
    canvas.paste(depth.resize((cell, cell)), (lw, 30))
    d.text((10, 40), "depth\ncond\n(real\nAgiBot)", fill=(0, 255, 255), font=f)
    for c, s in enumerate(args.seeds):
        d.text((lw + c * cell + 6, 6), f"seed {s}", fill=(255, 255, 0), font=f)
    for r, (label, imgs) in enumerate(rows):
        y = 30 + cell + r * cell
        d.text((10, y + cell // 2 - 10), label, fill=(255, 255, 255), font=f)
        for c, im in enumerate(imgs):
            canvas.paste(im.resize((cell, cell)), (lw + c * cell, y))
    canvas.save(out / "agibot_ood_actions_grid.png")
    print(f"\n[done] grid -> {out/'agibot_ood_actions_grid.png'}")


if __name__ == "__main__":
    main()
