#!/usr/bin/env python
"""Sanity generation for the AgiBot-fine-tuned resadapt adapter (Phase 2 demo).

Generates from a depth-map conditioning with the AgiBot-trained `resadapt` attached,
vs. the same pipeline without it (baseline), at identical seeds — so every difference
is the domain adaptation. No subject LoRA / IP-Adapter (we have no third-person G1
identity bank; this isolates the scene/structure realism the fine-tune adds).

  python agibot_gen.py --depth /workspace/agibot-data/depth/<...>_depth.png \
      --prompt "ohwx robot, a robot pick washing bottles, ... photorealistic" \
      --ckpt weights/agibot_resadapt.pt --seeds 11 33 77
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from pose_conditioned_dreambooth import PoseDreamBoothPipeline


def parse_args():
    p = argparse.ArgumentParser(description="AgiBot resadapt sanity generation")
    p.add_argument("--depth", required=True, help="Depth map PNG (ControlNet conditioning)")
    p.add_argument("--prompt", required=True)
    p.add_argument("--negative", default="text, watermark, blurry, lowres, deformed, extra limbs")
    p.add_argument("--ckpt", default=str(HERE / "weights" / "agibot_resadapt.pt"))
    p.add_argument("--ip-scale", type=float, default=0.7,
                   help="IP-Adapter scale for the identity row (0 disables)")
    p.add_argument("--ip-refs", nargs="+", default=None,
                   help="Identity reference image(s) for the IP-Adapter (this dataset's robot)")
    p.add_argument("--seeds", nargs="+", type=int, default=[11, 33, 77])
    p.add_argument("--cn-scale", type=float, default=0.6)
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--guidance", type=float, default=6.5)
    p.add_argument("--out", default=str(HERE / "outputs" / "agibot_demo"))
    return p.parse_args()


def _font(sz):
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", sz)
    except OSError:
        return ImageFont.load_default()


def build_pipe(attach_ckpt: str | None, ip_scale: float = 0.0):
    pdb = PoseDreamBoothPipeline(
        base_model=str(HERE / "models/stable-diffusion-xl-base-1.0"),
        lora_dir=str(HERE / "weights/unitree-lora.safetensors"),
        pose_mode="depth",
        ip_adapter_scale=ip_scale,   # >0 loads the IP-Adapter
    )
    try:
        pdb.pipe.unload_lora_weights()   # AgiBot != Unitree subject; identity comes from IP refs
    except Exception:
        pass
    if attach_ckpt:
        pdb.attach_adapters(attach_ckpt, ["resadapt"])
    return pdb


def main():
    import gc, torch
    args = parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    depth = Image.open(args.depth).convert("RGB").resize((1024, 1024), Image.LANCZOS)
    depth.save(out / "_depth.png")

    ip_refs = None
    if args.ip_refs:
        ip_refs = [Image.open(p).convert("RGB") for p in args.ip_refs]
        print(f"[ip] {len(ip_refs)} identity reference(s)", flush=True)

    # (label, ckpt, ip_scale)
    configs = [
        ("resadapt (no IP)", args.ckpt, 0.0),
        (f"resadapt + IP-Adapter (s={args.ip_scale})", args.ckpt, args.ip_scale),
    ]
    rows = []
    for label, ckpt, ips in configs:
        print(f"\n===== {label} =====", flush=True)
        pdb = build_pipe(ckpt, ip_scale=ips)
        use_refs = ip_refs if (ips > 0 and ip_refs) else None
        imgs = []
        for s in args.seeds:
            print(f"[gen] {label} seed={s}", flush=True)
            img = pdb.generate(
                prompt=args.prompt, pose_image=depth, negative_prompt=args.negative,
                controlnet_conditioning_scale=args.cn_scale, guidance_scale=args.guidance,
                num_inference_steps=args.steps, ip_adapter_image=use_refs, lora_scale=0.0, seed=s)
            img.save(out / f"{label.split()[0]}_{'ip' if ips>0 else 'noip'}_seed{s}.png")
            imgs.append(img)
        rows.append((label, imgs))
        del pdb; gc.collect(); torch.cuda.empty_cache()

    # grid: rows = {depth, baseline, adapted}, cols = seeds
    cell, lw = 340, 230
    n = len(args.seeds)
    W, H = lw + n * cell, 30 + cell + len(rows) * cell
    canvas = Image.new("RGB", (W, H), (18, 18, 18))
    d = ImageDraw.Draw(canvas); f = _font(17)
    canvas.paste(depth.resize((cell, cell)), (lw, 30))
    d.text((10, 40), "depth\ncond", fill=(0, 255, 255), font=f)
    for c, s in enumerate(args.seeds):
        d.text((lw + c * cell + 6, 6), f"seed {s}", fill=(255, 255, 0), font=f)
    for r, (label, imgs) in enumerate(rows):
        y = 30 + cell + r * cell
        d.text((10, y + cell // 2), label, fill=(255, 255, 255), font=f)
        for c, im in enumerate(imgs):
            canvas.paste(im.resize((cell, cell)), (lw + c * cell, y))
    canvas.save(out / "agibot_demo_grid.png")
    print(f"\n[done] grid -> {out/'agibot_demo_grid.png'}")


if __name__ == "__main__":
    main()
