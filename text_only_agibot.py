#!/usr/bin/env python
"""Text-only AgiBot G1 generation: SDXL + DreamBooth LoRA + IP-Adapter, NO ControlNet.

This is the "DreamBooth only" path requested for the AgiBot goal: drop the depth /
pose ControlNet entirely and place the AgiBot G1 in *novel scenes that are not in
the training data* using **text conditioning alone**, with identity coming from
the DreamBooth subject LoRA (`train_agibot_lora.py`) and, optionally, an IP-Adapter
identity anchor.

Contrast with the rest of the repo: `run_exp_unitree_depth.py` /
`agibot_phase34.py` use `StableDiffusionXLControlNetPipeline` and require a pose /
depth map. Here we use a plain `StableDiffusionXLPipeline` — there is no structural
conditioning, so the scene is whatever the prompt + SDXL prior produce, and the
egocentric-ControlNet humanoid prior (RESULTS.md §2) is removed from the loop.

Usage:
  python text_only_agibot.py --lora weights/agibot-g1-lora --token "ohwx robot"
  python text_only_agibot.py --lora weights/agibot-g1-lora --no-ip          # LoRA only
  python text_only_agibot.py --prompts "ohwx robot standing in a snowy forest"
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
DEFAULT_BASE = str(HERE / "models" / "stable-diffusion-xl-base-1.0")

_IP_HUB = "h94/IP-Adapter"
_IP_SUB = "sdxl_models"
_IP_W = "ip-adapter-plus_sdxl_vit-h.safetensors"
_IP_ENC = "models/image_encoder"

# Out-of-distribution scenes: NONE of these (beach, forest, office, city, …) appear
# in the AgiBot training tasks (washing bottles / dishes, folding shorts). {S} = token.
OOD_SCENES = [
    "{S} standing on a sandy beach at sunset, ocean waves behind, golden hour light",
    "{S} walking through a snowy pine forest, soft overcast daylight",
    "{S} standing in a modern open-plan office with glass walls and desks",
    "{S} on a busy neon-lit city street at night, cyberpunk atmosphere",
    "{S} in a sunlit public park with green grass and trees, people in the distance",
    "{S} inside a grand library with tall wooden bookshelves, warm lighting",
]
NEG = ("blurry, low quality, distorted, deformed, extra limbs, missing limbs, "
       "text, letters, words, logo, watermark, signage, cartoon, painting, lowres")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Text-only SDXL + LoRA + IP-Adapter (no ControlNet)")
    p.add_argument("--base-model", default=DEFAULT_BASE)
    p.add_argument("--lora", default=str(HERE / "weights" / "agibot-g1-lora"),
                   help="DreamBooth LoRA dir or .safetensors (load_lora_weights compatible)")
    p.add_argument("--token", default="ohwx robot", help="Subject token used in prompts")
    p.add_argument("--prompts", nargs="*", default=None,
                   help="Explicit prompts (override the default OOD scene set)")
    p.add_argument("--ip-ref", default=str(HERE / "data" / "agibot_g1_ref_images" / "g1_hero.jpg"),
                   help="IP-Adapter identity reference image")
    p.add_argument("--no-ip", action="store_true", help="Disable IP-Adapter (LoRA-only)")
    p.add_argument("--ip-scale", type=float, default=0.6)
    p.add_argument("--lora-scale", type=float, default=0.9)
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--guidance", type=float, default=6.5)
    p.add_argument("--seeds", type=int, nargs="*", default=[11, 33])
    p.add_argument("--resolution", type=int, default=1024)
    p.add_argument("--out", default=str(HERE / "outputs" / "text_only_agibot"))
    return p.parse_args()


def font(sz: int):
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", sz)
    except OSError:
        return ImageFont.load_default()


def main() -> None:
    from diffusers import StableDiffusionXLPipeline

    args = parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    device = "cuda"

    print(f"[init] loading SDXL base: {args.base_model}", flush=True)
    pipe = StableDiffusionXLPipeline.from_pretrained(
        args.base_model, torch_dtype=torch.bfloat16, use_safetensors=True, variant="fp16").to(device)
    pipe.set_progress_bar_config(disable=True)

    print(f"[init] loading DreamBooth LoRA: {args.lora}", flush=True)
    pipe.load_lora_weights(args.lora)

    use_ip = not args.no_ip
    if use_ip:
        from transformers import CLIPVisionModelWithProjection
        print(f"[init] loading IP-Adapter Plus (ViT-H), scale={args.ip_scale}", flush=True)
        pipe.image_encoder = CLIPVisionModelWithProjection.from_pretrained(
            _IP_HUB, subfolder=_IP_ENC, torch_dtype=torch.bfloat16).to(device)
        pipe.load_ip_adapter(_IP_HUB, subfolder=_IP_SUB, weight_name=_IP_W)
        pipe.set_ip_adapter_scale(args.ip_scale)
        ip_ref = Image.open(args.ip_ref).convert("RGB")
        print(f"[init] IP identity ref: {args.ip_ref}", flush=True)
    else:
        ip_ref = None
        print("[init] IP-Adapter DISABLED (LoRA-only identity)", flush=True)

    prompts = args.prompts or [s.format(S=args.token) for s in OOD_SCENES]
    records = []
    for pi, prompt in enumerate(prompts):
        for seed in args.seeds:
            gen = torch.Generator(device=device).manual_seed(seed)
            call = dict(
                prompt=prompt, negative_prompt=NEG,
                num_inference_steps=args.steps, guidance_scale=args.guidance,
                height=args.resolution, width=args.resolution, generator=gen,
                cross_attention_kwargs={"scale": args.lora_scale})
            if use_ip:
                call["ip_adapter_image"] = ip_ref
            print(f"[gen] p{pi} seed={seed}: {prompt[:60]}...", flush=True)
            img = pipe(**call).images[0]
            fn = out / f"scene{pi}_seed{seed}.png"
            img.save(fn)
            records.append((pi, prompt, seed, fn))

    # contact-sheet grid: rows = scenes, cols = seeds
    cell, lw, hh = 384, 40, 26
    cols, rows = len(args.seeds), len(prompts)
    W, H = lw + cols * cell, hh + rows * cell
    canvas = Image.new("RGB", (W, H), (16, 16, 16))
    d = ImageDraw.Draw(canvas); f = font(14)
    tag = f"text-only | LoRA {args.lora_scale}" + (f" | IP {args.ip_scale}" if use_ip else " | no-IP")
    d.text((6, 6), tag, fill=(255, 255, 0), font=f)
    for c, s in enumerate(args.seeds):
        d.text((lw + c * cell + 6, 8), f"seed {s}", fill=(0, 255, 255), font=f)
    for pi, prompt, seed, fn in records:
        c = args.seeds.index(seed)
        canvas.paste(Image.open(fn).resize((cell, cell)), (lw + c * cell, hh + pi * cell))
    for pi in range(rows):
        d.text((4, hh + pi * cell + cell // 2), f"s{pi}", fill=(255, 255, 255), font=f)
    grid = out / "grid_text_only.png"
    canvas.save(grid)
    print(f"[done] {len(records)} images → {out}\n[grid] {grid}", flush=True)


if __name__ == "__main__":
    main()
