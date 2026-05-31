#!/usr/bin/env python
"""
run_exp_unitree.py — Unitree G1 pose-conditioned generation (OpenPose / skeleton mode).

Reads all configuration from config.yaml:  prompt, negative prompt, COCO-18
keypoints, IP-Adapter / LoRA / ControlNet scales, and generation seeds.
Edit config.yaml to change any parameter without touching this file.

Pipeline:  SDXL 1.0 + DreamBooth LoRA v7 (ohwx token, rank=32)
           + OpenPose ControlNet  (thibaud/controlnet-openpose-sdxl-1.0)
           + IP-Adapter Plus ViT-H  (h94/IP-Adapter)

Usage:
    python run_exp_unitree.py                      # uses config.yaml
    python run_exp_unitree.py --config my.yaml     # alternate config file
    python run_exp_unitree.py --seeds 42 63 100    # override seeds from CLI
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Optional

import yaml
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from pose_conditioned_dreambooth import PoseDreamBoothPipeline, PoseExtractor


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Unitree G1 OpenPose generation")
    p.add_argument("--config", default=str(HERE / "config.yaml"),
                   help="Path to YAML config (default: config.yaml)")
    p.add_argument("--seeds", nargs="+", type=int, default=None,
                   help="Override seeds from the config file")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def load_identity_refs(paths: dict) -> list[Image.Image]:
    ref_dir = Path(paths["identity_refs_dir"])
    refs = []
    for fname in paths["identity_ref_files"]:
        fp = ref_dir / fname
        if fp.exists():
            refs.append(Image.open(fp).convert("RGB"))
    if not refs:
        print(
            f"[warn] No identity reference images found in {ref_dir}.\n"
            "       IP-Adapter will run with a blank placeholder "
            "(identity locking disabled).\n"
            "       Fetch G1 reference photos with: bash download_ref_images.sh",
            flush=True,
        )
    else:
        print(f"[refs] {len(refs)} identity reference image(s) loaded", flush=True)
    return refs


def parse_keypoints(raw: list) -> list[Optional[tuple[int, int]]]:
    return [tuple(pt) if pt is not None else None for pt in raw]


def make_strip(pose: Image.Image, imgs: list[Image.Image],
               seeds: list[int], cell: int = 256) -> Image.Image:
    all_items = [(pose, "pose")] + [(img, f"s{s}") for img, s in zip(imgs, seeds)]
    cols = (len(all_items) + 1) // 2
    strip = Image.new("RGB", (cell * cols, (cell + 22) * 2), (12, 12, 12))
    draw = ImageDraw.Draw(strip)
    try:
        fnt = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 12)
    except OSError:
        fnt = ImageFont.load_default()
    for i, (img, label) in enumerate(all_items):
        row, col = divmod(i, cols)
        x, y = col * cell, row * (cell + 22)
        strip.paste(img.resize((cell, cell), Image.LANCZOS), (x, y))
        draw.text((x + 4, y + cell + 4), label, fill=(150, 150, 150), font=fnt)
    return strip


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    args = parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    paths = cfg["paths"]
    exp = cfg["openpose"]

    # Point HuggingFace cache to the project-local directory
    os.environ.setdefault("HF_HOME", str(HERE / paths["hf_cache"]))
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

    out_dir = HERE / paths["output_dir"] / exp["output_subdir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Pose map ─────────────────────────────────────────────────────────────
    keypoints = parse_keypoints(exp["keypoints"])
    pp = exp["pose_params"]
    pose = PoseExtractor.from_keypoints(
        keypoints,
        canvas_size=(1024, 1024),
        body_only=pp["body_only"],
        drop_torso_limbs=pp["drop_torso_limbs"],
        line_width=pp["line_width"],
        blur_radius=pp["blur_radius"],
    )
    pose.save(out_dir / "posemap.png")
    print(f"[pose] Saved → {out_dir}/posemap.png", flush=True)

    # ── Identity refs ─────────────────────────────────────────────────────────
    refs = load_identity_refs(paths)

    # ── Pipeline ──────────────────────────────────────────────────────────────
    scales = exp["scales"]
    pipe = PoseDreamBoothPipeline(
        base_model=str(HERE / paths["base_model"]),
        lora_dir=str(HERE / paths["lora_dir"]),
        pose_mode="openpose",
        ip_adapter_scale=scales["ip_adapter"],
    )

    # ── Generate ──────────────────────────────────────────────────────────────
    gen = exp["generation"]
    seeds = args.seeds if args.seeds is not None else gen["seeds"]
    imgs: list[Image.Image] = []

    for seed in seeds:
        print(f"[gen]  seed={seed} ...", flush=True)
        img = pipe.generate(
            prompt=exp["prompt"],
            pose_image=pose,
            negative_prompt=exp["negative"],
            controlnet_conditioning_scale=scales["controlnet"],
            guidance_scale=gen["guidance_scale"],
            num_inference_steps=gen["num_inference_steps"],
            ip_adapter_image=refs if refs else None,
            lora_scale=scales["lora"],
            seed=seed,
        )
        out_path = out_dir / f"seed{seed}.png"
        img.save(out_path)
        imgs.append(img)
        print(f"       → {out_path}", flush=True)

    strip_path = out_dir / "strip.png"
    make_strip(pose, imgs, seeds).save(strip_path)
    print(f"\n[done] {len(imgs)} images — strip → {strip_path}")


if __name__ == "__main__":
    main()
