#!/usr/bin/env python
"""
run_exp_unitree_depth.py — Unitree G1 generation with Depth-Anything V2 ControlNet.

Why depth instead of OpenPose?
OpenPose and DWPose are trained on human skeletons. They return an empty (all-black)
pose map on metallic humanoid robots because they can't find skin-coloured landmarks.
Depth-Anything V2 estimates 3D surface geometry from any image, so it captures the
robot's posture (lean, arm reach, stance) without skeleton detection.

Reads all configuration from config.yaml (the [depth] section):
  - Pose reference image (any robot/human photo in the target pose)
  - Prompt, negative prompt
  - IP-Adapter / LoRA / ControlNet scales
  - Seeds and generation parameters

Winning config (verified across 10 seeds, R1 + R2):
  controlnet_scale=0.55, ip_adapter_scale=0.72, neutral prompt
  → Identity=5, Pose=5, Naturalness=5 on all seeds

Usage:
    python run_exp_unitree_depth.py                          # uses config.yaml
    python run_exp_unitree_depth.py --config my.yaml         # alternate config
    python run_exp_unitree_depth.py --pose-ref robot.jpg     # override pose source
    python run_exp_unitree_depth.py --seeds 11 33 77         # override seeds
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import yaml
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from pose_conditioned_dreambooth import PoseDreamBoothPipeline, PoseExtractor


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Unitree G1 Depth-Anything V2 generation")
    p.add_argument("--config", default=str(HERE / "config.yaml"))
    p.add_argument(
        "--pose-ref", default=None,
        help="Path to any robot/human photo in the desired pose "
             "(overrides depth.pose_ref_image in config.yaml)",
    )
    p.add_argument("--seeds", nargs="+", type=int, default=None,
                   help="Override seeds from config")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def load_identity_refs(paths: dict) -> list[Image.Image]:
    ref_dir = HERE / paths["identity_refs_dir"]
    refs = []
    for fname in paths["identity_ref_files"]:
        fp = ref_dir / fname
        if fp.exists():
            refs.append(Image.open(fp).convert("RGB"))
    if not refs:
        print(
            f"[warn] No identity reference images found in {ref_dir}.\n"
            "       Fetch G1 reference photos with: bash download_ref_images.sh",
            flush=True,
        )
    else:
        print(f"[refs] {len(refs)} identity reference image(s) loaded", flush=True)
    return refs


def load_pose_reference(exp: dict, cli_override: str | None) -> Image.Image:
    """Load, crop, and resize the pose reference image to 1024×1024."""
    if cli_override:
        src = Path(cli_override)
    elif exp.get("pose_ref_image"):
        src = HERE / exp["pose_ref_image"]
    else:
        raise FileNotFoundError(
            "No pose reference image configured.\n"
            "  Option A: set depth.pose_ref_image in config.yaml\n"
            "  Option B: pass --pose-ref <path-to-robot-or-human-photo.jpg>"
        )

    if not src.exists():
        raise FileNotFoundError(
            f"Pose reference image not found: {src}\n"
            "Provide any photo of the Unitree G1 (or a human) in the target pose."
        )

    img = Image.open(src).convert("RGB")
    crop = exp.get("pose_ref_crop")
    if crop:
        left, top, right, bottom = crop
        img = img.crop((left, top, right, bottom))
        print(f"[pose] Cropped to [{left}, {top}, {right}, {bottom}]", flush=True)

    return img.resize((1024, 1024), Image.LANCZOS)


def make_result_grid(
    ref: Image.Image,
    depth: Image.Image,
    imgs: list[Image.Image],
    seeds: list[int],
    cell: int = 320,
) -> Image.Image:
    """Grid: [ref | depth | seed_0 | seed_1 | ...]"""
    tiles = [("ref", ref), ("depth", depth)] + [
        (f"s{seeds[i]}", imgs[i]) for i in range(len(imgs))
    ]
    grid = Image.new("RGB", (len(tiles) * cell, cell + 26), (18, 18, 18))
    draw = ImageDraw.Draw(grid)
    try:
        fnt = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
    except OSError:
        fnt = ImageFont.load_default()
    for col, (label, img) in enumerate(tiles):
        grid.paste(img.convert("RGB").resize((cell, cell), Image.LANCZOS), (col * cell, 26))
        draw.text((col * cell + 6, 4), label, fill=(255, 255, 0), font=fnt)
    return grid


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    args = parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    paths = cfg["paths"]
    exp = cfg["depth"]

    os.environ.setdefault("HF_HOME", str(HERE / paths["hf_cache"]))
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

    out_dir = HERE / paths["output_dir"] / exp["output_subdir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Load pose reference → extract depth map ───────────────────────────────
    print("[pose] Loading pose reference image ...", flush=True)
    ref_img = load_pose_reference(exp, args.pose_ref)
    ref_img.save(out_dir / "_pose_ref.png")
    print(f"[pose] Reference saved → {out_dir}/_pose_ref.png", flush=True)

    print("[depth] Running Depth-Anything V2 ...", flush=True)
    depth_map = PoseExtractor.depth_from_image(ref_img)
    depth_map.save(out_dir / "_pose_depth.png")
    print(f"[depth] Depth map saved → {out_dir}/_pose_depth.png", flush=True)

    # ── Identity refs ─────────────────────────────────────────────────────────
    refs = load_identity_refs(paths)

    # ── Pipeline (depth ControlNet) ───────────────────────────────────────────
    scales = exp["scales"]
    pipe = PoseDreamBoothPipeline(
        base_model=str(HERE / paths["base_model"]),
        lora_dir=str(HERE / paths["lora_dir"]),
        pose_mode="depth",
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
            pose_image=depth_map,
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

    grid_path = out_dir / "grid.png"
    make_result_grid(ref_img, depth_map, imgs, seeds).save(grid_path)
    print(f"\n[done] {len(imgs)} images — grid → {grid_path}")


if __name__ == "__main__":
    main()
