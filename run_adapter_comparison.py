#!/usr/bin/env python
"""Row-by-row comparison of domain-adaptation strategies on the Unitree G1
pose-conditional generation task.

Five configurations, identical pose conditioning / prompt / scales / seeds —
the ONLY thing that varies per row is which frozen-backbone adapter is attached:

  1. baseline          no adapter (original config, inference only)
  2. textual (dapl)    learnable domain-context text tokens
  3. visual (virda)    CNN bias on the conditioning image
  4. textual+visual    dapl + virda composed
  5. resadapt          zero-conv modulation of ControlNet residuals (no prompt)

Each row generates the same N seeds; results are assembled into a single
labeled grid PNG (rows = configs, cols = seeds), with the shared pose reference
and extracted depth map shown as a header.

Usage:
    python run_adapter_comparison.py            # uses defaults below
    python run_adapter_comparison.py --seeds 11 33 77
"""
from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

import torch
import yaml
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from pose_conditioned_dreambooth import PoseDreamBoothPipeline, PoseExtractor

# (row label, adapter names | None, checkpoint key | None)
# Checkpoint path is built as weights/adapters_<key><suffix>.pt so a rerun with
# retrained adapters can be selected via --ckpt-suffix.
CONFIGS = [
    ("baseline (no adapt)", None, None),
    ("textual prompt (dapl)", ["dapl"], "dapl"),
    ("visual prompt (virda)", ["virda"], "virda"),
    ("textual+visual (dapl+virda)", ["dapl", "virda"], "joint"),
    ("resadapt (ControlNet zero-conv)", ["resadapt"], "resadapt"),
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Adapter comparison grid")
    p.add_argument("--config", default=str(HERE / "config.yaml"))
    p.add_argument("--seeds", nargs="+", type=int, default=[11, 33, 77])
    p.add_argument("--pose-ref", default=None)
    p.add_argument("--crop", nargs=4, type=int, default=None,
                   metavar=("L", "T", "R", "B"),
                   help="Override config pose_ref_crop (use with a new --pose-ref)")
    p.add_argument("--no-crop", action="store_true",
                   help="Disable cropping entirely (use the full pose-ref frame)")
    p.add_argument("--out", default=str(HERE / "outputs" / "adapter_comparison"))
    p.add_argument("--cell", type=int, default=340)
    p.add_argument("--ckpt-suffix", default="",
                   help="Select retrained adapters: weights/adapters_<key><suffix>.pt")
    p.add_argument("--lora-scale", type=float, default=None,
                   help="Override config LoRA scale at inference (applies to ALL rows)")
    p.add_argument("--ip-scale", type=float, default=None,
                   help="Override config IP-Adapter scale at inference (applies to ALL rows)")
    return p.parse_args()


def load_pose_reference(exp: dict, cli_override: str | None,
                        crop_override=None, no_crop=False) -> Image.Image:
    if cli_override:
        src = Path(cli_override)
    elif exp.get("pose_ref_image"):
        src = HERE / exp["pose_ref_image"]
    else:
        raise FileNotFoundError("No pose reference configured.")
    img = Image.open(src).convert("RGB")
    crop = None if no_crop else (crop_override or exp.get("pose_ref_crop"))
    if crop:
        img = img.crop(tuple(crop))
    return img.resize((1024, 1024), Image.LANCZOS)


def load_identity_refs(paths: dict) -> list[Image.Image]:
    ref_dir = HERE / paths["identity_refs_dir"]
    refs = []
    for fname in paths["identity_ref_files"]:
        fp = ref_dir / fname
        if fp.exists():
            refs.append(Image.open(fp).convert("RGB"))
    return refs


def _font(size: int) -> ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", size
        )
    except OSError:
        return ImageFont.load_default()


def build_grid(
    pose_ref: Image.Image,
    depth: Image.Image,
    rows: list[tuple[str, list[Image.Image]]],
    seeds: list[int],
    cell: int,
) -> Image.Image:
    """rows: list of (label, [img per seed]). Header shows pose ref + depth."""
    label_w = 300            # left column for row labels
    n_cols = len(seeds)
    header_h = cell + 30     # pose ref / depth strip
    col_hdr_h = 30           # seed labels
    grid_w = label_w + n_cols * cell
    grid_h = header_h + col_hdr_h + len(rows) * cell

    canvas = Image.new("RGB", (grid_w, grid_h), (18, 18, 18))
    draw = ImageDraw.Draw(canvas)
    f_big = _font(20)
    f_lbl = _font(17)
    f_sm = _font(16)

    # ---- header: pose reference + extracted depth (the shared conditioning) ----
    draw.text((10, 8), "INPUT", fill=(255, 255, 0), font=f_big)
    canvas.paste(pose_ref.resize((cell, cell), Image.LANCZOS), (label_w, 26))
    canvas.paste(depth.resize((cell, cell), Image.LANCZOS), (label_w + cell, 26))
    draw.text((label_w + 6, 6), "pose ref", fill=(0, 255, 255), font=f_sm)
    draw.text((label_w + cell + 6, 6), "depth (ControlNet cond)", fill=(0, 255, 255), font=f_sm)

    # ---- seed column headers ----
    y0 = header_h
    for c, s in enumerate(seeds):
        draw.text((label_w + c * cell + 6, y0 + 6), f"seed {s}", fill=(255, 255, 0), font=f_lbl)

    # ---- rows ----
    y0 += col_hdr_h
    for r, (label, imgs) in enumerate(rows):
        ry = y0 + r * cell
        # wrapped row label in the left gutter
        words, line, lines = label.split(), "", []
        for w in words:
            trial = (line + " " + w).strip()
            if draw.textlength(trial, font=f_lbl) > label_w - 16:
                lines.append(line); line = w
            else:
                line = trial
        if line:
            lines.append(line)
        ty = ry + cell // 2 - len(lines) * 11
        for ln in lines:
            draw.text((10, ty), ln, fill=(255, 255, 255), font=f_lbl)
            ty += 22
        for c, img in enumerate(imgs):
            canvas.paste(img.resize((cell, cell), Image.LANCZOS), (label_w + c * cell, ry))
        draw.line([(0, ry), (grid_w, ry)], fill=(60, 60, 60), width=1)
    return canvas


def main() -> None:
    args = parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    paths, exp = cfg["paths"], cfg["depth"]
    scales, gen = exp["scales"], exp["generation"]

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[pose] building pose reference + depth conditioning ...", flush=True)
    pose_ref = load_pose_reference(exp, args.pose_ref, args.crop, args.no_crop)
    pose_ref.save(out_dir / "_pose_ref.png")
    depth = PoseExtractor.depth_from_image(pose_ref)
    depth.save(out_dir / "_depth.png")
    refs = load_identity_refs(paths)
    print(f"[refs] {len(refs)} identity refs", flush=True)

    lora_scale = args.lora_scale if args.lora_scale is not None else scales["lora"]
    ip_scale = args.ip_scale if args.ip_scale is not None else scales["ip_adapter"]
    print(f"[scales] LoRA={lora_scale}  IP-Adapter={ip_scale}  "
          f"ControlNet={scales['controlnet']}", flush=True)

    rows: list[tuple[str, list[Image.Image]]] = []
    for label, names, key in CONFIGS:
        print(f"\n===== CONFIG: {label} =====", flush=True)
        pdb = PoseDreamBoothPipeline(
            base_model=str(HERE / paths["base_model"]),
            lora_dir=str(HERE / paths["lora_dir"]),
            pose_mode="depth",
            ip_adapter_scale=ip_scale,
        )
        if names:
            ckpt_path = str(HERE / "weights" / f"adapters_{key}{args.ckpt_suffix}.pt")
            print(f"[adapter] attaching {names} from {ckpt_path}", flush=True)
            pdb.attach_adapters(ckpt_path, names)

        imgs: list[Image.Image] = []
        sub = out_dir / (label.split()[0].lower().replace("+", "_"))
        sub.mkdir(exist_ok=True)
        for seed in args.seeds:
            print(f"[gen] {label} seed={seed}", flush=True)
            img = pdb.generate(
                prompt=exp["prompt"],
                pose_image=depth,
                negative_prompt=exp["negative"],
                controlnet_conditioning_scale=scales["controlnet"],
                guidance_scale=gen["guidance_scale"],
                num_inference_steps=gen["num_inference_steps"],
                ip_adapter_image=refs if refs else None,
                lora_scale=lora_scale,
                seed=seed,
            )
            img.save(sub / f"seed{seed}.png")
            imgs.append(img)
        rows.append((label, imgs))

        # free the pipeline so the next fresh build has no leftover hooks/VRAM
        del pdb
        gc.collect()
        torch.cuda.empty_cache()

    grid = build_grid(pose_ref, depth, rows, args.seeds, args.cell)
    grid_path = out_dir / "comparison_grid.png"
    grid.save(grid_path)
    print(f"\n[done] grid -> {grid_path}")


if __name__ == "__main__":
    main()
