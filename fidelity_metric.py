#!/usr/bin/env python
"""Quantitative subject-fidelity metric for the adapter comparison.

For each generated image we measure how close it is to the REAL Unitree G1
reference photos, using the two embeddings standard in the DreamBooth literature:

  CLIP-I : cosine similarity of CLIP image embeddings (openai/clip-vit-large-patch14)
  DINO   : cosine similarity of DINOv2 embeddings    (facebook/dinov2-base)

Each generated image is scored as its MEAN cosine similarity to all G1 refs.
Scores are averaged per config (over seeds, per pose and combined). Higher =
closer to the real robot. The baseline row is the reference; Δ columns show
whether an adapter moves toward (+) or away (−) from the G1 vs. no adaptation.

NOTE: scored on full frames (no robot crop), so absolute values include shared
background; the per-config DELTAS vs baseline are the meaningful signal since the
scene/prompt is identical across configs.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

HERE = Path(__file__).resolve().parent
REF_DIR = HERE / "data" / "unitree_g1_ref_images"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CLIP+DINO fidelity of comparison outputs")
    p.add_argument("--pose1-dir", default=str(HERE / "outputs" / "adapter_comparison"))
    p.add_argument("--pose2-dir", default=str(HERE / "outputs" / "adapter_comparison_pose2"))
    return p.parse_args()
CONFIGS = [  # (label, subdir)
    ("baseline (no adapt)", "baseline"),
    ("textual (dapl)", "textual"),
    ("visual (virda)", "visual"),
    ("textual+visual", "textual_visual"),
    ("resadapt", "resadapt"),
]
IMG_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def load_encoders():
    from transformers import (AutoImageProcessor, AutoModel, CLIPModel,
                              CLIPProcessor)
    print("[load] CLIP ViT-L/14 ...", flush=True)
    clip = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").to(DEV).eval()
    clip_proc = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
    print("[load] DINOv2-base ...", flush=True)
    dino = AutoModel.from_pretrained("facebook/dinov2-base").to(DEV).eval()
    dino_proc = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
    return clip, clip_proc, dino, dino_proc


@torch.no_grad()
def embed(imgs: list[Image.Image], clip, clip_proc, dino, dino_proc):
    """Return L2-normalized (clip_emb, dino_emb) stacks for a list of PIL images."""
    ci = clip_proc(images=imgs, return_tensors="pt").to(DEV)
    ce = clip.get_image_features(**ci)
    ce = F.normalize(ce, dim=-1)
    di = dino_proc(images=imgs, return_tensors="pt").to(DEV)
    de = dino(**di).last_hidden_state[:, 0]  # CLS token
    de = F.normalize(de, dim=-1)
    return ce, de


def main() -> None:
    args = parse_args()
    global POSES
    POSES = {
        "pose1 (wipe)": Path(args.pose1_dir),
        "pose2 (figure03)": Path(args.pose2_dir),
    }
    refs = [Image.open(p).convert("RGB")
            for p in sorted(REF_DIR.iterdir()) if p.suffix.lower() in IMG_EXT]
    print(f"[refs] {len(refs)} real G1 reference images", flush=True)
    clip, clip_proc, dino, dino_proc = load_encoders()
    ref_clip, ref_dino = embed(refs, clip, clip_proc, dino, dino_proc)

    def score(img: Image.Image):
        c, d = embed([img], clip, clip_proc, dino, dino_proc)
        return (c @ ref_clip.T).mean().item(), (d @ ref_dino.T).mean().item()

    # results[pose][config] = (clip_mean, dino_mean)
    results: dict[str, dict[str, tuple[float, float]]] = {}
    for pose, root in POSES.items():
        results[pose] = {}
        for label, sub in CONFIGS:
            files = sorted((root / sub).glob("seed*.png"))
            cs, ds = [], []
            for fp in files:
                c, d = score(Image.open(fp).convert("RGB"))
                cs.append(c); ds.append(d)
            results[pose][label] = (float(np.mean(cs)), float(np.mean(ds)))

    # ---- report ----
    def base(pose):
        return results[pose]["baseline (no adapt)"]

    for pose in POSES:
        bc, bd = base(pose)
        print(f"\n===== {pose} =====")
        print(f"{'config':<22}{'CLIP-I':>9}{'Δ':>8}   {'DINO':>9}{'Δ':>8}")
        for label, _ in CONFIGS:
            c, d = results[pose][label]
            print(f"{label:<22}{c:>9.4f}{c-bc:>+8.4f}   {d:>9.4f}{d-bd:>+8.4f}")

    # combined over both poses
    print(f"\n===== COMBINED (both poses) =====")
    bc = np.mean([base(p)[0] for p in POSES]); bd = np.mean([base(p)[1] for p in POSES])
    print(f"{'config':<22}{'CLIP-I':>9}{'Δ':>8}   {'DINO':>9}{'Δ':>8}")
    for label, _ in CONFIGS:
        c = np.mean([results[p][label][0] for p in POSES])
        d = np.mean([results[p][label][1] for p in POSES])
        print(f"{label:<22}{c:>9.4f}{c-bc:>+8.4f}   {d:>9.4f}{d-bd:>+8.4f}")
    print("\nHigher = closer to real G1. Δ is vs. baseline (no adapt).")


if __name__ == "__main__":
    main()
