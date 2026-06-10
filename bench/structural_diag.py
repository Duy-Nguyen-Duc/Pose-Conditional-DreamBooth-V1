#!/usr/bin/env python
"""Finding #1 — STRUCTURAL diagnosis: why exocentric preserves identity, egocentric doesn't.

Hypothesis: a subject's identity is learnable/preservable (by DreamBooth LoRA or IP-Adapter)
only when, in the training data, the subject is (a) a LARGE fraction of the frame and (b) the
INVARIANT signal across DIVERSE backgrounds. We measure both, per dataset, with one consistent
method (Depth-Anything foreground split + CLIP region embeddings):

  subject_frac      Otsu near/far split → fraction of pixels that are the near "subject" region.
  bg_diversity      mean pairwise CLIP distance of the BACKGROUND region across the set
                    (high = backgrounds vary → subject is separable from context).
  subj_diversity    mean pairwise CLIP distance of the SUBJECT region across the set
                    (how much the subject pixels themselves vary).
  invariance_ratio  bg_diversity / subj_diversity. >1 → the *background* is the variable and the
                    subject is the invariant (→ identity binds to the subject, GOOD). <1 → the
                    *subject* varies more than the background (→ the scene is the invariant, so a
                    LoRA/encoder binds the scene as "identity", BAD).

Exocentric sets: data/agibot_g1_ref_images + data/unitree_g1_ref_images.
Egocentric set:  a spread of the curated AgiBot head-camera frames.
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))


def foreground_mask(depth_L: np.ndarray) -> np.ndarray:
    """Otsu near/far split on a depth map (near=bright). Returns bool subject mask."""
    import cv2
    d = depth_L.astype(np.uint8)
    thr, _ = cv2.threshold(d, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return d > thr


def analyze(paths, label, M):
    from pose_conditioned_dreambooth import PoseExtractor
    fracs, subj_embs, bg_embs = [], [], []
    for p in paths:
        im = Image.open(p).convert("RGB").resize((512, 512))
        depth = np.asarray(PoseExtractor.depth_from_image(im, target_size=512).convert("L"))
        m = foreground_mask(depth)
        fracs.append(float(m.mean()))
        arr = np.asarray(im)
        subj = arr.copy(); subj[~m] = 127            # keep subject, grey the bg
        bg = arr.copy();   bg[m] = 127               # keep bg, grey the subject
        subj_embs.append(M._clip_img([Image.fromarray(subj)]))
        bg_embs.append(M._clip_img([Image.fromarray(bg)]))
    S = torch.cat(subj_embs); B = torch.cat(bg_embs)

    def pairwise_dist(E):
        sim = (E @ E.T).cpu().numpy()
        iu = np.triu_indices(len(E), k=1)
        return float((1 - sim[iu]).mean())

    subj_div = pairwise_dist(S); bg_div = pairwise_dist(B)
    return dict(n=len(paths), subject_frac=float(np.mean(fracs)),
                bg_diversity=bg_div, subj_diversity=subj_div,
                invariance_ratio=bg_div / max(subj_div, 1e-6))


def main():
    from bench.metrics import Metrics
    M = Metrics()

    exo = (sorted(glob.glob(str(REPO / "data/agibot_g1_ref_images/*"))) +
           sorted(glob.glob(str(REPO / "data/unitree_g1_ref_images/*"))))
    ego_all = sorted(glob.glob("/workspace/agibot-data/frames/*.jpg"))
    ego = ego_all[::max(1, len(ego_all) // 36)][:36]      # ~36 spread across tasks

    print(f"[data] exocentric refs: {len(exo)}   egocentric frames: {len(ego)}", flush=True)
    R = {"exocentric (robot refs)": analyze(exo, "exo", M),
         "egocentric (head-cam frames)": analyze(ego, "ego", M)}

    print(f"\n{'set':30s}{'subj_frac↑':>12}{'bg_div↑':>9}{'subj_div':>10}{'invar_ratio':>13}")
    for k, v in R.items():
        print(f"{k:30s}{v['subject_frac']:>12.3f}{v['bg_diversity']:>9.3f}"
              f"{v['subj_diversity']:>10.3f}{v['invariance_ratio']:>13.2f}")
    import json
    json.dump(R, open(REPO / "outputs/bench/structural_diag.json", "w"), indent=2)
    print("\n[interpretation]")
    print("  invariance_ratio > 1  → background is the variable, subject the invariant → identity binds to subject")
    print("  invariance_ratio < 1  → subject varies more than background → the SCENE is the invariant → identity binds to the scene")


if __name__ == "__main__":
    main()
