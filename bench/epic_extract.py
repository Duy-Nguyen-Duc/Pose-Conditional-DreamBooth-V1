#!/usr/bin/env python
"""Extract a curated egocentric-frame set from EPIC-KITCHENS videos for Stage-1 prior finetuning.

Decodes EPIC participant videos at a low fps, curates by sharpness (variance-of-Laplacian), and
writes JPEGs + a manifest (frame, caption) that `train_agibot_lora.py --manifest` can train on.
Caption is a generic domain anchor ("egocentric kitchen POV") — Stage 1 is broad distribution
finetuning to close the prior gap, NOT a rare-token subject DreamBooth.

Run:  python -m bench.epic_extract --videos /workspace/epic-data/P01/videos/*.MP4 --fps 1 --max 3000
"""
from __future__ import annotations

import argparse
import csv
import glob
from pathlib import Path

import numpy as np

OUT_DIR = Path("/workspace/epic-data/frames")
MANIFEST = Path("/workspace/epic-data/manifest_epic.csv")
CAPTION = "egocentric kitchen POV, first person view of hands manipulating objects, photo"


def sharpness(img) -> float:
    import cv2
    return float(cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var())


def main():
    import imageio.v3 as iio
    import av  # noqa: F401  (registers the pyav plugin)
    from PIL import Image

    p = argparse.ArgumentParser()
    p.add_argument("--videos", nargs="+", required=True)
    p.add_argument("--fps", type=float, default=1.0)
    p.add_argument("--max", type=int, default=3000, help="cap total kept frames")
    p.add_argument("--sharp-frac", type=float, default=0.6)
    args = p.parse_args()

    vids = []
    for v in args.videos:
        vids.extend(sorted(glob.glob(v)) if any(c in v for c in "*?[") else [v])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[epic] {len(vids)} videos", flush=True)

    kept = []  # (sharpness, name, rgb)
    per_video = max(1, args.max // max(1, len(vids)))
    for v in vids:
        stem = Path(v).stem
        c = av.open(v); src_fps = float(c.streams.video[0].average_rate); c.close()
        step = max(1, int(round(src_fps / args.fps)))
        cand = []
        for i, fr in enumerate(iio.imiter(v, plugin="pyav")):
            if i % step:
                continue
            rgb = np.asarray(fr)
            cand.append((sharpness(rgb), f"{stem}_{i:07d}", rgb))
        cand.sort(key=lambda t: t[0], reverse=True)
        cand = cand[: max(1, int(len(cand) * args.sharp_frac))][:per_video]
        kept.extend(cand)
        print(f"  {stem}: {src_fps:.0f}fps -> kept {len(cand)}", flush=True)

    kept = kept[: args.max]
    with open(MANIFEST, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["frame", "caption"])
        for _, name, rgb in kept:
            fp = OUT_DIR / f"{name}.jpg"
            Image.fromarray(rgb).save(fp, quality=92)
            w.writerow([str(fp), CAPTION])
    print(f"[done] {len(kept)} frames -> {OUT_DIR}  manifest -> {MANIFEST}", flush=True)


if __name__ == "__main__":
    main()
