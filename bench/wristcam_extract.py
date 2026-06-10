#!/usr/bin/env python
"""Extract close-up AgiBot gripper frames from the WRIST cameras (hand_left/right_color).

The head camera shows the gripper tiny/occluded; the wrist cameras show it large, central and
canonical — the gripper-appearance signal the head-cam LoRA never had (Findings §8/§9). We curate
these and bind them to the rare token "ohwx gripper" so the gripper becomes a promptable subject.
"""
from __future__ import annotations
import argparse, csv, glob
from pathlib import Path
import numpy as np

OUT = Path("/workspace/agibot-data/wrist_frames")
MANIFEST = Path("/workspace/agibot-data/manifest_wrist.csv")
CAPTION = "an egocentric view of ohwx gripper, a black robotic two-finger parallel-jaw gripper, photo"
ROOT = "/workspace/agibot-data/sample_extracted/sample_dataset"


def sharp(img):
    import cv2
    return float(cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var())


def main():
    import imageio.v3 as iio, av  # noqa: F401
    from PIL import Image
    p = argparse.ArgumentParser()
    p.add_argument("--fps", type=float, default=2.0)
    p.add_argument("--max", type=int, default=1800)
    p.add_argument("--max-decode", type=int, default=2000, help="decode only the first N frames/video")
    p.add_argument("--sharp-frac", type=float, default=0.6)
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    vids = sorted(glob.glob(f"{ROOT}/observations/*/*/videos/hand_right_color.mp4")) + \
           sorted(glob.glob(f"{ROOT}/observations/*/*/videos/hand_left_color.mp4"))
    print(f"[wrist] {len(vids)} wrist videos", flush=True)
    per = max(1, a.max // len(vids))
    kept = []
    for v in vids:
        c = av.open(v); fps = float(c.streams.video[0].average_rate); c.close()
        step = max(1, int(round(fps / a.fps)))
        tag = Path(v).parts[-3] + "_" + Path(v).stem[5:9]   # task_hand
        cand = []
        for i, fr in enumerate(iio.imiter(v, plugin="pyav")):
            if i >= a.max_decode:
                break
            if i % step:
                continue
            rgb = np.asarray(fr)
            # keep frames where the gripper (dark hardware) occupies a healthy fraction (visible, not all-black)
            dark = (np.asarray(Image.fromarray(rgb).convert("L")) < 70).mean()
            if 0.08 < dark < 0.75:
                cand.append((sharp(rgb), f"{tag}_{i:06d}", rgb))
        cand.sort(key=lambda t: t[0], reverse=True)
        cand = cand[: max(1, int(len(cand) * a.sharp_frac))][:per]
        kept.extend(cand)
        print(f"  {tag}: kept {len(cand)}", flush=True)

    kept = kept[: a.max]
    with open(MANIFEST, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["frame", "caption"])
        for _, name, rgb in kept:
            fp = OUT / f"{name}.jpg"
            Image.fromarray(rgb).save(fp, quality=92)
            w.writerow([str(fp), CAPTION])
    print(f"[done] {len(kept)} wrist-gripper frames -> {OUT}  manifest -> {MANIFEST}", flush=True)


if __name__ == "__main__":
    main()
