#!/usr/bin/env python
"""AgiBot-World → (image, depth, caption) training tuples  (Phase 1 of RESEARCH_PLAN.md).

Specialized to the verified AgiBot-World layout (sample_dataset / observations tars):

    <root>/observations/<task>/<episode>/videos/head_color.mp4     # 640x480, AV1, 30fps
    <root>/observations/<task>/<episode>/depth/head_depth_<idx>.png # 480x640 uint16 mm, per frame
    <root>/proprio_stats/<task>/<episode>/proprio_stats.h5          # joints + end-effector poses
    <root>/task_info/task_<task>.json                              # task_name, scene text, skills

For each sampled head_color frame we:
  - pair it with its EXACT depth PNG by frame index,
  - normalize the uint16 metric depth → 3-channel 8-bit ControlNet depth (near = bright),
  - build a caption from the task scene text + the per-frame-range skill,
  - curate by sharpness.
Outputs JPEG frames + 8-bit depth PNGs + a manifest CSV. Raw videos are NOT copied,
so the curated footprint stays tiny (quota-friendly).

Usage:
  python agibot_extract.py --root /workspace/agibot-data/sample_extracted/sample_dataset \
      --task 392 --episode 648767 --fps 2 --out /workspace/agibot-data
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="AgiBot episode → (image, depth, caption) tuples")
    p.add_argument("--root", required=True, help="Extracted sample_dataset root")
    p.add_argument("--task", required=True)
    p.add_argument("--episode", required=True)
    p.add_argument("--fps", type=float, default=2.0, help="Frame sampling rate")
    p.add_argument("--out", default="/workspace/agibot-data")
    p.add_argument("--sharp-frac", type=float, default=0.6, help="Keep top fraction by sharpness")
    p.add_argument("--max-frames", type=int, default=200, help="Cap kept frames per episode")
    p.add_argument("--subject-token", default="ohwx robot",
                   help="Rare subject token prepended to captions for DreamBooth")
    return p.parse_args()


def load_captions(task_json: Path, episode: int) -> tuple[str, list[tuple[int, int, str]]]:
    """Return (scene_text, [(start, end, skill_or_action), ...]) for the episode."""
    data = json.load(open(task_json))
    recs = data if isinstance(data, list) else [data]
    rec = next((r for r in recs if int(r.get("episode_id", -1)) == episode), recs[0])
    scene = rec.get("init_scene_text") or rec.get("task_name") or ""
    segs = []
    for a in rec.get("label_info", {}).get("action_config", []):
        txt = a.get("action_text") or a.get("skill") or ""
        segs.append((int(a["start_frame"]), int(a["end_frame"]), txt))
    return scene, segs


def caption_for(frame: int, scene: str, segs, task_name: str, token: str) -> str:
    skill = next((t for s, e, t in segs if s <= frame < e), "")
    parts = [f"{token},", f"a robot {skill.lower()}" if skill else "a robot", task_name.lower()]
    cap = " ".join(p for p in parts if p).strip().rstrip(",")
    if scene:
        cap += f", {scene.rstrip('.').lower()}"
    return cap + ", photorealistic, sharp focus"


def normalize_depth(d16: np.ndarray) -> np.ndarray:
    """uint16 metric depth (mm, 0=invalid) -> 3-channel uint8, near=bright (ControlNet)."""
    d = d16.astype(np.float32)
    valid = d > 0
    if valid.sum() < 16:
        return np.zeros((*d.shape, 3), np.uint8)
    lo, hi = np.percentile(d[valid], [2, 98])  # robust range
    dn = np.clip((d - lo) / max(1e-6, hi - lo), 0, 1)
    near_bright = 1.0 - dn          # metric: small=near -> bright
    near_bright[~valid] = 0.0       # invalid -> far/black
    g = (near_bright * 255).astype(np.uint8)
    return np.stack([g, g, g], axis=-1)


def sharpness(img: np.ndarray) -> float:
    import cv2
    return float(cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var())


def main() -> None:
    import imageio.v3 as iio
    args = parse_args()
    root = Path(args.root)
    ep_i = int(args.episode)
    obs = root / "observations" / args.task / args.episode
    color = obs / "videos" / "head_color.mp4"
    depth_dir = obs / "depth"
    task_json = root / "task_info" / f"task_{args.task}.json"
    for pth in (color, depth_dir, task_json):
        if not pth.exists():
            raise FileNotFoundError(pth)

    scene, segs = load_captions(task_json, ep_i)
    data = json.load(open(task_json))
    rec = next((r for r in (data if isinstance(data, list) else [data])
                if int(r.get("episode_id", -1)) == ep_i), None)
    task_name = (rec or {}).get("task_name", "")
    print(f"[task] {args.task}/{args.episode}: {task_name!r}; {len(segs)} action segments", flush=True)

    out = Path(args.out)
    fdir, ddir, cdir = out / "frames", out / "depth", out / "cache"
    for d in (fdir, ddir, cdir):
        d.mkdir(parents=True, exist_ok=True)

    import av
    c = av.open(str(color)); src_fps = float(c.streams.video[0].average_rate); c.close()
    step = max(1, int(round(src_fps / args.fps)))
    print(f"[color] {src_fps}fps, sampling every {step} frames", flush=True)

    # decode sampled frames, pair with depth by exact index
    kept = []  # (idx, rgb, depth3)
    for i, fr in enumerate(iio.imiter(color, plugin="pyav")):
        if i % step:
            continue
        dp = depth_dir / f"head_depth_{i:06d}.png"
        if not dp.exists():
            continue
        rgb = np.asarray(fr)
        d3 = normalize_depth(np.asarray(iio.imread(dp)))
        kept.append((i, rgb, d3))
    print(f"[pairs] {len(kept)} (rgb, depth) pairs", flush=True)

    # curate by sharpness
    kept.sort(key=lambda t: sharpness(t[1]), reverse=True)
    kept = kept[: max(1, int(len(kept) * args.sharp_frac))][: args.max_frames]
    kept.sort(key=lambda t: t[0])
    print(f"[curate] keeping {len(kept)} sharpest", flush=True)

    stem = f"t{args.task}_e{args.episode}"
    manifest = cdir / f"manifest_{stem}.csv"
    write_header = not manifest.exists()
    with open(manifest, "a", newline="") as fh:
        w = csv.writer(fh)
        if write_header:
            w.writerow(["frame", "depth", "caption", "task", "episode", "frame_index"])
        for idx, rgb, d3 in kept:
            fp = fdir / f"{stem}_{idx:06d}.jpg"
            dpth = ddir / f"{stem}_{idx:06d}_depth.png"
            iio.imwrite(fp, rgb)
            iio.imwrite(dpth, d3)
            cap = caption_for(idx, scene, segs, task_name, args.subject_token)
            w.writerow([str(fp), str(dpth), cap, args.task, args.episode, idx])
    print(f"[done] {len(kept)} tuples → {manifest}", flush=True)
    print(f"[sample caption] {caption_for(kept[0][0], scene, segs, task_name, args.subject_token)}")


if __name__ == "__main__":
    main()
