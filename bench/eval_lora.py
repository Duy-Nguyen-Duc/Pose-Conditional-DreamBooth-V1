#!/usr/bin/env python
"""Phase 3 — evaluate a LoRA config on the benchmark + swap test, vs Baseline B.

Generates the full pipeline (depth-ControlNet + the GIVEN LoRA + IP-Adapter[arm refs] +
resadapt) on every benchmark item, scores the locked metric suite, runs the swap test for
this LoRA, and prints the deltas against Baseline B (phase0_results.json / swap_results.json).

Run:  python -m bench.eval_lora --lora weights/agibot-egocentric-lora-masked --label masked
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))
from pose_conditioned_dreambooth import PoseDreamBoothPipeline  # noqa: E402
from bench.run_gate import ARM_REFS, RESADAPT, aggregate, print_table  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--lora", required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--lora-scale", type=float, default=0.75)
    p.add_argument("--ip-scale", type=float, default=1.0)
    p.add_argument("--cn", type=float, default=0.7)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--neg-extra", default="",
                   help="Phase-3: extra negative-prompt terms (e.g. seen scenes) appended at inference")
    p.add_argument("--no-swap", action="store_true", help="Skip the swap test (leakage-only run)")
    return p.parse_args()


def main():
    args = parse_args()
    spec = json.load(open(HERE / "benchmark.json"))
    items, neg, caps = spec["items"], spec["negative_prompt"], spec["train_scene_captions"]
    if args.neg_extra:
        neg = neg + ", " + args.neg_extra
        print(f"[neg] appended scene negatives: {args.neg_extra!r}", flush=True)
    OUT = REPO / "outputs" / "bench" / f"eval_{args.label}"
    OUT.mkdir(parents=True, exist_ok=True)

    # generate
    pdb = PoseDreamBoothPipeline(
        base_model=str(REPO / "models/stable-diffusion-xl-base-1.0"),
        lora_dir=args.lora, pose_mode="depth", ip_adapter_scale=args.ip_scale)
    pdb.attach_adapters(RESADAPT, ["resadapt"])
    ip_imgs = [Image.open(p).convert("RGB") for p in ARM_REFS]
    paths = {}
    for it in items:
        depth = Image.open(it["cond_depth"]).convert("RGB")
        img = pdb.generate(prompt=it["prompt"], pose_image=depth, negative_prompt=neg,
                           controlnet_conditioning_scale=args.cn, guidance_scale=6.5,
                           num_inference_steps=40, lora_scale=args.lora_scale, seed=args.seed,
                           width=1024, height=768, ip_adapter_image=ip_imgs)
        p = OUT / f"{it['id']}.png"; img.save(p); paths[it["id"]] = str(p)
        print(f"[{args.label}] {it['id']}", flush=True)
    del pdb; gc.collect(); torch.cuda.empty_cache()

    # score
    from bench.metrics import Metrics
    M = Metrics()
    scores = {it["id"]: M.score(Image.open(paths[it["id"]]).convert("RGB"), it, caps) for it in items}
    agg = aggregate(items, scores)

    # swap test for this LoRA (full mode)
    swap = []
    if not args.no_swap:
        from bench.swap_test import run_mode, TASKS, depth_of
        from bench.metrics import _crop_fg
        id_crops = {t: M._dino([_crop_fg(Image.open(f).convert("RGB"),
                    Image.open(depth_of(f)).convert("RGB"))]) for t, f in TASKS.items()}
        swap = run_mode("full", M, id_crops, lora_path=args.lora,
                        out_root=REPO / "outputs" / "bench" / f"swap_{args.label}")

    # compare vs Baseline B
    B = json.load(open(REPO / "outputs/bench/phase0_results.json"))["baselineB"]["agg"]
    print_table(f"Baseline B (current LoRA)", B)
    print_table(f"Config {args.label} (this LoRA)", agg)
    print("\n=== Δ (this − B), all-tier ===")
    for k in ["identity", "action", "structure", "scene_leakage"]:
        arrow = "↓ better" if k == "scene_leakage" else "↑ better"
        print(f"  {k:14s} {agg['all'][k]-B['all'][k]:+.4f}   ({arrow})")

    if swap:
        import numpy as np
        al = float(np.mean([r["identity"] for r in swap if r["aligned"]]))
        sw = float(np.mean([r["identity"] for r in swap if not r["aligned"]]))
        print(f"\n=== swap test [{args.label}, full] ===")
        print(f"  aligned {al:.4f}  swapped {sw:.4f}  Δ {al-sw:+.4f}  (B full Δ was +0.0740)")

    json.dump(dict(agg=agg, scores=scores, swap=swap, paths=paths),
              open(OUT / "eval_results.json", "w"), indent=2)
    print(f"\n[done] -> {OUT / 'eval_results.json'}")


if __name__ == "__main__":
    main()
