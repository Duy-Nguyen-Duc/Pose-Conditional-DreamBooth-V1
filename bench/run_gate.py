#!/usr/bin/env python
"""Phase 0 — establish the two baselines on the held-out novel-action benchmark.

  Baseline A  base SDXL + prompt only            (no depth / no LoRA / no IP)
  Baseline B  current full pipeline as-is        (depth-ControlNet + egocentric LoRA
              + IP-Adapter[arm refs] + resadapt) — the number every later experiment beats.

Generates 1 image per benchmark item per baseline (single seed), frees the pipelines,
then loads the metric models and scores everything. Emits a per-tier table + JSON.

Run:  python bench/run_gate.py
"""
from __future__ import annotations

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

SEED = 42
EGO_LORA = str(REPO / "weights" / "agibot-egocentric-lora")
ARM_REFS = [str(REPO / "data/agibot_egocentric_ref/arm_left.jpg"),
            str(REPO / "data/agibot_egocentric_ref/arm_open_wide.jpg")]
RESADAPT = str(REPO / "weights" / "agibot_resadapt.pt")
OUT = REPO / "outputs" / "bench"


def gen_baseline_a(items, neg) -> dict:
    """Base SDXL + prompt only."""
    from diffusers import StableDiffusionXLPipeline
    pipe = StableDiffusionXLPipeline.from_pretrained(
        str(REPO / "models/stable-diffusion-xl-base-1.0"),
        torch_dtype=torch.bfloat16, use_safetensors=True, variant="fp16").to("cuda")
    pipe.set_progress_bar_config(disable=True)
    d = OUT / "baseA"; d.mkdir(parents=True, exist_ok=True)
    paths = {}
    for it in items:
        g = torch.Generator(device="cuda").manual_seed(SEED)
        img = pipe(prompt=it["prompt"], negative_prompt=neg, num_inference_steps=40,
                   guidance_scale=6.5, height=1024, width=1024, generator=g).images[0]
        p = d / f"{it['id']}.png"; img.save(p); paths[it["id"]] = str(p)
        print(f"[A] {it['id']}", flush=True)
    del pipe; gc.collect(); torch.cuda.empty_cache()
    return paths


def gen_baseline_b(items, neg) -> dict:
    """Current full pipeline: depth-ControlNet + egocentric LoRA + IP-Adapter + resadapt."""
    pdb = PoseDreamBoothPipeline(
        base_model=str(REPO / "models/stable-diffusion-xl-base-1.0"),
        lora_dir=EGO_LORA, pose_mode="depth", ip_adapter_scale=1.0)
    pdb.attach_adapters(RESADAPT, ["resadapt"])
    ip_imgs = [Image.open(p).convert("RGB") for p in ARM_REFS]
    d = OUT / "baseB"; d.mkdir(parents=True, exist_ok=True)
    paths = {}
    for it in items:
        depth = Image.open(it["cond_depth"]).convert("RGB")
        img = pdb.generate(prompt=it["prompt"], pose_image=depth, negative_prompt=neg,
                           controlnet_conditioning_scale=0.7, guidance_scale=6.5,
                           num_inference_steps=40, lora_scale=0.75, seed=SEED,
                           width=1024, height=768, ip_adapter_image=ip_imgs)
        p = d / f"{it['id']}.png"; img.save(p); paths[it["id"]] = str(p)
        print(f"[B] {it['id']}", flush=True)
    del pdb; gc.collect(); torch.cuda.empty_cache()
    return paths


def aggregate(items, scores) -> dict:
    import numpy as np
    keys = ["identity", "action", "structure", "scene_leakage"]
    agg = {}
    for t in (1, 2, 3):
        ids = [i["id"] for i in items if i["tier"] == t]
        agg[f"tier{t}"] = {k: float(np.mean([scores[i][k] for i in ids])) for k in keys}
    ids = [i["id"] for i in items]
    agg["all"] = {k: float(np.mean([scores[i][k] for i in ids])) for k in keys}
    return agg


def print_table(name, agg) -> None:
    print(f"\n=== {name} ===")
    print(f"{'tier':>8}{'identity↑':>11}{'action↑':>10}{'structure↑':>12}{'leakage↓':>10}")
    for t in ["tier1", "tier2", "tier3", "all"]:
        a = agg[t]
        print(f"{t:>8}{a['identity']:>11.4f}{a['action']:>10.4f}{a['structure']:>12.4f}{a['scene_leakage']:>10.4f}")


def main() -> None:
    spec = json.load(open(HERE / "benchmark.json"))
    items, neg, caps = spec["items"], spec["negative_prompt"], spec["train_scene_captions"]
    print(f"[gate] {len(items)} items, baselines A (prompt-only) + B (full pipeline)", flush=True)

    a_paths = gen_baseline_a(items, neg)
    b_paths = gen_baseline_b(items, neg)

    from bench.metrics import Metrics
    M = Metrics()
    a_scores, b_scores = {}, {}
    for it in items:
        a_scores[it["id"]] = M.score(Image.open(a_paths[it["id"]]).convert("RGB"), it, caps)
        b_scores[it["id"]] = M.score(Image.open(b_paths[it["id"]]).convert("RGB"), it, caps)
        print(f"[score] {it['id']}", flush=True)

    a_agg, b_agg = aggregate(items, a_scores), aggregate(items, b_scores)
    print_table("Baseline A — base SDXL + prompt only", a_agg)
    print_table("Baseline B — full pipeline (LoRA+ControlNet+IP+resadapt) as-is", b_agg)

    json.dump(dict(baselineA=dict(agg=a_agg, scores=a_scores, paths=a_paths),
                   baselineB=dict(agg=b_agg, scores=b_scores, paths=b_paths)),
              open(OUT / "phase0_results.json", "w"), indent=2)
    print(f"\n[done] -> {OUT / 'phase0_results.json'}")


if __name__ == "__main__":
    main()
