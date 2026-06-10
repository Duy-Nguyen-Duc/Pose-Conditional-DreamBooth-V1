#!/usr/bin/env python
"""Phase 1 — the swap test (THE GATE for appearance↔structure disentanglement).

Cross the three sources independently:
  identity   = which task's real gripper crop anchors the IP-Adapter (appearance source)
  structure  = which task's egocentric depth conditions the generation (pose source)
  object     = a novel object in the prompt (onion), held fixed

For each (identity_task A, structure_task B) we generate and measure identity-DINO of the
generated gripper vs task A's real gripper. ALIGNED = A==B (structure matches the identity
source); SWAPPED = A!=B (structure is novel w.r.t. the identity source).

Decision: if identity collapses on SWAPPED vs ALIGNED, appearance↔structure disentanglement
is the real bottleneck → go to Phase 3 (de-entanglement) before any sourcing/scaling work.
If identity survives, the bottleneck is elsewhere → go to Phase 2/4 (source & scale novelty).

We run it for two identity-source modes to also answer the identity-source ablation:
  IP-only   (LoRA off)   — does IP-Adapter generalize appearance across novel structure?
  LoRA+IP   (full)       — does adding the scene-trained LoRA help or hurt under swap?

Run:  python bench/swap_test.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))
from pose_conditioned_dreambooth import PoseDreamBoothPipeline  # noqa: E402

EGO_LORA = str(REPO / "weights" / "agibot-egocentric-lora")
RESADAPT = str(REPO / "weights" / "agibot_resadapt.pt")
OUT = REPO / "outputs" / "bench" / "swap"

# representative (depth, frame) per task = the STRUCTURE source; the frame also yields the
# IDENTITY gripper crop for that task.
TASKS = {
    "sink":       "/workspace/agibot-data/frames/t392_e648767_002085.jpg",  # bottles @ sink
    "dishwasher": "/workspace/agibot-data/frames/t357_e648751_002070.jpg",  # dishes @ dishwasher
}
OBJECT_PROMPT = ("egocentric top-down head-camera view from a humanoid robot, two black robotic "
                 "grippers with white forearms holding a fresh round brown onion, photorealistic, "
                 "sharp focus, detailed")
NEG = ("text, watermark, blurry, lowres, deformed, extra limbs, human hand, person, fingers, face, eyes")
SEEDS = [11, 33]


def depth_of(frame: str) -> str:
    return frame.replace("/frames/", "/depth/").replace(".jpg", "_depth.png")


def run_mode(mode: str, M, id_crops: dict, lora_path: str = EGO_LORA, out_root=None) -> list[dict]:
    """mode = 'ip_only' (LoRA off) or 'full' (LoRA+IP). lora_path overrides which LoRA in full mode."""
    global OUT
    if out_root is not None:
        OUT = out_root
    lora = None if mode == "ip_only" else lora_path
    pdb = PoseDreamBoothPipeline(
        base_model=str(REPO / "models/stable-diffusion-xl-base-1.0"),
        lora_dir=lora or str(REPO / "weights/unitree-lora.safetensors"),
        pose_mode="depth", ip_adapter_scale=1.0)
    if lora is None:
        try:
            pdb.pipe.unload_lora_weights()
        except Exception:
            pass
    pdb.attach_adapters(RESADAPT, ["resadapt"])
    lscale = 0.0 if lora is None else 0.75

    (OUT / mode).mkdir(parents=True, exist_ok=True)
    recs = []
    for id_task, id_frame in TASKS.items():
        ip_ref = [Image.open(id_frame).convert("RGB")]              # appearance from id_task
        for st_task, st_frame in TASKS.items():
            depth = Image.open(depth_of(st_frame)).convert("RGB")   # structure from st_task
            for seed in SEEDS:
                img = pdb.generate(prompt=OBJECT_PROMPT, pose_image=depth, negative_prompt=NEG,
                                   controlnet_conditioning_scale=0.7, guidance_scale=6.5,
                                   num_inference_steps=40, lora_scale=lscale, seed=seed,
                                   width=1024, height=768, ip_adapter_image=ip_ref)
                fn = OUT / mode / f"id{id_task}_st{st_task}_s{seed}.png"
                img.save(fn)
                # identity = DINO(gen gripper crop [cropped by structure depth], id_task real crop)
                from bench.metrics import _crop_fg
                g = M._dino([_crop_fg(img, depth)])
                idv = float((g @ id_crops[id_task].T).item())
                recs.append(dict(mode=mode, id=id_task, st=st_task, seed=seed,
                                 aligned=(id_task == st_task), identity=idv, path=str(fn)))
                print(f"[swap:{mode}] id={id_task} st={st_task} s{seed}  identity={idv:.4f}", flush=True)
    del pdb
    import gc; gc.collect(); torch.cuda.empty_cache()
    return recs


def summarize(recs: list[dict]) -> None:
    for mode in sorted({r["mode"] for r in recs}):
        al = [r["identity"] for r in recs if r["mode"] == mode and r["aligned"]]
        sw = [r["identity"] for r in recs if r["mode"] == mode and not r["aligned"]]
        am, sm = float(np.mean(al)), float(np.mean(sw))
        drop = am - sm
        print(f"\n=== swap test [{mode}] ===")
        print(f"  identity ALIGNED (A==B): {am:.4f}")
        print(f"  identity SWAPPED (A!=B): {sm:.4f}")
        print(f"  Δ (aligned - swapped):   {drop:+.4f}  "
              f"({'COLLAPSE → disentanglement is the bottleneck (Phase 3)' if drop > 0.05 else 'survives → source/scale novelty (Phase 2/4)'})")


def main() -> None:
    from bench.metrics import Metrics, _crop_fg
    M = Metrics()
    # precompute each task's real gripper crop DINO embedding (identity reference)
    id_crops = {}
    for task, frame in TASKS.items():
        depth = Image.open(depth_of(frame)).convert("RGB")
        id_crops[task] = M._dino([_crop_fg(Image.open(frame).convert("RGB"), depth)])

    recs = []
    recs += run_mode("ip_only", M, id_crops)
    recs += run_mode("full", M, id_crops)
    summarize(recs)
    json.dump(recs, open(OUT / "swap_results.json", "w"), indent=2)
    print(f"\n[done] -> {OUT / 'swap_results.json'}")


if __name__ == "__main__":
    main()
