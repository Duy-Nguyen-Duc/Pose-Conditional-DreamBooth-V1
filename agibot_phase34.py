#!/usr/bin/env python
"""Phase 3+4: tuned cross-embodiment, pose-following, realistic-scene generator + eval.

Final system = SDXL + depth-ControlNet + AgiBot-fine-tuned `resadapt` (scene realism)
+ IP-Adapter with the dataset robot as identity reference. We:

  PHASE 3 (tuning): sweep IP-scale x ControlNet-scale across 3 NEW online action poses
    (watering / sweeping / carrying a box). IP/CN scales change with no pipeline reload.
  PHASE 4 (eval + final): free the pipeline, then score every image on three axes —
    identity (vs robot ref), scene-realism (vs real AgiBot frames), pose-following
    (correlation of re-extracted depth to the conditioning depth) — pick the best
    (IP, CN), print tables, and assemble the final grid (robot doing each action).

Single pipeline load for all generation; metric models loaded only after the pipe is freed.
"""
from __future__ import annotations

import gc
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from pose_conditioned_dreambooth import PoseDreamBoothPipeline, PoseExtractor

REFS = Path("/workspace/agibot-data/refs")
FRAMES = Path("/workspace/agibot-data/frames")
OUT = HERE / "outputs" / "agibot_phase34"
CKPT = str(HERE / "weights" / "agibot_resadapt.pt")
ROBOT_REF = REFS / "robot_crop.jpg"

ACTIONS = [
    ("watering", REFS / "action_a.jpg",
     "an AgiBot humanoid robot watering plants with a watering can, white and black "
     "metallic humanoid robot, lush garden, photorealistic, sharp focus, detailed"),
    ("sweeping", REFS / "act_broom.jpg",
     "an AgiBot humanoid robot sweeping the floor with a broom, white and black "
     "metallic humanoid robot, indoor room, photorealistic, sharp focus, detailed"),
    ("carrying_box", REFS / "act_box.jpg",
     "an AgiBot humanoid robot carrying a large cardboard box, white and black "
     "metallic humanoid robot, doorway, photorealistic, sharp focus, detailed"),
]
NEG = "text, watermark, blurry, lowres, deformed, extra limbs, missing limbs, human face"
IP_GRID = [0.6, 0.9]
CN_GRID = [0.5, 0.7]
SEEDS = [11, 33]


def center_square(im: Image.Image) -> Image.Image:
    w, h = im.size
    s = min(w, h)
    return im.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2))


def font(sz):
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", sz)
    except OSError:
        return ImageFont.load_default()


def generate_all():
    OUT.mkdir(parents=True, exist_ok=True)
    # depth conditioning per action (cache)
    depths = {}
    for name, src, _ in ACTIONS:
        dpath = OUT / f"_depth_{name}.png"
        img = center_square(Image.open(src).convert("RGB"))
        depth = PoseExtractor.depth_from_image(img, target_size=1024)
        depth.save(dpath)
        depths[name] = depth
        center_square(img).resize((512, 512)).save(OUT / f"_pose_{name}.png")
    print("[depth] extracted for", list(depths), flush=True)

    pdb = PoseDreamBoothPipeline(
        base_model=str(HERE / "models/stable-diffusion-xl-base-1.0"),
        lora_dir=str(HERE / "weights/unitree-lora.safetensors"),
        pose_mode="depth", ip_adapter_scale=0.7)
    try:
        pdb.pipe.unload_lora_weights()
    except Exception:
        pass
    pdb.attach_adapters(CKPT, ["resadapt"])
    robot = Image.open(ROBOT_REF).convert("RGB")

    records = []
    for name, _, prompt in ACTIONS:
        for ip in IP_GRID:
            pdb.pipe.set_ip_adapter_scale(ip)
            pdb._ip_adapter_scale = ip
            for cn in CN_GRID:
                for s in SEEDS:
                    print(f"[gen] {name} ip={ip} cn={cn} seed={s}", flush=True)
                    img = pdb.generate(
                        prompt=prompt, pose_image=depths[name], negative_prompt=NEG,
                        controlnet_conditioning_scale=cn, guidance_scale=6.5,
                        num_inference_steps=40, ip_adapter_image=[robot],
                        lora_scale=0.0, seed=s)
                    fn = OUT / f"{name}_ip{ip}_cn{cn}_s{s}.png"
                    img.save(fn)
                    records.append(dict(action=name, ip=ip, cn=cn, seed=s, path=str(fn)))
    json.dump(records, open(OUT / "records.json", "w"))
    del pdb
    gc.collect(); torch.cuda.empty_cache()
    print(f"[gen] done: {len(records)} images", flush=True)
    return records


@torch.no_grad()
def evaluate(records):
    from transformers import (AutoImageProcessor, AutoModel, CLIPModel, CLIPProcessor)
    dev = "cuda"
    clip = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").to(dev).eval()
    cp = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
    dino = AutoModel.from_pretrained("facebook/dinov2-base").to(dev).eval()
    dp = AutoImageProcessor.from_pretrained("facebook/dinov2-base")

    def embed(ims):
        c = F.normalize(clip.get_image_features(**cp(images=ims, return_tensors="pt").to(dev)), dim=-1)
        d = F.normalize(dino(**dp(images=ims, return_tensors="pt").to(dev)).last_hidden_state[:, 0], dim=-1)
        return c, d

    rc, rd = embed([Image.open(ROBOT_REF).convert("RGB")])                 # identity target
    real = [Image.open(p).convert("RGB") for p in sorted(FRAMES.glob("*.jpg"))[:60]]
    fc, fd = embed(real)                                                   # realism target

    # pose-following: correlation of re-extracted depth vs conditioning depth
    def depth_corr(gen_img, cond_depth):
        gd = np.asarray(PoseExtractor.depth_from_image(gen_img, target_size=256).convert("L"), np.float32).ravel()
        cd = np.asarray(cond_depth.resize((256, 256)).convert("L"), np.float32).ravel()
        gd -= gd.mean(); cd -= cd.mean()
        denom = (np.linalg.norm(gd) * np.linalg.norm(cd)) or 1.0
        return float((gd @ cd) / denom)

    cond_depths = {name: Image.open(OUT / f"_depth_{name}.png").convert("RGB") for name, _, _ in ACTIONS}

    for r in records:
        im = Image.open(r["path"]).convert("RGB")
        c, d = embed([im])
        r["id_clip"] = float((c @ rc.T).mean()); r["id_dino"] = float((d @ rd.T).mean())
        r["re_clip"] = float((c @ fc.T).mean()); r["re_dino"] = float((d @ fd.T).mean())
        r["pose"] = depth_corr(im, cond_depths[r["action"]])

    # aggregate per (ip, cn) across actions+seeds
    def agg(key_filter):
        sub = [r for r in records if key_filter(r)]
        k = lambda m: float(np.mean([r[m] for r in sub]))
        return dict(id_dino=k("id_dino"), re_dino=k("re_dino"), pose=k("pose"),
                    id_clip=k("id_clip"), re_dino2=k("re_dino"))

    print("\n=== Phase-3 tuning sweep (mean over 3 actions x 2 seeds) ===")
    print(f"{'ip':>4}{'cn':>5}{'identity(DINO)':>16}{'realism(DINO)':>15}{'pose-follow':>13}{'  score':>9}")
    best, best_score = None, -1e9
    for ip in IP_GRID:
        for cn in CN_GRID:
            a = agg(lambda r, ip=ip, cn=cn: r["ip"] == ip and r["cn"] == cn)
            score = a["id_dino"] + a["re_dino"] + 0.5 * a["pose"]   # identity+realism, mild pose weight
            mark = ""
            if score > best_score:
                best_score, best, mark = score, (ip, cn), ""
            print(f"{ip:>4}{cn:>5}{a['id_dino']:>16.4f}{a['re_dino']:>15.4f}{a['pose']:>13.4f}{score:>9.4f}")
    print(f"\n[best config] ip={best[0]}, cn={best[1]} (max identity+realism+0.5*pose)")

    # per-action table at best config
    bip, bcn = best
    print(f"\n=== Phase-4 final per-action (ip={bip}, cn={bcn}, mean over seeds) ===")
    print(f"{'action':>14}{'identity(DINO)':>16}{'realism(DINO)':>15}{'pose-follow':>13}")
    for name, _, _ in ACTIONS:
        sub = [r for r in records if r["action"] == name and r["ip"] == bip and r["cn"] == bcn]
        m = lambda k: float(np.mean([r[k] for r in sub]))
        print(f"{name:>14}{m('id_dino'):>16.4f}{m('re_dino'):>15.4f}{m('pose'):>13.4f}")

    json.dump(records, open(OUT / "records_scored.json", "w"))
    return best


def build_grid(best):
    bip, bcn = best
    cell, lw = 320, 150
    cols = len(SEEDS) + 1  # pose-ref + seeds
    rows = len(ACTIONS)
    W, H = lw + cols * cell, 30 + rows * cell
    canvas = Image.new("RGB", (W, H), (18, 18, 18))
    d = ImageDraw.Draw(canvas); f = font(16)
    d.text((8, 6), f"AgiBot robot | ip={bip} cn={bcn}", fill=(255, 255, 0), font=f)
    d.text((lw + 6, 8), "pose ref (online)", fill=(0, 255, 255), font=f)
    for c, s in enumerate(SEEDS):
        d.text((lw + (c + 1) * cell + 6, 8), f"seed {s}", fill=(255, 255, 0), font=f)
    for r, (name, _, _) in enumerate(ACTIONS):
        y = 30 + r * cell
        d.text((8, y + cell // 2), name, fill=(255, 255, 255), font=f)
        canvas.paste(Image.open(OUT / f"_pose_{name}.png").resize((cell, cell)), (lw, y))
        for c, s in enumerate(SEEDS):
            p = OUT / f"{name}_ip{bip}_cn{bcn}_s{s}.png"
            if p.exists():
                canvas.paste(Image.open(p).resize((cell, cell)), (lw + (c + 1) * cell, y))
    canvas.save(OUT / "phase34_final_grid.png")
    print(f"[grid] -> {OUT/'phase34_final_grid.png'}")


def main():
    records = generate_all()
    best = evaluate(records)
    build_grid(best)
    print("\n[done] Phase 3+4 complete")


if __name__ == "__main__":
    main()
