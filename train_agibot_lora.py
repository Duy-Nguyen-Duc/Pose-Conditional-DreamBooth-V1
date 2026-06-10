#!/usr/bin/env python
"""DreamBooth LoRA fine-tuning of SDXL on the AgiBot G1 robot (subject identity).

Why this exists
---------------
The AgiBot-World cameras are egocentric, so the dataset frames never show the
robot's body (see RESULTS.md §2) — they cannot teach the G1's appearance. To get
a *DreamBooth* subject for AgiBot we instead train on third-person photos of the
AgiBot G1 platform (`data/agibot_g1_ref_images/`, fetched from the web), exactly
the recipe RESULTS.md §7 names as the missing next step.

This is a minimal, self-contained SDXL LoRA DreamBooth trainer (no accelerate /
datasets needed): frozen SDXL, a LoRA on the UNet attention projections, bf16 +
gradient checkpointing, batch 1, fixed instance prompt, optional horizontal-flip
augmentation. It saves a diffusers-format LoRA that `pipe.load_lora_weights(...)`
(and `text_only_agibot.py`) can load directly.

Usage:
  python train_agibot_lora.py \
      --instance-dir data/agibot_g1_ref_images \
      --output weights/agibot-g1-lora \
      --token "ohwx robot" --steps 1200 --lr 1e-4 --rank 16 --resolution 1024
"""
from __future__ import annotations

import argparse
import math
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

HERE = Path(__file__).resolve().parent
DEFAULT_BASE = str(HERE / "models" / "stable-diffusion-xl-base-1.0")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SDXL DreamBooth LoRA on AgiBot G1")
    p.add_argument("--base-model", default=DEFAULT_BASE)
    p.add_argument("--instance-dir", default=str(HERE / "data" / "agibot_g1_ref_images"))
    p.add_argument("--manifest", nargs="*", default=None,
                   help="Manifest CSV(s) of (frame, depth, caption) tuples. If set, trains on "
                        "the egocentric AgiBot frames with their per-frame captions instead of "
                        "--instance-dir (learns the real grippers + workspace appearance).")
    p.add_argument("--output", default=str(HERE / "weights" / "agibot-g1-lora"))
    p.add_argument("--token", default="ohwx robot",
                   help="Rare subject token bound to the AgiBot G1")
    p.add_argument("--instance-prompt", default=None,
                   help="Override full instance prompt (default built from --token)")
    p.add_argument("--init-lora", default=None,
                   help="Continue from an existing LoRA (curriculum: e.g. EPIC Stage-1 → AgiBot Stage-2)")
    p.add_argument("--caption-override", default=None,
                   help="Replace ALL manifest captions with this fixed string")
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--resolution", type=int, default=1024)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-flip", action="store_true", help="Disable horizontal-flip aug")
    p.add_argument("--bg-aug", action="store_true",
                   help="Phase-3 de-entanglement: mask depth-foreground arms and composite onto "
                        "random backgrounds (manifest mode only) so the LoRA can't memorize the scene")
    p.add_argument("--save-every", type=int, default=0,
                   help="Also save an intermediate checkpoint every N steps (0=off)")
    return p.parse_args()


# ── data ──────────────────────────────────────────────────────────────────────
def _to_array(im: Image.Image):
    import numpy as np
    return np.asarray(im, dtype="uint8")


def load_manifest_samples(manifests: list[str]) -> list[tuple[str, str]]:
    """Return [(frame_path, caption), ...] from one or more extract manifest CSVs."""
    import csv
    import glob
    paths: list[str] = []
    for m in manifests:
        paths.extend(sorted(glob.glob(m)) if any(c in m for c in "*?[") else [m])
    samples: list[tuple[str, str]] = []
    for m in paths:
        for row in csv.DictReader(open(m)):
            samples.append((row["frame"], row["caption"]))
    if not samples:
        raise FileNotFoundError(f"No rows in manifests: {manifests}")
    print(f"[data] {len(samples)} egocentric frames from {len(paths)} manifest(s)", flush=True)
    return samples


def _square(im: Image.Image, resolution: int) -> Image.Image:
    w, h = im.size
    s = min(w, h)
    return im.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2)).resize(
        (resolution, resolution), Image.LANCZOS)


def crop_to_tensor(path: str, resolution: int) -> torch.Tensor:
    """Center-crop square, resize, normalize to [-1, 1] (one image)."""
    im = _square(Image.open(path).convert("RGB"), resolution)
    return torch.from_numpy(_to_array(im).copy()).permute(2, 0, 1).float() / 127.5 - 1.0


def masked_bg_tensor(frame_path: str, resolution: int, thr: int = 130) -> torch.Tensor:
    """Phase-3 de-entanglement: keep only the depth-foreground arms/grippers, composite
    onto a RANDOM background (fresh each call → background augmentation). Stops the LoRA
    from memorizing the training scene, which the swap test showed is the entanglement source.
    """
    import cv2

    depth_path = frame_path.replace("/frames/", "/depth/").replace(".jpg", "_depth.png")
    im = _to_array(Image.open(frame_path).convert("RGB"))
    dp = _to_array(Image.open(depth_path).convert("L"))
    mask = (dp > thr).astype("uint8")
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _ones(11))
    # keep only large connected components (drop sparse-depth speckle)
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = _np().zeros_like(mask)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] > 400:
            keep[lbl == i] = 1
    mask = cv2.morphologyEx(keep, cv2.MORPH_CLOSE, _ones(15))   # fill holes within the arms
    mask = cv2.dilate(mask, _ones(5), iterations=1)
    H, W = mask.shape
    r = random.random()
    if r < 0.55:                                   # random solid colour
        bg = _full(H, W, [random.randint(0, 255) for _ in range(3)])
    else:                                          # random vertical gradient
        c0 = [random.randint(0, 255) for _ in range(3)]
        c1 = [random.randint(0, 255) for _ in range(3)]
        t = _np().linspace(0, 1, H)[:, None, None]
        bg = ((1 - t) * _np().array(c0) + t * _np().array(c1)).astype("uint8")
        bg = _np().broadcast_to(bg, (H, W, 3)).copy()
    m3 = mask[..., None]
    out = (im * m3 + bg * (1 - m3)).astype("uint8")
    out = _square(Image.fromarray(out), resolution)
    return torch.from_numpy(_to_array(out).copy()).permute(2, 0, 1).float() / 127.5 - 1.0


def _np():
    import numpy as np
    return np


def _ones(k):
    return _np().ones((k, k), "uint8")


def _full(h, w, color):
    return _np().full((h, w, 3), color, "uint8")


# ── SDXL prompt encoding (both text encoders) ─────────────────────────────────
@torch.no_grad()
def encode_prompt(prompt, tokenizers, text_encoders, device):
    embeds_list = []
    pooled = None
    for tok, enc in zip(tokenizers, text_encoders):
        ids = tok(prompt, padding="max_length", max_length=tok.model_max_length,
                  truncation=True, return_tensors="pt").input_ids.to(device)
        out = enc(ids, output_hidden_states=True)
        pooled = out[0]                      # text_encoder_2 pooled projection (last wins)
        embeds_list.append(out.hidden_states[-2])
    prompt_embeds = torch.cat(embeds_list, dim=-1)   # (1, 77, 2048)
    return prompt_embeds, pooled                      # pooled: (1, 1280)


def main() -> None:
    from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
    from diffusers.training_utils import cast_training_params
    from diffusers.utils import convert_state_dict_to_diffusers
    from peft import LoraConfig
    from peft.utils import get_peft_model_state_dict
    from transformers import (CLIPTextModel, CLIPTextModelWithProjection,
                              CLIPTokenizer)

    args = parse_args()
    random.seed(args.seed); torch.manual_seed(args.seed)
    device = "cuda"
    base = args.base_model
    instance_prompt = args.instance_prompt or (
        f"a photo of {args.token}, a white and black humanoid robot")
    print(f"[cfg] instance prompt: {instance_prompt!r}", flush=True)

    # load frozen components (fp16 variant on disk)
    tokenizer = CLIPTokenizer.from_pretrained(base, subfolder="tokenizer")
    tokenizer_2 = CLIPTokenizer.from_pretrained(base, subfolder="tokenizer_2")
    text_encoder = CLIPTextModel.from_pretrained(
        base, subfolder="text_encoder", variant="fp16", torch_dtype=torch.bfloat16).to(device)
    text_encoder_2 = CLIPTextModelWithProjection.from_pretrained(
        base, subfolder="text_encoder_2", variant="fp16", torch_dtype=torch.bfloat16).to(device)
    vae = AutoencoderKL.from_pretrained(
        base, subfolder="vae", variant="fp16", torch_dtype=torch.float32).to(device)  # fp32: SDXL vae is fp16-unstable
    unet = UNet2DConditionModel.from_pretrained(
        base, subfolder="unet", variant="fp16", torch_dtype=torch.bfloat16).to(device)
    noise_scheduler = DDPMScheduler.from_pretrained(base, subfolder="scheduler")

    for m in (text_encoder, text_encoder_2, vae, unet):
        m.requires_grad_(False)

    # LoRA on UNet attention projections (fresh, or continue from an existing LoRA = curriculum)
    if args.init_lora:
        unet.load_lora_adapter(args.init_lora, weight_name="pytorch_lora_weights.safetensors",
                               prefix="unet", adapter_name="default")
        n_lora = sum(1 for nm, _ in unet.named_parameters() if "lora" in nm.lower())
        for nm, p in unet.named_parameters():
            if "lora" in nm.lower():
                p.requires_grad_(True)
        if n_lora == 0:
            raise RuntimeError(f"init-lora loaded 0 LoRA params from {args.init_lora} (prefix mismatch)")
        print(f"[lora] continued from {args.init_lora} ({n_lora} lora tensors)", flush=True)
    else:
        unet.add_adapter(LoraConfig(
            r=args.rank, lora_alpha=args.rank, init_lora_weights="gaussian",
            target_modules=["to_k", "to_q", "to_v", "to_out.0"]))
    cast_training_params(unet, dtype=torch.float32)   # keep trainable LoRA params fp32
    unet.enable_gradient_checkpointing()
    lora_params = [p for p in unet.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in lora_params)
    print(f"[lora] rank {args.rank}, {n_train/1e6:.2f}M trainable params", flush=True)

    # build training samples: (frame_path, caption). manifest mode = egocentric frames with
    # per-frame captions; otherwise the single-subject instance dir with one fixed prompt.
    if args.manifest:
        samples = load_manifest_samples(args.manifest)
    else:
        exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
        paths = sorted(str(p) for p in Path(args.instance_dir).iterdir() if p.suffix.lower() in exts)
        if not paths:
            raise FileNotFoundError(f"No images in {args.instance_dir}")
        samples = [(p, instance_prompt) for p in paths]
        print(f"[data] {len(samples)} instance images from {args.instance_dir}", flush=True)

    if args.caption_override:
        samples = [(p, args.caption_override) for p, _ in samples]
        print(f"[data] caption overridden -> {args.caption_override!r}", flush=True)

    # pre-encode the (few) unique captions once, then free the text encoders
    uniq_caps = sorted({c for _, c in samples})
    cap_embeds = {}
    for c in uniq_caps:
        pe, po = encode_prompt(c, [tokenizer, tokenizer_2], [text_encoder, text_encoder_2], device)
        cap_embeds[c] = (pe.to("cpu"), po.to("cpu"))
    print(f"[data] {len(uniq_caps)} unique caption(s) encoded", flush=True)
    del text_encoder, text_encoder_2
    torch.cuda.empty_cache()

    # SDXL micro-conditioning: (orig_h, orig_w, crop_top, crop_left, target_h, target_w)
    add_time_ids = torch.tensor(
        [[args.resolution, args.resolution, 0, 0, args.resolution, args.resolution]],
        device=device, dtype=torch.bfloat16)

    img_cache: dict[str, torch.Tensor] = {}   # path -> CPU tensor (decode each frame once)
    flip = not args.no_flip

    opt = torch.optim.AdamW(lora_params, lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)
    vae_sf = vae.config.scaling_factor

    unet.train()
    print(f"[train] {args.steps} steps, lr {args.lr}, res {args.resolution}, flip={flip}", flush=True)
    running = 0.0
    for step in range(1, args.steps + 1):
        path, caption = random.choice(samples)
        if args.bg_aug:
            img = masked_bg_tensor(path, args.resolution)   # fresh random bg each step (no cache)
        else:
            if path not in img_cache:
                img_cache[path] = crop_to_tensor(path, args.resolution)
            img = img_cache[path]
        if flip and random.random() < 0.5:
            img = torch.flip(img, dims=[2])
        px = img.unsqueeze(0).to(device, torch.float32)

        with torch.no_grad():
            latents = vae.encode(px).latent_dist.sample() * vae_sf
        latents = latents.to(torch.bfloat16)

        noise = torch.randn_like(latents)
        t = torch.randint(0, noise_scheduler.config.num_train_timesteps, (1,), device=device).long()
        noisy = noise_scheduler.add_noise(latents, noise, t)

        pe_cpu, po_cpu = cap_embeds[caption]
        model_pred = unet(
            noisy, t,
            encoder_hidden_states=pe_cpu.to(device, torch.bfloat16),
            added_cond_kwargs={"text_embeds": po_cpu.to(device, torch.bfloat16),
                               "time_ids": add_time_ids}).sample

        if noise_scheduler.config.prediction_type == "v_prediction":
            target = noise_scheduler.get_velocity(latents, noise, t)
        else:
            target = noise
        loss = F.mse_loss(model_pred.float(), target.float())

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
        opt.step(); sched.step()

        running += loss.item()
        if step % 50 == 0 or step == 1:
            avg = running / (50 if step % 50 == 0 else 1)
            print(f"  step {step:4d}/{args.steps}  loss {avg:.4f}  lr {sched.get_last_lr()[0]:.2e}", flush=True)
            running = 0.0
        if args.save_every and step % args.save_every == 0 and step < args.steps:
            _save(unet, args.output + f"-step{step}", convert_state_dict_to_diffusers,
                  get_peft_model_state_dict)

    _save(unet, args.output, convert_state_dict_to_diffusers, get_peft_model_state_dict)
    print(f"[done] LoRA saved → {args.output}", flush=True)
    print(f"[hint] generate with: python text_only_agibot.py --lora {args.output} "
          f"--token \"{args.token}\"", flush=True)


def _save(unet, out_dir, convert_fn, get_fn) -> None:
    from diffusers import StableDiffusionXLPipeline
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    lora_sd = convert_fn(get_fn(unet))
    StableDiffusionXLPipeline.save_lora_weights(out_dir, unet_lora_layers=lora_sd, safe_serialization=True)
    print(f"[save] {out_dir}/pytorch_lora_weights.safetensors", flush=True)


if __name__ == "__main__":
    main()
