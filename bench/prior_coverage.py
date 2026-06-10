#!/usr/bin/env python
"""Finding #1 (corrected) — is the egocentric view simply OUT-OF-DISTRIBUTION for the frozen
base SDXL prior? The framing/diversity hypothesis was refuted (see structural_diag.py); the
remaining structural asymmetry is **base-model prior coverage**.

Two clean measurements:

  (A) base-UNet denoising error — for each real image, VAE-encode, add noise at several
      timesteps, and let the FROZEN base UNet (no LoRA, empty prompt) predict it. ε-MSE is how
      poorly the generative prior models that image. Higher for egocentric ⇒ the prior covers it
      worse ⇒ identity/structure must be *invented* by the LoRA/adapter from scratch, which is why
      it's brittle. This is the real lever the exocentric case gets for free.

  (B) within-SCENE background diversity — re-measure bg diversity using egocentric frames from a
      SINGLE task (the honest comparison), vs the exocentric refs.
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))
BASE = str(REPO / "models" / "stable-diffusion-xl-base-1.0")
TIMESTEPS = [150, 350, 550, 750]


@torch.no_grad()
def encode_prompt(prompt, toks, encs, device):
    embs, pooled = [], None
    for tok, enc in zip(toks, encs):
        ids = tok(prompt, padding="max_length", max_length=tok.model_max_length,
                  truncation=True, return_tensors="pt").input_ids.to(device)
        out = enc(ids, output_hidden_states=True)
        pooled = out[0]; embs.append(out.hidden_states[-2])
    return torch.cat(embs, dim=-1), pooled


@torch.no_grad()
def prior_error(paths, vae, unet, sched, pe, pooled, tids, device):
    errs = []
    for p in paths:
        im = Image.open(p).convert("RGB").resize((1024, 1024))
        px = (torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).float() / 127.5 - 1
              ).unsqueeze(0).to(device, torch.float32)
        lat = (vae.encode(px).latent_dist.sample() * vae.config.scaling_factor).to(torch.bfloat16)
        per_img = []
        for ti, t in enumerate(TIMESTEPS):
            g = torch.Generator(device=device).manual_seed(1000 + ti)  # same noise for all images
            noise = torch.randn(lat.shape, generator=g, device=device, dtype=lat.dtype)
            tt = torch.tensor([t], device=device).long()
            noisy = sched.add_noise(lat, noise, tt)
            pred = unet(noisy, tt, encoder_hidden_states=pe,
                        added_cond_kwargs={"text_embeds": pooled, "time_ids": tids}).sample
            per_img.append(F.mse_loss(pred.float(), noise.float()).item())
        errs.append(float(np.mean(per_img)))
    return errs


def main():
    import argparse
    from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
    from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer
    ap = argparse.ArgumentParser()
    ap.add_argument("--lora", default=None, help="apply this LoRA to the UNet before the probe (Stage-1 test)")
    ap.add_argument("--prompt", default="", help="conditioning prompt for the probe (exercise a text LoRA)")
    ap.add_argument("--frames-glob", default=None,
                    help="if set, measure ε-MSE ONLY on this frame glob (control / sanity set)")
    args = ap.parse_args()
    dev = "cuda"
    tok = CLIPTokenizer.from_pretrained(BASE, subfolder="tokenizer")
    tok2 = CLIPTokenizer.from_pretrained(BASE, subfolder="tokenizer_2")
    te = CLIPTextModel.from_pretrained(BASE, subfolder="text_encoder", variant="fp16", torch_dtype=torch.bfloat16).to(dev)
    te2 = CLIPTextModelWithProjection.from_pretrained(BASE, subfolder="text_encoder_2", variant="fp16", torch_dtype=torch.bfloat16).to(dev)
    vae = AutoencoderKL.from_pretrained(BASE, subfolder="vae", variant="fp16", torch_dtype=torch.float32).to(dev)
    if args.lora:
        # load the LoRA into the UNet via a pipeline and FUSE it (bakes into UNet weights)
        from diffusers import StableDiffusionXLPipeline
        _p = StableDiffusionXLPipeline.from_pretrained(BASE, torch_dtype=torch.bfloat16,
                                                       use_safetensors=True, variant="fp16")
        _p.load_lora_weights(args.lora); _p.fuse_lora()
        unet = _p.unet.to(dev)
        print(f"[probe] LoRA fused into UNet: {args.lora}", flush=True)
    else:
        unet = UNet2DConditionModel.from_pretrained(BASE, subfolder="unet", variant="fp16", torch_dtype=torch.bfloat16).to(dev)
    sched = DDPMScheduler.from_pretrained(BASE, subfolder="scheduler")
    pe, pooled = encode_prompt(args.prompt, [tok, tok2], [te, te2], dev)
    print(f"[probe] prompt={args.prompt!r}", flush=True)
    tids = torch.tensor([[1024, 1024, 0, 0, 1024, 1024]], device=dev, dtype=torch.bfloat16)

    if args.frames_glob:
        fr = sorted(glob.glob(args.frames_glob)); fr = fr[::max(1, len(fr) // 30)][:30]
        e = prior_error(fr, vae, unet, sched, pe, pooled, tids, dev)
        print(f"\n[control set] {args.frames_glob}  ε-MSE mean {np.mean(e):.4f} ± {np.std(e):.4f} (n={len(fr)})")
        return

    exo = (sorted(glob.glob(str(REPO / "data/agibot_g1_ref_images/*"))) +
           sorted(glob.glob(str(REPO / "data/unitree_g1_ref_images/*"))))
    ego_all = sorted(glob.glob("/workspace/agibot-data/frames/*.jpg"))
    ego = ego_all[::max(1, len(ego_all) // 30)][:30]

    e_exo = prior_error(exo, vae, unet, sched, pe, pooled, tids, dev)
    e_ego = prior_error(ego, vae, unet, sched, pe, pooled, tids, dev)
    print("\n=== (A) base-UNet denoising ε-MSE (higher = more out-of-distribution for the prior) ===")
    print(f"  exocentric (robot refs)        mean {np.mean(e_exo):.4f}  ± {np.std(e_exo):.4f}  (n={len(exo)})")
    print(f"  egocentric (head-cam frames)   mean {np.mean(e_ego):.4f}  ± {np.std(e_ego):.4f}  (n={len(ego)})")
    print(f"  → egocentric is {np.mean(e_ego)/np.mean(e_exo):.2f}× the prior error of exocentric")

    # (B) within-scene bg diversity: ego from ONE task (392 sink) only
    del unet, te, te2; torch.cuda.empty_cache()
    from bench.metrics import Metrics
    from bench.structural_diag import analyze
    M = Metrics()
    ego_one = sorted(glob.glob("/workspace/agibot-data/frames/t392_e648767_*.jpg"))
    ego_one = ego_one[::max(1, len(ego_one) // 24)][:24]
    a_exo = analyze(exo, "exo", M)
    a_ego1 = analyze(ego_one, "ego-1scene", M)
    print("\n=== (B) background diversity — within a SINGLE scene (honest comparison) ===")
    print(f"  exocentric refs (varied scenes)   bg_div {a_exo['bg_diversity']:.3f}")
    print(f"  egocentric, ONE task (392 sink)    bg_div {a_ego1['bg_diversity']:.3f}")
    print(f"  → within one scene, egocentric backgrounds are {a_exo['bg_diversity']/max(a_ego1['bg_diversity'],1e-6):.2f}× less diverse")


if __name__ == "__main__":
    main()
