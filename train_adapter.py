#!/usr/bin/env python
"""Train lightweight domain adapters on top of the FROZEN Pose-Conditional DreamBooth
stack (SDXL + depth-ControlNet + LoRA), via a denoising reconstruction loss.

Supervised PEFT: targets are real Unitree G1 photos; the conditioning signal is the
depth map extracted from each target (Depth-Anything V2), matching the depth inference
pipeline. Everything except the chosen adapter(s) is frozen.

    python train_adapter.py --adapter resadapt
    python train_adapter.py --adapter resadapt virda dapl --steps 800 --lr 1e-4

Saves a single checkpoint bundling all trained adapters:
    weights/adapters.pt   (override with --out)
Load it at inference with:
    python run_exp_unitree_depth.py --adapter resadapt --adapter-ckpt weights/adapters.pt
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from diffusers import DDPMScheduler
from PIL import Image
from torchvision import transforms

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from adapters import build_adapter, channels_from_residuals, count_params
from pose_conditioned_dreambooth import PoseDreamBoothPipeline, PoseExtractor

IMG_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train domain adapters (frozen SDXL+ControlNet+LoRA)")
    p.add_argument("--config", default=str(HERE / "config.yaml"))
    p.add_argument("--adapter", nargs="+", required=True,
                   choices=["virda", "dapl", "resadapt"],
                   help="Which adapter(s) to train (composable)")
    p.add_argument("--images-dir", default=None,
                   help="Dir of target images (default: paths.identity_refs_dir)")
    p.add_argument("--resolution", type=int, default=1024)
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--save-every", type=int, default=200)
    p.add_argument("--out", default=str(HERE / "weights" / "adapters.pt"))
    p.add_argument("--vae-fp32", action="store_true", default=True,
                   help="Encode targets with an fp32 VAE (SDXL bf16 VAE can be unstable)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--manifest", nargs="+", default=None,
                   help="AgiBot manifest CSV(s) with columns frame,depth,caption. When set, "
                        "trains on these REAL (image, real-depth, caption) tuples instead of "
                        "images-dir + Depth-Anything.")
    p.add_argument("--no-lora", action="store_true",
                   help="Unload the subject LoRA (use for a different embodiment, e.g. AgiBot).")
    p.add_argument("--augment", action="store_true",
                   help="On-the-fly augmentation (geometry-consistent flip+crop on "
                        "image AND depth; brightness jitter on image only) to enlarge "
                        "the effective dataset from the limited real refs.")
    return p.parse_args()


def _augment(tgt: "torch.Tensor", cond: "torch.Tensor", R: int):
    """Geometry-consistent augmentation of a single (image, depth) pair.

    Flip and random-resized-crop are applied with the SAME parameters to both
    the VAE target and the ControlNet depth conditioning (they must stay
    pixel-aligned). Brightness jitter is applied to the IMAGE only -- the depth
    map encodes geometry and must not be photometrically perturbed.
    """
    # horizontal flip
    if torch.rand(1).item() < 0.5:
        tgt = torch.flip(tgt, dims=[3])
        cond = torch.flip(cond, dims=[3])
    # random resized crop (keep 85-100% of the frame), same box for both
    if torch.rand(1).item() < 0.8:
        scale = 0.85 + 0.15 * torch.rand(1).item()
        ch = max(8, int(R * scale))
        top = torch.randint(0, R - ch + 1, (1,)).item()
        left = torch.randint(0, R - ch + 1, (1,)).item()
        tgt = F.interpolate(tgt[..., top:top + ch, left:left + ch],
                            size=(R, R), mode="bilinear", align_corners=False)
        cond = F.interpolate(cond[..., top:top + ch, left:left + ch],
                             size=(R, R), mode="bilinear", align_corners=False)
    # brightness jitter on the target only
    if torch.rand(1).item() < 0.5:
        b = 0.9 + 0.2 * torch.rand(1).item()
        tgt = (((tgt + 1) / 2) * b).clamp(0, 1) * 2 - 1
    return tgt, cond


def list_images(d: Path) -> list[Path]:
    return sorted(p for p in d.iterdir() if p.suffix.lower() in IMG_EXT)


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device, dtype = "cuda", torch.bfloat16
    R = args.resolution

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    paths, exp = cfg["paths"], cfg["depth"]

    # ---- frozen backbone (IP-Adapter off during training: adapter learns structure) ----
    pdb = PoseDreamBoothPipeline(
        base_model=str(HERE / paths["base_model"]),
        lora_dir=str(HERE / paths["lora_dir"]),
        pose_mode="depth",
        ip_adapter_scale=0.0,
    )
    pipe = pdb.pipe
    if args.no_lora:
        try:
            pipe.unload_lora_weights()
            print("[lora] unloaded (training a different embodiment)", flush=True)
        except Exception as exc:
            print(f"[lora] unload failed ({exc}); proceeding with LoRA loaded", flush=True)
    unet, controlnet, vae = pipe.unet, pipe.controlnet, pipe.vae
    for m in (unet, controlnet, vae, pipe.text_encoder, pipe.text_encoder_2):
        m.requires_grad_(False)
        m.eval()
    unet.enable_gradient_checkpointing()  # not controlnet: in dapl/resadapt-only runs
    # its inputs don't require grad, which breaks reentrant checkpointing.
    if args.vae_fp32:
        vae.to(torch.float32)

    noise_sched = DDPMScheduler.from_config(pipe.scheduler.config)
    n_train_t = noise_sched.config.num_train_timesteps
    pred_type = noise_sched.config.prediction_type  # 'epsilon' for SDXL base

    add_time_ids = torch.tensor([[R, R, 0, 0, R, R]], device=device, dtype=dtype)
    cn_scale = float(exp["scales"]["controlnet"])  # match inference distribution
    to_tensor = transforms.Compose([transforms.Resize((R, R)), transforms.ToTensor()])

    def encode(prompt: str):
        with torch.no_grad():
            pe, _, pl, _ = pipe.encode_prompt(
                prompt=prompt, prompt_2=None, device=device,
                num_images_per_prompt=1, do_classifier_free_guidance=False)
        return pe, pl

    manifest_mode = bool(args.manifest)
    if manifest_mode:
        # ---- AgiBot manifests: REAL (image, real-depth, caption) tuples, lazy-loaded ----
        import csv as _csv
        rows = []
        for mp in args.manifest:
            with open(mp) as fh:
                for r in _csv.DictReader(fh):
                    rows.append((r["frame"], r["depth"], r["caption"]))
        if not rows:
            raise FileNotFoundError(f"No rows in manifests {args.manifest}")
        uniq = sorted({c for _, _, c in rows})
        cap_embeds = {c: encode(c) for c in uniq}          # unique-caption embedding cache
        samples = [(f, d, c) for f, d, c in rows]
        n = len(samples)
        prompt_embeds, pooled = cap_embeds[samples[0][2]]  # default for shape probe
        print(f"[data] manifest mode: {n} real tuples, {len(uniq)} unique captions", flush=True)

        def load_sample(i):
            f, d, _ = samples[i]
            tgt = to_tensor(Image.open(f).convert("RGB")) * 2 - 1
            cond = to_tensor(Image.open(d).convert("RGB"))
            return tgt.unsqueeze(0), cond.unsqueeze(0)

        def text_for(i):
            return cap_embeds[samples[i][2]]
    else:
        prompt_embeds, pooled = encode(exp["prompt"])
        img_dir = Path(args.images_dir) if args.images_dir else HERE / paths["identity_refs_dir"]
        files = list_images(img_dir)
        if not files:
            raise FileNotFoundError(f"No target images in {img_dir}")
        cond_dir = Path(args.out).parent / "cond_cache"
        cond_dir.mkdir(parents=True, exist_ok=True)
        targets, conds = [], []
        print(f"[data] preparing {len(files)} (image, depth) pairs ...", flush=True)
        for fp in files:
            img = Image.open(fp).convert("RGB")
            cache = cond_dir / f"{fp.stem}_depth.png"
            depth = Image.open(cache).convert("RGB") if cache.exists() \
                else PoseExtractor.depth_from_image(img, target_size=R)
            if not cache.exists():
                depth.save(cache)
            targets.append(to_tensor(img) * 2 - 1)
            conds.append(to_tensor(depth))
        targets = torch.stack(targets)
        conds = torch.stack(conds)
        n = targets.shape[0]

        def load_sample(i):
            return targets[i:i + 1], conds[i:i + 1]

        def text_for(i):
            return prompt_embeds, pooled

    # ---- adapters ----
    adapters: dict[str, torch.nn.Module] = {}
    if "virda" in args.adapter:
        adapters["virda"] = build_adapter("virda").to(device, dtype)
    if "dapl" in args.adapter:
        adapters["dapl"] = build_adapter("dapl").to(device, dtype)
    if "resadapt" in args.adapter:
        with torch.no_grad():  # probe residual shapes
            z = torch.randn(1, 4, R // 8, R // 8, device=device, dtype=dtype)
            _, probe_cond = load_sample(0)
            d, m = controlnet(
                z, 0, encoder_hidden_states=prompt_embeds,
                controlnet_cond=probe_cond.to(device, dtype), conditioning_scale=cn_scale,
                added_cond_kwargs={"text_embeds": pooled, "time_ids": add_time_ids},
                return_dict=False,
            )
        ch = channels_from_residuals(d, m)
        print(f"[resadapt] {len(ch)} residuals, channels={ch}", flush=True)
        adapters["resadapt"] = build_adapter("resadapt", channel_list=ch).to(device, dtype)

    params = [p for a in adapters.values() for p in a.parameters()]
    for name, a in adapters.items():
        print(f"[adapter] {name}: {count_params(a):,} params", flush=True)
    opt = torch.optim.AdamW(params, lr=args.lr)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # ---- training loop ----
    vae_sf = vae.config.scaling_factor
    print(f"[train] {args.steps} steps, lr={args.lr}, {n} images", flush=True)
    for step in range(1, args.steps + 1):
        i = torch.randint(0, n, (1,)).item()
        tgt, cond = load_sample(i)
        tgt = tgt.to(device)
        cond = cond.to(device, dtype)
        if args.augment:
            tgt, cond = _augment(tgt, cond, R)
        emb_i, pooled_i = text_for(i)

        with torch.no_grad():
            ve = vae.encode((tgt.float() if args.vae_fp32 else tgt.to(dtype))).latent_dist.sample()
            latents = (ve * vae_sf).to(dtype)
        noise = torch.randn_like(latents)
        t = torch.randint(0, n_train_t, (1,), device=device).long()
        noisy = noise_sched.add_noise(latents, noise, t)

        # input-space (virda) -> controlnet -> residual-space (resadapt) -> unet
        cnet_cond = adapters["virda"](cond) if "virda" in adapters else cond
        down, mid = controlnet(
            noisy, t, encoder_hidden_states=emb_i,
            controlnet_cond=cnet_cond, conditioning_scale=cn_scale,
            added_cond_kwargs={"text_embeds": pooled_i, "time_ids": add_time_ids},
            return_dict=False,
        )
        if "resadapt" in adapters:
            down, mid = adapters["resadapt"](down, mid)

        ehs, pooled_u = emb_i, pooled_i
        if "dapl" in adapters:                          # prompt-space, UNet only
            ehs, pooled_u = adapters["dapl"](emb_i, pooled_i)
        model_pred = unet(
            noisy, t, encoder_hidden_states=ehs,
            down_block_additional_residuals=[r.to(dtype) for r in down],
            mid_block_additional_residual=mid.to(dtype),
            added_cond_kwargs={"text_embeds": pooled_u, "time_ids": add_time_ids},
            return_dict=False,
        )[0]

        target = noise if pred_type == "epsilon" else \
            noise_sched.get_velocity(latents, noise, t)
        loss = F.mse_loss(model_pred.float(), target.float())

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        if step % 25 == 0 or step == 1:
            print(f"  step {step:>4}/{args.steps}  loss={loss.item():.4f}", flush=True)
        if step % args.save_every == 0 or step == args.steps:
            torch.save({k: v.state_dict() for k, v in adapters.items()}, out_path)
            print(f"  [ckpt] -> {out_path}", flush=True)

    print(f"[done] adapters saved -> {out_path}")


if __name__ == "__main__":
    main()
