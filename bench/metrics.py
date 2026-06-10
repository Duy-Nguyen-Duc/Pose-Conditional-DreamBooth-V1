#!/usr/bin/env python
"""Phase 0 — locked metric suite for the AgiBot novel-action benchmark.

Automated metrics (all in [0,1]-ish, higher = better unless noted):
  identity      DINOv2 cosine between the generated gripper crop and the REAL
                conditioning frame's gripper crop (foreground = near/bright depth).
  action        CLIP-T: image↔action-text cosine ("picking up an onion").
  structure     re-estimated depth (Depth-Anything V2) of the generation, Pearson-
                correlated to the conditioning depth (reuses the phase34 convention).
  scene_leakage CLIP image↔text cosine of the generated BACKGROUND (foreground
                masked out) vs the training-scene captions. HIGHER = MORE leakage
                (worse) — this is the metric that catches the action-distribution
                failure mode (model paints a seen scene regardless of the prompt).

Deferred (need extra infra, stubbed so the schema is stable):
  plausibility_urdf  → URDF FK/IK joint-limit & self-collision feasibility flag.
  action_vlm         → VLM-as-judge / skill classifier agreement with the prompt.
  human              → human plausibility rating.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

_DEV = "cuda" if torch.cuda.is_available() else "cpu"


def _depth_foreground_bbox(depth: Image.Image, thr: int = 140, pad: float = 0.08):
    """Bounding box of the near (bright) region of a ControlNet depth map (grippers/faucet)."""
    d = np.asarray(depth.convert("L"))
    ys, xs = np.where(d > thr)
    H, W = d.shape
    if xs.size < 50:                       # too sparse → center box
        return int(0.2 * W), int(0.2 * H), int(0.8 * W), int(0.8 * H)
    x0, x1 = xs.min(), xs.max()
    y0, y1 = ys.min(), ys.max()
    px, py = int(pad * W), int(pad * H)
    return max(0, x0 - px), max(0, y0 - py), min(W, x1 + px), min(H, y1 + py)


def _crop_fg(img: Image.Image, depth: Image.Image) -> Image.Image:
    """Crop img to the depth-foreground bbox (img is resized to depth size first)."""
    dsz = depth.size
    im = img.convert("RGB").resize(dsz, Image.LANCZOS)
    return im.crop(_depth_foreground_bbox(depth))


def _mask_fg(img: Image.Image, depth: Image.Image) -> Image.Image:
    """Return img with the near-foreground region greyed out (keeps background only)."""
    dsz = depth.size
    im = np.asarray(img.convert("RGB").resize(dsz, Image.LANCZOS)).copy()
    d = np.asarray(depth.convert("L"))
    im[d > 140] = 127
    return Image.fromarray(im)


class Metrics:
    def __init__(self) -> None:
        from transformers import (AutoImageProcessor, AutoModel, CLIPModel, CLIPProcessor)
        self.clip = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").to(_DEV).eval()
        self.cp = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
        self.dino = AutoModel.from_pretrained("facebook/dinov2-base").to(_DEV).eval()
        self.dp = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
        self._depth = None

    # ── embedders ─────────────────────────────────────────────────────────────
    @torch.no_grad()
    def _clip_img(self, ims):
        f = self.clip.get_image_features(**self.cp(images=ims, return_tensors="pt").to(_DEV))
        return F.normalize(f, dim=-1)

    @torch.no_grad()
    def _clip_txt(self, txts):
        f = self.clip.get_text_features(**self.cp(text=txts, return_tensors="pt",
                                                  padding=True, truncation=True).to(_DEV))
        return F.normalize(f, dim=-1)

    @torch.no_grad()
    def _dino(self, ims):
        out = self.dino(**self.dp(images=ims, return_tensors="pt").to(_DEV))
        return F.normalize(out.last_hidden_state[:, 0], dim=-1)

    def _depth_of(self, img: Image.Image) -> Image.Image:
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        from pose_conditioned_dreambooth import PoseExtractor
        return PoseExtractor.depth_from_image(img, target_size=256)

    # ── metrics ────────────────────────────────────────────────────────────────
    @torch.no_grad()
    def identity(self, gen: Image.Image, cond_frame: Image.Image, depth: Image.Image) -> float:
        g = self._dino([_crop_fg(gen, depth)])
        r = self._dino([_crop_fg(cond_frame, depth)])
        return float((g @ r.T).item())

    @torch.no_grad()
    def action(self, gen: Image.Image, action_text: str) -> float:
        return float((self._clip_img([gen]) @ self._clip_txt([action_text]).T).item())

    @torch.no_grad()
    def structure(self, gen: Image.Image, depth: Image.Image) -> float:
        gd = np.asarray(self._depth_of(gen).convert("L"), np.float32).ravel()
        cd = np.asarray(depth.resize((256, 256)).convert("L"), np.float32).ravel()
        valid = cd > 8                       # drop invalid (black) sensor-depth holes
        if valid.sum() < 64:
            return 0.0
        gd, cd = gd[valid], cd[valid]
        gd -= gd.mean(); cd -= cd.mean()
        denom = (np.linalg.norm(gd) * np.linalg.norm(cd)) or 1.0
        return float((gd @ cd) / denom)

    @torch.no_grad()
    def scene_leakage(self, gen: Image.Image, depth: Image.Image, train_caps: list[str]) -> float:
        bg = self._mask = _mask_fg(gen, depth)
        sims = self._clip_img([bg]) @ self._clip_txt(train_caps).T
        return float(sims.max().item())

    def score(self, gen: Image.Image, item: dict, train_caps: list[str]) -> dict:
        depth = Image.open(item["cond_depth"]).convert("RGB")
        cond_frame = Image.open(item["cond_frame"]).convert("RGB")
        return dict(
            identity=self.identity(gen, cond_frame, depth),
            action=self.action(gen, item["action_text"]),
            structure=self.structure(gen, depth),
            scene_leakage=self.scene_leakage(gen, depth, train_caps),
            # deferred:
            plausibility_urdf=None, action_vlm=None, human=None,
        )
