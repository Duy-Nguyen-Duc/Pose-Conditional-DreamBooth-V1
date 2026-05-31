"""
Pose-Conditioned DreamBooth
===========================
Combines DreamBooth LoRA (subject identity) with ControlNet (body pose).

Two pose input modes
--------------------
(A) Keypoint mode
    Caller supplies {joint_name: (x, y)} coordinates (see QUAD_JOINT_NAMES).
    A COCO-18-style colored skeleton is drawn on a black canvas and fed to
    a ControlNet-OpenPose-SDXL model.

(B) Reference-image mode
    Caller supplies any PIL Image showing the desired pose.
    DWPose extracts a skeleton (with controlnet_aux fallback to Canny edges)
    and the result is fed to the same OpenPose ControlNet, or to a Canny
    ControlNet if DWPose cannot detect a skeleton.

Architecture
------------
  StableDiffusionXLControlNetPipeline(
      base       = SDXL 1.0,
      controlnet = thibaud/controlnet-openpose-sdxl-1.0   [keypoint / DWPose]
                 | diffusers/controlnet-canny-sdxl-1.0    [Canny fallback]
  ) + load_lora_weights(dreambooth_lora_dir)
  + IP-Adapter (optional, h94/IP-Adapter sdxl_models/ip-adapter_sdxl.bin)

Subject-fidelity design
-----------------------
The ControlNet governs *body pose* only; it must not govern *facial anatomy*.
For quadrupeds, COCO-18 face-joint connections (shoulder→ear, eye→ear) are
anatomically wrong and cause the model to generate a dog whose silhouette
matches the skeleton edges rather than the trained subject.  We address this
with three independent mechanisms that stack:

  1. body_only skeleton   — strips face/ear limbs from the pose map so
                            ControlNet constrains only torso + limbs.
  2. IP-Adapter identity  — visual reference images lock breed/color/texture
                            independently of pose; complements the LoRA.
  3. lora_scale           — amplifies DreamBooth LoRA via cross_attention_kwargs
                            so it is not overwhelmed by ControlNet at inference.

Dog ↔ COCO-18 joint mapping
----------------------------
  COCO-18 (human)          → Quadruped analogue
  neck                     → neck / throat
  LShoulder / RShoulder    → left/right front shoulder
  LElbow / RElbow          → left/right front knee
  LWrist / RWrist          → left/right front paw
  LHip / RHip              → left/right rear hip
  LKnee / RKnee            → left/right rear knee
  LAnkle / RAnkle          → left/right rear paw
  LEye / REye / LEar / REar → same
  nose                     → nose
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Optional, Union

import cv2
import numpy as np
import torch
from PIL import Image

# ---------------------------------------------------------------------------
# Joint / skeleton constants  (COCO-18 index order)
# ---------------------------------------------------------------------------
QUAD_JOINT_NAMES = [
    "nose",             # 0
    "neck",             # 1
    "right_shoulder",   # 2  (front)
    "right_elbow",      # 3  (front knee)
    "right_wrist",      # 4  (front paw)
    "left_shoulder",    # 5  (front)
    "left_elbow",       # 6  (front knee)
    "left_wrist",       # 7  (front paw)
    "right_hip",        # 8
    "right_knee",       # 9
    "right_ankle",      # 10 (rear paw)
    "left_hip",         # 11
    "left_knee",        # 12
    "left_ankle",       # 13 (rear paw)
    "right_eye",        # 14
    "left_eye",         # 15
    "right_ear",        # 16
    "left_ear",         # 17
]
JOINT_IDX = {n: i for i, n in enumerate(QUAD_JOINT_NAMES)}

# Skeleton limb pairs (indices) + BGR draw color — matches OpenPose convention
LIMBS: list[tuple[int, int, tuple[int, int, int]]] = [
    (1,  2,  (255,   0,   0)),   # neck → R.front shoulder
    (1,  5,  (255,  85,   0)),   # neck → L.front shoulder
    (2,  3,  (255, 170,   0)),   # R.front shoulder → R.front knee
    (3,  4,  (255, 255,   0)),   # R.front knee → R.front paw
    (5,  6,  (170, 255,   0)),   # L.front shoulder → L.front knee
    (6,  7,  ( 85, 255,   0)),   # L.front knee → L.front paw
    (1,  8,  (  0, 255,   0)),   # neck → R.hip
    (8,  9,  (  0, 255,  85)),   # R.hip → R.knee
    (9, 10,  (  0, 255, 170)),   # R.knee → R.rear paw
    (1, 11,  (  0, 255, 255)),   # neck → L.hip
    (11,12,  (  0, 170, 255)),   # L.hip → L.knee
    (12,13,  (  0,  85, 255)),   # L.knee → L.rear paw
    (1,  0,  (  0,   0, 255)),   # neck → nose
    (0, 14,  ( 85,   0, 255)),   # nose → R.eye
    (14,16,  (170,   0, 255)),   # R.eye → R.ear
    (0, 15,  (255,   0, 255)),   # nose → L.eye
    (15,17,  (255,   0, 170)),   # L.eye → L.ear
    (2, 16,  (255,   0,  85)),   # R.shoulder → R.ear
    (5, 17,  (128,   0,   0)),   # L.shoulder → L.ear
]

# ---------------------------------------------------------------------------
# Demo poses   (COCO-18 order, canvas 1024×1024)
# ---------------------------------------------------------------------------
DEMO_POSES: dict[str, list[Optional[tuple[int, int]]]] = {
    "sitting": [
        (512, 175),   # 0 nose
        (512, 285),   # 1 neck
        (430, 345),   # 2 R.shoulder
        (390, 490),   # 3 R.elbow
        (375, 650),   # 4 R.paw
        (594, 345),   # 5 L.shoulder
        (634, 490),   # 6 L.elbow
        (649, 650),   # 7 L.paw
        (430, 595),   # 8 R.hip
        (405, 745),   # 9 R.knee
        (400, 875),   # 10 R.rear paw
        (594, 595),   # 11 L.hip
        (619, 745),   # 12 L.knee
        (624, 875),   # 13 L.rear paw
        (548, 145),   # 14 R.eye
        (476, 145),   # 15 L.eye
        (578, 115),   # 16 R.ear
        (446, 115),   # 17 L.ear
    ],
    "standing": [
        (740, 285),   # 0 nose
        (635, 335),   # 1 neck
        (565, 355),   # 2 R.shoulder
        (545, 500),   # 3 R.elbow
        (540, 668),   # 4 R.paw
        (515, 360),   # 5 L.shoulder
        (495, 505),   # 6 L.elbow
        (490, 668),   # 7 L.paw
        (355, 365),   # 8 R.hip
        (325, 510),   # 9 R.knee
        (320, 670),   # 10 R.rear paw
        (305, 370),   # 11 L.hip
        (275, 515),   # 12 L.knee
        (270, 670),   # 13 L.rear paw
        (775, 250),   # 14 R.eye
        (710, 255),   # 15 L.eye
        (810, 220),   # 16 R.ear
        (700, 225),   # 17 L.ear
    ],
    "lying": [
        (800, 410),   # 0 nose
        (690, 450),   # 1 neck
        (595, 428),   # 2 R.shoulder
        (488, 418),   # 3 R.elbow
        (372, 412),   # 4 R.paw
        (585, 475),   # 5 L.shoulder
        (478, 468),   # 6 L.elbow
        (362, 462),   # 7 L.paw
        (462, 555),   # 8 R.hip
        (335, 560),   # 9 R.knee
        (218, 558),   # 10 R.rear paw
        (452, 595),   # 11 L.hip
        (325, 600),   # 12 L.knee
        (208, 598),   # 13 L.rear paw
        (838, 378),   # 14 R.eye
        (770, 382),   # 15 L.eye
        (870, 352),   # 16 R.ear
        (760, 356),   # 17 L.ear
    ],
    "jumping": [
        (512, 145),   # 0 nose
        (512, 258),   # 1 neck
        (418, 300),   # 2 R.shoulder
        (335, 205),   # 3 R.elbow  (front legs raised)
        (282, 122),   # 4 R.paw
        (606, 300),   # 5 L.shoulder
        (689, 205),   # 6 L.elbow
        (742, 122),   # 7 L.paw
        (388, 458),   # 8 R.hip
        (308, 590),   # 9 R.knee   (rear legs tucked back)
        (258, 718),   # 10 R.paw
        (636, 458),   # 11 L.hip
        (716, 590),   # 12 L.knee
        (766, 718),   # 13 L.paw
        (550, 112),   # 14 R.eye
        (474, 112),   # 15 L.eye
        (588,  82),   # 16 R.ear
        (436,  82),   # 17 L.ear
    ],
}

# ControlNet model IDs
_OPENPOSE_CTRL  = "thibaud/controlnet-openpose-sdxl-1.0"
_CANNY_CTRL     = "diffusers/controlnet-canny-sdxl-1.0"
_DEPTH_CTRL     = "diffusers/controlnet-depth-sdxl-1.0"
_IP_ADAPTER_HUB = "h94/IP-Adapter"
_IP_ADAPTER_SUB = "sdxl_models"
_IP_ADAPTER_W   = "ip-adapter-plus_sdxl_vit-h.safetensors"

# ControlNet model to use for each pose_mode.
_CTRL_BY_MODE: dict[str, str] = {
    "openpose": _OPENPOSE_CTRL,   # skeleton conditioning (keypoint / DWPose)
    "canny":    _CANNY_CTRL,      # Canny edge conditioning
    "depth":    _DEPTH_CTRL,      # depth-map conditioning (DepthAnything)
}

# Depth estimator used by ``PoseExtractor.depth_from_image``.  DepthAnything V2
# works on *any* image — including metallic humanoid robots — where OpenPose /
# DWPose return an empty skeleton, because it captures 3D surface geometry
# rather than human skeletal landmarks.
_DEPTH_MODEL = "depth-anything/Depth-Anything-V2-Small-hf"

# Limb pairs (by joint-index pair) that encode facial anatomy.
# The ControlNet was trained on humans; these connections have no meaningful
# quadruped analogue and actively corrupt the skeleton for extreme poses
# (e.g. shoulder→ear lines cross the body during a jump, and the model
# treats them as structural limbs rather than ear markers).
# Suppressed when body_only=True in from_keypoints().
_FACE_LIMB_PAIRS: frozenset[tuple[int, int]] = frozenset({
    (0,  14),   # nose     → R.eye
    (0,  15),   # nose     → L.eye
    (14, 16),   # R.eye    → R.ear
    (15, 17),   # L.eye    → L.ear
    (2,  16),   # R.shoulder → R.ear  ← most harmful: long diagonal in jump
    (5,  17),   # L.shoulder → L.ear  ← same
})


# ---------------------------------------------------------------------------
# PoseExtractor
# ---------------------------------------------------------------------------
class PoseExtractor:
    """Static helpers that convert various pose inputs to 1024×1024 PIL images
    suitable for ControlNet conditioning."""

    # Lazily-instantiated DepthAnything pipeline, shared across calls so the
    # model is loaded onto the GPU only once.
    _depth_estimator = None

    @staticmethod
    def depth_from_image(
        image: Image.Image,
        model: str = _DEPTH_MODEL,
        target_size: int = 1024,
    ) -> Image.Image:
        """Estimate a depth map from any image using DepthAnything V2.

        Returns a ``target_size``×``target_size`` RGB image (depth replicated
        across channels) ready to drive ``diffusers/controlnet-depth-sdxl-1.0``.

        Unlike OpenPose/DWPose, this works on humanoid-robot photos: depth
        estimation captures 3D structure (lean, arm reach, stance) directly from
        the pixels, with no need to detect a human skeleton.
        """
        from transformers import pipeline as hf_pipeline

        if PoseExtractor._depth_estimator is None:
            device = 0 if torch.cuda.is_available() else -1
            PoseExtractor._depth_estimator = hf_pipeline(
                "depth-estimation", model=model, device=device
            )
        img = image.convert("RGB")
        depth = PoseExtractor._depth_estimator(img)["depth"]
        return depth.convert("RGB").resize((target_size, target_size), Image.LANCZOS)

    @staticmethod
    def from_keypoints(
        keypoints: Union[list[Optional[tuple[int, int]]],
                         dict[str, tuple[int, int]]],
        canvas_size: tuple[int, int] = (1024, 1024),
        line_width: int = 8,
        joint_radius: int = 10,
        body_only: bool = True,
        smooth_legs: bool = False,
        drop_torso_limbs: bool = False,
        blur_radius: int = 0,
    ) -> Image.Image:
        """Draw a COCO-18 colored skeleton from keypoint coordinates.

        Parameters
        ----------
        keypoints:
            Either a list of 18 (x, y) positions (COCO-18 index order,
            use None to mark a missing joint), or a dict keyed by
            QUAD_JOINT_NAMES.
        canvas_size:
            Output image size (width, height).
        body_only:
            When True (default), suppresses the six face/ear limbs defined in
            ``_FACE_LIMB_PAIRS``.  This lets ControlNet control only body
            pose while the LoRA + IP-Adapter govern facial anatomy.  Set to
            False only if you need full COCO-18 skeleton output for debugging.
        smooth_legs:
            When True, draws thigh and shin segments in a unified color per
            side and reduces knee joint circle radius to line_width//2.
            This prevents the ControlNet from seeing an exaggerated knee joint,
            which can cause segmented / robotic-looking leg artifacts.
        drop_torso_limbs:
            When True, suppress the neck→hip limbs (1,8) and (1,11).  On a
            seated/leaning pose these long diagonals read as an extra "leg"
            segment, producing the 3-piece broken-leg artifact.  Dropping them
            lets ControlNet see torso and legs as distinct structures.
        blur_radius:
            If > 0, applies a Gaussian blur of this kernel radius to the pose
            map before returning.  A value of 2–3 softens hard segment
            boundaries without losing structural information.
        """
        if isinstance(keypoints, dict):
            kp_list: list[Optional[tuple[int, int]]] = [
                keypoints.get(name) for name in QUAD_JOINT_NAMES
            ]
        else:
            kp_list = list(keypoints)

        if len(kp_list) != 18:
            raise ValueError(f"Expected 18 keypoints, got {len(kp_list)}.")

        canvas = np.zeros((canvas_size[1], canvas_size[0], 3), dtype=np.uint8)

        # Unified leg colors: right leg green family, left leg blue family.
        _LEG_COLOR: dict[tuple[int, int], tuple[int, int, int]] = {
            (8,  9):  (0, 200,  80),   # R thigh → same green
            (9, 10):  (0, 200,  80),   # R shin  → same green
            (11,12):  (0, 120, 255),   # L thigh → same blue
            (12,13):  (0, 120, 255),   # L shin  → same blue
        }

        for idx_a, idx_b, bgr in LIMBS:
            if body_only and (idx_a, idx_b) in _FACE_LIMB_PAIRS:
                continue
            if drop_torso_limbs and (idx_a, idx_b) in {(1, 8), (1, 11)}:
                continue
            pa = kp_list[idx_a]
            pb = kp_list[idx_b]
            if pa is None or pb is None:
                continue
            color = _LEG_COLOR.get((idx_a, idx_b), bgr) if smooth_legs else bgr
            cv2.line(canvas, pa, pb, color, line_width, cv2.LINE_AA)

        # Knee/ankle joints get a smaller radius when smooth_legs is on so
        # the bend point doesn't appear as a prominent white disk.
        _SMALL_JOINTS: frozenset[int] = frozenset({9, 10, 12, 13})
        small_r = max(line_width // 2, 3)

        face_joints: frozenset[int] = frozenset({14, 15, 16, 17}) if body_only else frozenset()
        for idx, pt in enumerate(kp_list):
            if pt is None or idx in face_joints:
                continue
            r = small_r if (smooth_legs and idx in _SMALL_JOINTS) else joint_radius
            cv2.circle(canvas, pt, r, (255, 255, 255), -1, cv2.LINE_AA)

        if blur_radius > 0:
            k = blur_radius * 2 + 1
            canvas = cv2.GaussianBlur(canvas, (k, k), blur_radius)

        return Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))

    @staticmethod
    def from_reference_image(
        image: Image.Image,
        method: str = "dwpose",
        canny_low: int = 80,
        canny_high: int = 200,
        target_size: int = 1024,
    ) -> tuple[Image.Image, str]:
        """Extract a pose conditioning image from a reference photo.

        Returns (pose_image, method_used).  For ``method='depth'`` a DepthAnything
        depth map is returned (pair with ``pose_mode='depth'``).  For the skeleton
        methods it falls back gracefully:  dwpose → openpose → canny
        """
        img = image.convert("RGB").resize((target_size, target_size), Image.LANCZOS)

        if method == "depth":
            return PoseExtractor.depth_from_image(img, target_size=target_size), "depth"

        if method in ("dwpose", "openpose"):
            try:
                pose_img, used = PoseExtractor._try_neural_pose(img, method)
                if pose_img is not None:
                    return pose_img, used
            except Exception as exc:
                warnings.warn(f"Neural pose extraction failed ({exc}); falling back to Canny.")

        return PoseExtractor._canny(img, canny_low, canny_high), "canny"

    @staticmethod
    def recenter_posemap(
        pose_image: Image.Image,
        canvas_size: tuple[int, int] = (1024, 1024),
        fill: float = 0.8,
        threshold: int = 12,
    ) -> Image.Image:
        """Recenter and rescale a rendered skeleton so it fills the frame.

        DWPose/OpenPose extraction from a reference photo yields a skeleton
        positioned wherever the subject was in the source image (often
        off-center and small).  Fed directly to ControlNet, this places the
        generated subject off-center too.  This helper finds the bounding box
        of the drawn (non-black) skeleton, then scales and pastes it centered
        on a fresh black canvas so its largest dimension spans ``fill`` of the
        frame — preserving aspect ratio and the natural joint angles.

        Parameters
        ----------
        fill:
            Fraction of the canvas the skeleton's longer side should occupy
            (0.8 leaves a comfortable margin).
        threshold:
            Per-pixel max-channel value above which a pixel counts as "drawn".
            Filters out JPEG/blur noise near pure black.
        """
        rgb = pose_image.convert("RGB")
        arr = np.asarray(rgb)
        mask = arr.max(axis=2) > threshold
        ys, xs = np.where(mask)
        if xs.size == 0:
            # Nothing detected — return a blank canvas rather than crash.
            return Image.new("RGB", canvas_size, (0, 0, 0))

        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        crop = rgb.crop((x0, y0, x1 + 1, y1 + 1))

        cw, ch = canvas_size
        bw, bh = crop.width, crop.height
        scale = (fill * min(cw, ch)) / max(bw, bh)
        new_w = max(1, int(round(bw * scale)))
        new_h = max(1, int(round(bh * scale)))
        crop = crop.resize((new_w, new_h), Image.LANCZOS)

        canvas = Image.new("RGB", canvas_size, (0, 0, 0))
        canvas.paste(crop, ((cw - new_w) // 2, (ch - new_h) // 2))
        return canvas

    # --- internals -----------------------------------------------------------

    @staticmethod
    def _try_neural_pose(
        image: Image.Image, method: str
    ) -> tuple[Optional[Image.Image], str]:
        from controlnet_aux import DWposeDetector, OpenposeDetector

        if method == "dwpose":
            try:
                detector = DWposeDetector.from_pretrained("yzd-v/DWPose")
                result = detector(image, detect_resolution=1024, image_resolution=1024)
                return result, "dwpose"
            except Exception:
                pass
        # fallback to classical OpenPose
        detector = OpenposeDetector.from_pretrained("lllyasviel/Annotators")
        result = detector(image, detect_resolution=1024, image_resolution=1024)
        return result, "openpose"

    @staticmethod
    def _canny(image: Image.Image, low: int, high: int) -> Image.Image:
        img_np = np.array(image)
        gray   = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
        edges  = cv2.Canny(gray, low, high)
        return Image.fromarray(np.stack([edges] * 3, axis=2))


# ---------------------------------------------------------------------------
# PoseDreamBoothPipeline
# ---------------------------------------------------------------------------
class PoseDreamBoothPipeline:
    """SDXL + ControlNet + DreamBooth LoRA for pose-conditioned generation.

    Parameters
    ----------
    base_model:
        Path or HF hub ID for the SDXL base model.
    lora_dir:
        Directory containing ``pytorch_lora_weights.safetensors``.
    pose_mode:
        ``'openpose'`` — use skeleton conditioning (keypoint / DWPose outputs).
        ``'canny'``    — use Canny edge conditioning (reference image path).
        ``'depth'``    — use depth-map conditioning (DepthAnything V2).  Works on
                         robot / non-human images where OpenPose finds no skeleton.
    controlnet_id:
        Override the ControlNet model ID.  Defaults based on ``pose_mode``.
    device:
        Torch device string (default: ``'cuda'``).
    """

    def __init__(
        self,
        base_model: str,
        lora_dir: str,
        pose_mode: str = "openpose",
        controlnet_id: Optional[str] = None,
        device: str = "cuda",
        ip_adapter_scale: float = 0.6,
    ) -> None:
        """
        Parameters
        ----------
        ip_adapter_scale:
            Strength of the IP-Adapter identity conditioning (0 = disabled).
            Values around 0.5–0.7 preserve subject appearance across all poses
            without overriding the ControlNet pose signal.  Requires weights at
            ``h94/IP-Adapter`` (sdxl_models/ip-adapter_sdxl.bin); the init
            will warn and disable IP-Adapter gracefully if not available.
        """
        from diffusers import ControlNetModel, StableDiffusionXLControlNetPipeline

        if controlnet_id:
            ctrl_id = controlnet_id
        elif pose_mode in _CTRL_BY_MODE:
            ctrl_id = _CTRL_BY_MODE[pose_mode]
        else:
            raise ValueError(
                f"Unknown pose_mode {pose_mode!r}; expected one of "
                f"{sorted(_CTRL_BY_MODE)} (or pass an explicit controlnet_id)."
            )
        print(f"[init] Loading ControlNet: {ctrl_id}")
        # thibaud/controlnet-openpose-sdxl-1.0 ships only .bin; try safetensors
        # first and fall back automatically by not setting the flag.
        try:
            controlnet = ControlNetModel.from_pretrained(
                ctrl_id, torch_dtype=torch.bfloat16, use_safetensors=True
            )
        except OSError:
            controlnet = ControlNetModel.from_pretrained(
                ctrl_id, torch_dtype=torch.bfloat16, use_safetensors=False
            )
        print(f"[init] Loading SDXL base: {base_model}")
        self.pipe = StableDiffusionXLControlNetPipeline.from_pretrained(
            base_model,
            controlnet=controlnet,
            torch_dtype=torch.bfloat16,
            use_safetensors=True,
            variant="fp16",   # load the fp16 SDXL components (~7 GB), not fp32 (~14 GB)
        ).to(device)

        print(f"[init] Loading LoRA weights: {lora_dir}")
        self.pipe.load_lora_weights(lora_dir)
        self.pipe.set_progress_bar_config(disable=True)
        self.pose_mode = pose_mode

        # IP-Adapter: identity conditioning independent of ControlNet pose.
        # It reads a reference image through CLIP-image encoder and injects
        # visual features into cross-attention, complementing the text LoRA.
        self._use_ip_adapter = False
        self._ip_adapter_scale = ip_adapter_scale
        if ip_adapter_scale > 0:
            try:
                print(f"[init] Loading IP-Adapter (scale={ip_adapter_scale})")
                # IP-Adapter Plus (vit-h) needs its own ViT-H/14 image encoder.
                # The SDXL pipeline defaults to ViT-bigG (1664-dim), which causes
                # a shape mismatch with the Plus adapter's 1280-dim resampler.
                # Load the bundled image_encoder from the same repo subfolder.
                if "plus" in _IP_ADAPTER_W:
                    from transformers import CLIPVisionModelWithProjection
                    # Plus adapter uses ViT-H (1280 dim) from models/image_encoder,
                    # NOT from sdxl_models/image_encoder (which is ViT-bigG, 1664 dim).
                    enc_subfolder = "models/image_encoder"
                    print(f"[init] Loading ViT-H image encoder for IP-Adapter Plus")
                    image_encoder = CLIPVisionModelWithProjection.from_pretrained(
                        _IP_ADAPTER_HUB,
                        subfolder=enc_subfolder,
                        torch_dtype=torch.bfloat16,
                    ).to(device)
                    self.pipe.image_encoder = image_encoder
                self.pipe.load_ip_adapter(
                    _IP_ADAPTER_HUB,
                    subfolder=_IP_ADAPTER_SUB,
                    weight_name=_IP_ADAPTER_W,
                )
                self.pipe.set_ip_adapter_scale(ip_adapter_scale)
                self._use_ip_adapter = True
            except Exception as exc:
                warnings.warn(
                    f"IP-Adapter could not be loaded ({exc}); "
                    "subject-fidelity will rely on LoRA alone.  "
                    "Download h94/IP-Adapter to enable identity locking."
                )

        print("[init] Ready.")

    def generate(
        self,
        prompt: str,
        pose_image: Image.Image,
        negative_prompt: str = (
            "blurry, low quality, distorted, deformed, extra limbs, "
            "text, letters, words, logo, watermark, signage, "
            "person, human, cartoon, painting"
        ),
        controlnet_conditioning_scale: float = 0.9,
        num_inference_steps: int = 30,
        guidance_scale: float = 7.5,
        seed: int = 42,
        height: int = 1024,
        width: int = 1024,
        ip_adapter_image: Optional[Union[Image.Image, list[Image.Image]]] = None,
        lora_scale: float = 0.9,
    ) -> Image.Image:
        """Generate an image of the fine-tuned subject in the given pose.

        Parameters
        ----------
        prompt:
            Text prompt; should contain the rare token (e.g. ``sks dog``).
        pose_image:
            A 1024×1024 PIL image encoding the desired body pose — a colored
            COCO-18 skeleton (from ``PoseExtractor.from_keypoints`` with
            ``body_only=True``), a Canny edge map, or a depth map (from
            ``PoseExtractor.depth_from_image``), matching ``pose_mode``.
        controlnet_conditioning_scale:
            How strongly ControlNet constrains diffusion (0–1).  Raised to 0.9
            for tighter pose adherence; lower toward 0.5 if subject identity
            is overwhelmed by the pose signal.
        ip_adapter_image:
            One or more reference images of the subject (e.g. training crops).
            When provided and IP-Adapter was loaded at init, these act as a
            visual identity anchor that is independent of the text prompt and
            of ControlNet pose conditioning.  Pass ``None`` to skip.
        lora_scale:
            Multiplier applied to LoRA weights via ``cross_attention_kwargs``.
            Values 0.85–1.0 work well; increase if identity is still weak.
        """
        gen = torch.Generator(device="cuda").manual_seed(seed)
        pose_image = pose_image.resize((width, height), Image.LANCZOS)

        call_kwargs: dict = dict(
            prompt=prompt,
            image=pose_image,
            negative_prompt=negative_prompt,
            controlnet_conditioning_scale=controlnet_conditioning_scale,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            height=height,
            width=width,
            generator=gen,
            cross_attention_kwargs={"scale": lora_scale},
        )

        if self._use_ip_adapter:
            if ip_adapter_image is not None:
                # Diffusers expects [[img, ...]] — outer list indexes adapters,
                # inner list provides multiple references averaged by IP-Adapter Plus.
                refs = (
                    ip_adapter_image
                    if isinstance(ip_adapter_image, list)
                    else [ip_adapter_image]
                )
                call_kwargs["ip_adapter_image"] = [refs]
            else:
                # IP-Adapter is loaded but no reference image was given.
                # Once loaded, the UNet config always requires image_embeds
                # even when scale=0.  Supply a neutral black image at scale=0
                # so it contributes nothing while satisfying the contract.
                blank = Image.new("RGB", (224, 224), (0, 0, 0))
                call_kwargs["ip_adapter_image"] = blank
                self.pipe.set_ip_adapter_scale(0.0)
                result = self.pipe(**call_kwargs).images[0]
                self.pipe.set_ip_adapter_scale(self._ip_adapter_scale)
                return result

        return self.pipe(**call_kwargs).images[0]
