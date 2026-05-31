from __future__ import annotations

import warnings
from typing import Optional, Union

import cv2
import numpy as np
import torch
from PIL import Image

from skeleton import QUAD_JOINT_NAMES, LIMBS, FACE_LIMB_PAIRS

_OPENPOSE_CTRL  = "thibaud/controlnet-openpose-sdxl-1.0"
_CANNY_CTRL     = "diffusers/controlnet-canny-sdxl-1.0"
_DEPTH_CTRL     = "diffusers/controlnet-depth-sdxl-1.0"
_IP_ADAPTER_HUB = "h94/IP-Adapter"
_IP_ADAPTER_SUB = "sdxl_models"
_IP_ADAPTER_W   = "ip-adapter-plus_sdxl_vit-h.safetensors"

_CTRL_BY_MODE: dict[str, str] = {
    "openpose": _OPENPOSE_CTRL,
    "canny":    _CANNY_CTRL,
    "depth":    _DEPTH_CTRL,
}

_DEPTH_MODEL = "depth-anything/Depth-Anything-V2-Small-hf"


class PoseExtractor:

    _depth_estimator = None

    @staticmethod
    def depth_from_image(
        image: Image.Image,
        model: str = _DEPTH_MODEL,
        target_size: int = 1024,
    ) -> Image.Image:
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
        if isinstance(keypoints, dict):
            kp_list: list[Optional[tuple[int, int]]] = [
                keypoints.get(name) for name in QUAD_JOINT_NAMES
            ]
        else:
            kp_list = list(keypoints)

        if len(kp_list) != 18:
            raise ValueError(f"Expected 18 keypoints, got {len(kp_list)}.")

        canvas = np.zeros((canvas_size[1], canvas_size[0], 3), dtype=np.uint8)

        _LEG_COLOR: dict[tuple[int, int], tuple[int, int, int]] = {
            (8,  9):  (0, 200,  80),
            (9, 10):  (0, 200,  80),
            (11,12):  (0, 120, 255),
            (12,13):  (0, 120, 255),
        }

        for idx_a, idx_b, bgr in LIMBS:
            if body_only and (idx_a, idx_b) in FACE_LIMB_PAIRS:
                continue
            if drop_torso_limbs and (idx_a, idx_b) in {(1, 8), (1, 11)}:
                continue
            pa = kp_list[idx_a]
            pb = kp_list[idx_b]
            if pa is None or pb is None:
                continue
            color = _LEG_COLOR.get((idx_a, idx_b), bgr) if smooth_legs else bgr
            cv2.line(canvas, pa, pb, color, line_width, cv2.LINE_AA)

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
        rgb = pose_image.convert("RGB")
        arr = np.asarray(rgb)
        mask = arr.max(axis=2) > threshold
        ys, xs = np.where(mask)
        if xs.size == 0:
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
        detector = OpenposeDetector.from_pretrained("lllyasviel/Annotators")
        result = detector(image, detect_resolution=1024, image_resolution=1024)
        return result, "openpose"

    @staticmethod
    def _canny(image: Image.Image, low: int, high: int) -> Image.Image:
        img_np = np.array(image)
        gray   = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
        edges  = cv2.Canny(gray, low, high)
        return Image.fromarray(np.stack([edges] * 3, axis=2))


class PoseDreamBoothPipeline:

    def __init__(
        self,
        base_model: str,
        lora_dir: str,
        pose_mode: str = "openpose",
        controlnet_id: Optional[str] = None,
        device: str = "cuda",
        ip_adapter_scale: float = 0.6,
    ) -> None:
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
            variant="fp16",
        ).to(device)

        print(f"[init] Loading LoRA weights: {lora_dir}")
        self.pipe.load_lora_weights(lora_dir)
        self.pipe.set_progress_bar_config(disable=True)
        self.pose_mode = pose_mode

        self._use_ip_adapter = False
        self._ip_adapter_scale = ip_adapter_scale
        if ip_adapter_scale > 0:
            try:
                print(f"[init] Loading IP-Adapter (scale={ip_adapter_scale})")
                if "plus" in _IP_ADAPTER_W:
                    from transformers import CLIPVisionModelWithProjection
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
                refs = (
                    ip_adapter_image
                    if isinstance(ip_adapter_image, list)
                    else [ip_adapter_image]
                )
                call_kwargs["ip_adapter_image"] = [refs]
            else:
                blank = Image.new("RGB", (224, 224), (0, 0, 0))
                call_kwargs["ip_adapter_image"] = blank
                self.pipe.set_ip_adapter_scale(0.0)
                result = self.pipe(**call_kwargs).images[0]
                self.pipe.set_ip_adapter_scale(self._ip_adapter_scale)
                return result

        return self.pipe(**call_kwargs).images[0]
