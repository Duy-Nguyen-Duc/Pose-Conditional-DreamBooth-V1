"""Lightweight, frozen-backbone domain adapters for the Pose-Conditional DreamBooth
stack (SDXL + depth-ControlNet + LoRA + IP-Adapter).

Three composable adapters, each a faithful translation of one PEFT-for-UDA mechanism
into the *generative diffusion-conditioning* setting. All are gated to behave as the
identity transform at initialization, so attaching an untrained adapter is a no-op.

  --virda    Input-space reprogramming  (faithful to VirDA, arXiv / Duy-Nguyen-Duc/VirDA)
             A small CNN adds a learned textural bias to the ControlNet conditioning
             image before it enters the network.  ~1-2M params.

  --dapl     Prompt-space reprogramming (faithful to DAPL,  LeapLabTHU/DAPrompt)
             Learnable domain-context tokens (agnostic + specific) concatenated to the
             UNet text conditioning, plus a pooled-embedding shift.  ~1e4-1e5 params.

  --resadapt Residual-space reprogramming  (this project's contribution; neither paper)
             FiLM-style 1x1-conv modulation of ControlNet's per-resolution residual
             feature maps, translating the source-domain conditioning into a
             Unitree-feasible distribution.  ~1e5-1e6 params.

NOTE ON FRAMING: with (image, extracted-pose) pairs and a denoising reconstruction
loss this is *supervised* PEFT, not unsupervised DA.  We borrow the architectural
philosophy of DAPL/VirDA (tiny module, frozen backbone, per-domain modifier), not
their unlabeled-target alignment objectives.
"""
from __future__ import annotations

import torch
import torch.nn as nn


def _zero_(module: nn.Conv2d | nn.Linear) -> None:
    nn.init.zeros_(module.weight)
    if module.bias is not None:
        nn.init.zeros_(module.bias)


class VirDAAdapter(nn.Module):
    """Input-space reprogramming. Adds a gated, learned bias to the conditioning
    image `x` in [0, 1], shaped [B, C, H, W]. Identity at init (zero-init head)."""

    def __init__(self, channels: int = 3, hidden: int = 64, depth: int = 4) -> None:
        super().__init__()
        layers: list[nn.Module] = [nn.Conv2d(channels, hidden, 3, 1, 1), nn.GELU()]
        for _ in range(max(0, depth - 2)):
            layers += [nn.Conv2d(hidden, hidden, 3, 1, 1), nn.GELU()]
        head = nn.Conv2d(hidden, channels, 3, 1, 1)
        _zero_(head)  # ControlNet-style zero-conv: identity at init, gradients still flow
        layers.append(head)
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x + self.net(x)).clamp(0.0, 1.0)


class DAPLAdapter(nn.Module):
    """Prompt-space reprogramming. Learns `n_agnostic + n_specific` context-token
    embeddings prepended to the UNet text conditioning (encoder_hidden_states), plus
    an additive shift on the SDXL pooled text embedding.

    SDXL dims: encoder_hidden_states = 2048, pooled (text_embeds) = 1280.
    """

    def __init__(
        self,
        n_agnostic: int = 4,
        n_specific: int = 4,
        ehs_dim: int = 2048,
        pooled_dim: int = 1280,
    ) -> None:
        super().__init__()
        n = n_agnostic + n_specific
        self.tokens = nn.Parameter(torch.randn(n, ehs_dim) * 0.02)
        self.pooled_delta = nn.Parameter(torch.zeros(pooled_dim))

    def forward(
        self, encoder_hidden_states: torch.Tensor, pooled: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        b = encoder_hidden_states.shape[0]
        tok = self.tokens.to(encoder_hidden_states.dtype).unsqueeze(0).expand(b, -1, -1)
        ehs = torch.cat([tok, encoder_hidden_states], dim=1)
        if pooled is not None:
            pooled = pooled + self.pooled_delta.to(pooled.dtype)
        return ehs, pooled


class ResAdaptAdapter(nn.Module):
    """Residual-space reprogramming. For each per-resolution ControlNet residual r
    (the `down_block_res_samples` tuple followed by `mid_block_res_sample`):

        r' = r + Conv1x1_i(GroupNorm_i(r))

    ControlNet-style zero-conv head => identity at init while gradients still flow
    (do NOT also gate with a zero-init scalar: a zero·zero product is a dead pair
    that never receives gradient). `channel_list` is the channel count of each
    residual, in order (discover it with `channels_from_residuals`).
    """

    def __init__(self, channel_list: list[int]) -> None:
        super().__init__()
        self.blocks = nn.ModuleList()
        for c in channel_list:
            head = nn.Conv2d(c, c, 1)
            _zero_(head)
            self.blocks.append(nn.Sequential(nn.GroupNorm(min(32, c), c), head))

    def forward(
        self, down_res: tuple[torch.Tensor, ...], mid_res: torch.Tensor
    ) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
        res = list(down_res) + [mid_res]
        if len(res) != len(self.blocks):
            raise ValueError(
                f"ResAdapt built for {len(self.blocks)} residuals, got {len(res)}."
            )
        out = [r + self.blocks[i](r) for i, r in enumerate(res)]
        return tuple(out[:-1]), out[-1]


def channels_from_residuals(
    down_res: tuple[torch.Tensor, ...], mid_res: torch.Tensor
) -> list[int]:
    """Channel count of each ControlNet residual, in order, for building ResAdapt."""
    return [t.shape[1] for t in down_res] + [mid_res.shape[1]]


_REGISTRY = {"virda": VirDAAdapter, "dapl": DAPLAdapter, "resadapt": ResAdaptAdapter}


def build_adapter(name: str, **kwargs) -> nn.Module:
    if name not in _REGISTRY:
        raise KeyError(f"Unknown adapter {name!r}; choose from {sorted(_REGISTRY)}.")
    return _REGISTRY[name](**kwargs)


def count_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())
