# SPDX-License-Identifier: Apache-2.0
"""Pixtral Vision Encoder, 2x2 PatchMerger, and Vision-Language Adapter for Mistral 5.

Implements the exact multimodal vision tower of `mistralai/NemoChonk-Nano-95B-A7B-Preview`
and `mistralai/NemoChonk-Flash-422B-A24B-Preview` matching Mistral's official vLLM
reference (`vllm/model_executor/models/pixtral.py` & `mistral_large5/nvidia/model.py`):
- `patch_conv`: `Conv2d(3, 2048, kernel_size=14, stride=14, bias=False)`
- `ln_pre`: `RMSNorm(2048, eps=1e-5)`
- 30-layer bidirectional ViT (`hidden_size=2048`, `num_heads=16`, `head_dim=128`,
  `intermediate_size=6144`):
  - Exact Mistral native complex-interleaved 2D RoPE (`theta=10000.0`, even freq
    indices for row `h`, odd freq indices for col `w`, FP32 rotation cast back to input
    dtype — loads raw Mistral `wq`/`wk` weights directly with zero row permutation!).
  - Single-image `mask=None` zero-allocation Flash SDPA; multi-image boolean
    block-diagonal attention mask (`True` within each image, `False` across images).
  - Pre-norm SwiGLU FFN (`w2(silu(w1(x)) * w3(x))`, no bias).
- `pre_mm_projector_norm`: `RMSNorm(2048, eps=1e-5)`
- `MistralLarge5PatchMerger`: vectorized 2x2 spatial patch merger matching PyTorch
  `F.unfold` channel-major order `[D, merge_h, merge_w]` (`8192 -> 2048`, no bias).
- `VisionLanguageAdapter`: `w_out(gelu(w_in(x), approximate="tanh"))` (`2048 -> 3072 -> 3072`).
- `sanitize_vision_weights`: loads raw Mistral native keys (`vision_encoder.*`,
  `pre_mm_projector_norm.*`, `patch_merger.*`, `vision_language_adapter.*`, plus
  `mm_embeddings.*` aliases) AND HF/PR-#6567 converted keys (`vision_tower.*`,
  `multi_modal_projector.*`, un-permuting HF `q_proj`/`k_proj` back to interleaved RoPE).
- `merge_image_embeddings`: vectorized GPU replacement of `[IMG]` (`id=10`) placeholders.
"""

from __future__ import annotations

import inspect
import re
from dataclasses import dataclass
from functools import partial
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import mlx.core as mx
import mlx.nn as nn

# CLIP normalization constants used by Mistral / Pixtral image preprocessing.
PIXTRAL_IMAGE_MEAN: Tuple[float, float, float] = (0.48145466, 0.4578275, 0.40821073)
PIXTRAL_IMAGE_STD: Tuple[float, float, float] = (0.26862954, 0.26130258, 0.27577711)

_VISION_LAYER_RE = re.compile(
    r"^(?:vision_encoder|vision_tower)\.transformer\.layers\.(\d+)\.(.+)$"
)

_HF_TO_NATIVE_LAYER_SUBKEYS: Dict[str, str] = {
    "attention.q_proj.weight": "attention.wq.weight",
    "attention.k_proj.weight": "attention.wk.weight",
    "attention.v_proj.weight": "attention.wv.weight",
    "attention.o_proj.weight": "attention.wo.weight",
    "attention_norm.weight": "attention_norm.weight",
    "feed_forward.gate_proj.weight": "feed_forward.w1.weight",
    "feed_forward.down_proj.weight": "feed_forward.w2.weight",
    "feed_forward.up_proj.weight": "feed_forward.w3.weight",
    "ffn_norm.weight": "ffn_norm.weight",
}

_NATIVE_LAYER_SUBKEYS = frozenset(
    {
        "attention.wq.weight",
        "attention.wk.weight",
        "attention.wv.weight",
        "attention.wo.weight",
        "attention_norm.weight",
        "feed_forward.w1.weight",
        "feed_forward.w2.weight",
        "feed_forward.w3.weight",
        "ffn_norm.weight",
    }
)


@dataclass
class VisionConfig:
    """Configuration for Mistral Large 5 Pixtral Vision Encoder + PatchMerger + Adapter."""

    hidden_size: int = 2048
    intermediate_size: int = 6144
    num_hidden_layers: int = 30
    num_attention_heads: int = 16
    head_dim: Optional[int] = None
    num_channels: int = 3
    image_size: int = 1540
    max_image_size: int = 1540
    patch_size: int = 14
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-5

    # Multimodal projector / adapter fields
    text_hidden_size: int = 3072
    spatial_merge_size: int = 2
    mm_projector_id: str = "patch_merge"
    add_pre_mm_projector_layer_norm: bool = True
    adapter_bias: bool = False
    projector_gelu_tanh_approximate: bool = True

    # Special token IDs (Tekken v15 defaults)
    image_token_id: int = 10
    image_break_token_id: int = 12
    image_end_token_id: int = 13

    def __post_init__(self) -> None:
        if self.head_dim is None:
            if self.hidden_size % self.num_attention_heads != 0:
                raise ValueError(
                    f"hidden_size ({self.hidden_size}) must be divisible by "
                    f"num_attention_heads ({self.num_attention_heads})"
                )
            self.head_dim = self.hidden_size // self.num_attention_heads
        if self.max_image_size < self.image_size:
            self.max_image_size = self.image_size
        if self.head_dim % 4 != 0:
            raise ValueError(
                f"Pixtral 2D RoPE requires head_dim divisible by 4, got {self.head_dim}"
            )

    @property
    def max_patches_per_side(self) -> int:
        return max(self.image_size, self.max_image_size) // self.patch_size

    @classmethod
    def from_dict(
        cls,
        params: Dict[str, Any],
        *,
        text_hidden_size: Optional[int] = None,
        rms_norm_eps: Optional[float] = None,
    ) -> "VisionConfig":
        """Parse from raw `params.json` (`vision_encoder` dict or full `params.json`)
        or HuggingFace `config.json` (`vision_config` dict or full `config.json`).
        """
        raw = dict(params)
        top_level = raw
        if "vision_encoder" in raw and isinstance(raw["vision_encoder"], dict):
            raw = dict(raw["vision_encoder"])
        elif "vision_config" in raw and isinstance(raw["vision_config"], dict):
            raw = dict(raw["vision_config"])

        # Resolve text_hidden_size from explicit arg, text_config, or top-level dim/hidden_size
        if text_hidden_size is None:
            tc = top_level.get("text_config")
            if isinstance(tc, dict) and tc.get("hidden_size") is not None:
                text_hidden_size = int(tc["hidden_size"])
            elif top_level is not raw and top_level.get("dim") is not None:
                text_hidden_size = int(top_level["dim"])
            elif top_level is not raw and top_level.get("hidden_size") is not None:
                text_hidden_size = int(top_level["hidden_size"])
            elif raw.get("text_hidden_size") is not None:
                text_hidden_size = int(raw["text_hidden_size"])
            else:
                text_hidden_size = 3072

        if rms_norm_eps is None:
            if raw.get("rms_norm_eps") is not None:
                rms_norm_eps = float(raw["rms_norm_eps"])
            elif raw.get("norm_eps") is not None:
                rms_norm_eps = float(raw["norm_eps"])
            elif top_level.get("norm_eps") is not None:
                rms_norm_eps = float(top_level["norm_eps"])
            elif top_level.get("rms_norm_eps") is not None:
                rms_norm_eps = float(top_level["rms_norm_eps"])
            else:
                rms_norm_eps = 1e-5

        # Inherit top-level HF multimodal fields if present outside vision_config
        merged: Dict[str, Any] = dict(raw)
        for key in (
            "spatial_merge_size",
            "add_pre_mm_projector_layer_norm",
            "adapter_bias",
            "projector_gelu_tanh_approximate",
            "image_token_id",
            "image_break_token_id",
            "image_end_token_id",
            "mm_projector_id",
        ):
            if key not in merged and key in top_level and top_level[key] is not None:
                merged[key] = top_level[key]
        if "image_token_id" not in merged and "image_token_index" in top_level:
            merged["image_token_id"] = int(top_level["image_token_index"])
        if "image_size" in merged and "max_image_size" not in merged:
            merged["max_image_size"] = merged["image_size"]
        elif "max_image_size" in merged and "image_size" not in merged:
            merged["image_size"] = merged["max_image_size"]

        merged["text_hidden_size"] = int(text_hidden_size)
        merged["rms_norm_eps"] = float(rms_norm_eps)

        valid_keys = set(inspect.signature(cls).parameters.keys())
        filtered = {k: v for k, v in merged.items() if k in valid_keys}
        return cls(**filtered)


@partial(mx.compile, shapeless=True)
def _swiglu(x_gate: mx.array, x_up: mx.array) -> mx.array:
    return nn.silu(x_gate) * x_up


def _apply_interleaved_2d_rope(
    q: mx.array,
    k: mx.array,
    cos: mx.array,
    sin: mx.array,
) -> Tuple[mx.array, mx.array]:
    """Apply Mistral's native complex-interleaved 2D RoPE in FP32.

    Matches `vllm/model_executor/models/pixtral.py:apply_rotary_emb`:
    treats consecutive pairs `(x[..., 2j], x[..., 2j+1])` as complex numbers
    `(re, im)` and multiplies by `cos + i * sin` in FP32 before casting back.

    Args:
        q, k: `[B, H, L, D]`
        cos, sin: `[L, D // 2]` float32
    """
    orig_dtype = q.dtype
    B, H, L, D = q.shape
    half = D // 2
    cos_b = cos[None, None, :, :]  # [1, 1, L, D//2]
    sin_b = sin[None, None, :, :]

    q_pairs = q.astype(mx.float32).reshape(B, H, L, half, 2)
    q_re = q_pairs[..., 0]
    q_im = q_pairs[..., 1]
    q_out_re = q_re * cos_b - q_im * sin_b
    q_out_im = q_re * sin_b + q_im * cos_b
    q_rot = mx.stack([q_out_re, q_out_im], axis=-1).reshape(B, H, L, D).astype(orig_dtype)

    k_pairs = k.astype(mx.float32).reshape(B, H, L, half, 2)
    k_re = k_pairs[..., 0]
    k_im = k_pairs[..., 1]
    k_out_re = k_re * cos_b - k_im * sin_b
    k_out_im = k_re * sin_b + k_im * cos_b
    k_rot = mx.stack([k_out_re, k_out_im], axis=-1).reshape(B, H, L, D).astype(orig_dtype)

    return q_rot, k_rot


class PixtralRotaryEmbedding2D:
    """Exact Mistral Pixtral 2D RoPE frequency generator.

    Matches `vllm/model_executor/models/pixtral.py:precompute_freqs_cis_2d`:
    - `freqs = 1.0 / (theta ** (arange(0, head_dim, 2, float32) / head_dim))` (length `head_dim // 2`)
    - Row frequencies use even indices `freqs[0::2]` (length `head_dim // 4`)
    - Col frequencies use odd indices `freqs[1::2]` (length `head_dim // 4`)
    - Per patch `(h, w)`: `angles = concat([h * freqs_h, w * freqs_w])` (length `head_dim // 2`)
    """

    def __init__(
        self,
        head_dim: int,
        max_patches_per_side: int,
        theta: float = 10000.0,
    ) -> None:
        self.head_dim = int(head_dim)
        self.theta = float(theta)
        self._max_side = 0
        self._cos_table: Optional[mx.array] = None
        self._sin_table: Optional[mx.array] = None
        self._ensure_table(max(1, int(max_patches_per_side)))

    def _ensure_table(self, max_side: int) -> None:
        if max_side <= self._max_side and self._cos_table is not None:
            return
        freqs = 1.0 / (
            self.theta ** (mx.arange(0, self.head_dim, 2, dtype=mx.float32) / self.head_dim)
        )
        h_idx = mx.arange(max_side, dtype=mx.float32)
        w_idx = mx.arange(max_side, dtype=mx.float32)
        freqs_h = mx.outer(h_idx, freqs[0::2])  # [max_side, D//4]
        freqs_w = mx.outer(w_idx, freqs[1::2])  # [max_side, D//4]
        # Grid [max_side, max_side, D//2]
        angles = mx.concatenate(
            [
                mx.broadcast_to(
                    freqs_h[:, None, :], (max_side, max_side, self.head_dim // 4)
                ),
                mx.broadcast_to(
                    freqs_w[None, :, :], (max_side, max_side, self.head_dim // 4)
                ),
            ],
            axis=-1,
        )
        self._cos_table = mx.cos(angles)
        self._sin_table = mx.sin(angles)
        self._max_side = max_side

    def get_cos_sin(
        self, grid_sizes: Sequence[Tuple[int, int]]
    ) -> Tuple[mx.array, mx.array]:
        """Return `(cos, sin)` of shape `[total_patches, head_dim // 2]` (float32)."""
        max_needed = max((max(h, w) for h, w in grid_sizes), default=1)
        if max_needed > self._max_side:
            self._ensure_table(max_needed)
        assert self._cos_table is not None and self._sin_table is not None

        if len(grid_sizes) == 1:
            h, w = grid_sizes[0]
            cos = self._cos_table[:h, :w, :].reshape(h * w, -1)
            sin = self._sin_table[:h, :w, :].reshape(h * w, -1)
            return cos, sin

        cos_parts: List[mx.array] = []
        sin_parts: List[mx.array] = []
        for h, w in grid_sizes:
            cos_parts.append(self._cos_table[:h, :w, :].reshape(h * w, -1))
            sin_parts.append(self._sin_table[:h, :w, :].reshape(h * w, -1))
        return mx.concatenate(cos_parts, axis=0), mx.concatenate(sin_parts, axis=0)


def build_block_diagonal_mask(
    patch_counts: Sequence[int],
) -> Optional[mx.array]:
    """Build boolean block-diagonal attention mask `[1, 1, L, L]` across images.

    Returns `None` for single-image inputs so MLX Flash SDPA executes with zero
    mask allocation (saves ~293 MB at 1540x1540!).
    """
    if len(patch_counts) <= 1:
        return None
    total = int(sum(patch_counts))
    # Assign each patch its image index [0..N_img-1]; mask[i, j] = (img_id[i] == img_id[j]).
    img_ids_list: List[int] = []
    for idx, count in enumerate(patch_counts):
        img_ids_list.extend([idx] * int(count))
    img_ids = mx.array(img_ids_list, dtype=mx.int32)
    mask = img_ids[:, None] == img_ids[None, :]  # [total, total] bool
    return mask.reshape(1, 1, total, total)


class PixtralAttention(nn.Module):
    """Bidirectional multi-head self-attention with native Mistral interleaved 2D RoPE."""

    def __init__(self, config: VisionConfig) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        assert config.head_dim is not None
        self.head_dim = config.head_dim
        self.scale = self.head_dim**-0.5

        proj_dim = self.num_heads * self.head_dim
        self.wq = nn.Linear(self.hidden_size, proj_dim, bias=False)
        self.wk = nn.Linear(self.hidden_size, proj_dim, bias=False)
        self.wv = nn.Linear(self.hidden_size, proj_dim, bias=False)
        self.wo = nn.Linear(proj_dim, self.hidden_size, bias=False)

    def __call__(
        self,
        x: mx.array,
        cos: mx.array,
        sin: mx.array,
        mask: Optional[mx.array] = None,
    ) -> mx.array:
        B, L, _ = x.shape
        q = self.wq(x).reshape(B, L, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.wk(x).reshape(B, L, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.wv(x).reshape(B, L, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)

        q, k = _apply_interleaved_2d_rope(q, k, cos, sin)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        out = out.transpose(0, 2, 1, 3).reshape(B, L, self.num_heads * self.head_dim)
        return self.wo(out)


class PixtralFeedForward(nn.Module):
    """SwiGLU FFN (`w2(silu(w1(x)) * w3(x))`, no bias)."""

    def __init__(self, config: VisionConfig) -> None:
        super().__init__()
        self.w1 = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.w2 = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        self.w3 = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.w2(_swiglu(self.w1(x), self.w3(x)))


class PixtralTransformerBlock(nn.Module):
    """Pre-norm Pixtral ViT transformer block."""

    def __init__(self, config: VisionConfig) -> None:
        super().__init__()
        self.attention_norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.attention = PixtralAttention(config)
        self.ffn_norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.feed_forward = PixtralFeedForward(config)

    def __call__(
        self,
        x: mx.array,
        cos: mx.array,
        sin: mx.array,
        mask: Optional[mx.array] = None,
    ) -> mx.array:
        x = x + self.attention(self.attention_norm(x), cos, sin, mask=mask)
        x = x + self.feed_forward(self.ffn_norm(x))
        return x


class PixtralTransformer(nn.Module):
    """Container holding `layers` to match `vision_encoder.transformer.layers.{i}.*`."""

    def __init__(self, config: VisionConfig) -> None:
        super().__init__()
        self.layers = [
            PixtralTransformerBlock(config) for _ in range(config.num_hidden_layers)
        ]


def _normalize_images_to_nhwc_list(
    pixel_values: Union[mx.array, Sequence[mx.array]],
    image_sizes: Optional[Union[mx.array, Sequence[Tuple[int, int]]]],
    num_channels: int,
    data_format: str = "auto",
) -> Tuple[List[mx.array], List[Tuple[int, int]], bool]:
    """Normalize NCHW/NHWC batched or variable-size list inputs into NHWC per-image tensors.

    Returns `(nhwc_images, resolved_image_sizes, is_uniform_batch)` where each
    `nhwc_images[i]` has shape `(1, H_buf, W_buf, C)` and `resolved_image_sizes[i]`
    is `(H_i, W_i)`.
    """

    def _to_nhwc_4d(arr: mx.array) -> mx.array:
        if arr.ndim == 3:
            if data_format == "nhwc" or (
                data_format == "auto"
                and arr.shape[-1] == num_channels
                and arr.shape[0] != num_channels
            ):
                return arr[None, ...]
            return arr.transpose(1, 2, 0)[None, ...]
        if arr.ndim == 4:
            if data_format == "nhwc" or (
                data_format == "auto"
                and arr.shape[-1] == num_channels
                and arr.shape[1] != num_channels
            ):
                return arr
            return arr.transpose(0, 2, 3, 1)
        raise ValueError(
            f"Expected 3D or 4D pixel_values tensor, got shape {tuple(arr.shape)}"
        )

    parsed_sizes: Optional[List[Tuple[int, int]]] = None
    if image_sizes is not None:
        if isinstance(image_sizes, mx.array):
            raw_list = image_sizes.tolist()
            if isinstance(raw_list, list) and raw_list and not isinstance(raw_list[0], list):
                raw_list = [raw_list]
            parsed_sizes = [(int(sz[0]), int(sz[1])) for sz in raw_list]
        else:
            parsed_sizes = []
            for sz in image_sizes:
                if hasattr(sz, "tolist"):
                    sz = sz.tolist()
                parsed_sizes.append((int(sz[0]), int(sz[1])))

    if isinstance(pixel_values, mx.array):
        batch_nhwc = _to_nhwc_4d(pixel_values)
        n_imgs = batch_nhwc.shape[0]
        if parsed_sizes is None:
            parsed_sizes = [(int(batch_nhwc.shape[1]), int(batch_nhwc.shape[2]))] * n_imgs
        elif len(parsed_sizes) != n_imgs:
            raise ValueError(
                f"image_sizes length ({len(parsed_sizes)}) != batch size ({n_imgs})"
            )
        return [batch_nhwc], parsed_sizes, True

    imgs: List[mx.array] = []
    inferred_sizes: List[Tuple[int, int]] = []
    for item in pixel_values:
        arr = item if isinstance(item, mx.array) else mx.array(item)
        nhwc = _to_nhwc_4d(arr)
        for b in range(nhwc.shape[0]):
            one = nhwc[b : b + 1]
            imgs.append(one)
            inferred_sizes.append((int(one.shape[1]), int(one.shape[2])))

    if not imgs:
        raise ValueError("pixel_values sequence is empty")

    if parsed_sizes is None:
        parsed_sizes = inferred_sizes
    elif len(parsed_sizes) != len(imgs):
        raise ValueError(
            f"image_sizes length ({len(parsed_sizes)}) != number of images ({len(imgs)})"
        )
    return imgs, parsed_sizes, False


class PixtralVisionModel(nn.Module):
    """Pixtral ViT encoder matching Mistral's native `vision_encoder.*` weight layout."""

    def __init__(self, config: VisionConfig) -> None:
        super().__init__()
        self.config = config
        self.patch_size = config.patch_size
        self.num_channels = config.num_channels

        self.patch_conv = nn.Conv2d(
            in_channels=config.num_channels,
            out_channels=config.hidden_size,
            kernel_size=config.patch_size,
            stride=config.patch_size,
            bias=False,
        )
        self.ln_pre = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.transformer = PixtralTransformer(config)
        assert config.head_dim is not None
        self.rope_2d = PixtralRotaryEmbedding2D(
            head_dim=config.head_dim,
            max_patches_per_side=config.max_patches_per_side,
            theta=config.rope_theta,
        )

    def __call__(
        self,
        pixel_values: Union[mx.array, Sequence[mx.array]],
        image_sizes: Optional[Union[mx.array, Sequence[Tuple[int, int]]]] = None,
        *,
        data_format: str = "auto",
    ) -> Tuple[mx.array, List[Tuple[int, int]]]:
        """Encode one or more images into concatenated patch features.

        Returns:
            `features`: `[total_patches, vision_hidden_size]`
            `grid_sizes`: list of `(h_patches, w_patches)` per image
        """
        nhwc_list, resolved_sizes, is_uniform_batch = _normalize_images_to_nhwc_list(
            pixel_values, image_sizes, self.num_channels, data_format=data_format
        )
        target_dtype = self.patch_conv.weight.dtype
        ps = self.patch_size

        patch_grids: List[mx.array] = []
        grid_sizes: List[Tuple[int, int]] = []

        if is_uniform_batch:
            batch_x = nhwc_list[0]
            if batch_x.dtype != target_dtype:
                batch_x = batch_x.astype(target_dtype)
            conv_out = self.patch_conv(batch_x)  # [B, H_p_max, W_p_max, D]
            for i, (h_px, w_px) in enumerate(resolved_sizes):
                hp, wp = h_px // ps, w_px // ps
                if hp <= 0 or wp <= 0:
                    raise ValueError(
                        f"Image {i} size ({h_px}, {w_px}) smaller than patch_size={ps}"
                    )
                grid_sizes.append((hp, wp))
                patch_grids.append(conv_out[i, :hp, :wp, :])
        else:
            for i, (img_x, (h_px, w_px)) in enumerate(zip(nhwc_list, resolved_sizes)):
                if img_x.dtype != target_dtype:
                    img_x = img_x.astype(target_dtype)
                conv_out = self.patch_conv(img_x)[0]  # [H_p_buf, W_p_buf, D]
                hp, wp = h_px // ps, w_px // ps
                if hp <= 0 or wp <= 0:
                    raise ValueError(
                        f"Image {i} size ({h_px}, {w_px}) smaller than patch_size={ps}"
                    )
                grid_sizes.append((hp, wp))
                patch_grids.append(conv_out[:hp, :wp, :])

        flat_patches = [g.reshape(-1, g.shape[-1]) for g in patch_grids]
        x = (
            flat_patches[0][None, :, :]
            if len(flat_patches) == 1
            else mx.concatenate(flat_patches, axis=0)[None, :, :]
        )  # [1, total_patches, D]

        x = self.ln_pre(x)
        cos, sin = self.rope_2d.get_cos_sin(grid_sizes)
        mask = build_block_diagonal_mask([hp * wp for hp, wp in grid_sizes])

        for layer in self.transformer.layers:
            x = layer(x, cos, sin, mask=mask)

        return x.squeeze(0), grid_sizes


class MistralLarge5PatchMerger(nn.Module):
    """Vectorized 2x2 spatial patch merger matching PyTorch `F.unfold` channel-major order.

    For each image grid `(h_p, w_p, D)` with merge factor `m = spatial_merge_size` (2):
    unfolds non-overlapping `(m, m)` blocks in exact channel-major order `[D, m, m]`
    (matching `vllm/model_executor/models/pixtral.py:1496-1522`) -> linear `D*m*m -> D`.
    """

    def __init__(self, config: VisionConfig) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.spatial_merge_size = int(config.spatial_merge_size)
        self.patch_size = int(config.patch_size)
        self.merging_layer = nn.Linear(
            self.hidden_size * (self.spatial_merge_size**2),
            self.hidden_size,
            bias=False,
        )

    def __call__(
        self,
        image_features: mx.array,
        grid_sizes: Sequence[Tuple[int, int]],
    ) -> mx.array:
        if image_features.ndim == 3 and image_features.shape[0] == 1:
            image_features = image_features.squeeze(0)
        m = self.spatial_merge_size
        d = image_features.shape[-1]

        chunks: List[mx.array] = []
        offset = 0
        for hp, wp in grid_sizes:
            if hp % m != 0 or wp % m != 0:
                raise ValueError(
                    f"Patch grid ({hp}, {wp}) is not divisible by spatial_merge_size={m}"
                )
            n_toks = hp * wp
            tokens = image_features[offset : offset + n_toks]
            offset += n_toks
            hm, wm = hp // m, wp // m
            # Channel-major unfold: (hm, m, wm, m, d) -> (hm, wm, d, m, m) -> (hm*wm, d*m*m)
            unfolded = (
                tokens.reshape(hm, m, wm, m, d)
                .transpose(0, 2, 4, 1, 3)
                .reshape(hm * wm, d * m * m)
            )
            chunks.append(unfolded)

        merged = chunks[0] if len(chunks) == 1 else mx.concatenate(chunks, axis=0)
        return self.merging_layer(merged)


class VisionLanguageAdapter(nn.Module):
    """2-layer MLP adapter projecting merged vision patches into text hidden space."""

    def __init__(self, config: VisionConfig) -> None:
        super().__init__()
        vis_dim = config.hidden_size
        text_dim = config.text_hidden_size
        bias = bool(config.adapter_bias)
        self.w_in = nn.Linear(vis_dim, text_dim, bias=bias)
        self.w_out = nn.Linear(text_dim, text_dim, bias=bias)
        self.use_tanh_gelu = bool(config.projector_gelu_tanh_approximate)

    def __call__(self, x: mx.array) -> mx.array:
        h = self.w_in(x)
        h = nn.gelu_approx(h) if self.use_tanh_gelu else nn.gelu(h)
        return self.w_out(h)


class MistralLarge5VisionTower(nn.Module):
    """Complete Mistral Large 5 multimodal vision stack:
    `vision_encoder` -> `pre_mm_projector_norm` -> `patch_merger` -> `vision_language_adapter`.

    Attribute names match the raw Mistral checkpoint top-level hierarchy 1-to-1:
    - `vision_encoder.*`
    - `pre_mm_projector_norm.*`
    - `patch_merger.*`
    - `vision_language_adapter.*`
    """

    def __init__(
        self,
        config: VisionConfig,
        *,
        text_hidden_size: Optional[int] = None,
    ) -> None:
        super().__init__()
        if text_hidden_size is not None and int(text_hidden_size) != config.text_hidden_size:
            from dataclasses import replace

            config = replace(config, text_hidden_size=int(text_hidden_size))
        self.config = config
        self.vision_encoder = PixtralVisionModel(config)
        self.add_pre_norm = bool(config.add_pre_mm_projector_layer_norm)
        if self.add_pre_norm:
            self.pre_mm_projector_norm: Optional[nn.RMSNorm] = nn.RMSNorm(
                config.hidden_size, eps=config.rms_norm_eps
            )
        else:
            self.pre_mm_projector_norm = None
        self.patch_merger = MistralLarge5PatchMerger(config)
        self.vision_language_adapter = VisionLanguageAdapter(config)

    def __call__(
        self,
        pixel_values: Union[mx.array, Sequence[mx.array]],
        image_sizes: Optional[Union[mx.array, Sequence[Tuple[int, int]]]] = None,
        *,
        data_format: str = "auto",
    ) -> mx.array:
        """Encode images into projected `[total_merged_patches, text_hidden_size]` embeddings."""
        features, grid_sizes = self.vision_encoder(
            pixel_values, image_sizes=image_sizes, data_format=data_format
        )
        if self.pre_mm_projector_norm is not None:
            features = self.pre_mm_projector_norm(features)
        merged = self.patch_merger(features, grid_sizes)
        return self.vision_language_adapter(merged)


def _unpermute_hf_rope_proj(
    weight: mx.array, num_heads: int, head_dim: int
) -> mx.array:
    """Inverse of HF Pixtral RoPE permutation: rotate_half layout -> Mistral interleaved layout."""
    out_dim, in_dim = weight.shape
    return (
        weight.reshape(num_heads, 2, head_dim // 2, in_dim)
        .transpose(0, 2, 1, 3)
        .reshape(out_dim, in_dim)
    )


def sanitize_vision_weights(
    weights: Dict[str, mx.array],
    config: Optional[VisionConfig] = None,
    *,
    prefix: str = "",
) -> Dict[str, mx.array]:
    """Sanitize raw Mistral native (or HF/PR-#6567 converted) vision checkpoint tensors.

    Handles:
    - Raw Mistral native keys:
      `vision_encoder.*`, `pre_mm_projector_norm.*`, `patch_merger.*`, `vision_language_adapter.*`
    - `mm_embeddings.*` prefixed native keys (`mm_embeddings.vision_encoder.*`, etc.)
    - HF / PR #6567 converted keys:
      `vision_tower.*`, `multi_modal_projector.*` (automatically un-permuting HF `q_proj`/`k_proj`
      back to native Mistral interleaved 2D RoPE layout!)
    - Transposing `patch_conv.weight` from PyTorch NCHW `[D, C, kH, kW]` to MLX NHWC `[D, kH, kW, C]`
    - Dropping FP8/fake-quant metadata (`*.qscale_weight`, `*.qscale_act`,
      `*image_tokens_fake_quantizer*`, `*position_ids*`)
    """
    n_heads = config.num_attention_heads if config is not None else 16
    head_dim = (
        int(config.head_dim)
        if (config is not None and config.head_dim is not None)
        else (config.hidden_size // n_heads if config is not None else 128)
    )
    num_channels = config.num_channels if config is not None else 3

    out: Dict[str, mx.array] = {}
    for raw_name, tensor in weights.items():
        if raw_name.endswith((".qscale_weight", ".qscale_act")):
            continue
        if "image_tokens_fake_quantizer" in raw_name or "position_ids" in raw_name:
            continue

        name = raw_name
        if name.startswith("vision_tower.vision_encoder."):
            name = name.removeprefix("vision_tower.")
        elif name.startswith(
            (
                "vision_tower.pre_mm_projector_norm.",
                "vision_tower.patch_merger.",
                "vision_tower.vision_language_adapter.",
            )
        ):
            name = name.removeprefix("vision_tower.")
        elif name.startswith("mm_embeddings."):
            name = name.removeprefix("mm_embeddings.")

        dst_key: Optional[str] = None
        arr = tensor

        # Top-level non-layer vision tensors (both native and HF/PR-#6567 names)
        if name in ("vision_encoder.patch_conv.weight", "vision_tower.patch_conv.weight"):
            dst_key = "vision_encoder.patch_conv.weight"
            if arr.ndim == 4 and arr.shape[1] == num_channels and arr.shape[-1] != num_channels:
                arr = arr.transpose(0, 2, 3, 1)
        elif name in ("vision_encoder.ln_pre.weight", "vision_tower.ln_pre.weight"):
            dst_key = "vision_encoder.ln_pre.weight"
        elif name in ("pre_mm_projector_norm.weight", "multi_modal_projector.norm.weight"):
            dst_key = "pre_mm_projector_norm.weight"
        elif name in (
            "patch_merger.merging_layer.weight",
            "multi_modal_projector.patch_merger.merging_layer.weight",
        ):
            dst_key = "patch_merger.merging_layer.weight"
        elif name in (
            "vision_language_adapter.w_in.weight",
            "multi_modal_projector.linear_1.weight",
        ):
            dst_key = "vision_language_adapter.w_in.weight"
        elif name in (
            "vision_language_adapter.w_in.bias",
            "multi_modal_projector.linear_1.bias",
        ):
            dst_key = "vision_language_adapter.w_in.bias"
        elif name in (
            "vision_language_adapter.w_out.weight",
            "multi_modal_projector.linear_2.weight",
        ):
            dst_key = "vision_language_adapter.w_out.weight"
        elif name in (
            "vision_language_adapter.w_out.bias",
            "multi_modal_projector.linear_2.bias",
        ):
            dst_key = "vision_language_adapter.w_out.bias"
        else:
            m = _VISION_LAYER_RE.match(name)
            if m is not None:
                layer_idx = int(m.group(1))
                sub = m.group(2)
                if sub in _NATIVE_LAYER_SUBKEYS:
                    dst_key = f"vision_encoder.transformer.layers.{layer_idx}.{sub}"
                elif sub in _HF_TO_NATIVE_LAYER_SUBKEYS:
                    mapped_sub = _HF_TO_NATIVE_LAYER_SUBKEYS[sub]
                    if sub in ("attention.q_proj.weight", "attention.k_proj.weight"):
                        arr = _unpermute_hf_rope_proj(arr, n_heads, head_dim)
                    dst_key = f"vision_encoder.transformer.layers.{layer_idx}.{mapped_sub}"

        if dst_key is not None:
            out[f"{prefix}{dst_key}"] = arr

    return out


def merge_image_embeddings(
    input_ids: mx.array,
    text_embeds: mx.array,
    image_embeds: mx.array,
    image_token_id: int = 10,
    *,
    strict: bool = True,
) -> mx.array:
    """Replace `[IMG]` (`id=image_token_id`) token embeddings with projected vision embeddings.

    Vectorized on-device replacement supporting single-image, multi-image, and
    batched (`B >= 1`) prompts.
    """
    if image_embeds.ndim == 3 and image_embeds.shape[0] == 1:
        image_embeds = image_embeds.squeeze(0)
    if image_embeds.ndim != 2:
        raise ValueError(
            f"Expected 2D image_embeds [N_img, D], got shape {tuple(image_embeds.shape)}"
        )

    n_img = int(image_embeds.shape[0])
    if text_embeds.ndim == 2:
        # Handle unbatched [T, D] gracefully
        flat_ids = input_ids.reshape(-1)
        flat_text = text_embeds
    else:
        flat_ids = input_ids.reshape(-1)
        flat_text = text_embeds.reshape(-1, text_embeds.shape[-1])

    mask = flat_ids == int(image_token_id)
    if strict:
        n_placeholders = int(mx.sum(mask.astype(mx.int32)).item())
        if n_placeholders != n_img:
            raise ValueError(
                f"Image placeholder count ({n_placeholders}, token_id={image_token_id}) "
                f"does not match image_embeds rows ({n_img})"
            )
        if n_placeholders == 0:
            return text_embeds
    elif n_img == 0:
        return text_embeds

    img_cast = image_embeds.astype(text_embeds.dtype)
    img_pos = mx.cumsum(mask.astype(mx.int32)) - 1
    safe_pos = mx.clip(img_pos, 0, max(n_img - 1, 0))
    gathered = img_cast[safe_pos]
    merged_flat = mx.where(mask[:, None], gathered, flat_text)
    return merged_flat.reshape(text_embeds.shape)


_VISION_KEY_PREFIXES = (
    "vision_encoder.",
    "pre_mm_projector_norm.",
    "patch_merger.",
    "vision_language_adapter.",
    "mm_embeddings.vision_encoder.",
    "mm_embeddings.pre_mm_projector_norm.",
    "mm_embeddings.patch_merger.",
    "mm_embeddings.vision_language_adapter.",
    "vision_tower.",
    "multi_modal_projector.",
)


@dataclass
class _FallbackInputEmbeddingsFeatures:
    """Fallback matching `mlx_vlm.models.base.InputEmbeddingsFeatures`."""

    inputs_embeds: mx.array


def _make_input_embeddings_features(inputs_embeds: mx.array) -> Any:
    try:
        from mlx_vlm.models.base import InputEmbeddingsFeatures

        return InputEmbeddingsFeatures(inputs_embeds=inputs_embeds)
    except Exception:  # noqa: BLE001
        return _FallbackInputEmbeddingsFeatures(inputs_embeds=inputs_embeds)


@dataclass
class MistralLarge5VLMConfig:
    """Top-level VLM configuration combining `ModelArgs` (text) + `VisionConfig`."""

    text_config: Any
    vision_config: Optional[VisionConfig] = None
    model_type: str = "mistral_large5"
    image_token_index: int = 10
    spatial_merge_size: int = 2
    eos_token_id: int = 2
    bos_token_id: int = 1
    pad_token_id: int = 11
    vocab_size: int = 262144

    def __post_init__(self) -> None:
        from .config import ModelArgs

        if isinstance(self.text_config, dict):
            self.text_config = ModelArgs.from_dict(self.text_config)
        if isinstance(self.vision_config, dict):
            self.vision_config = VisionConfig.from_dict(
                self.vision_config,
                text_hidden_size=self.text_config.hidden_size,
                rms_norm_eps=self.text_config.rms_norm_eps,
            )
        if self.vision_config is not None:
            self.image_token_index = int(self.vision_config.image_token_id)
            self.spatial_merge_size = int(self.vision_config.spatial_merge_size)
        self.vocab_size = int(self.text_config.vocab_size)
        self.eos_token_id = int(self.text_config.eos_token_id)
        self.bos_token_id = int(self.text_config.bos_token_id)
        self.pad_token_id = int(self.text_config.pad_token_id)

    @classmethod
    def from_dict(cls, params: Dict[str, Any]) -> "MistralLarge5VLMConfig":
        from .config import ModelArgs, normalize_params_dict

        norm = (
            normalize_params_dict(params)
            if (
                "dim" in params
                or isinstance(params.get("text_config"), dict)
                or params.get("model_type") in ("nemochonk", "nemochonk_text")
                or "vision_encoder" in params
            )
            else dict(params)
        )
        text_args = ModelArgs.from_dict(norm)
        vis_raw = norm.get("vision_config") or params.get("vision_encoder") or params.get("vision_config")
        vis_cfg = (
            VisionConfig.from_dict(
                vis_raw,
                text_hidden_size=text_args.hidden_size,
                rms_norm_eps=text_args.rms_norm_eps,
            )
            if isinstance(vis_raw, dict)
            else None
        )
        return cls(
            text_config=text_args,
            vision_config=vis_cfg,
            model_type="mistral_large5",
            image_token_index=int(
                vis_cfg.image_token_id
                if vis_cfg is not None
                else norm.get("image_token_index", 10)
            ),
            spatial_merge_size=int(vis_cfg.spatial_merge_size if vis_cfg is not None else 2),
        )


ModelConfig = MistralLarge5VLMConfig


class MistralLarge5VLMModel(nn.Module):
    """Top-level multimodal Mistral Large 5 VLM model for `VLMBatchedEngine` / `VLMModelAdapter`.

    Wraps our fused-Metal-kernel `Model` (preserving all `T=1..6` decode/MTP kernels and
    100% lossless Lightning MTP) alongside `MistralLarge5VisionTower` (Pixtral ViT +
    channel-major 2x2 `PatchMerger` + tanh-GELU `VisionLanguageAdapter`).
    """

    def __init__(
        self,
        config: Union[MistralLarge5VLMConfig, Dict[str, Any], Any],
    ) -> None:
        super().__init__()
        from .config import ModelArgs
        from .model import Model as LanguageModel

        if isinstance(config, MistralLarge5VLMConfig):
            vlm_cfg = config
        elif isinstance(config, ModelArgs):
            vis_cfg = (
                VisionConfig.from_dict(
                    config.vision_config,
                    text_hidden_size=config.hidden_size,
                    rms_norm_eps=config.rms_norm_eps,
                )
                if isinstance(config.vision_config, dict)
                else None
            )
            vlm_cfg = MistralLarge5VLMConfig(
                text_config=config,
                vision_config=vis_cfg,
                image_token_index=config.image_token_index,
            )
        elif isinstance(config, dict):
            vlm_cfg = MistralLarge5VLMConfig.from_dict(config)
        else:
            raise TypeError(
                f"Unsupported config type for MistralLarge5VLMModel: {type(config).__name__}"
            )

        self.config = vlm_cfg
        self.model_type = vlm_cfg.model_type
        self.language_model = LanguageModel(vlm_cfg.text_config)
        if vlm_cfg.vision_config is not None:
            self.vision_tower: Optional[MistralLarge5VisionTower] = (
                MistralLarge5VisionTower(
                    vlm_cfg.vision_config,
                    text_hidden_size=vlm_cfg.text_config.hidden_size,
                )
            )
        else:
            self.vision_tower = None

    @property
    def layers(self) -> List[Any]:
        return self.language_model.layers

    def make_cache(self) -> List[Any]:
        return self.language_model.make_cache()

    def encode_images(
        self,
        pixel_values: Union[mx.array, Sequence[mx.array]],
        image_sizes: Optional[Union[mx.array, Sequence[Tuple[int, int]]]] = None,
        **kwargs: Any,
    ) -> mx.array:
        """Encode images through Pixtral ViT + PatchMerger + VisionLanguageAdapter.

        Compatible with `VLMBatchedEngine` (`image_sizes` from `Mistral3Processor`)
        and `VisionFeatureSSDCache`.
        """
        if self.vision_tower is None:
            raise RuntimeError(
                "MistralLarge5VLMModel has no vision_tower configured (text-only config)"
            )
        data_format = kwargs.get("data_format", "auto")
        return self.vision_tower(
            pixel_values, image_sizes=image_sizes, data_format=data_format
        )

    # Alias for VLMBatchedEngine Strategy 1 (`hasattr(model, "encode_image")`)
    encode_image = encode_images

    def get_input_embeddings(
        self,
        input_ids: Optional[mx.array] = None,
        pixel_values: Optional[Union[mx.array, Sequence[mx.array]]] = None,
        **kwargs: Any,
    ) -> Any:
        """Compute merged text + vision embeddings for `VLMModelAdapter`."""
        if input_ids is None:
            raise ValueError("input_ids is required for get_input_embeddings")
        inputs_embeds = self.language_model.model.embed_tokens(input_ids)

        cached = kwargs.get("cached_image_features")
        if cached is not None:
            image_features = cached
        elif pixel_values is not None and self.vision_tower is not None:
            image_features = self.encode_images(
                pixel_values,
                image_sizes=kwargs.get("image_sizes"),
                data_format=kwargs.get("data_format", "auto"),
            )
        else:
            return _make_input_embeddings_features(inputs_embeds)

        merged = merge_image_embeddings(
            input_ids,
            inputs_embeds,
            image_features,
            image_token_id=self.config.image_token_index,
        )
        return _make_input_embeddings_features(merged)

    def __call__(
        self,
        input_ids: Optional[mx.array] = None,
        pixel_values: Optional[Union[mx.array, Sequence[mx.array]]] = None,
        mask: Optional[Any] = None,
        cache: Optional[List[Any]] = None,
        **kwargs: Any,
    ) -> Any:
        del mask  # MistralLarge5Model builds causal/SSM masks internally per layer type.
        inputs_embeds = kwargs.pop("inputs_embeds", None)
        if inputs_embeds is None:
            emb = self.get_input_embeddings(input_ids, pixel_values, **kwargs)
            inputs_embeds = emb.inputs_embeds

        lm_kwargs: Dict[str, Any] = {}
        for k in ("return_hidden", "skip_logits", "n_confirmed"):
            if k in kwargs:
                lm_kwargs[k] = kwargs[k]
        return self.language_model(
            inputs=None,
            inputs_embeds=inputs_embeds,
            cache=cache,
            **lm_kwargs,
        )

    def sanitize(self, weights: Dict[str, mx.array]) -> Dict[str, mx.array]:
        """Sanitize raw Mistral or pre-mapped MLX VLM weights into `MistralLarge5VLMModel` layout.

        Routes vision keys -> `vision_tower.*` and text/MTP keys -> `language_model.*`,
        automatically preserving `language_model.mtp.*` when MTP is attached.
        """
        vis_raw: Dict[str, mx.array] = {}
        lm_raw: Dict[str, mx.array] = {}

        for key, tensor in weights.items():
            if key.startswith(_VISION_KEY_PREFIXES):
                vis_raw[key] = tensor
            elif key.startswith("language_model."):
                lm_raw[key.removeprefix("language_model.")] = tensor
            else:
                lm_raw[key] = tensor

        out: Dict[str, mx.array] = {}
        if self.vision_tower is not None and vis_raw:
            out.update(
                sanitize_vision_weights(
                    vis_raw,
                    config=self.config.vision_config,
                    prefix="vision_tower.",
                )
            )
        if lm_raw:
            lm_sanitized = self.language_model.sanitize(lm_raw)
            for k, v in lm_sanitized.items():
                out[f"language_model.{k}"] = v
        return out


__all__ = [
    "PIXTRAL_IMAGE_MEAN",
    "PIXTRAL_IMAGE_STD",
    "VisionConfig",
    "MistralLarge5VLMConfig",
    "ModelConfig",
    "PixtralRotaryEmbedding2D",
    "PixtralAttention",
    "PixtralFeedForward",
    "PixtralTransformerBlock",
    "PixtralTransformer",
    "PixtralVisionModel",
    "MistralLarge5PatchMerger",
    "VisionLanguageAdapter",
    "MistralLarge5VisionTower",
    "MistralLarge5VLMModel",
    "build_block_diagonal_mask",
    "sanitize_vision_weights",
    "merge_image_embeddings",
]
