# SPDX-License-Identifier: Apache-2.0
"""Unit & independent NumPy parity tests for Mistral Large 5 Pixtral Vision Tower."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Dict, List, Tuple

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten

from omlx.patches.mistral_large5.config import (
    has_mistral_large5_vision,
    normalize_params_dict,
)
from omlx.patches.mistral_large5.vision import (
    MistralLarge5PatchMerger,
    MistralLarge5VLMConfig,
    MistralLarge5VLMModel,
    MistralLarge5VisionTower,
    VisionConfig,
    merge_image_embeddings,
    sanitize_vision_weights,
)

REAL_95B_DIR = Path(
    os.environ.get(
        "OMLX_NEMOCHONK_DIR",
        str(Path.home() / ".omlx/models/mistralai/NemoChonk-Nano-95B-A7B-Preview"),
    )
)


# ---------------------------------------------------------------------------
# Pure-NumPy Reference Oracle for Mistral Pixtral ViT + PatchMerger + Adapter
# ---------------------------------------------------------------------------


def _np_rms_norm(x: np.ndarray, weight: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    x32 = x.astype(np.float32)
    rms = np.sqrt(np.mean(x32 * x32, axis=-1, keepdims=True) + eps)
    return (x32 / rms) * weight.astype(np.float32)


def _np_silu(x: np.ndarray) -> np.ndarray:
    x32 = x.astype(np.float32)
    return x32 / (1.0 + np.exp(-x32))


def _np_gelu_tanh(x: np.ndarray) -> np.ndarray:
    x32 = x.astype(np.float32)
    return 0.5 * x32 * (
        1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x32 + 0.044715 * (x32**3)))
    )


def _np_softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


def _np_pixtral_vision_oracle(
    cfg: VisionConfig,
    np_weights: Dict[str, np.ndarray],
    images_nchw: List[np.ndarray],
) -> np.ndarray:
    """Independent pure-NumPy FP32 reference matching Mistral's `pixtral.py`."""
    ps = cfg.patch_size
    D = cfg.hidden_size
    H = cfg.num_attention_heads
    Dh = cfg.head_dim
    assert Dh is not None
    m = cfg.spatial_merge_size

    # 1. Non-overlapping stride-ps Conv2d (NCHW weight [D, C, ps, ps])
    w_conv = np_weights["vision_encoder.patch_conv.weight"].astype(np.float32)
    w_conv_flat = w_conv.reshape(D, -1)  # [D, C*ps*ps]

    patch_chunks: List[np.ndarray] = []
    grid_sizes: List[Tuple[int, int]] = []
    for img in images_nchw:
        C, H_px, W_px = img.shape
        hp, wp = H_px // ps, W_px // ps
        grid_sizes.append((hp, wp))
        # Crop to exact multiple of ps and extract (hp, wp, C, ps, ps)
        cropped = img[:, : hp * ps, : wp * ps].astype(np.float32)
        patches = (
            cropped.reshape(C, hp, ps, wp, ps)
            .transpose(1, 3, 0, 2, 4)
            .reshape(hp * wp, C * ps * ps)
        )
        patch_chunks.append(patches @ w_conv_flat.T)  # [hp*wp, D]

    x = np.concatenate(patch_chunks, axis=0)  # [L, D]
    L = x.shape[0]

    # 2. Pre-norm
    x = _np_rms_norm(x, np_weights["vision_encoder.ln_pre.weight"], cfg.rms_norm_eps)

    # 3. Exact Mistral 2D RoPE frequencies (interleaved complex pairs)
    freqs = 1.0 / (cfg.rope_theta ** (np.arange(0, Dh, 2, dtype=np.float32) / Dh))
    freqs_h_base = freqs[0::2]  # [Dh // 4]
    freqs_w_base = freqs[1::2]  # [Dh // 4]
    angle_chunks: List[np.ndarray] = []
    for hp, wp in grid_sizes:
        rows = np.arange(hp, dtype=np.float32)
        cols = np.arange(wp, dtype=np.float32)
        fh = np.outer(rows, freqs_h_base)  # [hp, Dh//4]
        fw = np.outer(cols, freqs_w_base)  # [wp, Dh//4]
        grid_ang = np.concatenate(
            [
                np.broadcast_to(fh[:, None, :], (hp, wp, Dh // 4)),
                np.broadcast_to(fw[None, :, :], (hp, wp, Dh // 4)),
            ],
            axis=-1,
        ).reshape(hp * wp, Dh // 2)
        angle_chunks.append(grid_ang)
    angles = np.concatenate(angle_chunks, axis=0)  # [L, Dh//2]
    cis = np.cos(angles) + 1j * np.sin(angles)  # complex64/128 [L, Dh//2]

    # 4. Block-diagonal attention mask across images
    img_ids = np.concatenate(
        [np.full(hp * wp, i, dtype=np.int32) for i, (hp, wp) in enumerate(grid_sizes)]
    )
    valid_mask = img_ids[:, None] == img_ids[None, :]  # [L, L] bool

    # 5. Transformer layers
    scale = Dh**-0.5
    for i in range(cfg.num_hidden_layers):
        p = f"vision_encoder.transformer.layers.{i}"
        xn = _np_rms_norm(x, np_weights[f"{p}.attention_norm.weight"], cfg.rms_norm_eps)
        q = (xn @ np_weights[f"{p}.attention.wq.weight"].astype(np.float32).T).reshape(L, H, Dh)
        k = (xn @ np_weights[f"{p}.attention.wk.weight"].astype(np.float32).T).reshape(L, H, Dh)
        v = (xn @ np_weights[f"{p}.attention.wv.weight"].astype(np.float32).T).reshape(L, H, Dh)

        # Complex interleaved RoPE
        q_c = q[..., 0::2] + 1j * q[..., 1::2]
        k_c = k[..., 0::2] + 1j * k[..., 1::2]
        q_rot_c = q_c * cis[:, None, :]
        k_rot_c = k_c * cis[:, None, :]
        q_rot = np.stack([q_rot_c.real, q_rot_c.imag], axis=-1).reshape(L, H, Dh)
        k_rot = np.stack([k_rot_c.real, k_rot_c.imag], axis=-1).reshape(L, H, Dh)

        # [H, L, Dh]
        qh = q_rot.transpose(1, 0, 2)
        kh = k_rot.transpose(1, 0, 2)
        vh = v.transpose(1, 0, 2)
        scores = np.matmul(qh, kh.transpose(0, 2, 1)) * scale
        scores = np.where(valid_mask[None, :, :], scores, -np.inf)
        probs = _np_softmax(scores, axis=-1)
        attn_out = np.matmul(probs, vh).transpose(1, 0, 2).reshape(L, D)
        x = x + attn_out @ np_weights[f"{p}.attention.wo.weight"].astype(np.float32).T

        # SwiGLU FFN
        fn = _np_rms_norm(x, np_weights[f"{p}.ffn_norm.weight"], cfg.rms_norm_eps)
        w1 = fn @ np_weights[f"{p}.feed_forward.w1.weight"].astype(np.float32).T
        w3 = fn @ np_weights[f"{p}.feed_forward.w3.weight"].astype(np.float32).T
        ffn_out = (_np_silu(w1) * w3) @ np_weights[f"{p}.feed_forward.w2.weight"].astype(np.float32).T
        x = x + ffn_out

    # 6. pre_mm_projector_norm
    if cfg.add_pre_mm_projector_layer_norm:
        x = _np_rms_norm(x, np_weights["pre_mm_projector_norm.weight"], cfg.rms_norm_eps)

    # 7. Exact PyTorch F.unfold channel-major 2x2 PatchMerger
    # For each image: NCHW (D, hp, wp) -> non-overlapping (m, m) blocks -> [hm*wm, D*m*m]
    merged_chunks: List[np.ndarray] = []
    off = 0
    for hp, wp in grid_sizes:
        toks = x[off : off + hp * wp]
        off += hp * wp
        hm, wm = hp // m, wp // m
        # Build explicitly via NCHW loops to independently verify vectorized transpose!
        nchw = toks.reshape(hp, wp, D).transpose(2, 0, 1)  # [D, hp, wp]
        out_img = np.zeros((hm * wm, D * m * m), dtype=np.float32)
        pos = 0
        for bh in range(hm):
            for bw in range(wm):
                block = nchw[:, bh * m : (bh + 1) * m, bw * m : (bw + 1) * m]  # [D, m, m]
                out_img[pos] = block.reshape(-1)
                pos += 1
        merged_chunks.append(out_img)
    merged = np.concatenate(merged_chunks, axis=0)
    merged = merged @ np_weights["patch_merger.merging_layer.weight"].astype(np.float32).T

    # 8. VisionLanguageAdapter
    h = merged @ np_weights["vision_language_adapter.w_in.weight"].astype(np.float32).T
    h = _np_gelu_tanh(h)
    return h @ np_weights["vision_language_adapter.w_out.weight"].astype(np.float32).T


def _make_mini_vision_weights(
    cfg: VisionConfig, seed: int = 42, dtype: mx.Dtype = mx.float32
) -> Tuple[Dict[str, mx.array], Dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    D = cfg.hidden_size
    I = cfg.intermediate_size
    Dt = cfg.text_hidden_size
    ps = cfg.patch_size
    C = cfg.num_channels
    m = cfg.spatial_merge_size

    def randn(shape, scale=0.08):
        return (rng.standard_normal(shape).astype(np.float32)) * scale

    np_w: Dict[str, np.ndarray] = {
        "vision_encoder.patch_conv.weight": randn((D, C, ps, ps), 0.1),
        "vision_encoder.ln_pre.weight": 1.0 + randn((D,), 0.05),
        "pre_mm_projector_norm.weight": 1.0 + randn((D,), 0.05),
        "patch_merger.merging_layer.weight": randn((D, D * m * m), 0.05),
        "vision_language_adapter.w_in.weight": randn((Dt, D), 0.08),
        "vision_language_adapter.w_out.weight": randn((Dt, Dt), 0.08),
    }
    for i in range(cfg.num_hidden_layers):
        p = f"vision_encoder.transformer.layers.{i}"
        np_w[f"{p}.attention_norm.weight"] = 1.0 + randn((D,), 0.05)
        np_w[f"{p}.attention.wq.weight"] = randn((D, D), 0.08)
        np_w[f"{p}.attention.wk.weight"] = randn((D, D), 0.08)
        np_w[f"{p}.attention.wv.weight"] = randn((D, D), 0.08)
        np_w[f"{p}.attention.wo.weight"] = randn((D, D), 0.08)
        np_w[f"{p}.ffn_norm.weight"] = 1.0 + randn((D,), 0.05)
        np_w[f"{p}.feed_forward.w1.weight"] = randn((I, D), 0.08)
        np_w[f"{p}.feed_forward.w2.weight"] = randn((D, I), 0.08)
        np_w[f"{p}.feed_forward.w3.weight"] = randn((I, D), 0.08)

    mx_w = {k: mx.array(v).astype(dtype) for k, v in np_w.items()}
    return mx_w, np_w


# ---------------------------------------------------------------------------
# 1. Independent NumPy Parity Tests (FP32 CPU + BF16 GPU, Single & Multi-Image)
# ---------------------------------------------------------------------------


def test_pixtral_vision_tower_numpy_oracle_single_and_multi_image():
    """Verify exact FP32 CPU (<1e-4) and BF16 GPU parity vs pure-NumPy Pixtral oracle."""
    cfg = VisionConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_channels=3,
        image_size=112,
        max_image_size=112,
        patch_size=14,
        rope_theta=10000.0,
        rms_norm_eps=1e-5,
        text_hidden_size=96,
        spatial_merge_size=2,
    )
    mx_w_f32, np_w = _make_mini_vision_weights(cfg, seed=123, dtype=mx.float32)
    tower_f32 = MistralLarge5VisionTower(cfg)
    sanitized = sanitize_vision_weights(mx_w_f32, config=cfg)
    tower_f32.load_weights(list(sanitized.items()), strict=True)
    mx.eval(tower_f32.parameters())

    rng = np.random.default_rng(7)
    # Single image: 28x56 -> 2x4 patches -> 1x2 = 2 merged tokens
    img0 = rng.standard_normal((3, 28, 56)).astype(np.float32)
    # Second image with DIFFERENT aspect ratio: 56x28 -> 4x2 patches -> 2x1 = 2 merged tokens
    img1 = rng.standard_normal((3, 56, 28)).astype(np.float32)

    ref_single = _np_pixtral_vision_oracle(cfg, np_w, [img0])
    ref_multi = _np_pixtral_vision_oracle(cfg, np_w, [img0, img1])

    # A. Exact FP32 CPU parity: single image (both NCHW and NHWC)
    with mx.stream(mx.cpu):
        got_single_nchw = tower_f32(mx.array(img0)[None, ...])
        got_single_nhwc = tower_f32(mx.array(img0.transpose(1, 2, 0))[None, ...])
    mx.eval(got_single_nchw, got_single_nhwc)
    assert got_single_nchw.shape == (2, 96)
    err_s = float(np.max(np.abs(np.array(got_single_nchw) - ref_single)))
    err_nhwc = float(np.max(np.abs(np.array(got_single_nhwc) - ref_single)))
    assert err_s < 1e-4, f"Single-image FP32 CPU err={err_s}"
    assert err_nhwc < 1e-4, f"Single-image NHWC FP32 CPU err={err_nhwc}"

    # B. Exact FP32 CPU parity: multi-image variable-size list AND padded 4D batch with image_sizes!
    padded = np.zeros((2, 3, 56, 56), dtype=np.float32)
    padded[0, :, :28, :56] = img0
    padded[1, :, :56, :28] = img1
    with mx.stream(mx.cpu):
        got_multi_list = tower_f32([mx.array(img0), mx.array(img1)])
        got_multi_padded = tower_f32(mx.array(padded), image_sizes=[(28, 56), (56, 28)])
    mx.eval(got_multi_list, got_multi_padded)
    assert got_multi_list.shape == (4, 96)
    err_ml = float(np.max(np.abs(np.array(got_multi_list) - ref_multi)))
    err_mp = float(np.max(np.abs(np.array(got_multi_padded) - ref_multi)))
    assert err_ml < 1e-4, f"Multi-image list FP32 CPU err={err_ml}"
    assert err_mp < 1e-4, f"Multi-image padded FP32 CPU err={err_mp}"

    # C. Strict block-diagonal isolation: image 0 output in multi-image MUST match single-image!
    iso_diff = float(np.max(np.abs(np.array(got_multi_list)[:2] - np.array(got_single_nchw))))
    assert iso_diff < 1e-5, f"Multi-image attention leaked across images: diff={iso_diff}"

    # D. Metal GPU BF16 parity (exercises Metal Conv2d, SDPA, SwiGLU, RoPE, PatchMerger, GELU)
    mx_w_bf16 = {k: v.astype(mx.bfloat16) for k, v in mx_w_f32.items()}
    tower_bf16 = MistralLarge5VisionTower(cfg)
    tower_bf16.load_weights(list(sanitize_vision_weights(mx_w_bf16, config=cfg).items()), strict=True)
    mx.eval(tower_bf16.parameters())

    got_bf16_single = tower_bf16(mx.array(img0)[None, ...].astype(mx.bfloat16))
    got_bf16_multi = tower_bf16(
        mx.array(padded).astype(mx.bfloat16), image_sizes=mx.array([[28, 56], [56, 28]])
    )
    mx.eval(got_bf16_single, got_bf16_multi)
    assert got_bf16_single.dtype == mx.bfloat16
    assert got_bf16_multi.dtype == mx.bfloat16
    err_bf16_s = float(np.max(np.abs(np.array(got_bf16_single.astype(mx.float32)) - ref_single)))
    err_bf16_m = float(np.max(np.abs(np.array(got_bf16_multi.astype(mx.float32)) - ref_multi)))
    assert err_bf16_s < 5e-2, f"BF16 GPU single-image err={err_bf16_s}"
    assert err_bf16_m < 5e-2, f"BF16 GPU multi-image err={err_bf16_m}"


def test_patch_merger_channel_major_order_exact():
    """Verify PatchMerger uses PyTorch F.unfold channel-major [D, m, m] order, NOT [m, m, D]."""
    cfg = VisionConfig(hidden_size=4, num_attention_heads=1, patch_size=14, spatial_merge_size=2)
    merger = MistralLarge5PatchMerger(cfg)
    # Use identity-like merging_layer? Use random weights and compare against explicit unfold
    rng = np.random.default_rng(99)
    tokens_np = rng.standard_normal((16, 4)).astype(np.float32)  # 4x4 patches, D=4
    w_np = rng.standard_normal((4, 16)).astype(np.float32)
    merger.merging_layer.weight = mx.array(w_np)
    mx.eval(merger.parameters())

    got = merger(mx.array(tokens_np), grid_sizes=[(4, 4)])
    mx.eval(got)

    # Explicit channel-major unfold: (D=4, H=4, W=4) -> 2x2 blocks of [D=4, 2, 2]
    nchw = tokens_np.reshape(4, 4, 4).transpose(2, 0, 1)
    expected_unfold = np.stack(
        [
            nchw[:, 0:2, 0:2].reshape(-1),
            nchw[:, 0:2, 2:4].reshape(-1),
            nchw[:, 2:4, 0:2].reshape(-1),
            nchw[:, 2:4, 2:4].reshape(-1),
        ],
        axis=0,
    )
    expected = expected_unfold @ w_np.T
    assert float(np.max(np.abs(np.array(got) - expected))) < 1e-5

    # Ensure spatial-major [m, m, D] would NOT match (sanity check test discriminates!)
    wrong_unfold = tokens_np.reshape(2, 2, 2, 2, 4).transpose(0, 2, 1, 3, 4).reshape(4, 16)
    wrong = wrong_unfold @ w_np.T
    assert float(np.max(np.abs(np.array(got) - wrong))) > 0.5


def test_sanitize_vision_weights_hf_and_mm_embeddings_equivalence():
    """Verify HF/PR-#6567 permuted `q_proj`/`k_proj` and `mm_embeddings.*` match raw Mistral 0.0."""
    cfg = VisionConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        patch_size=14,
        image_size=56,
        text_hidden_size=96,
    )
    mx_w, _ = _make_mini_vision_weights(cfg, seed=314, dtype=mx.float32)

    # 1. Build HF / PR-#6567 converted dict (including forward RoPE permutation on wq/wk!)
    hf_w: Dict[str, mx.array] = {
        "vision_tower.patch_conv.weight": mx_w["vision_encoder.patch_conv.weight"].transpose(0, 2, 3, 1),
        "vision_tower.ln_pre.weight": mx_w["vision_encoder.ln_pre.weight"],
        "multi_modal_projector.norm.weight": mx_w["pre_mm_projector_norm.weight"],
        "multi_modal_projector.patch_merger.merging_layer.weight": mx_w["patch_merger.merging_layer.weight"],
        "multi_modal_projector.linear_1.weight": mx_w["vision_language_adapter.w_in.weight"],
        "multi_modal_projector.linear_2.weight": mx_w["vision_language_adapter.w_out.weight"],
        # Noise keys that must be dropped:
        "vision_tower.position_ids": mx.zeros((16,), dtype=mx.int32),
        "vision_language_adapter.w_in.qscale_weight": mx.ones((96, 2), dtype=mx.float32),
    }
    n_h = cfg.num_attention_heads
    dh = cfg.head_dim
    assert dh is not None
    for i in range(cfg.num_hidden_layers):
        p = f"vision_encoder.transformer.layers.{i}"
        q_perm = mx_w[f"{p}.attention.wq.weight"].reshape(n_h, dh // 2, 2, 64).transpose(0, 2, 1, 3).reshape(64, 64)
        k_perm = mx_w[f"{p}.attention.wk.weight"].reshape(n_h, dh // 2, 2, 64).transpose(0, 2, 1, 3).reshape(64, 64)
        hp = f"vision_tower.transformer.layers.{i}"
        hf_w[f"{hp}.attention.q_proj.weight"] = q_perm
        hf_w[f"{hp}.attention.k_proj.weight"] = k_perm
        hf_w[f"{hp}.attention.v_proj.weight"] = mx_w[f"{p}.attention.wv.weight"]
        hf_w[f"{hp}.attention.o_proj.weight"] = mx_w[f"{p}.attention.wo.weight"]
        hf_w[f"{hp}.attention_norm.weight"] = mx_w[f"{p}.attention_norm.weight"]
        hf_w[f"{hp}.feed_forward.gate_proj.weight"] = mx_w[f"{p}.feed_forward.w1.weight"]
        hf_w[f"{hp}.feed_forward.down_proj.weight"] = mx_w[f"{p}.feed_forward.w2.weight"]
        hf_w[f"{hp}.feed_forward.up_proj.weight"] = mx_w[f"{p}.feed_forward.w3.weight"]
        hf_w[f"{hp}.ffn_norm.weight"] = mx_w[f"{p}.ffn_norm.weight"]

    # 2. Build `mm_embeddings.*` prefixed dict
    mm_w = {f"mm_embeddings.{k}": v for k, v in mx_w.items()}

    san_native = sanitize_vision_weights(mx_w, config=cfg)
    san_hf = sanitize_vision_weights(hf_w, config=cfg)
    san_mm = sanitize_vision_weights(mm_w, config=cfg)

    assert set(san_native.keys()) == set(san_hf.keys()) == set(san_mm.keys())
    for k in san_native:
        mx.eval(san_native[k], san_hf[k], san_mm[k])
        assert float(mx.max(mx.abs(san_native[k] - san_hf[k])).item()) == 0.0, f"HF mismatch on {k}"
        assert float(mx.max(mx.abs(san_native[k] - san_mm[k])).item()) == 0.0, f"mm_embeddings mismatch on {k}"


# ---------------------------------------------------------------------------
# 2. merge_image_embeddings & Full MistralLarge5VLMModel End-to-End Tests
# ---------------------------------------------------------------------------


def test_merge_image_embeddings_and_vlm_model_end_to_end():
    """Verify vectorized `[IMG]` merging + full `MistralLarge5VLMModel` prefill/decode/skip_logits."""
    # 1. Direct merge_image_embeddings test (batched B=2, multiple [IMG] runs)
    ids = mx.array([[1, 10, 10, 12, 10, 13, 5], [1, 7, 10, 13, 8, 9, 2]], dtype=mx.int32)
    text_emb = mx.ones((2, 7, 16), dtype=mx.bfloat16)
    img_emb = mx.arange(4 * 16, dtype=mx.float32).reshape(4, 16)
    merged = merge_image_embeddings(ids, text_emb, img_emb, image_token_id=10)
    mx.eval(merged)
    assert merged.dtype == mx.bfloat16
    assert merged.shape == (2, 7, 16)
    # Replaced positions: (0,1)->row 0, (0,2)->row 1, (0,4)->row 2, (1,2)->row 3
    for (b, t), row_i in [((0, 1), 0), ((0, 2), 1), ((0, 4), 2), ((1, 2), 3)]:
        assert float(mx.max(mx.abs(merged[b, t].astype(mx.float32) - img_emb[row_i])).item()) < 1e-1
    # Unchanged text positions stay 1.0
    assert float(mx.max(mx.abs(merged[0, 0].astype(mx.float32) - 1.0)).item()) == 0.0
    assert float(mx.max(mx.abs(merged[0, 3].astype(mx.float32) - 1.0)).item()) == 0.0
    assert float(mx.max(mx.abs(merged[1, 6].astype(mx.float32) - 1.0)).item()) == 0.0

    # Strict mismatch check
    with pytest.raises(ValueError, match="Image placeholder count"):
        merge_image_embeddings(ids, text_emb, img_emb[:3], image_token_id=10, strict=True)

    # 2. Full MistralLarge5VLMModel end-to-end (raw params.json style dict!)
    params = {
        "dim": 96,
        "n_layers": 4,
        "head_dim": 32,
        "hidden_dim": 192,
        "n_heads": 4,
        "n_kv_heads": 1,
        "rope_theta": 10000.0,
        "norm_eps": 1e-5,
        "vocab_size": 128,
        "tied_embeddings": False,
        "max_position_embeddings": 1024,
        "hybrid_layer_pattern": "M-M*",
        "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": 16.0,
        "unemb_logits_in_fp32": True,
        "gdp": {
            "n_qk_heads": 2,
            "n_v_heads": 2,
            "qk_head_dim": 32,
            "v_head_dim": 32,
            "conv_kernel_size": 4,
            "num_householder": 3,
            "decay": {"activation": "softplus", "lower_bound": None},
        },
        "dsa": {
            "topk": 16,
            "n_heads": 2,
            "head_dim": 32,
            "norm_eps": 1e-6,
        },
        "moe": {
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "expert_hidden_dim": 64,
            "expert_latent_dim": 32,
            "num_shared_experts": 1,
            "routed_scale": 1.0,
            "renorm_strategy": "NORMALIZED_SIGMOID",
            "use_load_balancing_bias": True,
            "router_bias_space": "score",
            "shortcut_moe_pos1": True,
            "expert_latent_rms_norm": True,
        },
        "residual": {
            "wide_residual": {
                "num_residuals": 3,
                "retention": {"max_forget": 0.1},
            }
        },
        "vision_encoder": {
            "image_token_id": 10,
            "image_break_token_id": 12,
            "image_end_token_id": 13,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_channels": 3,
            "image_size": 56,
            "max_image_size": 56,
            "patch_size": 14,
            "spatial_merge_size": 2,
            "rope_theta": 10000.0,
            "add_pre_mm_projector_layer_norm": True,
            "adapter_bias": False,
            "projector_gelu_tanh_approximate": True,
        },
    }
    vlm_cfg = MistralLarge5VLMConfig.from_dict(params)
    assert vlm_cfg.model_type == "mistral_large5"
    assert vlm_cfg.image_token_index == 10
    assert vlm_cfg.vision_config is not None
    assert vlm_cfg.vision_config.text_hidden_size == 96

    vlm = MistralLarge5VLMModel(vlm_cfg)
    mx.eval(vlm.parameters())

    # 1 image 28x56 -> 2x4 patches -> 1x2 = 2 merged [IMG] tokens
    pv = mx.random.normal((1, 3, 28, 56))
    # Prompt: <s> [INST] [IMG] [IMG] [IMG_END] tok [/INST]
    input_ids = mx.array([[1, 3, 10, 10, 13, 42, 4]], dtype=mx.int32)

    # Check encode_images + cached_image_features produce identical embeddings
    img_feats = vlm.encode_images(pv, image_sizes=[(28, 56)])
    emb_direct = vlm.get_input_embeddings(input_ids, pv, image_sizes=[(28, 56)])
    emb_cached = vlm.get_input_embeddings(input_ids, None, cached_image_features=img_feats)
    mx.eval(img_feats, emb_direct.inputs_embeds, emb_cached.inputs_embeds)
    assert img_feats.shape == (2, 96)
    assert float(mx.max(mx.abs(emb_direct.inputs_embeds - emb_cached.inputs_embeds)).item()) == 0.0

    # Check skip_logits=True returns pre-lm_head hidden states [B, T, 96]
    cache_skip = vlm.make_cache()
    hidden_only = vlm(input_ids, pv, cache=cache_skip, image_sizes=[(28, 56)], skip_logits=True)
    mx.eval(hidden_only)
    assert hidden_only.shape == (1, 7, 96)

    # Full prefill + 1-token text decode
    cache = vlm.make_cache()
    logits_pre = vlm(input_ids, pv, cache=cache, image_sizes=[(28, 56)])
    next_id = mx.argmax(logits_pre[:, -1:, :], axis=-1).astype(mx.int32)
    logits_dec = vlm.language_model(next_id, cache=cache)
    mx.eval(logits_pre, logits_dec)
    assert logits_pre.shape == (1, 7, 128) and logits_pre.dtype == mx.float32
    assert logits_dec.shape == (1, 1, 128) and logits_dec.dtype == mx.float32

    # Check VLM sanitize() splits raw vision + text weights cleanly
    vis_raw, _ = _make_mini_vision_weights(vlm_cfg.vision_config, seed=5)
    san = vlm.sanitize(vis_raw)
    assert all(k.startswith("vision_tower.") for k in san)
    assert len(san) == len(vis_raw)


# ---------------------------------------------------------------------------
# 3. has_mistral_large5_vision Routing & Real 95B Inventory Check (Zero Weight Load)
# ---------------------------------------------------------------------------


def test_has_mistral_large5_vision_detection_rules(tmp_path: Path):
    """Verify `has_mistral_large5_vision` distinguishes full VLM vs text-only & partial stubs."""
    base_params = {
        "dim": 96,
        "n_layers": 2,
        "head_dim": 32,
        "hidden_dim": 192,
        "n_heads": 4,
        "n_kv_heads": 1,
        "vocab_size": 128,
        "hybrid_layer_pattern": "M-",
        "gdp": {
            "n_qk_heads": 2,
            "n_v_heads": 2,
            "qk_head_dim": 32,
            "v_head_dim": 32,
            "conv_kernel_size": 4,
            "num_householder": 3,
        },
        "moe": {
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "expert_hidden_dim": 64,
            "expert_latent_dim": 32,
        },
        "vision_encoder": {
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "patch_size": 14,
            "image_size": 56,
        },
    }

    # Case 1: Full vision config + complete vision weights -> True
    d_full = tmp_path / "full_vlm"
    d_full.mkdir()
    (d_full / "params.json").write_text(json.dumps(base_params), encoding="utf-8")
    (d_full / "consolidated.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "vision_encoder.patch_conv.weight": "consolidated-00001.safetensors",
                    "vision_encoder.transformer.layers.0.attention.wq.weight": "consolidated-00001.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )
    assert has_mistral_large5_vision(d_full) is True

    # Case 2: Text-only checkpoint (vision_encoder config present or absent, NO vision weights) -> False
    d_text = tmp_path / "text_only_q8"
    d_text.mkdir()
    norm_cfg = normalize_params_dict(base_params)
    norm_cfg.pop("vision_config", None)
    (d_text / "config.json").write_text(json.dumps(norm_cfg), encoding="utf-8")
    (d_text / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"model.embed_tokens.weight": "model-00001.safetensors"}}),
        encoding="utf-8",
    )
    assert has_mistral_large5_vision(d_text) is False

    # Case 3: Partial stub (has patch_conv only, missing transformer layer 0!) -> False
    d_stub = tmp_path / "partial_stub"
    d_stub.mkdir()
    (d_stub / "params.json").write_text(json.dumps(base_params), encoding="utf-8")
    (d_stub / "consolidated.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "vision_encoder.patch_conv.weight": "consolidated-00001.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )
    assert has_mistral_large5_vision(d_stub) is False


@pytest.mark.skipif(
    not (REAL_95B_DIR / "consolidated.safetensors.index.json").is_file(),
    reason="Real 95B NemoChonk checkpoint not present locally (set $OMLX_NEMOCHONK_DIR)",
)
def test_real_95b_vision_config_and_index_key_coverage():
    """Verify ALL 276 real 95B vision tensors map 1-to-1 with zero missing/extra keys (0 weight load)."""
    params = json.loads((REAL_95B_DIR / "params.json").read_text(encoding="utf-8"))
    vcfg = VisionConfig.from_dict(params)
    assert vcfg.hidden_size == 2048
    assert vcfg.intermediate_size == 6144
    assert vcfg.num_hidden_layers == 30
    assert vcfg.num_attention_heads == 16
    assert vcfg.head_dim == 128
    assert vcfg.patch_size == 14
    assert vcfg.image_size == 1540
    assert vcfg.max_image_size == 1540
    assert vcfg.spatial_merge_size == 2
    assert vcfg.text_hidden_size == 3072
    assert vcfg.image_token_id == 10
    assert vcfg.image_break_token_id == 12
    assert vcfg.image_end_token_id == 13
    assert vcfg.add_pre_mm_projector_layer_norm is True
    assert vcfg.adapter_bias is False
    assert vcfg.projector_gelu_tanh_approximate is True

    assert has_mistral_large5_vision(REAL_95B_DIR) is True

    idx = json.loads((REAL_95B_DIR / "consolidated.safetensors.index.json").read_text(encoding="utf-8"))
    wm = idx["weight_map"]
    vis_keys = {
        k
        for k in wm
        if k.startswith(
            (
                "vision_encoder.",
                "pre_mm_projector_norm.",
                "patch_merger.",
                "vision_language_adapter.",
                "mm_embeddings.vision_",
                "mm_embeddings.patch_merger.",
                "mm_embeddings.pre_mm_projector_norm.",
            )
        )
    }
    assert len(vis_keys) == 276

    # Map every key with lightweight dummy scalars (zero memory!)
    dummy = {k: mx.zeros((1,), dtype=mx.bfloat16) for k in vis_keys}
    mapped = sanitize_vision_weights(dummy, config=vcfg)
    assert len(mapped) == 276

    # Compare mapped keys against exact parameter tree of a 30-layer VisionTower (lazy tiny dims!)
    vcfg_tiny_tree = VisionConfig(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=vcfg.num_hidden_layers,
        num_attention_heads=4,
        patch_size=14,
        text_hidden_size=32,
        spatial_merge_size=2,
        add_pre_mm_projector_layer_norm=True,
        adapter_bias=False,
    )
    expected_keys = set(dict(tree_flatten(MistralLarge5VisionTower(vcfg_tiny_tree).parameters())).keys())
    assert set(mapped.keys()) == expected_keys
