# SPDX-License-Identifier: Apache-2.0
"""Unit, numerical-parity, 95B key-coverage, and BatchGenerator MTP tests for mistral_large5."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten

from omlx.admin.routes import _mtp_compat_for_model
from omlx.patches.mistral_large5 import (
    BatchDSAKVCache,
    DSAKVCache,
    ModelArgs,
    apply_mistral_large5_patch,
    load_mistral_large5_config,
    normalize_params_dict,
)
from omlx.patches.mistral_large5.model import Model
from omlx.patches.mistral_large5.mtp import (
    MistralLarge5MTP,
    apply_mistral_large5_mtp_patch,
    map_ml5_mtp_weight_name,
    sanitize_mtp_weights,
)
from omlx.patches.mlx_lm_mtp import (
    apply_mlx_lm_mtp_patch,
    is_mtp_active,
    set_mtp_active,
    set_mtp_depth,
)
from omlx.utils.model_loading import (
    _checkpoint_has_mtp_weights,
    _has_mtp_heads,
    _is_mtp_compatible,
    lightning_mtp_supported,
    maybe_apply_pre_load_patches,
)

REAL_NEMOCHONK_DIR = Path(
    os.environ.get(
        "OMLX_NEMOCHONK_DIR",
        str(Path.home() / ".omlx/models/mistralai/NemoChonk-Nano-95B-A7B-Preview"),
    )
)

# ---------------------------------------------------------------------------
# Pure-NumPy FP32 Reference Helpers (matching vllm/models/mistral/mistral_large5/nvidia/mtp.py)
# ---------------------------------------------------------------------------

_E2M1_LUT = np.array(
    [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ],
    dtype=np.float32,
)


def _np_sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x.astype(np.float64))).astype(np.float32)


def _np_rms_norm(x: np.ndarray, w: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    x32 = x.astype(np.float32)
    inv = 1.0 / np.sqrt(np.mean(x32 * x32, axis=-1, keepdims=True) + eps)
    return x32 * inv * w.astype(np.float32)


def _np_layer_norm(
    x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-6
) -> np.ndarray:
    x32 = x.astype(np.float32)
    mean = np.mean(x32, axis=-1, keepdims=True)
    var = np.mean((x32 - mean) ** 2, axis=-1, keepdims=True)
    return (x32 - mean) / np.sqrt(var + eps) * w.astype(np.float32) + b.astype(np.float32)


def _np_clamped_relu2(x: np.ndarray, clamp_scale: float = 16.0) -> np.ndarray:
    c = clamp_scale * np.tanh(x.astype(np.float32) / clamp_scale)
    r = np.maximum(c, 0.0)
    return r * r


def _np_dequant_mxfp4(w_u8: np.ndarray, sc_u8: np.ndarray) -> np.ndarray:
    lo = _E2M1_LUT[w_u8 & 0xF]
    hi = _E2M1_LUT[w_u8 >> 4]
    vals = np.stack([lo, hi], axis=-1).reshape(*sc_u8.shape, 32)
    scale_f32 = np.ldexp(
        np.ones_like(sc_u8, dtype=np.float32), sc_u8.astype(np.int32) - 127
    )
    return (vals * scale_f32[..., None]).reshape(*w_u8.shape[:-1], w_u8.shape[-1] * 2)


def _np_quant_mxfp4_random(
    rng: np.random.Generator,
    out_dim: int,
    in_dim: int,
    scale_exp_low: int = 120,
    scale_exp_high: int = 124,
) -> Tuple[np.ndarray, np.ndarray]:
    w_u8 = rng.integers(0, 256, size=(out_dim, in_dim // 2), dtype=np.uint8)
    sc_u8 = rng.integers(
        scale_exp_low, scale_exp_high, size=(out_dim, in_dim // 32), dtype=np.uint8
    )
    return w_u8, sc_u8


def _make_mini_params(
    *,
    pattern: str = "M-M*EMEM-",
    topk: int = 8,
    mtp_topk: int = 8,
    mxfp4: bool = True,
    with_mtp: bool = True,
    mtp_is_moe: bool = True,
    mtp_shortcut_moe: bool = True,
    mtp_norm_strategy: str = "megatron",
) -> Dict[str, Any]:
    params: Dict[str, Any] = {
        "dim": 128,
        "n_layers": len(pattern),
        "head_dim": 64,
        "hidden_dim": 256,
        "n_heads": 4,
        "n_kv_heads": 1,
        "rope_theta": 10000.0,
        "norm_eps": 1e-5,
        "vocab_size": 256,
        "tied_embeddings": False,
        "max_position_embeddings": 4096,
        "nope": "nope",
        "dsa": {
            "topk": topk,
            "n_heads": 4,
            "head_dim": 32,
            "rope_head_dim": 0,
            "match_nope": True,
            "ssmax_scaling": False,
            "norm_eps": 1e-6,
            "sharing": ",".join("full" if ch == "*" else "off" for ch in pattern),
            "fp8_indexer": True,
            "fp8_kv_cache": True,
        },
        "moe": {
            "num_experts": 16,
            "num_experts_per_tok": 4,
            "routed_scale": 3.16,
            "expert_hidden_dim": 128,
            "num_shared_experts": 1,
            "expert_latent_dim": 64,
            "expert_latent_rms_norm": True,
            "shortcut_moe_pos1": True,
            "experts_fake_quant": "mxfp4" if mxfp4 else None,
            "renorm_strategy": "NORMALIZED_SIGMOID",
            "use_load_balancing_bias": True,
            "router_bias_space": "score",
        },
        "hybrid_layer_pattern": pattern,
        "layer_naming_convention": "megatron",
        "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": 16.0,
        "unemb_logits_in_fp32": True,
        "gdp": {
            "n_qk_heads": 4,
            "n_v_heads": 4,
            "qk_head_dim": 32,
            "v_head_dim": 32,
            "conv_kernel_size": 4,
            "output_gate": "mamba2",
            "decay": {"activation": "softplus", "lower_bound": None},
            "num_householder": 3,
        },
        "residual": {
            "wide_residual": {
                "num_residuals": 3,
                "wide_embedding": False,
                "retention": {"init": 0.999, "max_forget": 0.1},
            }
        },
        "converted": {"PackMxfp4RoutedExperts": mxfp4},
    }
    if with_mtp:
        params["mtp"] = {
            "n_layers": 1,
            "depth": 3,
            "ragged_attention": None,
            "target_activation_layers": "-1",
            "norm_strategy": mtp_norm_strategy,
            "dspark": None,
            "is_moe": mtp_is_moe,
            "nope": "nope",
            "shortcut_moe": mtp_shortcut_moe,
            "dsa": {
                "topk": mtp_topk,
                "n_heads": 4,
                "head_dim": 32,
                "rope_head_dim": 0,
                "match_nope": True,
                "ssmax_scaling": False,
                "norm_eps": 1e-6,
                "sharing": None,
                "fp8_indexer": True,
                "fp8_kv_cache": False,
            },
        }
    return params


def _build_native_weights(
    params: Dict[str, Any],
    *,
    seed: int = 42,
    dtype: mx.Dtype = mx.float32,
    include_mtp: bool = True,
) -> Tuple[Dict[str, mx.array], Dict[str, np.ndarray]]:
    """Synthesize a complete Mistral-native consolidated weight dict (trunk + MTP)."""
    rng = np.random.default_rng(seed)
    D = params["dim"]
    V = params["vocab_size"]
    I_dense = params["hidden_dim"]
    H = params["n_heads"]
    H_kv = params["n_kv_heads"]
    Dh = params["head_dim"]
    gdp = params["gdp"]
    H_g = gdp["n_qk_heads"]
    Dk_g = gdp["qk_head_dim"]
    Dv_g = gdp["v_head_dim"]
    R = gdp["num_householder"]
    Kc = gdp["conv_kernel_size"]
    dsa = params["dsa"]
    H_idx = dsa["n_heads"]
    D_idx = dsa["head_dim"]
    moe = params["moe"]
    E = moe["num_experts"]
    L = moe["expert_latent_dim"]
    I_moe = moe["expert_hidden_dim"]
    S = params["residual"]["wide_residual"]["num_residuals"]
    mxfp4 = bool(params.get("converted", {}).get("PackMxfp4RoutedExperts", False))

    raw_np: Dict[str, np.ndarray] = {}

    def add(name: str, shape: Tuple[int, ...], scale: float = 0.05) -> None:
        raw_np[name] = (rng.standard_normal(shape) * scale).astype(np.float32)

    def add_norm(name: str, dim: int) -> None:
        raw_np[name] = (1.0 + rng.standard_normal((dim,)) * 0.05).astype(np.float32)

    def add_conn(prefix: str) -> None:
        raw_np[f"{prefix}.reader.read_logit"] = rng.standard_normal((S,)).astype(np.float32) * 0.3
        raw_np[f"{prefix}.writer.write_logit"] = rng.standard_normal((S,)).astype(np.float32) * 0.3
        raw_np[f"{prefix}.writer.discount.retention_logit"] = (
            rng.standard_normal((S,)).astype(np.float32) * 0.3
        )

    add("tok_embeddings.weight", (V, D), 0.1)
    raw_np["wide_residual_readout.read_logit"] = rng.standard_normal((S,)).astype(np.float32) * 0.2
    add_norm("norm.weight", D)
    add("output.weight", (V, D), 0.08)

    pattern = params["hybrid_layer_pattern"]
    sub = 0
    while sub < len(pattern):
        ch = pattern[sub]
        p = f"layers.{sub}"
        add_conn(f"{p}.attention_connection")
        add_norm(f"{p}.attention_norm.weight", D)
        if ch == "M":
            add(f"{p}.attention.wq.weight", (H_g * Dk_g, D))
            add(f"{p}.attention.wk.weight", (H_g * R * Dk_g, D))
            add(f"{p}.attention.wv.weight", (H_g * R * Dv_g, D))
            add(f"{p}.attention.wo_gate.weight", (H_g * Dv_g, D))
            add(f"{p}.attention.w_decay.weight", (H_g, D))
            add(f"{p}.attention.w_beta.weight", (H_g * R, D))
            add(f"{p}.attention.q_conv1d.weight", (H_g * Dk_g, Kc), 0.1)
            add(f"{p}.attention.k_conv1d.weight", (H_g * R * Dk_g, Kc), 0.1)
            add(f"{p}.attention.v_conv1d.weight", (H_g * R * Dv_g, Kc), 0.1)
            raw_np[f"{p}.attention.decay.A_log"] = rng.uniform(-1.0, 0.2, (H_g,)).astype(np.float32)
            raw_np[f"{p}.attention.decay.dt_bias"] = rng.uniform(-0.5, 0.5, (H_g,)).astype(np.float32)
            add_norm(f"{p}.attention.o_norm.weight", H_g * Dv_g)
            add(f"{p}.attention.wo.weight", (D, H_g * Dv_g))
        elif ch == "*":
            add(f"{p}.attention.wq.weight", (H * Dh, D))
            add(f"{p}.attention.wk.weight", (H_kv * Dh, D))
            add(f"{p}.attention.wv.weight", (H_kv * Dh, D))
            add(f"{p}.attention.wo.weight", (D, H * Dh))
            add_norm(f"{p}.attention.indexer.q_input_norm.weight", D)
            raw_np[f"{p}.attention.indexer.q_input_norm.bias"] = rng.standard_normal((D,)).astype(np.float32) * 0.02
            add(f"{p}.attention.indexer.wq_b.weight", (H_idx * D_idx, D))
            add(f"{p}.attention.indexer.wk.weight", (D_idx, D))
            add_norm(f"{p}.attention.indexer.k_norm.weight", D_idx)
            raw_np[f"{p}.attention.indexer.k_norm.bias"] = rng.standard_normal((D_idx,)).astype(np.float32) * 0.02
            add(f"{p}.attention.indexer.weights_proj.weight", (H_idx, D))

        nxt = pattern[sub + 1] if (sub + 1) < len(pattern) else None
        if nxt == "-":
            pf = f"layers.{sub + 1}"
            add_conn(f"{pf}.ffn_connection")
            add_norm(f"{pf}.ffn_norm.weight", D)
            add(f"{pf}.ffn.ffn.w1.weight", (I_dense, D))
            add(f"{pf}.ffn.ffn.w2.weight", (D, I_dense))
            sub += 2
        elif nxt == "E":
            raw_np[f"{p}.shortcut_moe_reader.read_logit"] = rng.standard_normal((S,)).astype(np.float32) * 0.2
            add_norm(f"{p}.shortcut_moe_pre_norm.weight", D)
            add_conn(f"{p}.ffn_connection")
            add_norm(f"{p}.ffn_norm.weight", D)
            add(f"{p}.gate.weight", (E, D), 0.1)
            raw_np[f"{p}.router_biases"] = rng.standard_normal((E,)).astype(np.float32) * 0.05
            add(f"{p}.routed_expert_down_proj.weight", (L, D))
            add_norm(f"{p}.routed_expert_norm.weight", L)
            add(f"{p}.routed_expert_up_proj.weight", (D, L))
            add(f"{p}.shared_experts.w1.weight", (I_moe, D))
            add(f"{p}.shared_experts.w2.weight", (D, I_moe))
            for e in range(E):
                if mxfp4:
                    w1_u8, s1_u8 = _np_quant_mxfp4_random(rng, I_moe, L)
                    w2_u8, s2_u8 = _np_quant_mxfp4_random(rng, L, I_moe)
                    raw_np[f"{p}.experts.{e}.w1.weight"] = w1_u8
                    raw_np[f"{p}.experts.{e}.w1.weight_scale"] = s1_u8
                    raw_np[f"{p}.experts.{e}.w2.weight"] = w2_u8
                    raw_np[f"{p}.experts.{e}.w2.weight_scale"] = s2_u8
                else:
                    add(f"{p}.experts.{e}.w1.weight", (I_moe, L))
                    add(f"{p}.experts.{e}.w2.weight", (L, I_moe))
            sub += 2
        else:
            sub += 1

    if include_mtp and isinstance(params.get("mtp"), dict):
        mtp = params["mtp"]
        if mtp.get("norm_strategy", "megatron") == "megatron":
            add_norm("mtp_norm_e.weight", D)
            add_norm("mtp_norm_h.weight", D)
        add_norm("mtp_norm.weight", D)
        add("mtp_linear.weight", (D, 2 * D), 0.05)
        raw_np["mtp_linear.qscale_weight"] = np.ones((D, (2 * D) // 32), dtype=np.float32)

        mtp_dsa = mtp.get("dsa") or dsa
        m_h_idx = mtp_dsa["n_heads"]
        m_d_idx = mtp_dsa["head_dim"]
        for i in range(int(mtp.get("n_layers", 1))):
            pm = f"mtp_layers.{i}"
            add_norm(f"{pm}.attention_norm.weight", D)
            add_norm(f"{pm}.ffn_norm.weight", D)
            add(f"{pm}.attention.wq.weight", (H * Dh, D))
            raw_np[f"{pm}.attention.wq.qscale_weight"] = np.ones((H * Dh, D // 32), dtype=np.float32)
            add(f"{pm}.attention.wk.weight", (H_kv * Dh, D))
            raw_np[f"{pm}.attention.wk.qscale_weight"] = np.ones((H_kv * Dh, D // 32), dtype=np.float32)
            add(f"{pm}.attention.wv.weight", (H_kv * Dh, D))
            raw_np[f"{pm}.attention.wv.qscale_weight"] = np.ones((H_kv * Dh, D // 32), dtype=np.float32)
            add(f"{pm}.attention.wo.weight", (D, H * Dh))
            raw_np[f"{pm}.attention.wo.qscale_weight"] = np.ones((D, (H * Dh) // 32), dtype=np.float32)
            add_norm(f"{pm}.attention.indexer.q_input_norm.weight", D)
            raw_np[f"{pm}.attention.indexer.q_input_norm.bias"] = (
                rng.standard_normal((D,)).astype(np.float32) * 0.02
            )
            add(f"{pm}.attention.indexer.wq_b.weight", (m_h_idx * m_d_idx, D))
            raw_np[f"{pm}.attention.indexer.wq_b.qscale_weight"] = np.ones(
                (m_h_idx * m_d_idx, D // 32), dtype=np.float32
            )
            add(f"{pm}.attention.indexer.wk.weight", (m_d_idx, D))
            add_norm(f"{pm}.attention.indexer.k_norm.weight", m_d_idx)
            raw_np[f"{pm}.attention.indexer.k_norm.bias"] = (
                rng.standard_normal((m_d_idx,)).astype(np.float32) * 0.02
            )
            add(f"{pm}.attention.indexer.weights_proj.weight", (m_h_idx, D))
            if mtp.get("is_moe", True):
                if mtp.get("shortcut_moe", True):
                    add_norm(f"{pm}.shortcut_moe_pre_norm.weight", D)
                add(f"{pm}.gate.weight", (E, D), 0.1)
                raw_np[f"{pm}.router_biases"] = rng.standard_normal((E,)).astype(np.float32) * 0.05
                add(f"{pm}.routed_expert_down_proj.weight", (L, D))
                add_norm(f"{pm}.routed_expert_norm.weight", L)
                add(f"{pm}.routed_expert_up_proj.weight", (D, L))
                add(f"{pm}.shared_experts.w1.weight", (I_moe, D))
                raw_np[f"{pm}.shared_experts.w1.qscale_weight"] = np.ones((I_moe, D // 32), dtype=np.float32)
                add(f"{pm}.shared_experts.w2.weight", (D, I_moe))
                raw_np[f"{pm}.shared_experts.w2.qscale_weight"] = np.ones((D, I_moe // 32), dtype=np.float32)
                for e in range(E):
                    if mxfp4:
                        w1_u8, s1_u8 = _np_quant_mxfp4_random(rng, I_moe, L)
                        w2_u8, s2_u8 = _np_quant_mxfp4_random(rng, L, I_moe)
                        raw_np[f"{pm}.experts.{e}.w1.weight"] = w1_u8
                        raw_np[f"{pm}.experts.{e}.w1.weight_scale"] = s1_u8
                        raw_np[f"{pm}.experts.{e}.w2.weight"] = w2_u8
                        raw_np[f"{pm}.experts.{e}.w2.weight_scale"] = s2_u8
                    else:
                        add(f"{pm}.experts.{e}.w1.weight", (I_moe, L))
                        add(f"{pm}.experts.{e}.w2.weight", (L, I_moe))
            else:
                add(f"{pm}.ffn.ffn.w1.weight", (I_dense, D))
                add(f"{pm}.ffn.ffn.w2.weight", (D, I_dense))

    mx_weights: Dict[str, mx.array] = {}
    for k, v in raw_np.items():
        if v.dtype == np.uint8:
            mx_weights[k] = mx.array(v, dtype=mx.uint8)
        elif k.endswith(("router_biases", ".qscale_weight")):
            mx_weights[k] = mx.array(v, dtype=mx.float32)
        else:
            mx_weights[k] = mx.array(v, dtype=dtype)
    return mx_weights, raw_np


def _np_mtp_step_reference(
    raw_np: Dict[str, np.ndarray],
    params: Dict[str, Any],
    hidden_states: np.ndarray,  # [B, L, D]
    next_ids: np.ndarray,       # [B, L]
    kv_cache: Dict[str, Optional[np.ndarray]],
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact NumPy FP32 reference for MistralLarge5MTP + shared lm_head."""
    B, L_q, D = hidden_states.shape
    eps = params["norm_eps"]
    mtp = params["mtp"]
    mtp_dsa = mtp["dsa"]
    H = params["n_heads"]
    H_kv = params["n_kv_heads"]
    Dh = params["head_dim"]
    H_idx = mtp_dsa["n_heads"]
    D_idx = mtp_dsa["head_dim"]
    topk = mtp_dsa["topk"]
    idx_eps = mtp_dsa["norm_eps"]
    moe = params["moe"]
    E = moe["num_experts"]
    K_top = moe["num_experts_per_tok"]
    routed_scale = moe["routed_scale"]
    clamp_scale = params["squared_relu_tanh_clamp_scale"]
    mxfp4 = bool(params.get("converted", {}).get("PackMxfp4RoutedExperts", False))

    emb = raw_np["tok_embeddings.weight"][next_ids]  # [B, L_q, D]
    if mtp.get("norm_strategy", "megatron") == "megatron":
        emb = _np_rms_norm(emb, raw_np["mtp_norm_e.weight"], eps)
        h = _np_rms_norm(hidden_states, raw_np["mtp_norm_h.weight"], eps)
    else:
        h = hidden_states.astype(np.float32)
    x = np.concatenate([emb, h], axis=-1) @ raw_np["mtp_linear.weight"].T

    residual: Optional[np.ndarray] = None
    for i in range(int(mtp.get("n_layers", 1))):
        pm = f"mtp_layers.{i}"
        if residual is None:
            residual = x
            normed_attn = _np_rms_norm(x, raw_np[f"{pm}.attention_norm.weight"], eps)
        else:
            residual = residual + x
            normed_attn = _np_rms_norm(residual, raw_np[f"{pm}.attention_norm.weight"], eps)

        shortcut_in = residual if mtp.get("shortcut_moe", True) else None

        # SparseMQA + DSA Indexer
        q = (normed_attn @ raw_np[f"{pm}.attention.wq.weight"].T).reshape(B, L_q, H, Dh)
        k_new = (normed_attn @ raw_np[f"{pm}.attention.wk.weight"].T).reshape(B, L_q, H_kv, Dh)
        v_new = (normed_attn @ raw_np[f"{pm}.attention.wv.weight"].T).reshape(B, L_q, H_kv, Dh)

        ik_new = _np_layer_norm(
            normed_attn @ raw_np[f"{pm}.attention.indexer.wk.weight"].T,
            raw_np[f"{pm}.attention.indexer.k_norm.weight"],
            raw_np[f"{pm}.attention.indexer.k_norm.bias"],
            idx_eps,
        )  # [B, L_q, D_idx]

        if kv_cache["k"] is None:
            k_all, v_all, ik_all = k_new, v_new, ik_new
            offset = 0
        else:
            offset = kv_cache["k"].shape[1]
            k_all = np.concatenate([kv_cache["k"], k_new], axis=1)
            v_all = np.concatenate([kv_cache["v"], v_new], axis=1)
            ik_all = np.concatenate([kv_cache["ik"], ik_new], axis=1)
        kv_cache["k"] = k_all
        kv_cache["v"] = v_all
        kv_cache["ik"] = ik_all

        S_total = k_all.shape[1]
        q_pos = np.arange(offset, offset + L_q)[:, None]
        k_pos = np.arange(S_total)[None, :]
        causal = k_pos <= q_pos  # [L_q, S_total]

        if S_total > topk:
            iq = (
                _np_layer_norm(
                    normed_attn,
                    raw_np[f"{pm}.attention.indexer.q_input_norm.weight"],
                    raw_np[f"{pm}.attention.indexer.q_input_norm.bias"],
                    idx_eps,
                )
                @ raw_np[f"{pm}.attention.indexer.wq_b.weight"].T
            ).reshape(B, L_q, H_idx, D_idx)
            iw = (
                normed_attn @ raw_np[f"{pm}.attention.indexer.weights_proj.weight"].T
            ) * ((D_idx * H_idx) ** -0.5)
            # scores: [B, L_q, S_total]
            dots = np.maximum(np.einsum("blhd,bsd->blhs", iq, ik_all), 0.0)
            idx_scores = np.sum(dots * iw[..., None], axis=2)
            idx_scores = np.where(causal[None, :, :], idx_scores, -np.inf)
            eff_mask = np.zeros((B, L_q, S_total), dtype=bool)
            for b in range(B):
                for t in range(L_q):
                    top_idx = np.argpartition(idx_scores[b, t], -topk)[-topk:]
                    eff_mask[b, t, top_idx] = True
            eff_mask = eff_mask & causal[None, :, :]
        else:
            eff_mask = np.broadcast_to(causal[None, :, :], (B, L_q, S_total))

        scale = Dh ** -0.5
        # MQA: k_all is [B, S_total, 1, Dh]
        scores = np.einsum("blhd,bsd->bhls", q, k_all[:, :, 0, :]) * scale
        scores = np.where(eff_mask[:, None, :, :], scores, -1e9)
        scores = scores - np.max(scores, axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs = probs / np.sum(probs, axis=-1, keepdims=True)
        attn_out = np.einsum("bhls,bsd->blhd", probs, v_all[:, :, 0, :]).reshape(B, L_q, H * Dh)
        attn_out = attn_out @ raw_np[f"{pm}.attention.wo.weight"].T

        residual = residual + attn_out
        normed_ffn = _np_rms_norm(residual, raw_np[f"{pm}.ffn_norm.weight"], eps)

        if mtp.get("is_moe", True):
            routed_in = (
                _np_rms_norm(shortcut_in, raw_np[f"{pm}.shortcut_moe_pre_norm.weight"], eps)
                if shortcut_in is not None
                else normed_ffn
            )
            r_logits = routed_in @ raw_np[f"{pm}.gate.weight"].T
            r_scores = _np_sigmoid(r_logits)
            r_keys = r_scores + raw_np[f"{pm}.router_biases"]
            top_ids = np.argsort(-r_keys, axis=-1)[..., :K_top]
            top_w = np.take_along_axis(r_scores, top_ids, axis=-1)
            top_w = (top_w / np.sum(top_w, axis=-1, keepdims=True)) * routed_scale

            latent_in = routed_in @ raw_np[f"{pm}.routed_expert_down_proj.weight"].T
            routed_lat = np.zeros_like(latent_in)
            for b in range(B):
                for t in range(L_q):
                    for k_i in range(K_top):
                        e = int(top_ids[b, t, k_i])
                        if mxfp4:
                            w1 = _np_dequant_mxfp4(
                                raw_np[f"{pm}.experts.{e}.w1.weight"],
                                raw_np[f"{pm}.experts.{e}.w1.weight_scale"],
                            )
                            w2 = _np_dequant_mxfp4(
                                raw_np[f"{pm}.experts.{e}.w2.weight"],
                                raw_np[f"{pm}.experts.{e}.w2.weight_scale"],
                            )
                        else:
                            w1 = raw_np[f"{pm}.experts.{e}.w1.weight"]
                            w2 = raw_np[f"{pm}.experts.{e}.w2.weight"]
                        he = _np_clamped_relu2(latent_in[b, t] @ w1.T, clamp_scale)
                        ye = he @ w2.T
                        routed_lat[b, t] += top_w[b, t, k_i] * ye
            routed_lat = _np_rms_norm(routed_lat, raw_np[f"{pm}.routed_expert_norm.weight"], eps)
            routed_out = routed_lat @ raw_np[f"{pm}.routed_expert_up_proj.weight"].T

            shared_h = _np_clamped_relu2(
                normed_ffn @ raw_np[f"{pm}.shared_experts.w1.weight"].T, clamp_scale
            )
            shared_out = shared_h @ raw_np[f"{pm}.shared_experts.w2.weight"].T
            x = routed_out + shared_out
        else:
            fh = _np_clamped_relu2(normed_ffn @ raw_np[f"{pm}.ffn.ffn.w1.weight"].T, clamp_scale)
            x = fh @ raw_np[f"{pm}.ffn.ffn.w2.weight"].T

    out_hidden = _np_rms_norm(x + residual, raw_np["mtp_norm.weight"], eps)
    logits = out_hidden @ raw_np["output.weight"].T
    return logits, out_hidden


def _build_patched_model(
    params: Dict[str, Any],
    *,
    mtp_enabled: bool = True,
    depth: int = 3,
    fixed: bool = False,
    dtype: mx.Dtype = mx.float32,
    seed: int = 42,
    include_mtp_weights: bool = True,
) -> Tuple[Model, Dict[str, np.ndarray]]:
    apply_mistral_large5_patch()
    assert apply_mlx_lm_mtp_patch()
    prev_active = is_mtp_active()
    try:
        set_mtp_active(mtp_enabled)
        set_mtp_depth(depth, fixed=fixed)
        args = ModelArgs.from_dict(params)
        model = Model(args)
        mx_weights, raw_np = _build_native_weights(
            params, seed=seed, dtype=dtype, include_mtp=include_mtp_weights
        )
        sanitized = model.sanitize(mx_weights)
        model.load_weights(list(sanitized.items()), strict=True)
        model.eval()
        mx.eval(model.parameters())
        return model, raw_np
    finally:
        set_mtp_active(prev_active)


# ---------------------------------------------------------------------------
# 1. Config, Discovery, Admin & Pre-load Gating Tests
# ---------------------------------------------------------------------------


def test_config_and_discovery_gates_synthetic(tmp_path: Path) -> None:
    params = _make_mini_params(with_mtp=True)
    norm = normalize_params_dict(params)
    assert norm["mtp_num_hidden_layers"] == 1
    assert norm["mtp_depth"] == 3
    assert norm["mtp_norm_strategy"] == "megatron"
    assert norm["mtp_is_moe"] is True
    assert norm["mtp_shortcut_moe"] is True
    assert norm["mtp_index_topk"] == 8
    assert norm["mtp_index_n_heads"] == 4
    assert norm["mtp_index_head_dim"] == 32
    assert norm["mtp_indexer_norm_eps"] == pytest.approx(1e-6)
    assert _has_mtp_heads(norm) is True
    assert _has_mtp_heads(params) is True
    assert _is_mtp_compatible(norm, "mistral_large5") is True

    # Native checkpoint directory WITH consolidated.safetensors.index.json containing mtp_*
    ckpt = tmp_path / "NemoChonk-WithMTP"
    ckpt.mkdir()
    (ckpt / "params.json").write_text(json.dumps(params), encoding="utf-8")
    (ckpt / "consolidated.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {},
                "weight_map": {
                    "tok_embeddings.weight": "consolidated-00001-of-00001.safetensors",
                    "mtp_linear.weight": "consolidated-00001-of-00001.safetensors",
                    "mtp_layers.0.attention.wq.weight": "consolidated-00001-of-00001.safetensors",
                },
            }
        ),
        encoding="utf-8",
    )
    assert _checkpoint_has_mtp_weights(ckpt) is True
    assert lightning_mtp_supported(ckpt) is True
    ok, reason = _mtp_compat_for_model({"model_path": str(ckpt)})
    assert ok is True, reason

    # Native checkpoint directory WITHOUT mtp_* tensors in index
    ckpt_no_mtp = tmp_path / "NemoChonk-NoMTP"
    ckpt_no_mtp.mkdir()
    (ckpt_no_mtp / "params.json").write_text(json.dumps(params), encoding="utf-8")
    (ckpt_no_mtp / "consolidated.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {},
                "weight_map": {
                    "tok_embeddings.weight": "consolidated-00001-of-00001.safetensors",
                },
            }
        ),
        encoding="utf-8",
    )
    assert _checkpoint_has_mtp_weights(ckpt_no_mtp) is False
    assert lightning_mtp_supported(ckpt_no_mtp) is False
    ok2, reason2 = _mtp_compat_for_model({"model_path": str(ckpt_no_mtp)})
    assert ok2 is False
    assert reason2

    # Pre-load patch wiring
    prev_active = is_mtp_active()
    try:
        maybe_apply_pre_load_patches(
            str(ckpt),
            model_settings=SimpleNamespace(mtp_enabled=True, mtp_adaptive_max_depth=None, mtp_fixed_depth=None),
        )
        assert is_mtp_active() is True
    finally:
        set_mtp_active(prev_active)


# ---------------------------------------------------------------------------
# 2. Real 95B Checkpoint Read-Only Key Coverage & Gating Check
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not (REAL_NEMOCHONK_DIR / "consolidated.safetensors.index.json").is_file(),
    reason="Real 95B NemoChonk checkpoint not present locally",
)
def test_real_95b_mtp_key_coverage_and_gates() -> None:
    """Strictly read-only check against the real 95B params.json & safetensors index."""
    cfg = load_mistral_large5_config(REAL_NEMOCHONK_DIR)
    assert cfg["mtp_num_hidden_layers"] == 1
    assert cfg["mtp_depth"] == 3
    assert cfg["mtp_norm_strategy"] == "megatron"
    assert cfg["mtp_is_moe"] is True
    assert cfg["mtp_shortcut_moe"] is True
    assert cfg["mtp_index_topk"] == 2048
    assert cfg["mtp_index_n_heads"] == 4
    assert cfg["mtp_index_head_dim"] == 128

    assert _checkpoint_has_mtp_weights(REAL_NEMOCHONK_DIR) is True
    assert lightning_mtp_supported(REAL_NEMOCHONK_DIR) is True
    ok, reason = _mtp_compat_for_model({"model_path": str(REAL_NEMOCHONK_DIR)})
    assert ok is True, reason

    wm = json.loads(
        (REAL_NEMOCHONK_DIR / "consolidated.safetensors.index.json").read_text()
    )["weight_map"]
    mtp_raw_keys = [k for k in wm if k.startswith("mtp")]
    assert len(mtp_raw_keys) == 2081

    # Verify every single one of the 2,081 real keys maps cleanly with zero orphans
    mapped_non_expert: set[str] = set()
    expert_slots: Dict[Tuple[int, str, str], set[int]] = {}
    dropped_qscales = 0

    for k in mtp_raw_keys:
        m = map_ml5_mtp_weight_name(k, shortcut_moe=True)
        if m is None:
            assert k.endswith(".qscale_weight"), f"Unexpected dropped key: {k}"
            dropped_qscales += 1
            continue
        if ".mlp.experts." in m:
            parts = m.split(".")
            # mtp.layers.{idx}.mlp.experts.{eid}.{w1|w2}.{weight|weight_scale}
            layer_idx = int(parts[2])
            eid = int(parts[5])
            proj = parts[6]
            kind = parts[7]
            expert_slots.setdefault((layer_idx, proj, kind), set()).add(eid)
        else:
            mapped_non_expert.add(m)

    assert dropped_qscales == 8
    assert len(mapped_non_expert) == 25
    assert set(expert_slots.keys()) == {
        (0, "w1", "weight"),
        (0, "w1", "weight_scale"),
        (0, "w2", "weight"),
        (0, "w2", "weight_scale"),
    }
    for slot, eids in expert_slots.items():
        assert eids == set(range(512)), f"Missing expert IDs in {slot}"

    # Expected full parameter key set after stacking
    expected_keys = mapped_non_expert | {
        "mtp.layers.0.mlp.experts.w1.weight",
        "mtp.layers.0.mlp.experts.w1.scales",
        "mtp.layers.0.mlp.experts.w2.weight",
        "mtp.layers.0.mlp.experts.w2.scales",
    }

    # Construct a tiny MistralLarge5MTP (uses < 1 MB RAM) and verify 100% key match!
    tiny_args = ModelArgs.from_dict(_make_mini_params(with_mtp=True, mxfp4=True))
    tiny_mtp = MistralLarge5MTP(tiny_args)
    actual_keys = {f"mtp.{k}" for k, _ in tree_flatten(tiny_mtp.parameters())}
    assert actual_keys == expected_keys, (
        f"Missing: {expected_keys - actual_keys}, Extra: {actual_keys - expected_keys}"
    )


# ---------------------------------------------------------------------------
# 3. Numerical Parity vs Pure-NumPy Reference (Dense, Sparse top-k, Chain & Trim)
# ---------------------------------------------------------------------------


def test_mtp_numerical_parity_dense_sparse_and_trim() -> None:
    """Verify MLX MistralLarge5MTP matches pure-NumPy reference across prime, chain, sparse & trim."""
    params = _make_mini_params(topk=6, mtp_topk=6, mxfp4=True, with_mtp=True)
    model, raw_np = _build_patched_model(
        params, mtp_enabled=True, depth=3, dtype=mx.float32, seed=7
    )
    assert hasattr(model, "mtp")
    assert model._omlx_mtp_decode_enabled is True
    assert model._omlx_mtp_chain is True
    assert model._omlx_mtp_head_hidden_normed is True

    rng = np.random.default_rng(123)
    D = params["dim"]
    V = params["vocab_size"]

    mtp_cache = model.make_mtp_cache()
    assert len(mtp_cache) == 1 and isinstance(mtp_cache[0], DSAKVCache)
    np_cache: Dict[str, Optional[np.ndarray]] = {"k": None, "v": None, "ik": None}

    # Phase 1: Multi-token prompt-priming fold (L=5 <= topk=6, dense path)
    h0 = rng.standard_normal((1, 5, D)).astype(np.float32) * 0.2
    t0 = rng.integers(0, V, size=(1, 5), dtype=np.int32)
    ref_logits0, ref_h0 = _np_mtp_step_reference(raw_np, params, h0, t0, np_cache)
    mlx_logits0, mlx_h0 = model.mtp_forward(
        mx.array(h0), mx.array(t0), mtp_cache, return_hidden=True
    )
    mx.eval(mlx_logits0, mlx_h0)
    assert mtp_cache[0].offset == 5
    np.testing.assert_allclose(np.array(mlx_h0), ref_h0, atol=2e-3, rtol=2e-3)
    np.testing.assert_allclose(np.array(mlx_logits0), ref_logits0, atol=2e-3, rtol=2e-3)

    # Phase 2: Sequential depth-3 chained drafting crossing topk=6 -> S=6, 7, 8 (sparse DSA path!)
    cur_h_mlx = mlx_h0[:, -1:, :]
    cur_h_np = ref_h0[:, -1:, :]
    saved_offset = mtp_cache[0].offset
    saved_np_cache = {k: v.copy() for k, v in np_cache.items()}

    for step in range(3):
        tok_id = int(np.argmax(ref_logits0[0, -1])) if step == 0 else int(np.argmax(ref_logits_j[0, -1]))
        tok_np = np.array([[tok_id]], dtype=np.int32)
        ref_logits_j, ref_h_j = _np_mtp_step_reference(raw_np, params, cur_h_np, tok_np, np_cache)
        mlx_logits_j, mlx_h_j = model.mtp_forward(
            cur_h_mlx, mx.array(tok_np), mtp_cache, return_hidden=True
        )
        mx.eval(mlx_logits_j, mlx_h_j)
        assert mtp_cache[0].offset == saved_offset + step + 1
        np.testing.assert_allclose(np.array(mlx_h_j), ref_h_j, atol=3e-3, rtol=3e-3)
        np.testing.assert_allclose(np.array(mlx_logits_j), ref_logits_j, atol=3e-3, rtol=3e-3)
        cur_h_mlx = mlx_h_j[:, -1:, :]
        cur_h_np = ref_h_j[:, -1:, :]

    # Phase 3: Trim all 3 speculative entries from DSAKVCache and verify exact re-run!
    trimmed = mtp_cache[0].trim(3)
    assert trimmed == 3
    assert mtp_cache[0].offset == saved_offset

    # Run a new committed token from offset=5 and compare against clean np_cache at offset=5
    h_commit = rng.standard_normal((1, 2, D)).astype(np.float32) * 0.2
    t_commit = rng.integers(0, V, size=(1, 2), dtype=np.int32)
    ref_logits_c, ref_h_c = _np_mtp_step_reference(
        raw_np, params, h_commit, t_commit, saved_np_cache
    )
    mlx_logits_c, mlx_h_c = model.mtp_forward(
        mx.array(h_commit), mx.array(t_commit), mtp_cache, return_hidden=True, logits_keep=1
    )
    mx.eval(mlx_logits_c, mlx_h_c)
    assert mtp_cache[0].offset == saved_offset + 2
    assert mlx_logits_c.shape == (1, 1, V)
    np.testing.assert_allclose(np.array(mlx_h_c), ref_h_c, atol=2e-3, rtol=2e-3)
    np.testing.assert_allclose(np.array(mlx_logits_c), ref_logits_c[:, -1:, :], atol=2e-3, rtol=2e-3)


def test_mtp_disabled_and_stripped_checkpoint_behavior() -> None:
    params = _make_mini_params(with_mtp=True)

    # 1. mtp_enabled=False -> no .mtp attached, sanitize strips mtp_* keys cleanly
    model_off, _ = _build_patched_model(params, mtp_enabled=False, seed=11)
    assert not hasattr(model_off, "mtp")
    assert model_off._omlx_mtp_decode_enabled is False
    assert model_off.make_mtp_cache() == []

    # 2. mtp_enabled=True but checkpoint stripped mtp_* -> gracefully detaches .mtp
    model_stripped, _ = _build_patched_model(
        params, mtp_enabled=True, include_mtp_weights=False, seed=11
    )
    assert not hasattr(model_stripped, "mtp")
    assert model_stripped._omlx_mtp_decode_enabled is False


# ---------------------------------------------------------------------------
# 4. Hybrid Backbone Partial Rollback Exactness (GDP ArraysCache + DSA Cache)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_batch_dsa", [False, True])
@pytest.mark.parametrize("accepted", [0, 1, 2, 3])
def test_hybrid_gdp_dsa_partial_rollback_exact(
    use_batch_dsa: bool, accepted: int
) -> None:
    """Verify mtp_partial_rollback leaves GDP + DSA caches exact for every accept count 0..3."""
    params = _make_mini_params(pattern="M-M*EMEM-", topk=6, mtp_topk=6, mxfp4=True)
    model, _ = _build_patched_model(
        params, mtp_enabled=True, depth=3, dtype=mx.float32, seed=99
    )

    prompt = mx.array([[3, 17, 42, 8, 91, 5, 12]], dtype=mx.int32)
    window = mx.array([[21, 55, 66, 77]], dtype=mx.int32)  # [confirmed, d1, d2, d3]
    next_tok = mx.array([[104]], dtype=mx.int32)

    def make_caches():
        caches = model.make_cache()
        if use_batch_dsa:
            caches = [
                BatchDSAKVCache.merge([c]) if isinstance(c, DSAKVCache) else c
                for c in caches
            ]
        return caches

    # Speculative path: prefill -> verify [confirmed, d1, d2, d3] -> rollback(accepted, 3) -> step(next_tok)
    spec_cache = make_caches()
    _ = model(prompt, cache=spec_cache)
    mx.eval([c.state for c in spec_cache])

    logits_v, hidden_v = model(window, cache=spec_cache, return_hidden=True, n_confirmed=1)
    mx.eval(logits_v, hidden_v)
    ok = model.mtp_partial_rollback(spec_cache, accepted=accepted, num_drafts=3)
    assert ok is True

    spec_next = model(next_tok, cache=spec_cache)
    mx.eval(spec_next)

    # Reference path: prefill -> ONLY kept prefix [confirmed, d1..d_accepted] -> step(next_tok)
    ref_cache = make_caches()
    _ = model(prompt, cache=ref_cache)
    mx.eval([c.state for c in ref_cache])

    kept = window[:, : 1 + accepted]
    _ = model(kept, cache=ref_cache)
    mx.eval([c.state for c in ref_cache])

    ref_next = model(next_tok, cache=ref_cache)
    mx.eval(ref_next)

    # Verify cache offsets match on every DSA layer
    for sc, rc in zip(spec_cache, ref_cache):
        if isinstance(sc, (DSAKVCache, BatchDSAKVCache)):
            assert sc.size() == rc.size()
            sk, sv, sik = sc.fetch()
            rk, rv, rik = rc.fetch()
            np.testing.assert_allclose(np.array(sk), np.array(rk), atol=1e-4, rtol=1e-4)
            np.testing.assert_allclose(np.array(sv), np.array(rv), atol=1e-4, rtol=1e-4)
            np.testing.assert_allclose(np.array(sik), np.array(rik), atol=1e-4, rtol=1e-4)

    np.testing.assert_allclose(
        np.array(spec_next), np.array(ref_next), atol=2e-4, rtol=2e-4
    )


# ---------------------------------------------------------------------------
# 5. End-to-End BatchGenerator Greedy Speculative Decoding Losslessness
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fixed_depth", [True, False])
def test_batch_generator_mtp_greedy_lossless(fixed_depth: bool) -> None:
    """Run real mlx_lm.generate.BatchGenerator with MTP OFF vs ON and assert identical greedy tokens."""
    from mlx_lm.generate import BatchGenerator

    params = _make_mini_params(pattern="M-M*EMEM-", topk=12, mtp_topk=12, mxfp4=True)
    prompt = [1, 10, 22, 35, 48, 59, 71, 83]
    max_tokens = 18

    def run_gen(model: Model) -> Tuple[List[int], Any]:
        gen = BatchGenerator(
            model,
            sampler=lambda lp: mx.argmax(lp, axis=-1),
            stop_tokens={2},
            completion_batch_size=4,
            max_tokens=max_tokens,
        )
        uids = gen.insert([prompt], max_tokens=[max_tokens])
        uid = uids[0]
        tokens: List[int] = []
        mtp_state = None
        try:
            for _ in range(max_tokens + 32):
                prompt_resps, gen_resps = gen.next()
                gb = getattr(gen, "_generation_batch", None)
                if gb is not None and getattr(gb, "_omlx_mtp_state", None) is not None:
                    mtp_state = gb._omlx_mtp_state
                if not prompt_resps and not gen_resps:
                    break
                for r in gen_resps:
                    if r.uid == uid:
                        tokens.append(int(r.token))
        finally:
            gen.close()
        return tokens, mtp_state

    model_off, _ = _build_patched_model(
        params, mtp_enabled=False, dtype=mx.float32, seed=2026
    )
    baseline_tokens, off_state = run_gen(model_off)
    assert off_state is None
    assert len(baseline_tokens) > 0

    model_on, _ = _build_patched_model(
        params,
        mtp_enabled=True,
        depth=3,
        fixed=fixed_depth,
        dtype=mx.float32,
        seed=2026,
    )
    mtp_tokens, on_state = run_gen(model_on)

    assert on_state is not None, "BatchGenerator did not activate Lightning MTP!"
    assert on_state.stats.cycles > 0
    assert on_state.head_history_primed is True
    assert mtp_tokens == baseline_tokens, (
        f"Greedy MTP output diverged!\nMTP:  {mtp_tokens}\nBase: {baseline_tokens}"
    )


def test_batch_generator_mtp_mixed_accept_partial_and_reject() -> None:
    """Force full accepts, partial accepts, and rejects inside BatchGenerator and verify exact output."""
    from mlx_lm.generate import BatchGenerator

    params = _make_mini_params(pattern="M-M*EMEM-", topk=12, mtp_topk=12, mxfp4=True)
    prompt = [1, 10, 22, 35, 48, 59, 71, 83]
    max_tokens = 20

    def run_gen(model: Model) -> Tuple[List[int], Any]:
        gen = BatchGenerator(
            model,
            sampler=lambda lp: mx.argmax(lp, axis=-1),
            stop_tokens={2},
            completion_batch_size=4,
            max_tokens=max_tokens,
        )
        uids = gen.insert([prompt], max_tokens=[max_tokens])
        uid = uids[0]
        tokens: List[int] = []
        mtp_state = None
        try:
            for _ in range(max_tokens + 32):
                prompt_resps, gen_resps = gen.next()
                gb = getattr(gen, "_generation_batch", None)
                if gb is not None and getattr(gb, "_omlx_mtp_state", None) is not None:
                    mtp_state = gb._omlx_mtp_state
                if not prompt_resps and not gen_resps:
                    break
                for r in gen_resps:
                    if r.uid == uid:
                        tokens.append(int(r.token))
        finally:
            gen.close()
        return tokens, mtp_state

    model_off, _ = _build_patched_model(
        params, mtp_enabled=False, dtype=mx.float32, seed=3030
    )
    baseline_tokens, _ = run_gen(model_off)
    assert len(baseline_tokens) == max_tokens

    # Run MTP ON (depth=3, fixed=True) with a wrapper around mtp_forward that runs
    # the real MistralLarge5MTP + DSAKVCache, then steers logits to exercise:
    # - full accept (3/3)
    # - partial accept (1/3)
    # - full reject (0/3)
    model_on, _ = _build_patched_model(
        params, mtp_enabled=True, depth=3, fixed=True, dtype=mx.float32, seed=3030
    )
    orig_mtp_forward = model_on.mtp_forward
    V = params["vocab_size"]
    # Map each token's position in baseline_tokens (next_id -> index in baseline_tokens)
    pos_cursor = {"idx": 0, "cycle_step": 0, "mode": 0}

    def guided_mtp_forward(
        hidden_states, next_token_ids, mtp_cache, return_hidden=False, logits_keep=0
    ):
        res = orig_mtp_forward(
            hidden_states,
            next_token_ids,
            mtp_cache,
            return_hidden=return_hidden,
            logits_keep=logits_keep,
        )
        if not return_hidden:
            return res
        logits, out_h = res
        mx.eval(next_token_ids)
        last_tok = int(next_token_ids[0, -1].item())
        # Detect start of a new draft cycle (logits_keep == 1) vs chained step (logits_keep == 0)
        if logits_keep == 1:
            # Find where last_tok is in baseline_tokens from current cursor
            for cand in range(pos_cursor["idx"], len(baseline_tokens)):
                if baseline_tokens[cand] == last_tok:
                    pos_cursor["idx"] = cand + 1
                    break
            pos_cursor["cycle_step"] = 0
            pos_cursor["mode"] = (pos_cursor["mode"] + 1) % 3
        else:
            pos_cursor["cycle_step"] += 1

        step = pos_cursor["cycle_step"]
        target_pos = pos_cursor["idx"] + step
        mode = pos_cursor["mode"]
        # mode 1 -> accept all 3; mode 2 -> accept 1 then reject; mode 0 -> reject all
        want_match = (mode == 1) or (mode == 2 and step == 0)
        if target_pos < len(baseline_tokens):
            true_tok = baseline_tokens[target_pos]
            chosen = true_tok if want_match else ((true_tok + 1) % V)
            if chosen == 2:
                chosen = 3
            steered = np.full(logits.shape, -10.0, dtype=np.float32)
            steered[:, -1, chosen] = 10.0
            logits = mx.array(steered, dtype=logits.dtype)
        return logits, out_h

    model_on.mtp_forward = guided_mtp_forward
    mtp_tokens, on_state = run_gen(model_on)

    assert on_state is not None
    assert on_state.stats.cycles > 0
    assert on_state.stats.accepts > 0, "Expected at least one accepted draft"
    assert on_state.stats.rejects > 0, "Expected at least one rejected draft"
    assert mtp_tokens == baseline_tokens


def test_mtp_bf16_mxfp4_parity() -> None:
    """Verify BF16 trunk + OCP MXFP4 experts (matching real 95B dtypes) parity & trim."""
    params = _make_mini_params(topk=6, mtp_topk=6, mxfp4=True, with_mtp=True)
    model, raw_np = _build_patched_model(
        params, mtp_enabled=True, depth=3, dtype=mx.bfloat16, seed=77
    )
    rng = np.random.default_rng(77)
    D = params["dim"]
    V = params["vocab_size"]
    mtp_cache = model.make_mtp_cache()
    np_cache: Dict[str, Optional[np.ndarray]] = {"k": None, "v": None, "ik": None}

    h = rng.standard_normal((1, 8, D)).astype(np.float32) * 0.2
    t = rng.integers(0, V, size=(1, 8), dtype=np.int32)
    ref_logits, ref_h = _np_mtp_step_reference(raw_np, params, h, t, np_cache)
    mlx_logits, mlx_h = model.mtp_forward(
        mx.array(h, dtype=mx.bfloat16), mx.array(t), mtp_cache, return_hidden=True
    )
    mx.eval(mlx_logits, mlx_h)
    assert mlx_logits.dtype == mx.float32  # unemb_logits_in_fp32=True
    assert mtp_cache[0].offset == 8
    # BF16 tolerance
    np.testing.assert_allclose(
        np.array(mlx_h.astype(mx.float32)), ref_h, atol=5e-2, rtol=5e-2
    )
    np.testing.assert_allclose(
        np.array(mlx_logits), ref_logits, atol=5e-2, rtol=5e-2
    )


# ---------------------------------------------------------------------------
# 6. Converted --trunk-bits 8 (QuantizedLinear/QuantizedEmbedding) + MXFP4 MTP
# ---------------------------------------------------------------------------


def _export_converted_8bit_checkpoint(
    dst_dir: Path,
    params: Dict[str, Any],
    *,
    seed: int = 808,
    group_size: int = 64,
    bits: int = 8,
) -> Dict[str, Any]:
    """Export a pre-mapped MLX checkpoint with 8-bit affine trunk + lossless MXFP4 experts."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    cfg = normalize_params_dict(params)
    cfg["quantization"] = {"group_size": group_size, "bits": bits, "mode": "affine"}
    cfg["quantization_config"] = dict(cfg["quantization"])

    # Sanitize raw synthetic weights (trunk + MTP) using the patched model to get exact MLX keys
    model_tmp, _ = _build_patched_model(
        params, mtp_enabled=True, depth=3, dtype=mx.bfloat16, seed=seed
    )
    mx_weights, _ = _build_native_weights(
        params, seed=seed, dtype=mx.bfloat16, include_mtp=True
    )
    sanitized = model_tmp.sanitize(mx_weights)

    # Sensitive projections kept in BF16/FP32 (matching convert.py contract #62/#65)
    unquant_suffixes = (
        ".gate.weight",
        ".w_decay.weight",
        ".w_beta.weight",
        ".conv1d.weight",
        ".indexer.weights_proj.weight",
    )

    exported: Dict[str, mx.array] = {}
    for k, v in sanitized.items():
        if (
            k.endswith(".weight")
            and ".mlp.experts." not in k
            and v.ndim == 2
            and v.shape[-1] % group_size == 0
            and not k.endswith(unquant_suffixes)
        ):
            stem = k[: -len(".weight")]
            wq, sc, bi = mx.quantize(v, group_size=group_size, bits=bits, mode="affine")
            exported[f"{stem}.weight"] = wq
            exported[f"{stem}.scales"] = sc
            exported[f"{stem}.biases"] = bi
        else:
            exported[k] = v

    shard_name = "model-00001-of-00001.safetensors"
    mx.save_safetensors(str(dst_dir / shard_name), exported)
    index = {
        "metadata": {},
        "weight_map": {k: shard_name for k in sorted(exported)},
    }
    (dst_dir / "model.safetensors.index.json").write_text(
        json.dumps(index), encoding="utf-8"
    )
    (dst_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    return cfg


def test_converted_8bit_trunk_mxfp4_experts_load_model_and_mtp_lossless(
    tmp_path: Path,
) -> None:
    """Verify --trunk-bits 8 + MXFP4 checkpoint loads via mlx_lm.utils.load_model and runs lossless MTP."""
    import mlx.nn as nn
    import mlx_lm.utils as lu
    from mlx_lm.generate import BatchGenerator

    from omlx.patches.mistral_large5.model import MXFP4SwitchLinear

    params = _make_mini_params(pattern="M-M*EMEM-", topk=12, mtp_topk=12, mxfp4=True)
    ckpt_dir = tmp_path / "NemoChonk-8bit-Trunk"
    cfg = _export_converted_8bit_checkpoint(ckpt_dir, params, seed=808)

    # 1. Discovery / admin / model_loading MTP compatibility gates
    assert _has_mtp_heads(cfg) is True
    assert _is_mtp_compatible(cfg, "mistral_large5") is True
    assert _checkpoint_has_mtp_weights(ckpt_dir) is True
    assert lightning_mtp_supported(ckpt_dir) is True
    ok, reason = _mtp_compat_for_model({"model_path": str(ckpt_dir)})
    assert ok is True, reason

    apply_mistral_large5_patch()
    assert apply_mlx_lm_mtp_patch()

    prompt = [1, 10, 22, 35, 48, 59, 71, 83]
    max_tokens = 16

    def run_gen(model: Model) -> Tuple[List[int], Any]:
        gen = BatchGenerator(
            model,
            sampler=lambda lp: mx.argmax(lp, axis=-1),
            stop_tokens={2},
            completion_batch_size=4,
            max_tokens=max_tokens,
        )
        uids = gen.insert([prompt], max_tokens=[max_tokens])
        uid = uids[0]
        tokens: List[int] = []
        mtp_state = None
        try:
            for _ in range(max_tokens + 32):
                prompt_resps, gen_resps = gen.next()
                gb = getattr(gen, "_generation_batch", None)
                if gb is not None and getattr(gb, "_omlx_mtp_state", None) is not None:
                    mtp_state = gb._omlx_mtp_state
                if not prompt_resps and not gen_resps:
                    break
                for r in gen_resps:
                    if r.uid == uid:
                        tokens.append(int(r.token))
        finally:
            gen.close()
        return tokens, mtp_state

    prev_active = is_mtp_active()
    try:
        # 2. Load with MTP OFF via mlx_lm.utils.load_model (strict=True)
        set_mtp_active(False)
        model_off, _ = lu.load_model(ckpt_dir, strict=True)
        assert not hasattr(model_off, "mtp")
        assert isinstance(model_off.lm_head, nn.QuantizedLinear)
        assert isinstance(model_off.model.embed_tokens, nn.QuantizedEmbedding)
        # Verify MXFP4 routed experts stayed MXFP4SwitchLinear (never double-quantized)
        moe_layer = next(l for l in model_off.layers if l.is_moe)
        assert isinstance(moe_layer.mlp.experts.w1, MXFP4SwitchLinear)
        assert moe_layer.mlp.experts.w1.mode == "mxfp4"
        assert isinstance(moe_layer.mlp.gate, nn.Linear)
        assert not isinstance(moe_layer.mlp.gate, nn.QuantizedLinear)
        baseline_tokens, off_state = run_gen(model_off)
        assert off_state is None
        assert len(baseline_tokens) > 0

        # 3. Load with MTP ON via mlx_lm.utils.load_model (strict=True)
        set_mtp_active(True)
        set_mtp_depth(3, fixed=True)
        model_on, _ = lu.load_model(ckpt_dir, strict=True)
        assert hasattr(model_on, "mtp")
        assert model_on._omlx_mtp_decode_enabled is True
        assert model_on._omlx_mtp_chain is True
        assert isinstance(model_on.lm_head, nn.QuantizedLinear)
        assert isinstance(model_on.model.embed_tokens, nn.QuantizedEmbedding)
        assert isinstance(model_on.mtp.eagle_linear, nn.QuantizedLinear)
        assert model_on.mtp.eagle_linear.bits == 8
        assert model_on.mtp.eagle_linear.group_size == 64

        mtp_layer0 = model_on.mtp.layers[0]
        assert isinstance(mtp_layer0.self_attn.wq, nn.QuantizedLinear)
        assert isinstance(mtp_layer0.self_attn.indexer.wq_b, nn.QuantizedLinear)
        assert not isinstance(mtp_layer0.self_attn.indexer.weights_proj, nn.QuantizedLinear)
        assert isinstance(mtp_layer0.mlp.routed_expert_down_proj, nn.QuantizedLinear)
        assert isinstance(mtp_layer0.mlp.shared_experts.w1, nn.QuantizedLinear)
        assert not isinstance(mtp_layer0.mlp.gate, nn.QuantizedLinear)
        assert isinstance(mtp_layer0.mlp.experts.w1, MXFP4SwitchLinear)
        assert isinstance(mtp_layer0.mlp.experts.w2, MXFP4SwitchLinear)
        assert mtp_layer0.mlp.experts.w1.mode == "mxfp4"
        assert mtp_layer0.mlp.experts.w1.bits == 4

        # Verify mtp_forward returns FP32 logits (unemb_logits_in_fp32=True)
        mtp_cache = model_on.make_mtp_cache()
        h_test = mx.zeros((1, 2, params["dim"]), dtype=mx.bfloat16)
        t_test = mx.array([[10, 22]], dtype=mx.int32)
        mtp_logits, mtp_h = model_on.mtp_forward(
            h_test, t_test, mtp_cache, return_hidden=True, logits_keep=1
        )
        mx.eval(mtp_logits, mtp_h)
        assert mtp_logits.shape == (1, 1, params["vocab_size"])
        assert mtp_logits.dtype == mx.float32
        assert mtp_cache[0].offset == 2

        # 4. End-to-end BatchGenerator lossless greedy decoding on 8-bit trunk + MXFP4
        mtp_tokens, on_state = run_gen(model_on)
        assert on_state is not None, "BatchGenerator did not activate MTP on 8-bit trunk!"
        assert on_state.stats.cycles > 0
        assert on_state.head_history_primed is True
        assert mtp_tokens == baseline_tokens, (
            f"8-bit trunk greedy MTP diverged!\nMTP:  {mtp_tokens}\nBase: {baseline_tokens}"
        )
    finally:
        set_mtp_active(prev_active)


# ---------------------------------------------------------------------------
# 7. Projection-Free GDP State-Only Rollback (Zero Weight Re-Read + 95B Kernel)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("decay_lb", [None, -0.5])
@pytest.mark.parametrize("keep", [1, 2, 3])
def test_projection_free_gdp_rollback_95b_dims_exact_and_zero_proj(
    decay_lb: Optional[float], keep: int
) -> None:
    """Verify projection-free mega-kernel GDP rollback reads zero projection weights and matches exact T=1 steps."""
    from mlx_lm.models.cache import ArraysCache

    from omlx.patches.mistral_large5.model import MistralGDPAttention
    from omlx.patches.mistral_large5.mtp import _replay_gdp_state_only

    apply_mistral_large5_patch()
    assert apply_mlx_lm_mtp_patch()
    assert getattr(Model.mtp_forward, "_omlx_head_cache_only", False) is True

    # Single small-H layer with exact 95B head dims (Dk=128, Dv=64, R=3, K_conv=4)
    args = ModelArgs(
        hidden_size=128,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=128,
        linear_value_head_dim=64,
        linear_conv_kernel_dim=4,
        linear_num_householder=3,
        linear_decay_lower_bound=decay_lb,
    )
    attn = MistralGDPAttention(args)
    attn.set_dtype(mx.bfloat16)
    mx.eval(attn.parameters())

    mx.random.seed(1234)
    x_prefill = (mx.random.normal((1, 5, 128)) * 0.1).astype(mx.bfloat16)
    x_win = (mx.random.normal((1, 4, 128)) * 0.1).astype(mx.bfloat16)
    mx.eval(x_prefill, x_win)

    # Speculative path: prefill -> verify window (n_confirmed=1) -> projection-free replay(keep)
    spec_cache = ArraysCache(size=2)
    _ = attn(x_prefill, mask=None, cache=spec_cache)
    mx.eval(spec_cache[0], spec_cache[1])

    _ = attn(x_win, mask=None, cache=spec_cache, n_confirmed=1)
    mx.eval(spec_cache[0], spec_cache[1])

    conv0, ssm0 = spec_cache.rollback_state
    _, _, _, proj_cap = spec_cache._mtp_draft_stash
    assert proj_cap is not None

    # Ensure _project_inputs is NOT called during replay!
    proj_calls = {"n": 0}
    orig_proj = attn._project_inputs

    def counting_proj(x):
        proj_calls["n"] += 1
        return orig_proj(x)

    attn._project_inputs = counting_proj
    spec_cache[0] = conv0
    spec_cache[1] = ssm0
    _replay_gdp_state_only(attn, proj_cap, conv0, ssm0, keep, spec_cache)
    mx.eval(spec_cache[0], spec_cache[1])
    assert proj_calls["n"] == 0, "Projection weights were re-read during GDP rollback!"

    # Reference path: prefill -> sequential T=1 steps on x_win[:, :keep]
    attn._project_inputs = orig_proj
    ref_cache = ArraysCache(size=2)
    _ = attn(x_prefill, mask=None, cache=ref_cache)
    for s in range(keep):
        _ = attn(x_win[:, s : s + 1, :], mask=None, cache=ref_cache)
    mx.eval(ref_cache[0], ref_cache[1])

    np.testing.assert_allclose(
        np.array(spec_cache[0].astype(mx.float32)),
        np.array(ref_cache[0].astype(mx.float32)),
        atol=5e-3,
        rtol=5e-3,
    )
    np.testing.assert_allclose(
        np.array(spec_cache[1]),
        np.array(ref_cache[1]),
        atol=5e-3,
        rtol=5e-3,
    )


# ---------------------------------------------------------------------------
# 8. Lossless Draft-Only Quantization (Q4 Draft lm_head + Q8 MTP Linears)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("depth", [3, 4, 5])
def test_lossless_fast_draft_q4_lm_head_and_q8_mtp_linears(depth: int) -> None:
    """Verify draft-only Q4 lm_head + Q8 MTP linears leave target 100% untouched & greedy lossless."""
    import mlx.nn as nn
    from mlx_lm.generate import BatchGenerator

    from omlx.patches.mistral_large5.model import MXFP4SwitchLinear
    from omlx.patches.mistral_large5.mtp import _get_draft_lm_head

    params = _make_mini_params(pattern="M-M*EMEM-", topk=12, mtp_topk=12, mxfp4=True)
    prompt = [1, 10, 22, 35, 48, 59, 71, 83]
    max_tokens = 18

    def run_gen(model: Model) -> Tuple[List[int], Any]:
        gen = BatchGenerator(
            model,
            sampler=lambda lp: mx.argmax(lp, axis=-1),
            stop_tokens={2},
            completion_batch_size=4,
            max_tokens=max_tokens,
        )
        uids = gen.insert([prompt], max_tokens=[max_tokens])
        uid = uids[0]
        tokens: List[int] = []
        mtp_state = None
        try:
            for _ in range(max_tokens + 32):
                prompt_resps, gen_resps = gen.next()
                gb = getattr(gen, "_generation_batch", None)
                if gb is not None and getattr(gb, "_omlx_mtp_state", None) is not None:
                    mtp_state = gb._omlx_mtp_state
                if not prompt_resps and not gen_resps:
                    break
                for r in gen_resps:
                    if r.uid == uid:
                        tokens.append(int(r.token))
        finally:
            gen.close()
        return tokens, mtp_state

    model_off, _ = _build_patched_model(
        params, mtp_enabled=False, dtype=mx.bfloat16, seed=4242
    )
    baseline_tokens, off_state = run_gen(model_off)
    assert off_state is None
    assert len(baseline_tokens) > 0

    model_on, _ = _build_patched_model(
        params, mtp_enabled=True, depth=depth, fixed=True, dtype=mx.bfloat16, seed=4242
    )
    # Opt in explicitly on tiny vocab=256 (engages automatically on real 95B vocab=262144)
    model_on._omlx_mtp_fast_draft = True
    orig_lm_head = model_on.lm_head
    orig_lm_head_weight_id = id(model_on.lm_head.weight)

    mtp_tokens, on_state = run_gen(model_on)

    # 1. Target lm_head and target trunk MUST remain 100% untouched BF16 nn.Linear!
    assert model_on.lm_head is orig_lm_head
    assert type(model_on.lm_head) is nn.Linear
    assert id(model_on.lm_head.weight) == orig_lm_head_weight_id
    assert model_on.lm_head.weight.dtype == mx.bfloat16
    assert type(model_on.model.embed_tokens) is nn.Embedding
    for layer in model_on.layers:
        if layer.is_moe:
            assert type(layer.mlp.shared_experts.w1) is nn.Linear
            assert type(layer.mlp.routed_expert_down_proj) is nn.Linear

    # 2. Draft-only Q4 lm_head cached outside model.parameters()
    draft_head = _get_draft_lm_head(model_on)
    assert isinstance(draft_head, nn.QuantizedLinear)
    assert draft_head.bits == 4
    assert draft_head.group_size == 64
    param_keys = {k for k, _ in tree_flatten(model_on.parameters())}
    assert "lm_head.scales" not in param_keys

    # 3. Draft-only MTP linears quantized to Q8 while sensitive layers & MXFP4 experts untouched
    assert isinstance(model_on.mtp.eagle_linear, nn.QuantizedLinear)
    assert model_on.mtp.eagle_linear.bits == 8
    l0 = model_on.mtp.layers[0]
    assert isinstance(l0.self_attn.wq, nn.QuantizedLinear)
    assert isinstance(l0.self_attn.indexer.wq_b, nn.QuantizedLinear)
    assert type(l0.self_attn.indexer.weights_proj) is nn.Linear
    assert isinstance(l0.mlp.routed_expert_down_proj, nn.QuantizedLinear)
    assert isinstance(l0.mlp.shared_experts.w1, nn.QuantizedLinear)
    assert type(l0.mlp.gate) is nn.Linear
    assert isinstance(l0.mlp.experts.w1, MXFP4SwitchLinear)
    assert l0.mlp.experts.w1.mode == "mxfp4"

    # 4. End-to-end 100% lossless greedy token identity!
    assert on_state is not None
    assert on_state.stats.cycles > 0
    assert on_state.head_history_primed is True
    assert mtp_tokens == baseline_tokens, (
        f"Fast-draft depth={depth} greedy MTP diverged!\n"
        f"MTP:  {mtp_tokens}\nBase: {baseline_tokens}"
    )


# ---------------------------------------------------------------------------
# 9. VLMModelAdapter Multimodal + Text-Only Lossless Lightning MTP Integration
# ---------------------------------------------------------------------------


def test_mlx_vlm_mtp_runtime_patch_scoped_for_mistral_large5() -> None:
    """Verify mistral_large5/nemochonk never trigger the unscoped mlx_vlm_mtp sweep."""
    from omlx.patches.mlx_vlm_mtp import (
        _RUNTIME_PATCHES_BY_TYPE,
        _patches_for,
        apply_mlx_vlm_mtp_runtime_patch,
    )

    for mt in ("mistral_large5", "nemochonk", "nemochonk_text"):
        assert _patches_for(mt, _RUNTIME_PATCHES_BY_TYPE, "runtime") == ()
        assert apply_mlx_vlm_mtp_runtime_patch(mt) is False


def test_model_call_inputs_embeds_and_skip_logits_with_mtp() -> None:
    """Verify wrapped Model.__call__ supports inputs_embeds alias and skip_logits=True."""
    params = _make_mini_params(pattern="M-M*EMEM-", topk=12, mtp_topk=12, mxfp4=True)
    model, _ = _build_patched_model(
        params, mtp_enabled=True, depth=3, dtype=mx.bfloat16, seed=5150
    )

    prompt = mx.array([[1, 10, 10, 12, 10, 13, 42, 7]], dtype=mx.int32)
    embeds = model.model.embed_tokens(prompt)
    mx.eval(embeds)

    # 1. inputs_embeds produces identical logits to input_embeddings and token IDs
    c_tok = model.make_cache()
    c_emb = model.make_cache()
    logits_tok = model(prompt, cache=c_tok)
    logits_emb = model(None, cache=c_emb, inputs_embeds=embeds)
    mx.eval(logits_tok, logits_emb)
    np.testing.assert_allclose(
        np.array(logits_emb), np.array(logits_tok), atol=1e-4, rtol=1e-4
    )

    # 2. skip_logits=True skips trunk lm_head while keeping hidden states, cache & priming exact
    c_skip = model.make_cache()
    proj_shapes: List[Tuple[int, ...]] = []
    orig_proj = model.project_logits

    def recording_proj(h):
        proj_shapes.append(tuple(h.shape))
        return orig_proj(h)

    model.project_logits = recording_proj
    h_chunk1 = model(prompt[:, :4], cache=c_skip, skip_logits=True)
    mx.eval(h_chunk1)
    assert h_chunk1.shape == (1, 4, params["dim"])
    # Trunk did NOT project the 4-token chunk (only prompt_priming built a lazy 1-token mtp_forward call)
    assert (1, 4, params["dim"]) not in proj_shapes

    proj_shapes.clear()
    logits_chunk2 = model(prompt[:, 4:], cache=c_skip, skip_logits=False)
    mx.eval(logits_chunk2)
    assert (1, 4, params["dim"]) in proj_shapes
    np.testing.assert_allclose(
        np.array(logits_chunk2), np.array(logits_tok[:, 4:, :]), atol=2e-2, rtol=2e-2
    )

    # 3. With inputs_embeds + skip_logits=True, zero calls to project_logits occur at all
    proj_shapes.clear()
    c_emb_skip = model.make_cache()
    h_emb1 = model(None, cache=c_emb_skip, inputs_embeds=embeds[:, :4, :], skip_logits=True)
    mx.eval(h_emb1)
    assert h_emb1.shape == (1, 4, params["dim"])
    assert proj_shapes == []


def test_vlm_model_adapter_multimodal_and_text_lossless_mtp() -> None:
    """Verify VLMModelAdapter runs lossless depth-3 MTP on both multimodal ([IMG]) and text prompts."""
    from mlx_lm.generate import BatchGenerator

    from omlx.models.vlm import VLMModelAdapter

    params = _make_mini_params(pattern="M-M*EMEM-", topk=12, mtp_topk=12, mxfp4=True)
    D = params["dim"]
    max_tokens = 16

    class _MiniVLMWrapper:
        """Minimal VLM container matching MistralLarge5VLMModel's VLMModelAdapter contract."""

        def __init__(self, lang: Model, img_features: mx.array) -> None:
            self.language_model = lang
            self.config = SimpleNamespace(
                model_type="mistral_large5",
                image_token_index=10,
                text_config=SimpleNamespace(model_type="mistral_large5"),
            )
            self._img_features = img_features

        def get_input_embeddings(self, input_ids: mx.array, pixel_values=None, **kwargs):
            del pixel_values, kwargs
            embeds = self.language_model.model.embed_tokens(input_ids)
            # Replace [IMG] (id=10) positions with synthetic vision features
            mask = (input_ids == 10)[..., None]
            # Broadcast deterministic vision feature pattern into [IMG] slots
            img_row = self._img_features[: input_ids.shape[1]][None, :, :]
            merged = mx.where(mask, img_row, embeds)
            return SimpleNamespace(inputs_embeds=merged)

        def make_cache(self):
            return self.language_model.make_cache()

        @property
        def layers(self):
            return self.language_model.layers

    mx.random.seed(777)
    # Prompt containing [IMG]=10, [IMG_BREAK]=12, [IMG_END]=13 plus text tokens
    mm_prompt = [1, 3, 10, 10, 12, 10, 10, 13, 42, 55, 67, 4]
    text_prompt = [1, 3, 22, 35, 48, 59, 71, 83, 91, 4]
    synth_img_feats = (mx.random.normal((len(mm_prompt), D)) * 0.15).astype(mx.bfloat16)
    mx.eval(synth_img_feats)

    def run_vlm_gen(
        adapter: VLMModelAdapter,
        prompt_ids: List[int],
        *,
        multimodal: bool,
    ) -> Tuple[List[int], Any]:
        if multimodal:
            emb_out = adapter.get_input_embeddings(
                mx.array([prompt_ids], dtype=mx.int32), pixel_values=mx.zeros((1,))
            )
            adapter.set_pending_embeddings(emb_out.inputs_embeds)
        gen = BatchGenerator(
            adapter,
            sampler=lambda lp: mx.argmax(lp, axis=-1),
            stop_tokens={2},
            completion_batch_size=4,
            max_tokens=max_tokens,
        )
        uids = gen.insert([prompt_ids], max_tokens=[max_tokens])
        uid = uids[0]
        tokens: List[int] = []
        mtp_state = None
        try:
            for _ in range(max_tokens + 32):
                prompt_resps, gen_resps = gen.next()
                gb = getattr(gen, "_generation_batch", None)
                if gb is not None and getattr(gb, "_omlx_mtp_state", None) is not None:
                    mtp_state = gb._omlx_mtp_state
                if not prompt_resps and not gen_resps:
                    break
                for r in gen_resps:
                    if r.uid == uid:
                        tokens.append(int(r.token))
        finally:
            gen.close()
            adapter.clear_pending_embeddings()
        return tokens, mtp_state

    # Build MTP-OFF and MTP-ON (depth=3, fixed=True, fast-draft Q4 lm_head + Q8 MTP) VLM adapters
    lang_off, _ = _build_patched_model(
        params, mtp_enabled=False, dtype=mx.bfloat16, seed=9090
    )
    adapter_off = VLMModelAdapter(_MiniVLMWrapper(lang_off, synth_img_feats))

    lang_on, _ = _build_patched_model(
        params, mtp_enabled=True, depth=3, fixed=True, dtype=mx.bfloat16, seed=9090
    )
    lang_on._omlx_mtp_fast_draft = True
    adapter_on = VLMModelAdapter(_MiniVLMWrapper(lang_on, synth_img_feats))

    assert adapter_on.mtp is lang_on.mtp
    assert len(adapter_on.make_mtp_cache()) == 1
    assert isinstance(adapter_on.make_mtp_cache()[0], DSAKVCache)

    # 1. Multimodal prompt ([IMG] merged via inputs_embeds) -> 100% lossless greedy MTP
    base_mm, off_mm_state = run_vlm_gen(adapter_off, mm_prompt, multimodal=True)
    mtp_mm, on_mm_state = run_vlm_gen(adapter_on, mm_prompt, multimodal=True)
    assert off_mm_state is None
    assert on_mm_state is not None, "VLMModelAdapter did not activate MTP on multimodal prompt!"
    assert on_mm_state.stats.cycles > 0
    assert mtp_mm == base_mm, f"VLM multimodal MTP diverged!\nMTP:  {mtp_mm}\nBase: {base_mm}"

    # 2. Text-only prompt through VLMModelAdapter -> 100% lossless greedy MTP + prompt priming
    base_txt, off_txt_state = run_vlm_gen(adapter_off, text_prompt, multimodal=False)
    mtp_txt, on_txt_state = run_vlm_gen(adapter_on, text_prompt, multimodal=False)
    assert off_txt_state is None
    assert on_txt_state is not None, "VLMModelAdapter did not activate MTP on text prompt!"
    assert on_txt_state.stats.cycles > 0
    assert on_txt_state.head_history_primed is True
    assert mtp_txt == base_txt, f"VLM text MTP diverged!\nMTP:  {mtp_txt}\nBase: {base_txt}"


def test_real_mistral_large5_vlm_model_with_mtp_sanitize_and_decode() -> None:
    """Verify real MistralLarge5VLMModel (Pixtral vision + text + MTP) in VLMModelAdapter."""
    from mlx_lm.generate import BatchGenerator

    from omlx.models.vlm import VLMModelAdapter
    from omlx.patches.mistral_large5.vision import MistralLarge5VLMModel

    apply_mistral_large5_patch()
    assert apply_mlx_lm_mtp_patch()

    params = _make_mini_params(pattern="M-M*EMEM-", topk=12, mtp_topk=12, mxfp4=True)
    params["vision_encoder"] = {
        "image_token_id": 10,
        "image_break_token_id": 12,
        "image_end_token_id": 13,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "mm_projector_id": "patch_merge",
        "spatial_merge_size": 2,
        "hidden_size": 64,
        "num_channels": 3,
        "image_size": 28,
        "max_image_size": 28,
        "patch_size": 14,
        "rope_theta": 10000.0,
        "add_pre_mm_projector_layer_norm": True,
        "adapter_bias": False,
        "projector_gelu_tanh_approximate": True,
    }

    # Build a 28x28 image -> 2x2 patches -> 1x1 merged patch (1 [IMG] token!)
    pixel_values = mx.zeros((1, 3, 28, 28), dtype=mx.bfloat16)
    image_sizes = mx.array([[28, 28]], dtype=mx.int32)
    mm_prompt = [1, 3, 10, 13, 42, 55, 67, 4]
    max_tokens = 12

    def build_vlm(mtp_enabled: bool) -> MistralLarge5VLMModel:
        prev = is_mtp_active()
        try:
            set_mtp_active(mtp_enabled)
            set_mtp_depth(3, fixed=True)
            vlm = MistralLarge5VLMModel(params)
            vlm.set_dtype(mx.bfloat16)
            mx_w, _ = _build_native_weights(params, seed=6060, dtype=mx.bfloat16, include_mtp=True)
            # Keep random vision weights already initialized on vlm; sanitize text + MTP weights
            sanitized_text = vlm.sanitize(mx_w)
            assert all(k.startswith("language_model.") for k in sanitized_text)
            if mtp_enabled:
                assert any(k.startswith("language_model.mtp.") for k in sanitized_text)
            else:
                assert not any(".mtp." in k for k in sanitized_text)
            vlm.load_weights(list(sanitized_text.items()), strict=False)
            # Re-seed vision weights identically across mtp_enabled=False/True
            mx.random.seed(6061)
            vis_params = {
                f"vision_tower.{k}": (mx.random.normal(v.shape) * 0.05).astype(v.dtype)
                for k, v in tree_flatten(vlm.vision_tower.parameters())
            }
            vlm.load_weights(list(vis_params.items()), strict=False)
            vlm.eval()
            mx.eval(vlm.parameters())
            return vlm
        finally:
            set_mtp_active(prev)

    def run_adapter(vlm: MistralLarge5VLMModel) -> Tuple[List[int], Any]:
        adapter = VLMModelAdapter(vlm)
        emb = adapter.get_input_embeddings(
            mx.array([mm_prompt], dtype=mx.int32),
            pixel_values=pixel_values,
            image_sizes=image_sizes,
        )
        adapter.set_pending_embeddings(emb.inputs_embeds)
        gen = BatchGenerator(
            adapter,
            sampler=lambda lp: mx.argmax(lp, axis=-1),
            stop_tokens={2},
            completion_batch_size=4,
            max_tokens=max_tokens,
        )
        uids = gen.insert([mm_prompt], max_tokens=[max_tokens])
        uid = uids[0]
        tokens: List[int] = []
        mtp_state = None
        try:
            for _ in range(max_tokens + 32):
                pr, gr = gen.next()
                gb = getattr(gen, "_generation_batch", None)
                if gb is not None and getattr(gb, "_omlx_mtp_state", None) is not None:
                    mtp_state = gb._omlx_mtp_state
                if not pr and not gr:
                    break
                for r in gr:
                    if r.uid == uid:
                        tokens.append(int(r.token))
        finally:
            gen.close()
            adapter.clear_pending_embeddings()
        return tokens, mtp_state

    vlm_off = build_vlm(False)
    vlm_on = build_vlm(True)
    vlm_on.language_model._omlx_mtp_fast_draft = True

    base_toks, off_st = run_adapter(vlm_off)
    mtp_toks, on_st = run_adapter(vlm_on)
    assert off_st is None
    assert on_st is not None and on_st.stats.cycles > 0
    assert mtp_toks == base_toks






