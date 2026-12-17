# SPDX-License-Identifier: Apache-2.0
"""Unit & numerical-parity tests for Mistral 5 / NemoChonk (`mistral_large5`)."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from omlx.patches.mistral_large5 import (
    BatchDSAKVCache,
    DSAKVCache,
    ModelArgs,
    apply_mistral_large5_patch,
    blocks_of_sublayers,
    is_mistral_large5_dir,
    load_mistral_large5_config,
    normalize_params_dict,
    parse_hybrid_layer_pattern,
)
from omlx.patches.mistral_large5.model import (
    MistralGDPAttention,
    MistralLatentMoE,
    MistralSparseMQAAttention,
    Model,
    WideResidualConnection,
    clamped_relu2,
)

# ---------------------------------------------------------------------------
# Pure-NumPy FP32 Reference Helpers (derived strictly from nemochonk_spec.md)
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


def _np_silu(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    return x * _np_sigmoid(x)


def _np_softplus(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    return np.where(x > 20.0, x, np.log1p(np.exp(np.minimum(x, 20.0)))).astype(
        np.float32
    )


def _np_rms_norm(x: np.ndarray, w: Optional[np.ndarray], eps: float = 1e-5) -> np.ndarray:
    x32 = x.astype(np.float32)
    inv = 1.0 / np.sqrt(np.mean(x32 * x32, axis=-1, keepdims=True) + eps)
    y = x32 * inv
    if w is not None:
        y = y * w.astype(np.float32)
    return y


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
    scale_f32 = np.ldexp(np.ones_like(sc_u8, dtype=np.float32), sc_u8.astype(np.int32) - 127)
    return (vals * scale_f32[..., None]).reshape(*w_u8.shape[:-1], w_u8.shape[-1] * 2)


def _np_quant_mxfp4_random(
    rng: np.random.Generator, out_dim: int, in_dim: int, scale_exp_low: int = 120, scale_exp_high: int = 125
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate valid random OCP MXFP4 packed uint8 weights + E8M0 uint8 scales."""
    w_u8 = rng.integers(0, 256, size=(out_dim, in_dim // 2), dtype=np.uint8)
    sc_u8 = rng.integers(
        scale_exp_low, scale_exp_high, size=(out_dim, in_dim // 32), dtype=np.uint8
    )
    return w_u8, sc_u8


def _make_mini_params(
    *,
    pattern: str = "M-M*EMEM-",
    router_bias_space: str = "score",
    decay_lower_bound: Optional[float] = None,
    topk: int = 16,
    mxfp4: bool = True,
) -> Dict[str, Any]:
    """Build a Mistral-native `params.json` dict exercising every NemoChonk feature."""
    return {
        "dim": 128,
        "n_layers": len(pattern),
        "head_dim": 64,
        "hidden_dim": 256,
        "n_heads": 4,
        "n_kv_heads": 1,
        "rope_theta": 10000.0,
        "norm_eps": 1e-5,
        "vocab_size": 512,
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
            "router_bias_space": router_bias_space,
        },
        "hybrid_layer_pattern": pattern,
        "layer_naming_convention": "megatron",
        "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": 16.0,
        "unemb_logits_in_fp32": True,
        "gdp": {
            "n_qk_heads": 2,
            "n_v_heads": 2,
            "qk_head_dim": 128,  # Matches real Nano Dk=128 -> exercises packed Metal kernel!
            "v_head_dim": 64,    # Matches real Nano Dv=64!
            "conv_kernel_size": 4,
            "output_gate": "mamba2",
            "decay": {"activation": "softplus", "lower_bound": decay_lower_bound},
            "num_householder": 3,
        },
        "residual": {
            "residual_discount": None,
            "wide_residual": {
                "num_residuals": 3,
                "wide_embedding": False,
                "write_init_scale": 0.01,
                "retention": {"init": 0.999, "max_forget": 0.1},
            },
        },
        "quantization": {
            "qscheme_act": "BLOCK",
            "qformat_weight": "fp8_e4m3",
            "qdynamic_act": True,
            "qscheme_weight": "BLOCK",
            "use_ue8m0_for_qscales": True,
            "block_size_out": 1,
            "block_size_in": 32,
        },
        "converted": {"PackMxfp4RoutedExperts": mxfp4},
    }


def _make_native_weights(
    params: Dict[str, Any], seed: int = 1234, dtype: mx.Dtype = mx.float32
) -> Tuple[Dict[str, mx.array], Dict[str, np.ndarray]]:
    """Generate a Mistral-native weight dict (with sublayer keys, MXFP4 experts, qscales, dummy vision/MTP)."""
    rng = np.random.default_rng(seed)
    D = params["dim"]
    V = params["vocab_size"]
    H = params["n_heads"]
    H_kv = params["n_kv_heads"]
    Dh = params["head_dim"]
    I_dense = params["hidden_dim"]
    gdp = params["gdp"]
    Hg = gdp["n_qk_heads"]
    Dk = gdp["qk_head_dim"]
    Dv = gdp["v_head_dim"]
    R = gdp["num_householder"]
    Kc = gdp["conv_kernel_size"]
    dsa = params["dsa"]
    Hi = dsa["n_heads"]
    Di = dsa["head_dim"]
    moe = params["moe"]
    E = moe["num_experts"]
    L_lat = moe["expert_latent_dim"]
    I_exp = moe["expert_hidden_dim"]
    S = params["residual"]["wide_residual"]["num_residuals"]
    mxfp4 = params["converted"]["PackMxfp4RoutedExperts"]
    pattern = params["hybrid_layer_pattern"]

    np_w: Dict[str, np.ndarray] = {}

    def add_f(name: str, shape: Tuple[int, ...], scale: float = 0.05) -> None:
        arr = (rng.standard_normal(shape) * scale).astype(np.float32)
        np_w[name] = arr

    def add_ones(name: str, shape: Tuple[int, ...]) -> None:
        arr = (1.0 + rng.standard_normal(shape) * 0.05).astype(np.float32)
        np_w[name] = arr

    add_f("tok_embeddings.weight", (V, D), 0.1)
    add_f("output.weight", (V, D), 0.1)
    add_ones("norm.weight", (D,))
    add_f("wide_residual_readout.read_logit", (S,), 0.3)

    # Dummy vision + MTP tensors (must be cleanly dropped by sanitize)
    add_f("vision_encoder.ln_pre.weight", (32,), 0.1)
    add_f("patch_merger.merging_layer.weight", (32, 128), 0.1)
    add_f("pre_mm_projector_norm.weight", (32,), 0.1)
    add_f("vision_language_adapter.w_in.weight", (D, 32), 0.1)
    add_f("mtp_norm.weight", (D,), 0.1)
    add_f("mtp_layers.0.attention.wq.weight", (H * Dh, D), 0.1)

    sub = 0
    while sub < len(pattern):
        ch = pattern[sub]
        assert ch in ("M", "*")
        nxt = pattern[sub + 1] if sub + 1 < len(pattern) else None

        p = f"layers.{sub}"
        add_ones(f"{p}.attention_norm.weight", (D,))
        add_f(f"{p}.attention_connection.reader.read_logit", (S,), 0.3)
        add_f(f"{p}.attention_connection.writer.write_logit", (S,), 0.3)
        add_f(f"{p}.attention_connection.writer.discount.retention_logit", (S,), 0.3)

        if ch == "M":
            add_f(f"{p}.attention.wq.weight", (Hg * Dk, D), 0.08)
            add_f(f"{p}.attention.wk.weight", (Hg * R * Dk, D), 0.08)
            add_f(f"{p}.attention.wv.weight", (Hg * R * Dv, D), 0.08)
            add_f(f"{p}.attention.wo_gate.weight", (Hg * Dv, D), 0.08)
            add_f(f"{p}.attention.w_decay.weight", (Hg, D), 0.08)
            add_f(f"{p}.attention.w_beta.weight", (Hg * R, D), 0.08)
            add_f(f"{p}.attention.q_conv1d.weight", (Hg * Dk, Kc), 0.2)
            add_f(f"{p}.attention.k_conv1d.weight", (Hg * R * Dk, Kc), 0.2)
            add_f(f"{p}.attention.v_conv1d.weight", (Hg * R * Dv, Kc), 0.2)
            add_f(f"{p}.attention.decay.A_log", (Hg,), 0.2)
            add_f(f"{p}.attention.decay.dt_bias", (Hg,), 0.2)
            add_ones(f"{p}.attention.o_norm.weight", (Hg * Dv,))
            add_f(f"{p}.attention.wo.weight", (D, Hg * Dv), 0.08)
        else:
            add_f(f"{p}.attention.wq.weight", (H * Dh, D), 0.08)
            add_f(f"{p}.attention.wk.weight", (H_kv * Dh, D), 0.08)
            add_f(f"{p}.attention.wv.weight", (H_kv * Dh, D), 0.08)
            add_f(f"{p}.attention.wo.weight", (D, H * Dh), 0.08)
            # qscale_weight tensors (must be cleanly dropped by sanitize)
            add_f(f"{p}.attention.wq.qscale_weight", (H * Dh, D // 32), 0.1)
            add_f(f"{p}.attention.wk.qscale_weight", (H_kv * Dh, D // 32), 0.1)
            add_f(f"{p}.attention.wv.qscale_weight", (H_kv * Dh, D // 32), 0.1)
            add_f(f"{p}.attention.wo.qscale_weight", (D, H * Dh // 32), 0.1)
            # Indexer
            add_ones(f"{p}.attention.indexer.q_input_norm.weight", (D,))
            add_f(f"{p}.attention.indexer.q_input_norm.bias", (D,), 0.05)
            add_f(f"{p}.attention.indexer.wq_b.weight", (Hi * Di, D), 0.1)
            add_f(f"{p}.attention.indexer.wq_b.qscale_weight", (Hi * Di, D // 32), 0.1)
            add_f(f"{p}.attention.indexer.wk.weight", (Di, D), 0.1)
            add_ones(f"{p}.attention.indexer.k_norm.weight", (Di,))
            add_f(f"{p}.attention.indexer.k_norm.bias", (Di,), 0.05)
            add_f(f"{p}.attention.indexer.weights_proj.weight", (Hi, D), 0.1)

        if nxt == "-":
            # Dense FFN stored on separate sublayer index `sub + 1` (matches real checkpoint!)
            pf = f"layers.{sub + 1}"
            add_ones(f"{pf}.ffn_norm.weight", (D,))
            add_f(f"{pf}.ffn_connection.reader.read_logit", (S,), 0.3)
            add_f(f"{pf}.ffn_connection.writer.write_logit", (S,), 0.3)
            add_f(f"{pf}.ffn_connection.writer.discount.retention_logit", (S,), 0.3)
            add_f(f"{pf}.ffn.ffn.w1.weight", (I_dense, D), 0.08)
            add_f(f"{pf}.ffn.ffn.w1.qscale_weight", (I_dense, D // 32), 0.1)
            add_f(f"{pf}.ffn.ffn.w2.weight", (D, I_dense), 0.08)
            add_f(f"{pf}.ffn.ffn.w2.qscale_weight", (D, I_dense // 32), 0.1)
            sub += 2
        elif nxt == "E":
            # Shortcut Latent MoE stored merged on mixer's sublayer index `sub` (matches real checkpoint!)
            add_ones(f"{p}.shortcut_moe_pre_norm.weight", (D,))
            add_f(f"{p}.shortcut_moe_reader.read_logit", (S,), 0.3)
            add_ones(f"{p}.ffn_norm.weight", (D,))
            add_f(f"{p}.ffn_connection.reader.read_logit", (S,), 0.3)
            add_f(f"{p}.ffn_connection.writer.write_logit", (S,), 0.3)
            add_f(f"{p}.ffn_connection.writer.discount.retention_logit", (S,), 0.3)
            add_f(f"{p}.gate.weight", (E, D), 0.15)
            add_f(f"{p}.router_biases", (E,), 0.1)
            add_f(f"{p}.routed_expert_down_proj.weight", (L_lat, D), 0.08)
            add_ones(f"{p}.routed_expert_norm.weight", (L_lat,))
            add_f(f"{p}.routed_expert_up_proj.weight", (D, L_lat), 0.08)
            for eid in range(E):
                if mxfp4:
                    w1_u8, s1_u8 = _np_quant_mxfp4_random(rng, I_exp, L_lat)
                    w2_u8, s2_u8 = _np_quant_mxfp4_random(rng, L_lat, I_exp)
                    np_w[f"{p}.experts.{eid}.w1.weight"] = w1_u8
                    np_w[f"{p}.experts.{eid}.w1.weight_scale"] = s1_u8
                    np_w[f"{p}.experts.{eid}.w2.weight"] = w2_u8
                    np_w[f"{p}.experts.{eid}.w2.weight_scale"] = s2_u8
                else:
                    add_f(f"{p}.experts.{eid}.w1.weight", (I_exp, L_lat), 0.08)
                    add_f(f"{p}.experts.{eid}.w2.weight", (L_lat, I_exp), 0.08)
            add_f(f"{p}.shared_experts.w1.weight", (I_exp, D), 0.08)
            add_f(f"{p}.shared_experts.w1.qscale_weight", (I_exp, D // 32), 0.1)
            add_f(f"{p}.shared_experts.w2.weight", (D, I_exp), 0.08)
            add_f(f"{p}.shared_experts.w2.qscale_weight", (D, I_exp // 32), 0.1)
            sub += 2
        else:
            sub += 1

    mx_w: Dict[str, mx.array] = {}
    for k, arr in np_w.items():
        if arr.dtype == np.uint8:
            mx_w[k] = mx.array(arr)
        elif k.endswith(("router_biases", "qscale_weight")):
            mx_w[k] = mx.array(arr, dtype=mx.float32)
        else:
            mx_w[k] = mx.array(arr, dtype=dtype)
    return mx_w, np_w


def _np_forward_oracle(
    params: Dict[str, Any], np_w: Dict[str, np.ndarray], token_ids: np.ndarray
) -> np.ndarray:
    """Independent pure-NumPy FP32 forward pass implementing nemochonk_spec.md."""
    D = params["dim"]
    eps = params["norm_eps"]
    S = params["residual"]["wide_residual"]["num_residuals"]
    max_forget = params["residual"]["wide_residual"]["retention"]["max_forget"]
    clamp_scale = params["squared_relu_tanh_clamp_scale"]
    pattern = params["hybrid_layer_pattern"]

    H = params["n_heads"]
    H_kv = params["n_kv_heads"]
    Dh = params["head_dim"]
    gdp = params["gdp"]
    Hg = gdp["n_qk_heads"]
    Dk = gdp["qk_head_dim"]
    Dv = gdp["v_head_dim"]
    R = gdp["num_householder"]
    Kc = gdp["conv_kernel_size"]
    lb = gdp["decay"]["lower_bound"]
    dsa = params["dsa"]
    Hi = dsa["n_heads"]
    Di = dsa["head_dim"]
    topk = dsa["topk"]
    idx_eps = dsa["norm_eps"]
    moe = params["moe"]
    E = moe["num_experts"]
    top_k_exp = moe["num_experts_per_tok"]
    routed_scale = moe["routed_scale"]
    bias_space = moe["router_bias_space"]
    mxfp4 = params["converted"]["PackMxfp4RoutedExperts"]

    B, T = token_ids.shape
    x = np_w["tok_embeddings.weight"][token_ids].astype(np.float32)  # [B, T, D]
    streams = np.repeat(x[:, :, None, :], S, axis=2)  # [B, T, S, D]

    def wr_read(read_logit: np.ndarray, norm_w: np.ndarray) -> np.ndarray:
        alpha = _np_sigmoid(read_logit)
        mixed = np.sum(streams * alpha[None, None, :, None], axis=2)
        return _np_rms_norm(mixed, norm_w, eps)

    def wr_write(write_logit: np.ndarray, ret_logit: np.ndarray, upd: np.ndarray) -> None:
        nonlocal streams
        w = 2.0 * _np_sigmoid(write_logit)
        r = 1.0 - max_forget * _np_sigmoid(-ret_logit)
        streams = (
            streams * r[None, None, :, None]
            + upd[:, :, None, :] * w[None, None, :, None]
        )

    sub = 0
    while sub < len(pattern):
        ch = pattern[sub]
        nxt = pattern[sub + 1] if sub + 1 < len(pattern) else None
        p = f"layers.{sub}"

        mixer_in = wr_read(
            np_w[f"{p}.attention_connection.reader.read_logit"],
            np_w[f"{p}.attention_norm.weight"],
        )
        shortcut_in = (
            wr_read(
                np_w[f"{p}.shortcut_moe_reader.read_logit"],
                np_w[f"{p}.shortcut_moe_pre_norm.weight"],
            )
            if nxt == "E"
            else None
        )

        if ch == "M":
            q = mixer_in @ np_w[f"{p}.attention.wq.weight"].T
            k = mixer_in @ np_w[f"{p}.attention.wk.weight"].T
            v = mixer_in @ np_w[f"{p}.attention.wv.weight"].T
            gate = mixer_in @ np_w[f"{p}.attention.wo_gate.weight"].T
            decay_logits = mixer_in @ np_w[f"{p}.attention.w_decay.weight"].T
            beta_logits = mixer_in @ np_w[f"{p}.attention.w_beta.weight"].T

            def causal_conv_silu(arr: np.ndarray, w_c: np.ndarray) -> np.ndarray:
                # arr: [B, T, C], w_c: [C, Kc]
                padded = np.pad(arr, ((0, 0), (Kc - 1, 0), (0, 0)))
                out = np.zeros_like(arr, dtype=np.float32)
                for tap in range(Kc):
                    out += padded[:, tap : tap + T, :] * w_c[None, None, :, tap]
                return _np_silu(out)

            q = causal_conv_silu(q, np_w[f"{p}.attention.q_conv1d.weight"]).reshape(B, T, Hg, Dk)
            k = causal_conv_silu(k, np_w[f"{p}.attention.k_conv1d.weight"]).reshape(B, T, Hg, R, Dk)
            v = causal_conv_silu(v, np_w[f"{p}.attention.v_conv1d.weight"]).reshape(B, T, Hg, R, Dv)

            q = q / np.sqrt(np.sum(q * q, axis=-1, keepdims=True) + 1e-6) * (Dk**-0.5)
            k = k / np.sqrt(np.sum(k * k, axis=-1, keepdims=True) + 1e-6)

            a_log = np_w[f"{p}.attention.decay.A_log"]
            dt_bias = np_w[f"{p}.attention.decay.dt_bias"]
            log_g = -np.exp(a_log)[None, None, :] * _np_softplus(decay_logits + dt_bias[None, None, :])
            if lb is not None:
                log_g = np.maximum(log_g, lb)
            g = np.exp(log_g)  # [B, T, Hg]
            beta = _np_sigmoid(beta_logits).reshape(B, T, Hg, R)

            state = np.zeros((B, Hg, Dv, Dk), dtype=np.float32)
            ys = np.zeros((B, T, Hg, Dv), dtype=np.float32)
            for t in range(T):
                state = state * g[:, t, :, None, None]
                for r in range(R):
                    kr = k[:, t, :, r, :]  # [B, Hg, Dk]
                    vr = v[:, t, :, r, :]  # [B, Hg, Dv]
                    br = beta[:, t, :, r]  # [B, Hg]
                    v_pred = np.einsum("bhvd,bhd->bhv", state, kr)
                    delta = (vr - v_pred) * br[:, :, None]
                    state = state + delta[:, :, :, None] * kr[:, :, None, :]
                ys[:, t] = np.einsum("bhvd,bhd->bhv", state, q[:, t])

            o = ys.reshape(B, T, Hg * Dv)
            gated = (o * _np_silu(gate)).reshape(B, T, Hg, Dv)
            normed = _np_rms_norm(gated, None, eps).reshape(B, T, Hg * Dv) * np_w[f"{p}.attention.o_norm.weight"]
            mixer_out = normed @ np_w[f"{p}.attention.wo.weight"].T
        else:
            q = (mixer_in @ np_w[f"{p}.attention.wq.weight"].T).reshape(B, T, H, Dh)
            k = (mixer_in @ np_w[f"{p}.attention.wk.weight"].T).reshape(B, T, H_kv, Dh)
            v = (mixer_in @ np_w[f"{p}.attention.wv.weight"].T).reshape(B, T, H_kv, Dh)

            iq = (
                _np_layer_norm(
                    mixer_in,
                    np_w[f"{p}.attention.indexer.q_input_norm.weight"],
                    np_w[f"{p}.attention.indexer.q_input_norm.bias"],
                    idx_eps,
                )
                @ np_w[f"{p}.attention.indexer.wq_b.weight"].T
            ).reshape(B, T, Hi, Di)
            ik = _np_layer_norm(
                mixer_in @ np_w[f"{p}.attention.indexer.wk.weight"].T,
                np_w[f"{p}.attention.indexer.k_norm.weight"],
                np_w[f"{p}.attention.indexer.k_norm.bias"],
                idx_eps,
            )  # [B, T, Di]
            iw = (mixer_in @ np_w[f"{p}.attention.indexer.weights_proj.weight"].T) / math.sqrt(Di * Hi)

            # Causal mask
            causal = np.tril(np.ones((T, T), dtype=bool))
            # Indexer scores [B, T, T]
            idx_dots = np.maximum(np.einsum("bthd,bsd->bhts", iq, ik), 0.0)
            idx_scores = np.einsum("bhts,bth->bts", idx_dots, iw)
            idx_scores = np.where(causal[None, :, :], idx_scores, -np.inf)

            if T > topk:
                sel = np.zeros((B, T, T), dtype=bool)
                for b in range(B):
                    for t in range(T):
                        top_idx = np.argpartition(idx_scores[b, t], -topk)[-topk:]
                        sel[b, t, top_idx] = True
                eff_mask = sel & causal[None, :, :]
            else:
                eff_mask = np.broadcast_to(causal[None, :, :], (B, T, T))

            # MQA attention
            scores = np.einsum("bthd,bsd->bhts", q, k[:, :, 0, :]) * (Dh**-0.5)
            scores = np.where(eff_mask[:, None, :, :], scores, -1e30)
            scores = scores - np.max(scores, axis=-1, keepdims=True)
            probs = np.exp(scores)
            probs = probs / np.sum(probs, axis=-1, keepdims=True)
            attn_out = np.einsum("bhts,bsd->bthd", probs, v[:, :, 0, :]).reshape(B, T, H * Dh)
            mixer_out = attn_out @ np_w[f"{p}.attention.wo.weight"].T

        wr_write(
            np_w[f"{p}.attention_connection.writer.write_logit"],
            np_w[f"{p}.attention_connection.writer.discount.retention_logit"],
            mixer_out,
        )

        if nxt == "-":
            pf = f"layers.{sub + 1}"
            ffn_in = wr_read(
                np_w[f"{pf}.ffn_connection.reader.read_logit"],
                np_w[f"{pf}.ffn_norm.weight"],
            )
            ffn_out = (
                _np_clamped_relu2(ffn_in @ np_w[f"{pf}.ffn.ffn.w1.weight"].T, clamp_scale)
                @ np_w[f"{pf}.ffn.ffn.w2.weight"].T
            )
            wr_write(
                np_w[f"{pf}.ffn_connection.writer.write_logit"],
                np_w[f"{pf}.ffn_connection.writer.discount.retention_logit"],
                ffn_out,
            )
            sub += 2
        elif nxt == "E":
            ffn_in = wr_read(
                np_w[f"{p}.ffn_connection.reader.read_logit"],
                np_w[f"{p}.ffn_norm.weight"],
            )
            logits = shortcut_in @ np_w[f"{p}.gate.weight"].T  # [B, T, E]
            scores = _np_sigmoid(logits)
            rb = np_w[f"{p}.router_biases"]
            keys = (logits + rb) if bias_space == "logit" else (scores + rb)
            latent_in = shortcut_in @ np_w[f"{p}.routed_expert_down_proj.weight"].T

            w1_all = []
            w2_all = []
            for eid in range(E):
                if mxfp4:
                    w1_all.append(
                        _np_dequant_mxfp4(
                            np_w[f"{p}.experts.{eid}.w1.weight"],
                            np_w[f"{p}.experts.{eid}.w1.weight_scale"],
                        )
                    )
                    w2_all.append(
                        _np_dequant_mxfp4(
                            np_w[f"{p}.experts.{eid}.w2.weight"],
                            np_w[f"{p}.experts.{eid}.w2.weight_scale"],
                        )
                    )
                else:
                    w1_all.append(np_w[f"{p}.experts.{eid}.w1.weight"])
                    w2_all.append(np_w[f"{p}.experts.{eid}.w2.weight"])

            routed_latent = np.zeros_like(latent_in, dtype=np.float32)
            for b in range(B):
                for t in range(T):
                    top_e = np.argpartition(keys[b, t], -top_k_exp)[-top_k_exp:]
                    w_e = scores[b, t, top_e]
                    w_e = w_e / np.sum(w_e) * routed_scale
                    acc = np.zeros((latent_in.shape[-1],), dtype=np.float32)
                    for idx_e, weight_e in zip(top_e, w_e):
                        h_e = _np_clamped_relu2(latent_in[b, t] @ w1_all[idx_e].T, clamp_scale)
                        acc += weight_e * (h_e @ w2_all[idx_e].T)
                    routed_latent[b, t] = acc

            routed_latent = _np_rms_norm(
                routed_latent, np_w[f"{p}.routed_expert_norm.weight"], eps
            )
            routed_out = routed_latent @ np_w[f"{p}.routed_expert_up_proj.weight"].T
            shared_out = (
                _np_clamped_relu2(ffn_in @ np_w[f"{p}.shared_experts.w1.weight"].T, clamp_scale)
                @ np_w[f"{p}.shared_experts.w2.weight"].T
            )
            wr_write(
                np_w[f"{p}.ffn_connection.writer.write_logit"],
                np_w[f"{p}.ffn_connection.writer.discount.retention_logit"],
                routed_out + shared_out,
            )
            sub += 2
        else:
            sub += 1

    final_h = wr_read(np_w["wide_residual_readout.read_logit"], np_w["norm.weight"])
    return final_h @ np_w["output.weight"].T


# ---------------------------------------------------------------------------
# Unit & Parity Tests
# ---------------------------------------------------------------------------


def test_patch_registration_and_config_parsing(tmp_path: Path):
    apply_mistral_large5_patch()
    import mlx_lm.models
    import mlx_lm.models.cache as mlx_cache

    assert hasattr(mlx_lm.models, "mistral_large5")
    assert hasattr(mlx_lm.models, "nemochonk")
    assert hasattr(mlx_lm.models, "nemochonk_text")
    assert getattr(mlx_cache, "DSAKVCache") is DSAKVCache
    assert getattr(mlx_cache, "BatchDSAKVCache") is BatchDSAKVCache

    params = _make_mini_params()
    (tmp_path / "params.json").write_text(json.dumps(params))
    assert is_mistral_large5_dir(tmp_path)

    cfg = load_mistral_large5_config(tmp_path)
    assert cfg["model_type"] == "mistral_large5"
    assert "quantization" not in cfg  # Mistral FP8 block MUST NOT leak into MLX quantization!
    assert cfg["experts_mxfp4"] is True
    # "M-M*EMEM-" -> M-, M, *E, ME, M- (5 blocks, 9 Megatron sublayers)
    mixers, ffns = parse_hybrid_layer_pattern("M-M*EMEM-")
    assert len(mixers) == 5
    assert mixers == [
        "linear_attention",
        "linear_attention",
        "full_attention",
        "linear_attention",
        "linear_attention",
    ]
    assert ffns == ["dense", "none", "moe", "moe", "dense"]
    assert cfg["num_hidden_layers"] == 5
    assert cfg["layer_types"] == mixers
    assert cfg["ffn_layer_types"] == ffns

    # Malformed schemas must safely return False without raising TypeError
    for bad_idx, bad_cfg in enumerate(
        [
            {"architectures": 123, "model_type": ["bad"]},
            {"architectures": [123, {"k": "v"}], "text_config": {"model_type": [1]}},
            {"model_type": {"nested": True}},
        ]
    ):
        bad_dir = tmp_path / f"bad_cfg_{bad_idx}"
        bad_dir.mkdir()
        (bad_dir / "config.json").write_text(json.dumps(bad_cfg))
        assert not is_mistral_large5_dir(bad_dir)

    bad_params_dir = tmp_path / "bad_params"
    bad_params_dir.mkdir()
    (bad_params_dir / "params.json").write_text(
        json.dumps({"hybrid_layer_pattern": 123, "gdp": {}})
    )
    assert not is_mistral_large5_dir(bad_params_dir)


def test_clamped_relu2_and_wide_residual_parity():
    rng = np.random.default_rng(7)
    x_np = rng.standard_normal((2, 8, 64)).astype(np.float32) * 20.0
    y_mx = clamped_relu2(mx.array(x_np), 16.0)
    y_ref = _np_clamped_relu2(x_np, 16.0)
    mx.eval(y_mx)
    assert np.max(np.abs(np.array(y_mx) - y_ref)) < 1e-4
    assert float(np.max(np.array(y_mx))) <= 256.0 + 1e-3
    assert float(np.min(np.array(y_mx))) >= 0.0

    wr = WideResidualConnection(num_residuals=3, max_forget=0.1)
    norm = nn.RMSNorm(64, eps=1e-5)
    rl = rng.standard_normal(3).astype(np.float32)
    wl = rng.standard_normal(3).astype(np.float32)
    retl = rng.standard_normal(3).astype(np.float32)
    nw = (1.0 + rng.standard_normal(64) * 0.1).astype(np.float32)
    wr.read_logit = mx.array(rl)
    wr.write_logit = mx.array(wl)
    wr.retention_logit = mx.array(retl)
    norm.weight = mx.array(nw)

    streams_np = rng.standard_normal((2, 5, 3, 64)).astype(np.float32)
    upd_np = rng.standard_normal((2, 5, 64)).astype(np.float32)

    read_mx = wr.read_normed(mx.array(streams_np), norm)
    written_mx = wr.write(mx.array(streams_np), mx.array(upd_np))
    mx.eval(read_mx, written_mx)

    alpha = _np_sigmoid(rl)
    read_ref = _np_rms_norm(np.sum(streams_np * alpha[None, None, :, None], axis=2), nw, 1e-5)
    w_ref = 2.0 * _np_sigmoid(wl)
    r_ref = 1.0 - 0.1 * _np_sigmoid(-retl)
    written_ref = (
        streams_np * r_ref[None, None, :, None]
        + upd_np[:, :, None, :] * w_ref[None, None, :, None]
    )
    assert np.max(np.abs(np.array(read_mx) - read_ref)) < 1e-5
    assert np.max(np.abs(np.array(written_mx) - written_ref)) < 1e-5


def test_full_model_numerical_parity_dense_and_sparse_and_stepwise():
    """Verify full Mini-NemoChonk (MXFP4 + WideRes + GDP-3 + DSA + Shortcut MoE) vs NumPy oracle."""
    for router_bias_space, decay_lb in [("score", None), ("logit", -0.5)]:
        params = _make_mini_params(
            pattern="M-M*EMEM-",
            router_bias_space=router_bias_space,
            decay_lower_bound=decay_lb,
            topk=16,
            mxfp4=True,
        )
        mx_w, np_w = _make_native_weights(params, seed=42, dtype=mx.float32)
        args = ModelArgs.from_dict(params)
        model = Model(args)

        sanitized = model.sanitize(mx_w)
        model.load_weights(list(sanitized.items()), strict=True)
        mx.eval(model.parameters())

        rng = np.random.default_rng(99)
        toks_dense = rng.integers(0, params["vocab_size"], size=(1, 12), dtype=np.int32)
        toks_sparse = rng.integers(0, params["vocab_size"], size=(1, 24), dtype=np.int32)
        ref_dense = _np_forward_oracle(params, np_w, toks_dense)
        ref_sparse = _np_forward_oracle(params, np_w, toks_sparse)

        # 1. Exact IEEE-FP32 parity on CPU stream (dense, sparse, AND cached stepwise!)
        with mx.stream(mx.cpu):
            logits_dense_cpu = model(mx.array(toks_dense))
            logits_sparse_cpu = model(mx.array(toks_sparse))
            cache_cpu = model.make_cache()
            out_p_cpu = model(mx.array(toks_sparse[:, :10]), cache=cache_cpu)
            steps_cpu = [out_p_cpu]
            for t in range(10, 24):
                steps_cpu.append(model(mx.array(toks_sparse[:, t : t + 1]), cache=cache_cpu))
            logits_cached_cpu = mx.concatenate(steps_cpu, axis=1)
        mx.eval(logits_dense_cpu, logits_sparse_cpu, logits_cached_cpu)
        err_dense_cpu = float(np.max(np.abs(np.array(logits_dense_cpu) - ref_dense)))
        err_sparse_cpu = float(np.max(np.abs(np.array(logits_sparse_cpu) - ref_sparse)))
        err_cached_cpu = float(np.max(np.abs(np.array(logits_cached_cpu) - ref_sparse)))
        assert err_dense_cpu < 1e-4, f"CPU FP32 dense parity err={err_dense_cpu} ({router_bias_space})"
        assert err_sparse_cpu < 1e-4, f"CPU FP32 sparse parity err={err_sparse_cpu} ({router_bias_space})"
        assert err_cached_cpu < 1e-4, f"CPU FP32 cached parity err={err_cached_cpu} ({router_bias_space})"

        # 2. Metal GPU parity (exercises packed gated_delta_kernel + mxfp4 gather_qmm + Metal SDPA)
        logits_dense = model(mx.array(toks_dense))
        logits_sparse = model(mx.array(toks_sparse))
        mx.eval(logits_dense, logits_sparse)
        assert logits_dense.dtype == mx.float32
        err_dense = float(np.max(np.abs(np.array(logits_dense) - ref_dense)))
        per_tok_sparse = np.max(np.abs(np.array(logits_sparse)[0] - ref_sparse[0]), axis=-1)
        assert err_dense < 2.5e-2, f"GPU dense parity err={err_dense} ({router_bias_space})"
        # Median token diff stays within M5 TF32 matmul rounding (~1e-2); rare random router ties may flip 1 token.
        assert float(np.median(per_tok_sparse)) < 2.5e-2, (
            f"GPU sparse median parity err={np.median(per_tok_sparse)} ({router_bias_space})"
        )
        assert np.array_equal(np.argmax(np.array(logits_dense), axis=-1), np.argmax(ref_dense, axis=-1))

        # 3. Cached prefill (10 tokens <= topk) + 14 single-token decodes crossing topk=16 on Metal GPU!
        cache = model.make_cache()
        out_prefill = model(mx.array(toks_sparse[:, :10]), cache=cache)
        mx.eval(out_prefill, *[c.state for c in cache])
        step_outs = [np.array(out_prefill)]
        for t in range(10, 24):
            out_t = model(mx.array(toks_sparse[:, t : t + 1]), cache=cache)
            mx.eval(out_t)
            step_outs.append(np.array(out_t))
        logits_cached = np.concatenate(step_outs, axis=1)
        per_tok_vs_full = np.max(np.abs(logits_cached[0] - np.array(logits_sparse)[0]), axis=-1)
        assert float(np.median(per_tok_vs_full)) < 2.5e-2, (
            f"GPU cached vs full prefill median err={np.median(per_tok_vs_full)}"
        )


def test_full_model_bf16_mxfp4_parity():
    """Verify BF16 trunk + MXFP4 routed experts matches FP32 oracle cleanly on Apple Silicon."""
    params = _make_mini_params(pattern="M-M*EMEM-", topk=12, mxfp4=True)
    mx_w, np_w = _make_native_weights(params, seed=77, dtype=mx.bfloat16)
    args = ModelArgs.from_dict(params)
    model = Model(args)
    sanitized = model.sanitize(mx_w)
    model.load_weights(list(sanitized.items()), strict=True)
    mx.eval(model.parameters())

    rng = np.random.default_rng(78)
    toks = rng.integers(0, params["vocab_size"], size=(1, 18), dtype=np.int32)
    full_bf16 = model(mx.array(toks))
    mx.eval(full_bf16)
    assert full_bf16.dtype == mx.float32  # FP32 lm_head output even when trunk is BF16

    cache = model.make_cache()
    out_p = model(mx.array(toks[:, :10]), cache=cache)
    step_outs = [np.array(out_p.astype(mx.float32))]
    for t in range(10, 18):
        out_t = model(mx.array(toks[:, t : t + 1]), cache=cache)
        mx.eval(out_t)
        step_outs.append(np.array(out_t.astype(mx.float32)))
    logits_bf16 = np.concatenate(step_outs, axis=1)
    ref = _np_forward_oracle(params, np_w, toks)

    per_tok_ref = np.max(np.abs(logits_bf16[0] - ref[0]), axis=-1)
    per_tok_self = np.max(np.abs(logits_bf16[0] - np.array(full_bf16)[0]), axis=-1)
    # BF16 (eps=7.8e-3) accumulated across 5 layers gives ~0.07-0.11 vs FP32 (~1% of logit range)
    assert float(np.median(per_tok_ref)) < 0.15, f"BF16+MXFP4 median err={np.median(per_tok_ref)}"
    assert float(np.median(per_tok_self)) < 0.05, f"BF16 cached vs full median err={np.median(per_tok_self)}"
    argmax_match_rate = float(np.mean(np.argmax(logits_bf16[0], axis=-1) == np.argmax(ref[0], axis=-1)))
    assert argmax_match_rate >= 0.9, f"BF16+MXFP4 argmax match rate={argmax_match_rate}"


def test_dsa_kv_cache_and_batch_dsa_kv_cache_operations():
    # Single-sequence DSAKVCache: update, fetch, trim, state round-trip
    c = DSAKVCache()
    assert c.empty()
    assert c.is_trimmable()
    assert c.size() == 0

    k1 = mx.random.normal((1, 1, 10, 64))
    v1 = mx.random.normal((1, 1, 10, 64))
    ik1 = mx.random.normal((1, 1, 10, 32))
    fk, fv, fik = c.update_and_fetch(k1, v1, ik1)
    assert fk.shape == (1, 1, 10, 64)
    assert fv.shape == (1, 1, 10, 64)
    assert fik.shape == (1, 1, 10, 32)
    assert c.size() == 10
    assert not c.empty()
    assert c.nbytes > 0

    assert c.trim(3) == 3
    assert c.size() == 7
    st = c.state
    assert len(st) == 3 and st[0].shape == (1, 1, 7, 64) and st[2].shape == (1, 1, 7, 32)
    c2 = DSAKVCache()
    c2.state = st
    assert c2.size() == 7
    assert np.allclose(np.array(c2.state[2]), np.array(ik1[:, :, :7, :]))

    # BatchDSAKVCache: merge -> update -> extend -> filter -> extract
    ca = DSAKVCache()
    cb = DSAKVCache()
    ka, va, ika = mx.random.normal((1, 1, 5, 64)), mx.random.normal((1, 1, 5, 64)), mx.random.normal((1, 1, 5, 32))
    kb, vb, ikb = mx.random.normal((1, 1, 8, 64)), mx.random.normal((1, 1, 8, 64)), mx.random.normal((1, 1, 8, 32))
    ca.update_and_fetch(ka, va, ika)
    cb.update_and_fetch(kb, vb, ikb)

    bc = BatchDSAKVCache.merge([ca, cb])
    assert bc.size() == 8
    assert bc.left_padding.tolist() == [3, 0]
    assert bc.offset.tolist() == [5, 8]

    # Decode 1 step on merged batch
    kd = mx.random.normal((2, 1, 1, 64))
    vd = mx.random.normal((2, 1, 1, 64))
    ikd = mx.random.normal((2, 1, 1, 32))
    bc.update_and_fetch(kd, vd, ikd)
    assert bc.size() == 9
    assert bc.offset.tolist() == [6, 9]

    ex0 = bc.extract(0)
    ex1 = bc.extract(1)
    assert ex0.size() == 6 and ex1.size() == 9
    assert np.allclose(np.array(ex0.state[2][:, :, :5, :]), np.array(ika))
    assert np.allclose(np.array(ex0.state[2][:, :, 5:, :]), np.array(ikd[0:1]))
    assert np.allclose(np.array(ex1.state[2][:, :, :8, :]), np.array(ikb))

    # Filter down to index 1
    bc.filter(mx.array([1]))
    assert bc.offset.tolist() == [9]
    assert bc.left_padding.tolist() == [0]

    # Extend with another batch cache
    cc = DSAKVCache()
    cc.update_and_fetch(
        mx.random.normal((1, 1, 4, 64)),
        mx.random.normal((1, 1, 4, 64)),
        mx.random.normal((1, 1, 4, 32)),
    )
    bc2 = BatchDSAKVCache.merge([cc])
    bc.extend(bc2)
    assert bc.size() == 9
    assert bc.offset.tolist() == [9, 4]
    assert bc.left_padding.tolist() == [0, 5]


def test_batched_generation_matches_unbatched():
    """Verify BatchDSAKVCache + ArraysCache batched prefill/decode matches single-seq runs."""
    from mlx_lm.models.cache import ArraysCache

    params = _make_mini_params(pattern="M-M*EMEM-", topk=10, mxfp4=True)
    mx_w, _ = _make_native_weights(params, seed=2026, dtype=mx.float32)
    model = Model(ModelArgs.from_dict(params))
    model.load_weights(list(model.sanitize(mx_w).items()), strict=True)
    mx.eval(model.parameters())

    # Two sequences of different lengths (seq0=9 <= topk=10, seq1=13 > topk=10!)
    seq0_list = [10, 20, 30, 40, 50, 60, 70, 80, 90]
    seq1_list = [11, 21, 31, 41, 51, 61, 71, 81, 91, 101, 111, 121, 131]
    seq0 = mx.array([seq0_list], dtype=mx.int32)
    seq1 = mx.array([seq1_list], dtype=mx.int32)
    next0 = mx.array([[55]], dtype=mx.int32)
    next1 = mx.array([[66]], dtype=mx.int32)
    padded_batch = mx.array([[0, 0, 0, 0] + seq0_list, seq1_list], dtype=mx.int32)
    next_batch = mx.concatenate([next0, next1], axis=0)

    # 1. Exact IEEE-FP32 parity on CPU for BOTH merge-then-decode AND left-padded batched prefill!
    with mx.stream(mx.cpu):
        c0 = model.make_cache()
        out0_p_cpu = model(seq0, cache=c0)
        out0_d_cpu = model(next0, cache=c0)

        c1 = model.make_cache()
        out1_p_cpu = model(seq1, cache=c1)
        out1_d_cpu = model(next1, cache=c1)

        # 1a. Individual prefill -> merge -> batched decode
        c0_pre = model.make_cache()
        c1_pre = model.make_cache()
        model(seq0, cache=c0_pre)
        model(seq1, cache=c1_pre)
        merged_cpu = [ca.merge([ca, cb]) for ca, cb in zip(c0_pre, c1_pre)]
        out_merged_cpu = model(next_batch, cache=merged_cpu)

        # 1b. Left-padded batched prefill -> batched decode
        lp_cache = [
            ArraysCache(size=len(c.state), left_padding=[4, 0])
            if isinstance(c, ArraysCache)
            else BatchDSAKVCache([4, 0])
            for c in model.make_cache()
        ]
        out_lp_p_cpu = model(padded_batch, cache=lp_cache)
        out_lp_d_cpu = model(next_batch, cache=lp_cache)

    mx.eval(
        out0_p_cpu,
        out0_d_cpu,
        out1_p_cpu,
        out1_d_cpu,
        out_merged_cpu,
        out_lp_p_cpu,
        out_lp_d_cpu,
    )
    assert float(np.max(np.abs(np.array(out_merged_cpu[0:1]) - np.array(out0_d_cpu)))) < 1e-4
    assert float(np.max(np.abs(np.array(out_merged_cpu[1:2]) - np.array(out1_d_cpu)))) < 1e-4
    assert float(np.max(np.abs(np.array(out_lp_p_cpu[0:1, -1:]) - np.array(out0_p_cpu[:, -1:])))) < 1e-4
    assert float(np.max(np.abs(np.array(out_lp_p_cpu[1:2, -1:]) - np.array(out1_p_cpu[:, -1:])))) < 1e-4
    assert float(np.max(np.abs(np.array(out_lp_d_cpu[0:1]) - np.array(out0_d_cpu)))) < 1e-4
    assert float(np.max(np.abs(np.array(out_lp_d_cpu[1:2]) - np.array(out1_d_cpu)))) < 1e-4

    # 2. Metal GPU batched decode vs unbatched (GEMV vs GEMM TF32 rounding ~1e-2)
    c0_g = model.make_cache()
    model(seq0, cache=c0_g)
    out0_d = model(next0, cache=c0_g)
    c1_g = model.make_cache()
    model(seq1, cache=c1_g)
    out1_d = model(next1, cache=c1_g)

    c0_pre_g = model.make_cache()
    c1_pre_g = model.make_cache()
    model(seq0, cache=c0_pre_g)
    model(seq1, cache=c1_pre_g)
    merged_g = [ca.merge([ca, cb]) for ca, cb in zip(c0_pre_g, c1_pre_g)]
    out_batch_d = model(next_batch, cache=merged_g)
    mx.eval(out0_d, out1_d, out_batch_d)

    err0 = float(np.max(np.abs(np.array(out_batch_d[0:1]) - np.array(out0_d))))
    err1 = float(np.max(np.abs(np.array(out_batch_d[1:2]) - np.array(out1_d))))
    assert err0 < 3e-2, f"GPU Batched decode seq0 err={err0}"
    assert err1 < 3e-2, f"GPU Batched decode seq1 err={err1}"
    assert int(mx.argmax(out_batch_d[0, -1]).item()) == int(mx.argmax(out0_d[0, -1]).item())
    assert int(mx.argmax(out_batch_d[1, -1]).item()) == int(mx.argmax(out1_d[0, -1]).item())


def test_real_95b_params_and_index_key_coverage():
    """Read-only check against the real 95B params.json & consolidated.safetensors.index.json."""
    real_dir = Path(
        os.environ.get(
            "OMLX_NEMOCHONK_DIR",
            str(Path.home() / ".omlx/models/mistralai/NemoChonk-Nano-95B-A7B-Preview"),
        )
    )
    params_path = real_dir / "params.json"
    index_path = real_dir / "consolidated.safetensors.index.json"
    if not (params_path.is_file() and index_path.is_file()):
        return

    assert is_mistral_large5_dir(real_dir)
    cfg = load_mistral_large5_config(real_dir)
    assert cfg["model_type"] == "mistral_large5"
    assert cfg["num_hidden_layers"] == 40
    assert cfg["hidden_size"] == 3072
    assert cfg["vocab_size"] == 262144
    assert cfg["max_position_embeddings"] == 1048576
    assert cfg["experts_mxfp4"] is True
    assert "quantization" not in cfg
    assert sum(lt == "linear_attention" for lt in cfg["layer_types"]) == 32
    assert sum(lt == "full_attention" for lt in cfg["layer_types"]) == 8
    assert sum(ft == "moe" for ft in cfg["ffn_layer_types"]) == 28
    assert sum(ft == "dense" for ft in cfg["ffn_layer_types"]) == 4
    assert sum(ft == "none" for ft in cfg["ffn_layer_types"]) == 8

    # Verify every single one of the 60,861 real tensor names maps cleanly to Model parameters!
    with open(index_path, encoding="utf-8") as f:
        weight_map = json.load(f)["weight_map"]
    assert len(weight_map) == 60861

    # Instantiate real 40-layer Model structure (MXFP4SwitchLinear uses zero-init -> fast & tiny!)
    # Check key mapping without allocating 58 GB by mapping keys with dummy 0-byte placeholders
    args = ModelArgs.from_dict(cfg)
    assert len(blocks_of_sublayers(args.hybrid_layer_pattern)) == 72

    # Build expected parameter names from a lightweight dummy-dim model? Better: check Model(args)
    # Wait: full Model(args) only allocates lazy MLX arrays (not evaluated!) -> check param tree keys!
    model = Model(args)
    from mlx.utils import tree_flatten

    expected_keys = {k for k, _ in tree_flatten(model.parameters())}

    # Simulate sanitize key mapping on all 60,861 real keys (without stacking real tensors)
    sublayer_blocks = blocks_of_sublayers(args.hybrid_layer_pattern)
    from omlx.patches.mistral_large5.model import (
        _DROP_PREFIXES,
        _EXPERT_WEIGHT_RE,
        _SUBLAYER_RE,
        _map_ml5_sublayer_rest,
    )

    mapped_keys = set()
    conv_parts: Dict[int, set] = {}
    exp_counts: Dict[Tuple[int, str, str], int] = {}
    for raw_name in weight_map:
        if raw_name.startswith(_DROP_PREFIXES):
            continue
        if raw_name.endswith((".qscale_weight", ".qscale_act")):
            continue
        if ".image_tokens_fake_quantizer" in raw_name:
            continue
        if raw_name in ("tok_embeddings.weight", "mm_embeddings.tok_embeddings.weight"):
            name = "model.embed_tokens.weight"
        elif raw_name == "norm.weight":
            name = "model.norm.weight"
        elif raw_name == "output.weight":
            name = "lm_head.weight"
        elif raw_name == "wide_residual_readout.read_logit":
            name = "model.wide_residual_readout.read_logit"
        else:
            m = _SUBLAYER_RE.match(raw_name)
            assert m is not None, f"Unrecognized top-level key: {raw_name}"
            block_idx = sublayer_blocks[int(m.group(1))]
            name = f"model.layers.{block_idx}.{_map_ml5_sublayer_rest(m.group(2))}"

        em = _EXPERT_WEIGHT_RE.match(name)
        if em is not None:
            key = (int(em.group(1)), em.group(3), em.group(4))
            exp_counts[key] = exp_counts.get(key, 0) + 1
            continue
        if name.endswith((".q_conv1d.weight", ".k_conv1d.weight", ".v_conv1d.weight")):
            b = int(name.split(".")[2])
            conv_parts.setdefault(b, set()).add(name.rsplit(".", 2)[-2])
            continue
        mapped_keys.add(name)

    for b, parts in conv_parts.items():
        assert parts == {"q_conv1d", "k_conv1d", "v_conv1d"}
        mapped_keys.add(f"model.layers.{b}.self_attn.conv1d.weight")

    for (b, proj, kind), cnt in exp_counts.items():
        assert cnt == 512, f"Layer {b} {proj}.{kind} has {cnt} experts"
        suffix = "weight" if kind == "weight" else "scales"
        mapped_keys.add(f"model.layers.{b}.mlp.experts.{proj}.{suffix}")

    missing = expected_keys - mapped_keys
    unexpected = mapped_keys - expected_keys
    assert not missing, f"Missing keys in real 95B index: {sorted(missing)[:10]}"
    assert not unexpected, f"Unexpected keys in real 95B index: {sorted(unexpected)[:10]}"


def test_custom_kernel_fast_paths_match_reference():
    """Verify gated_delta_pipelined, dsa_topk_indices, and moe_weighted_sum fast paths."""
    from mlx_lm.models.gated_delta import gated_delta_ops
    from omlx.patches.mistral_large5 import model as ml5_mod
    from omlx.patches.mistral_large5.model import (
        MistralGDPAttention,
        MistralLarge5Indexer,
        MistralSwitchMLP,
    )

    # 1. GDP pipelined Metal kernel (Dk=128, Dv=64, steps >= 12) vs CPU gated_delta_ops
    params = _make_mini_params(pattern="M*E", topk=512, mxfp4=True)
    params["gdp"]["key_dim"] = 128
    params["gdp"]["value_dim"] = 64
    params["gdp"]["num_heads"] = 4
    params["moe"]["num_experts_per_tok"] = 8
    params["moe"]["num_experts"] = 16
    args = ModelArgs.from_dict(params)

    gdp = MistralGDPAttention(args)
    mx.random.seed(11)
    steps = 48  # 16 tokens * 3 Householder steps (>= 12 triggers gated_delta_pipelined)
    q = (mx.random.normal((1, steps, 4, 128)) * 0.1).astype(mx.float32)
    k = (mx.random.normal((1, steps, 4, 128)) * 0.1).astype(mx.float32)
    v = (mx.random.normal((1, steps, 4, 64)) * 0.1).astype(mx.float32)
    g = mx.sigmoid(mx.random.normal((1, steps, 4)) + 2.0).astype(mx.float32)
    beta = mx.sigmoid(mx.random.normal((1, steps, 4))).astype(mx.float32)
    st = mx.zeros((1, 4, 64, 128), dtype=mx.float32)
    y_fast, s_fast = gdp._run_delta_steps(q, k, v, g, beta, st, None)
    with mx.stream(mx.cpu):
        y_ref, s_ref = gated_delta_ops(q, k, v, g, beta, st, None)
    mx.eval(y_fast, s_fast, y_ref, s_ref)
    assert float(mx.max(mx.abs(y_fast - y_ref)).item()) < 1e-5
    assert float(mx.max(mx.abs(s_fast - s_ref)).item()) < 1e-5

    # 2. DSA native top-k (topk=512, BF16, causal mask) vs fallback argpartition
    idx_mod = MistralLarge5Indexer(args)
    L_q, S_k = 32, 1024
    x_q = (mx.random.normal((1, L_q, args.hidden_size)) * 0.2).astype(mx.bfloat16)
    ik = (mx.random.normal((1, 1, S_k, args.index_head_dim)) * 0.2).astype(mx.bfloat16)
    # Causal mask where offset = S_k - L_q so every query has >= 993 valid keys (> topk=512)
    rows = mx.arange(S_k - L_q, S_k)[:, None]
    cols = mx.arange(S_k)[None, :]
    bool_mask = (cols <= rows)[None, None, :, :]
    top_fast = idx_mod.select_topk(x_q, ik, bool_mask)
    saved_s = ml5_mod._sparse_index_fast
    try:
        ml5_mod._sparse_index_fast = None
        top_fb = idx_mod.select_topk(x_q, ik, bool_mask)
    finally:
        ml5_mod._sparse_index_fast = saved_s
    # Compute the exact BF16 masked scores to verify strict top-k optimality (exact modulo ties)
    iq = idx_mod.wq_b(idx_mod.q_input_norm(x_q)).reshape(
        1, L_q, idx_mod.n_heads, idx_mod.head_dim
    ).transpose(0, 2, 1, 3)
    iw = (idx_mod.weights_proj(x_q).astype(mx.float32) * idx_mod.weights_scale).transpose(0, 2, 1)[..., None]
    scores_f32 = mx.sum(mx.maximum(mx.matmul(iq, ik.swapaxes(-1, -2)).astype(mx.float32), 0.0) * iw, axis=1, keepdims=True)
    scores_16 = mx.where(bool_mask, scores_f32.astype(mx.bfloat16), mx.array(mx.finfo(mx.bfloat16).min, mx.bfloat16))
    mx.eval(top_fast, top_fb, scores_16)
    assert top_fast.shape == (1, 1, L_q, 512)
    tf_np = np.array(top_fast)[0, 0]
    s16_np = np.array(scores_16.astype(mx.float32))[0, 0]
    for r in range(L_q):
        assert int(tf_np[r].max()) <= (S_k - L_q + r)
        assert len(set(tf_np[r].tolist())) == 512  # all unique indices
        kth_val = float(np.partition(s16_np[r], -512)[-512])
        sel_vals = s16_np[r, tf_np[r]]
        # Every selected index has score >= kth cutoff, and every strictly-greater key is selected
        assert float(sel_vals.min()) >= kth_val
        strict_above = set(np.where(s16_np[r] > kth_val)[0].tolist())
        assert strict_above.issubset(set(tf_np[r].tolist()))

    # 3. MXFP4 MistralSwitchMLP fused moe_weighted_sum (top_k=8, T=16 -> routes=128 >= 64)
    sw = MistralSwitchMLP(
        input_dims=64,
        hidden_dims=64,
        num_experts=16,
        clamp_scale=16.0,
        mxfp4=True,
    )
    w1_q, s1_q = mx.quantize((mx.random.normal((16, 64, 64)) * 0.1).astype(mx.bfloat16), group_size=32, bits=4, mode="mxfp4")
    w2_q, s2_q = mx.quantize((mx.random.normal((16, 64, 64)) * 0.1).astype(mx.bfloat16), group_size=32, bits=4, mode="mxfp4")
    sw.w1["weight"] = w1_q
    sw.w1["scales"] = s1_q
    sw.w2["weight"] = w2_q
    sw.w2["scales"] = s2_q
    x_moe = (mx.random.normal((1, 16, 64)) * 0.2).astype(mx.bfloat16)
    logits = mx.random.normal((1, 16, 16))
    inds = mx.argpartition(-logits, kth=7, axis=-1)[..., :8].astype(mx.uint32)
    weights = mx.softmax(mx.take_along_axis(logits, inds, axis=-1), axis=-1).astype(mx.float32)
    out_fused = sw(x_moe, inds, weights=weights)
    # Compare against unweighted output + explicit FP32 sum
    out_unw = sw(x_moe, inds, weights=None)
    out_ref = mx.sum(out_unw.astype(mx.float32) * weights[..., None], axis=-2).astype(mx.bfloat16)
    mx.eval(out_fused, out_ref)
    assert out_fused.shape == (1, 16, 64) and out_fused.dtype == mx.bfloat16
    assert float(mx.max(mx.abs(out_fused.astype(mx.float32) - out_ref.astype(mx.float32))).item()) < 5e-3
    # Ensure graceful fallback when custom kernels are absent
    saved_q = ml5_mod._quant_matmul_fast
    try:
        ml5_mod._quant_matmul_fast = None
        out_fb = sw(x_moe, inds, weights=weights)
        mx.eval(out_fb)
        assert float(mx.max(mx.abs(out_fb.astype(mx.float32) - out_ref.astype(mx.float32))).item()) == 0.0
    finally:
        ml5_mod._quant_matmul_fast = saved_q


def test_decode_metal_kernels_and_zero_copy_fusion_parity():
    """Verify fused Metal decode kernels (lm_head, GDP mega-kernel, WideRes, FFN) & oQ4e quantized fusion."""
    from mlx.utils import tree_flatten
    from mlx_lm.models.cache import ArraysCache
    from omlx.patches.mistral_large5.model import (
        ClampedReLU2FeedForward,
        _wide_residual_read_pair_normed,
        bf16_fp32_linear,
    )

    mx.random.seed(2026)

    # 1. bf16_fp32_linear: Metal GEMV (M=1, M=4) + large-N chunked prefill (M=10, N=36000)
    w_small = (mx.random.normal((512, 256)) * 0.05).astype(mx.bfloat16)
    for shape in [(1, 1, 256), (2, 2, 256)]:
        x = mx.random.normal(shape).astype(mx.bfloat16)
        got = bf16_fp32_linear(x, w_small)
        ref = mx.matmul(x.astype(mx.float32), w_small.astype(mx.float32).T)
        mx.eval(got, ref)
        assert got.dtype == mx.float32 and got.shape == (*shape[:-1], 512)
        assert float(mx.max(mx.abs(got - ref)).item()) < 1e-4

    w_big = (mx.random.normal((36000, 128)) * 0.05).astype(mx.bfloat16)
    x_big = mx.random.normal((1, 10, 128)).astype(mx.bfloat16)
    got_big = bf16_fp32_linear(x_big, w_big)
    ref_big = mx.matmul(x_big.astype(mx.float32), w_big.astype(mx.float32).T)
    mx.eval(got_big, ref_big)
    assert float(mx.max(mx.abs(got_big - ref_big)).item()) < 1e-4

    # 2. Mega-fused T=1 GDP kernel vs CPU reference (both decay_lower_bound=None and -0.5, B=1 and B=2)
    for lb in (None, -0.5):
        params = _make_mini_params(pattern="M-", decay_lower_bound=lb, mxfp4=False)
        args = ModelArgs.from_dict(params)
        gdp = MistralGDPAttention(args)
        gdp.apply(lambda p: p.astype(mx.bfloat16) if p.dtype == mx.float32 else p)
        mx.eval(gdp.parameters())

        for B in (1, 2):
            c_gpu = ArraysCache(size=2)
            c_cpu = ArraysCache(size=2)
            x_pre = (mx.random.normal((B, 5, args.hidden_size)) * 0.2).astype(mx.bfloat16)
            _ = gdp(x_pre, cache=c_gpu)
            mx.eval(c_gpu.state)
            c_cpu[0] = mx.array(c_gpu[0])
            c_cpu[1] = mx.array(c_gpu[1])

            x_step = (mx.random.normal((B, 1, args.hidden_size)) * 0.2).astype(mx.bfloat16)
            y_gpu = gdp(x_step, cache=c_gpu)
            with mx.stream(mx.cpu):
                y_cpu = gdp(x_step, cache=c_cpu)
            mx.eval(y_gpu, c_gpu[0], c_gpu[1], y_cpu, c_cpu[0], c_cpu[1])
            assert float(mx.max(mx.abs(y_gpu.astype(mx.float32) - y_cpu.astype(mx.float32))).item()) < 1e-2
            assert float(mx.max(mx.abs(c_gpu[0][:, :2].astype(mx.float32) - c_cpu[0][:, :2].astype(mx.float32))).item()) == 0.0
            assert float(mx.max(mx.abs(c_gpu[0].astype(mx.float32) - c_cpu[0].astype(mx.float32))).item()) < 1e-2
            assert float(mx.max(mx.abs(c_gpu[1] - c_cpu[1])).item()) < 2e-2

    # 3. Fused WideResidual Metal kernels + dynamic logit mutation invalidation
    wr1 = WideResidualConnection(3, 0.1)
    wr2 = WideResidualConnection(3, 0.1)
    n1 = nn.RMSNorm(128, eps=1e-5)
    n2 = nn.RMSNorm(128, eps=1e-5)
    n1.weight = (1.0 + mx.random.normal((128,)) * 0.1).astype(mx.bfloat16)
    n2.weight = (1.0 + mx.random.normal((128,)) * 0.1).astype(mx.bfloat16)
    wr1.read_logit = mx.array([0.2, -0.3, 0.5], dtype=mx.float32)
    wr2.read_logit = mx.array([-0.4, 0.7, 0.1], dtype=mx.float32)
    wr1.write_logit = mx.array([0.1, 0.4, -0.2], dtype=mx.float32)
    wr1.retention_logit = mx.array([0.8, -0.1, 0.3], dtype=mx.float32)
    streams = mx.random.normal((2, 1, 3, 128)).astype(mx.bfloat16)
    upd = mx.random.normal((2, 1, 128)).astype(mx.bfloat16)
    mx.eval(wr1.parameters(), wr2.parameters(), n1.parameters(), n2.parameters(), streams, upd)

    p1_g, p2_g = _wide_residual_read_pair_normed(streams, wr1, n1, wr2, n2)
    s_g, f_g = wr1.write_and_read_normed(streams, upd, wr2, n2)
    with mx.stream(mx.cpu):
        p1_c = wr1.read_normed(streams, n1)
        p2_c = wr2.read_normed(streams, n2)
        s_c = wr1.write(streams, upd)
        f_c = wr2.read_normed(s_c, n2)
    mx.eval(p1_g, p2_g, s_g, f_g, p1_c, p2_c, s_c, f_c)
    assert float(mx.max(mx.abs(p1_g.astype(mx.float32) - p1_c.astype(mx.float32))).item()) < 2e-2
    assert float(mx.max(mx.abs(p2_g.astype(mx.float32) - p2_c.astype(mx.float32))).item()) < 2e-2
    assert float(mx.max(mx.abs(s_g.astype(mx.float32) - s_c.astype(mx.float32))).item()) < 1e-2
    assert float(mx.max(mx.abs(f_g.astype(mx.float32) - f_c.astype(mx.float32))).item()) < 2e-2

    # Mutating read_logit must immediately invalidate cached alpha!
    wr1.read_logit = mx.array([-1.5, 2.0, -0.8], dtype=mx.float32)
    r_after = wr1.read_normed(streams, n1)
    with mx.stream(mx.cpu):
        r_after_ref = wr1.read_normed(streams, n1)
    mx.eval(r_after, r_after_ref)
    assert float(mx.max(mx.abs(r_after.astype(mx.float32) - r_after_ref.astype(mx.float32))).item()) < 2e-2

    # 4. Fused ClampedReLU2FeedForward T=1 BF16 parity
    ffn = ClampedReLU2FeedForward(128, 256, 16.0)
    ffn.apply(lambda p: p.astype(mx.bfloat16) if p.dtype == mx.float32 else p)
    x_ffn = mx.random.normal((2, 1, 128)).astype(mx.bfloat16)
    mx.eval(ffn.parameters(), x_ffn)
    y_ffn_gpu = ffn(x_ffn)
    with mx.stream(mx.cpu):
        y_ffn_cpu = ffn(x_ffn)
    mx.eval(y_ffn_gpu, y_ffn_cpu)
    assert float(mx.max(mx.abs(y_ffn_gpu.astype(mx.float32) - y_ffn_cpu.astype(mx.float32))).item()) < 2e-2

    # 5. Quantized trunk (oQ4e-style nn.QuantizedLinear) + MXFP4 routed experts + zero-copy fusion
    params = _make_mini_params(pattern="M-M*EMEM-", topk=12, mxfp4=True)
    mx_w, _ = _make_native_weights(params, seed=101, dtype=mx.bfloat16)
    model = Model(ModelArgs.from_dict(params))
    keys_before = {k for k, _ in tree_flatten(model.parameters())}
    model.load_weights(list(model.sanitize(mx_w).items()), strict=True)
    # Quantize linear trunk (leaving w_decay, w_beta, gate, weights_proj, conv1d unquantized like oQ4e!)
    nn.quantize(
        model,
        group_size=32,
        bits=4,
        class_predicate=lambda path, mod: (
            isinstance(mod, nn.Linear)
            and not isinstance(mod, nn.QuantizedLinear)
            and not path.endswith((".w_decay", ".w_beta", ".gate", ".weights_proj"))
        ),
    )
    mx.eval(model.parameters())
    cache = model.make_cache()
    toks = mx.array([[5, 12, 23, 34, 45, 56]], dtype=mx.int32)
    out_p = model(toks, cache=cache)
    out_d = model(mx.array([[67]], dtype=mx.int32), cache=cache)
    mx.eval(out_p, out_d)
    assert out_p.dtype == mx.float32 and out_d.dtype == mx.float32
    assert not mx.any(mx.isnan(out_d)).item()

    # Verify plain BF16 model keeps exact parameter key tree after lazy fusion triggers
    model_bf16 = Model(ModelArgs.from_dict(params))
    model_bf16.load_weights(list(model_bf16.sanitize(mx_w).items()), strict=True)
    mx.eval(model_bf16.parameters())
    _ = model_bf16(mx.array([[5]], dtype=mx.int32), cache=model_bf16.make_cache())
    keys_after = {k for k, _ in tree_flatten(model_bf16.parameters())}
    assert keys_before == keys_after


def test_phase2_nax_sparse_prefill_gdp16_shared_indexer_and_8bit_trunk(tmp_path: Path):
    """Verify Phase 2: NAX gather sparse prefill, T>1 GDP16 kernel, sharing='shared', and 8-bit trunk."""
    from mlx_lm.models.cache import ArraysCache
    from mlx_lm.utils import load_model as mlx_load_model
    from omlx.patches.mistral_large5 import model as ml5_mod

    mx.random.seed(2027)

    # 1. NAX indexer + O(L*topk) gather-based sparse DSA prefill (head_dim=128, topk=512, S=640, L=64)
    params_dsa = _make_mini_params(pattern="M*", topk=512, mxfp4=False)
    params_dsa["dsa"]["head_dim"] = 128
    params_dsa["dsa"]["n_heads"] = 4
    args_dsa = ModelArgs.from_dict(params_dsa)
    dsa = MistralSparseMQAAttention(args_dsa, use_sparse=True, has_indexer=True)
    dsa.apply(lambda p: p.astype(mx.bfloat16) if p.dtype == mx.float32 else p)
    mx.eval(dsa.parameters())

    c_gpu = DSAKVCache()
    c_cpu = DSAKVCache()
    x_ctx = (mx.random.normal((1, 576, args_dsa.hidden_size)) * 0.15).astype(mx.bfloat16)
    _ = dsa(x_ctx, mask="causal", cache=c_gpu)
    mx.eval(c_gpu.keys, c_gpu.values, c_gpu.indexer_keys)
    c_cpu.state = (mx.array(c_gpu.state[0]), mx.array(c_gpu.state[1]), mx.array(c_gpu.state[2]))

    x_q = (mx.random.normal((1, 64, args_dsa.hidden_size)) * 0.15).astype(mx.bfloat16)
    out_gpu, topk_gpu = dsa(x_q, mask="causal", cache=c_gpu, return_topk=True)
    with mx.stream(mx.cpu):
        out_cpu, topk_cpu = dsa(x_q, mask="causal", cache=c_cpu, return_topk=True)
    mx.eval(out_gpu, topk_gpu, out_cpu, topk_cpu)
    assert out_gpu.shape == (1, 64, args_dsa.hidden_size)
    assert topk_gpu is not None and topk_gpu.shape == (1, 1, 64, 512)
    assert not mx.any(mx.isnan(out_gpu)).item()
    # Both GPU (NAX + gather) and CPU (exact FP32 + gather) should agree within BF16 tolerance
    err_sparse = float(mx.max(mx.abs(out_gpu.astype(mx.float32) - out_cpu.astype(mx.float32))).item())
    assert err_sparse < 5e-2, f"NAX gather sparse prefill err={err_sparse}"

    # Verify gather-based O(L*topk) sparse prefill matches Flash SDPA masked path exactly!
    q_chk, k_chk, v_chk, _ = dsa._project_qkv_ik(x_q)
    k_all, v_all, _ = c_gpu.fetch()
    g_out = dsa._sparse_mqa_prefill(
        q_chk, k_all, v_all, topk_gpu, offset=576, bool_mask=None, force_gather=True
    )
    s_out = dsa._sparse_mqa_prefill(
        q_chk, k_all, v_all, topk_gpu, offset=576, bool_mask=None, force_gather=False
    )
    mx.eval(g_out, s_out)
    assert float(mx.max(mx.abs(g_out.astype(mx.float32) - s_out.astype(mx.float32))).item()) < 2e-2

    # Left-padded B=2 batched sparse prefill (all-masked leading rows must never produce NaN!)
    params_lp = _make_mini_params(pattern="M*", topk=4, mxfp4=False)
    dsa_lp = MistralSparseMQAAttention(ModelArgs.from_dict(params_lp), use_sparse=True, has_indexer=True)
    dsa_lp.apply(lambda p: p.astype(mx.bfloat16) if p.dtype == mx.float32 else p)
    mx.eval(dsa_lp.parameters())
    bc = BatchDSAKVCache([4, 0])
    x_lp = (mx.random.normal((2, 72, params_lp["dim"])) * 0.2).astype(mx.bfloat16)
    mask_lp = bc.make_mask(72)
    out_lp = dsa_lp(x_lp, mask=mask_lp, cache=bc)
    mx.eval(out_lp)
    assert out_lp.shape == (2, 72, params_lp["dim"])
    assert not mx.any(mx.isnan(out_lp)).item()

    # 2. T > 1 16-row smem-staged 8-lane GDP prefill kernel (T=4 MTP verify, T=64 short prefill, B=2 masked)
    params_gdp = _make_mini_params(pattern="M-", decay_lower_bound=-0.5, mxfp4=False)
    gdp = MistralGDPAttention(ModelArgs.from_dict(params_gdp))
    gdp.apply(lambda p: p.astype(mx.bfloat16) if p.dtype == mx.float32 else p)
    mx.eval(gdp.parameters())

    for B_g, T_g, use_mask in [(1, 4, False), (1, 64, False), (2, 12, True)]:
        xg = (mx.random.normal((B_g, T_g, params_gdp["dim"])) * 0.2).astype(mx.bfloat16)
        mg = mx.array([[False, False, False, False] + [True] * (T_g - 4), [True] * T_g]) if use_mask else None
        cg = ArraysCache(size=2)
        cc = ArraysCache(size=2)
        yg = gdp(xg, mask=mg, cache=cg)
        with mx.stream(mx.cpu):
            yc = gdp(xg, mask=mg, cache=cc)
        mx.eval(yg, cg[0], cg[1], yc, cc[0], cc[1])
        assert float(mx.max(mx.abs(yg.astype(mx.float32) - yc.astype(mx.float32))).item()) < 2e-2
        assert float(mx.max(mx.abs(cg[1] - cc[1])).item()) < 3e-2

    # 3. sharing="shared" DSA indexer propagation ("F" -> "S") across prefill and decode
    params_sh = _make_mini_params(pattern="M*M*E", topk=8, mxfp4=False)
    params_sh["dsa"]["sharing"] = "off,full,off,shared,off"
    args_sh = ModelArgs.from_dict(params_sh)
    assert args_sh.index_topk_pattern == ["D", "F", "D", "S"]
    model_sh = Model(args_sh)
    assert model_sh.layers[1].self_attn.indexer is not None
    assert model_sh.layers[3].self_attn.indexer is None
    assert model_sh.layers[3].self_attn.use_sparse is True
    mx.eval(model_sh.parameters())

    toks_sh = mx.random.randint(0, params_sh["vocab_size"], (1, 14), dtype=mx.int32)
    c_sh_gpu = model_sh.make_cache()
    c_sh_cpu = model_sh.make_cache()
    o_sh_pre_g = model_sh(toks_sh[:, :12], cache=c_sh_gpu)
    o_sh_dec_g = model_sh(toks_sh[:, 12:13], cache=c_sh_gpu)
    with mx.stream(mx.cpu):
        o_sh_pre_c = model_sh(toks_sh[:, :12], cache=c_sh_cpu)
        o_sh_dec_c = model_sh(toks_sh[:, 12:13], cache=c_sh_cpu)
    mx.eval(o_sh_pre_g, o_sh_dec_g, o_sh_pre_c, o_sh_dec_c)
    assert float(mx.max(mx.abs(o_sh_pre_g - o_sh_pre_c)).item()) < 5e-2
    assert float(mx.max(mx.abs(o_sh_dec_g - o_sh_dec_c)).item()) < 5e-2

    # 4. Full affine 8-bit trunk (bits=8, group_size=64) + lossless MXFP4 experts round-trip via mlx_lm.load_model
    apply_mistral_large5_patch()
    params_q8 = _make_mini_params(pattern="M-M*EMEM-", topk=10, mxfp4=True)
    mx_w, _ = _make_native_weights(params_q8, seed=808, dtype=mx.bfloat16)
    norm_cfg = normalize_params_dict(params_q8)
    ref_model = Model(ModelArgs.from_dict(norm_cfg))
    ref_model.load_weights(list(ref_model.sanitize(mx_w).items()), strict=True)
    mx.eval(ref_model.parameters())

    # Simulate --trunk-bits 8 conversion (group_size=64, bits=8, mode="affine") + untouched MXFP4 experts
    q8_model = Model(ModelArgs.from_dict(norm_cfg))
    q8_model.load_weights(list(q8_model.sanitize(mx_w).items()), strict=True)
    nn.quantize(
        q8_model,
        group_size=64,
        bits=8,
        mode="affine",
        class_predicate=lambda path, mod: (
            hasattr(mod, "to_quantized")
            and not path.endswith((".w_decay", ".w_beta", ".gate", ".weights_proj"))
            and (mod.weight.shape[-1] % 64 == 0)
        ),
    )
    mx.eval(q8_model.parameters())

    from mlx.utils import tree_flatten as _tf
    q8_dir = tmp_path / "ml5_q8_ckpt"
    q8_dir.mkdir()
    q8_cfg = dict(norm_cfg)
    q8_cfg["quantization"] = {"group_size": 64, "bits": 8, "mode": "affine"}
    (q8_dir / "config.json").write_text(json.dumps(q8_cfg), encoding="utf-8")
    mx.save_safetensors(str(q8_dir / "model.safetensors"), dict(_tf(q8_model.parameters())))

    loaded_q8, _ = mlx_load_model(q8_dir)
    assert isinstance(loaded_q8.model.embed_tokens, nn.QuantizedEmbedding)
    assert isinstance(loaded_q8.lm_head, nn.QuantizedLinear)
    assert isinstance(loaded_q8.layers[0].self_attn.wq, nn.QuantizedLinear)
    assert not isinstance(loaded_q8.layers[0].self_attn.w_decay, nn.QuantizedLinear)
    assert isinstance(loaded_q8.layers[2].self_attn.wq, nn.QuantizedLinear)
    assert isinstance(loaded_q8.layers[2].self_attn.indexer.wk, nn.QuantizedLinear)
    assert not isinstance(loaded_q8.layers[2].mlp.gate, nn.QuantizedLinear)
    assert loaded_q8.layers[2].mlp.experts.w1.mode == "mxfp4"

    toks_q8 = mx.array([[10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120]], dtype=mx.int32)
    c_ref = ref_model.make_cache()
    c_q8 = loaded_q8.make_cache()
    r_pre = ref_model(toks_q8[:, :10], cache=c_ref)
    r_dec = ref_model(toks_q8[:, 10:11], cache=c_ref)
    q_pre = loaded_q8(toks_q8[:, :10], cache=c_q8)
    q_dec = loaded_q8(toks_q8[:, 10:11], cache=c_q8)
    mx.eval(r_pre, r_dec, q_pre, q_dec)
    assert q_pre.dtype == mx.float32 and q_dec.dtype == mx.float32
    assert float(mx.mean(mx.abs(q_pre - r_pre)).item()) < 0.05
    assert float(mx.max(mx.abs(q_pre - r_pre)).item()) < 0.35
    assert float(mx.mean(mx.abs(q_dec - r_dec)).item()) < 0.05
    assert float(mx.max(mx.abs(q_dec - r_dec)).item()) < 0.35
    assert int(mx.argmax(q_dec[0, -1]).item()) == int(mx.argmax(r_dec[0, -1]).item())
    # Verify 4-way quantized fusion triggered cleanly on both GDP and DSA!
    assert getattr(loaded_q8.layers[0].self_attn, "_fused_in_proj_quant", None) is not None
    assert getattr(loaded_q8.layers[2].self_attn, "_fused_qkv_ik_quant", None) is not None


def test_mtp_verify_multi_token_fast_paths_parity():
    """Verify all T=2..4 MTP verify Metal fast paths match exact references.

    Covers:
    1. Single-W-load multi-row `bf16_fp32_linear` (M in {2, 3, 4}, exact & unaligned N)
    2. Multi-token mega-fused GDP kernel (`_get_gdp_mega_mt_kernel`, T in {2, 3, 4}, B in {1, 2},
       both decay_lower_bound=None and -0.5) vs sequential T=1 decode & CPU FP32 reference
    3. Deduplicated multi-token OCP MXFP4 `MistralSwitchMLP` (T in {2, 3, 4}, all-unique,
       partial-overlap, full-overlap, AND synthetic within-token duplicate expert indices,
       with and without weights) vs `mx.gather_qmm + clamped_relu2` reference
    4. Compiled `T <= 4` `MistralLatentMoE` router (both `score` and `logit` bias spaces)
    """
    from mlx.utils import tree_map as _tm
    from mlx_lm.models.cache import ArraysCache
    from omlx.patches.mistral_large5.model import (
        MistralGDPAttention,
        MistralLatentMoE,
        MistralSwitchMLP,
        bf16_fp32_linear,
        clamped_relu2,
    )

    # 1. Unified single-shader multi-row bf16_fp32_linear (M = 2..6)
    for N, K in [(1280, 3072), (1283, 256)]:
        w = (mx.random.normal((N, K)) * 0.1).astype(mx.bfloat16)
        mx.eval(w)
        for M in (2, 3, 4, 5, 6):
            x = (mx.random.normal((1, M, K)) * 0.25).astype(mx.bfloat16)
            mx.eval(x)
            got = bf16_fp32_linear(x, w)
            with mx.stream(mx.cpu):
                ref = mx.matmul(x.astype(mx.float32), w.astype(mx.float32).T)
            mx.eval(got, ref)
            assert got.dtype == mx.float32
            assert got.shape == (1, M, N)
            err = float(mx.max(mx.abs(got - ref)).item())
            assert err < 1e-4, f"multi-row bf16_fp32_linear M={M} N={N} err={err}"

    # 2. Multi-token mega-fused GDP kernel (T = 2, 3, 4; B = 1, 2; decay_lb = None, -0.5)
    for lb in (None, -0.5):
        args_gdp = ModelArgs(
            hidden_size=256,
            linear_num_key_heads=4,
            linear_num_value_heads=4,
            linear_key_head_dim=128,
            linear_value_head_dim=64,
            linear_conv_kernel_dim=4,
            linear_num_householder=3,
            linear_decay_lower_bound=lb,
        )
        gdp = MistralGDPAttention(args_gdp)
        gdp.update(_tm(lambda a: a.astype(mx.bfloat16), gdp.parameters()))
        gdp.A_log = mx.random.normal((4,)) * 0.2
        gdp.dt_bias = mx.random.normal((4,)) * 0.2
        mx.eval(gdp.parameters())

        for B, T in [(1, 2), (1, 3), (1, 4), (1, 5), (1, 6), (2, 4)]:
            x = (mx.random.normal((B, T, 256)) * 0.2).astype(mx.bfloat16)
            cs0 = (mx.random.normal((B, 3, gdp.conv_dim)) * 0.1).astype(mx.bfloat16)
            ss0 = (mx.random.normal((B, 4, 64, 128)) * 0.1).astype(mx.float32)
            mx.eval(x, cs0, ss0)

            # Multi-token fused path
            c_mt = ArraysCache(size=2)
            c_mt[0] = cs0
            c_mt[1] = ss0
            y_mt = gdp(x, cache=c_mt)

            # Sequential T=1 mega-kernel path
            c_seq = ArraysCache(size=2)
            c_seq[0] = cs0
            c_seq[1] = ss0
            ys_seq = []
            for t in range(T):
                ys_seq.append(gdp(x[:, t : t + 1, :], cache=c_seq))
            y_seq = mx.concatenate(ys_seq, axis=1)

            # CPU reference path
            c_cpu = ArraysCache(size=2)
            c_cpu[0] = cs0
            c_cpu[1] = ss0
            with mx.stream(mx.cpu):
                y_cpu = gdp(x, cache=c_cpu)

            mx.eval(y_mt, c_mt[0], c_mt[1], y_seq, c_seq[0], c_seq[1], y_cpu, c_cpu[0], c_cpu[1])
            assert y_mt.shape == (B, T, 256)
            assert c_mt[0].shape == cs0.shape and c_mt[1].shape == ss0.shape
            dy_seq = float(mx.max(mx.abs(y_mt.astype(mx.float32) - y_seq.astype(mx.float32))).item())
            dcs_seq = float(mx.max(mx.abs(c_mt[0].astype(mx.float32) - c_seq[0].astype(mx.float32))).item())
            dss_seq = float(mx.max(mx.abs(c_mt[1] - c_seq[1])).item())
            dy_cpu = float(mx.max(mx.abs(y_mt.astype(mx.float32) - y_cpu.astype(mx.float32))).item())
            assert dy_seq < 5e-3, f"GDP mt vs seq y err={dy_seq} (B={B}, T={T}, lb={lb})"
            assert dcs_seq < 5e-3, f"GDP mt vs seq conv_state err={dcs_seq}"
            assert dss_seq < 5e-3, f"GDP mt vs seq ssm_state err={dss_seq}"
            assert dy_cpu < 2e-2, f"GDP mt vs cpu y err={dy_cpu} (B={B}, T={T}, lb={lb})"

    # 3. Deduplicated multi-token OCP MXFP4 MistralSwitchMLP (T = 2, 3, 4)
    E, L, I, top_k = 32, 64, 128, 6
    smlp = MistralSwitchMLP(L, I, E, clamp_scale=16.0, mxfp4=True)
    smlp.w1.weight = mx.random.randint(0, 2**31 - 1, smlp.w1.weight.shape, dtype=mx.uint32)
    smlp.w1.scales = mx.random.randint(120, 125, smlp.w1.scales.shape, dtype=mx.uint8)
    smlp.w2.weight = mx.random.randint(0, 2**31 - 1, smlp.w2.weight.shape, dtype=mx.uint32)
    smlp.w2.scales = mx.random.randint(120, 125, smlp.w2.scales.shape, dtype=mx.uint8)
    mx.eval(smlp.parameters())

    for T in (1, 2, 3, 4, 5, 6):
        x = (mx.random.normal((1, T, L)) * 0.25).astype(mx.bfloat16)
        wts = (mx.random.uniform(0.05, 0.3, (1, T, top_k))).astype(mx.float32)
        index_cases = {
            "unique": mx.arange(T * top_k, dtype=mx.uint32).reshape(1, T, top_k) % E,
            "partial_overlap": (mx.arange(T * top_k, dtype=mx.uint32) % 9).reshape(1, T, top_k),
            "full_overlap": mx.broadcast_to(
                mx.arange(top_k, dtype=mx.uint32)[None, None, :], (1, T, top_k)
            ),
            # Edge case: repeated expert ID within the SAME token!
            "intra_tok_dup": mx.full((1, T, top_k), 5, dtype=mx.uint32),
        }
        mx.eval(x, wts, *index_cases.values())

        for label, idx in index_cases.items():
            got_w = smlp(x, idx, weights=wts)
            got_raw = smlp(x, idx, weights=None)
            # Reference via gather_qmm + clamped_relu2
            xe = mx.expand_dims(x, (-2, -3))
            h_ref = clamped_relu2(smlp.w1(xe, idx, sorted_indices=False), 16.0)
            raw_ref = smlp.w2(h_ref, idx, sorted_indices=False).squeeze(-2)
            w_ref = mx.sum(raw_ref.astype(mx.float32) * wts[..., None], axis=-2).astype(mx.bfloat16)
            mx.eval(got_w, got_raw, w_ref, raw_ref)

            diff_raw = float(mx.max(mx.abs(got_raw.astype(mx.float32) - raw_ref.astype(mx.float32))).item())
            diff_w = float(mx.max(mx.abs(got_w.astype(mx.float32) - w_ref.astype(mx.float32))).item())
            scale_ref = max(float(mx.max(mx.abs(raw_ref.astype(mx.float32))).item()), 1.0)
            assert diff_raw / scale_ref < 2e-2, f"MXFP4 dedup raw T={T} {label} rel={diff_raw/scale_ref}"
            assert diff_w / scale_ref < 2e-2, f"MXFP4 dedup weighted T={T} {label} rel={diff_w/scale_ref}"

    # 4. Compiled T <= 4 MistralLatentMoE router (both score & logit bias spaces)
    for bias_space in ("score", "logit"):
        args_moe = ModelArgs(
            hidden_size=128,
            moe_latent_size=64,
            n_routed_experts=32,
            num_experts_per_tok=4,
            moe_intermediate_size=128,
            n_shared_experts=1,
            router_bias_space=bias_space,
            experts_mxfp4=True,
        )
        moe = MistralLatentMoE(args_moe)
        moe.update(_tm(lambda a: a.astype(mx.bfloat16) if a.dtype == mx.float32 else a, moe.parameters()))
        moe.router_biases = mx.random.normal((32,), dtype=mx.float32) * 0.1
        moe.experts.w1.weight = mx.random.randint(0, 2**31 - 1, moe.experts.w1.weight.shape, dtype=mx.uint32)
        moe.experts.w1.scales = mx.random.randint(120, 124, moe.experts.w1.scales.shape, dtype=mx.uint8)
        moe.experts.w2.weight = mx.random.randint(0, 2**31 - 1, moe.experts.w2.weight.shape, dtype=mx.uint32)
        moe.experts.w2.scales = mx.random.randint(120, 124, moe.experts.w2.scales.shape, dtype=mx.uint8)
        mx.eval(moe.parameters())

        for T in (1, 2, 3, 4, 5, 6):
            ffn_in = (mx.random.normal((1, T, 128)) * 0.2).astype(mx.bfloat16)
            sc_in = (mx.random.normal((1, T, 128)) * 0.2).astype(mx.bfloat16)
            mx.eval(ffn_in, sc_in)
            y_gpu = moe(ffn_in, sc_in)
            with mx.stream(mx.cpu):
                y_cpu = moe(ffn_in, sc_in)
            mx.eval(y_gpu, y_cpu)
            err = float(mx.max(mx.abs(y_gpu.astype(mx.float32) - y_cpu.astype(mx.float32))).item())
            scale_m = max(float(mx.max(mx.abs(y_cpu.astype(mx.float32))).item()), 1.0)
            assert err / scale_m < 3e-2, f"MistralLatentMoE T={T} {bias_space} rel={err/scale_m}"
