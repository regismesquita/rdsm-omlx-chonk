# SPDX-License-Identifier: Apache-2.0
"""End-to-end tests for the single-pass Mistral 5 / NemoChonk converter (`convert.py`).

Covers:
1. Converting a local tiny NemoChonk fixture (`$OMLX_TINY_NEMOCHONK_DIR`) with both
   `--trunk-bits 8 --group-size 64` and `--trunk-bits 16`.
2. Model discovery (`model_discovery.py`), Admin API (`admin/routes.py`),
   `lm_load_compat` loading (`TekkenStreamingDetokenizer` + `QuantizedLinear` /
   `QuantizedEmbedding` + lossless `MXFP4SwitchLinear`), and forward parity vs
   the raw native checkpoint.
3. Full-MTP Mistral-native sharded checkpoint conversion (`--trunk-bits 8`,
   `--trunk-bits 16`, and `--no-mtp`), verifying MTP discovery/compatibility,
   `mtp_enabled=True` loading, and MTP draft logit parity.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from omlx.admin.routes import _is_listed_model_folder, _model_config, _mtp_compat_for_model
from omlx.model_discovery import (
    _missing_weight_shards,
    detect_model_type,
    detect_reasoning_effort,
    detect_thinking_default,
    _read_model_context_length,
)
from omlx.patches.mistral_large5 import (
    apply_mistral_large5_patch,
    is_mistral_large5_dir,
    load_mistral_large5_config,
)
from omlx.patches.mistral_large5.convert import convert_checkpoint, main as convert_main
from omlx.patches.mistral_large5.model import MXFP4SwitchLinear
from omlx.patches.mistral_large5.mtp import (
    apply as apply_ml5_mtp,
    set_mtp_active_standalone,
)
from omlx.patches.mistral_large5.tokenizer import TekkenStreamingDetokenizer
from omlx.utils.model_loading import (
    _has_mtp_heads,
    lightning_mtp_supported,
    lm_load_compat,
)

TINY_NEMOCHONK_DIR = (
    Path(os.environ["OMLX_TINY_NEMOCHONK_DIR"])
    if os.environ.get("OMLX_TINY_NEMOCHONK_DIR")
    else Path("/nonexistent/nemochonk-tiny")
)
REAL_TEKKEN_JSON = (
    Path(
        os.environ.get(
            "OMLX_NEMOCHONK_DIR",
            str(Path.home() / ".omlx/models/mistralai/NemoChonk-Nano-95B-A7B-Preview"),
        )
    )
    / "tekken.json"
)


def _cosine_similarity(a: mx.array, b: mx.array) -> float:
    af = a.astype(mx.float32).reshape(-1)
    bf = b.astype(mx.float32).reshape(-1)
    num = float(mx.sum(af * bf).item())
    den = float((mx.sqrt(mx.sum(af * af)) * mx.sqrt(mx.sum(bf * bf))).item())
    return num / max(den, 1e-12)


def _quantize_mxfp4_native(weight_bf16: mx.array) -> tuple[mx.array, mx.array]:
    """Pack a 2D BF16 weight `[N, K]` into Mistral-native OCP MXFP4 `(uint8 [N, K//2], uint8 [N, K//32])`."""
    w_q, scales = mx.quantize(weight_bf16, group_size=32, bits=4, mode="mxfp4")
    # MLX uint32 [N, K//8] -> native OCP uint8 [N, K//2]
    w_u8 = mx.contiguous(w_q).view(mx.uint8)
    return w_u8, mx.contiguous(scales)


def _build_native_full_mtp_checkpoint(dst: Path) -> Path:
    """Create a small Mistral-native sharded checkpoint WITH complete MTP + MXFP4 experts."""
    dst.mkdir(parents=True, exist_ok=True)
    dim = 128
    hidden_dim = 256
    n_heads = 2
    n_kv_heads = 1
    head_dim = 64
    vocab_size = 256
    n_experts = 4
    expert_hidden = 128
    expert_latent = 128
    idx_heads = 2
    idx_dim = 64
    gdp_qk_heads = 2
    gdp_v_heads = 2
    gdp_qk_dim = 64
    gdp_v_dim = 64
    k_conv = 4

    params: Dict[str, Any] = {
        "dim": dim,
        "n_layers": 3,
        "head_dim": head_dim,
        "hidden_dim": hidden_dim,
        "n_heads": n_heads,
        "n_kv_heads": n_kv_heads,
        "rope_theta": 10000.0,
        "norm_eps": 1e-5,
        "vocab_size": vocab_size,
        "tied_embeddings": False,
        "max_position_embeddings": 1048576,
        "dsa": {
            "topk": 32,
            "n_heads": idx_heads,
            "head_dim": idx_dim,
            "norm_eps": 1e-6,
            "sharing": "off,full,off",
        },
        "moe": {
            "num_experts": n_experts,
            "num_experts_per_tok": 2,
            "routed_scale": 1.0,
            "expert_hidden_dim": expert_hidden,
            "num_shared_experts": 1,
            "expert_latent_dim": expert_latent,
            "expert_latent_rms_norm": True,
            "shortcut_moe_pos1": True,
            "experts_fake_quant": "mxfp4",
            "renorm_strategy": "NORMALIZED_SIGMOID",
            "use_load_balancing_bias": True,
            "router_bias_space": "score",
        },
        "mtp": {
            "n_layers": 1,
            "depth": 3,
            "norm_strategy": "megatron",
            "is_moe": True,
            "shortcut_moe": True,
            "dsa": {
                "topk": 32,
                "n_heads": idx_heads,
                "head_dim": idx_dim,
                "norm_eps": 1e-6,
            },
        },
        "hybrid_layer_pattern": "M*E",
        "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": 16.0,
        "unemb_logits_in_fp32": True,
        "gdp": {
            "n_qk_heads": gdp_qk_heads,
            "n_v_heads": gdp_v_heads,
            "qk_head_dim": gdp_qk_dim,
            "v_head_dim": gdp_v_dim,
            "conv_kernel_size": k_conv,
            "decay": {"activation": "softplus", "lower_bound": None},
            "num_householder": 3,
        },
        "residual": {
            "wide_residual": {
                "num_residuals": 3,
                "retention": {"max_forget": 0.1},
            }
        },
        "converted": {"PackMxfp4RoutedExperts": True},
    }
    (dst / "params.json").write_text(json.dumps(params, indent=2), encoding="utf-8")

    rng = np.random.default_rng(42)

    def bf16(shape: tuple[int, ...], scale: float = 0.04) -> mx.array:
        return mx.array(rng.normal(0.0, scale, size=shape).astype(np.float32)).astype(
            mx.bfloat16
        )

    def ones(shape: tuple[int, ...]) -> mx.array:
        return mx.ones(shape, dtype=mx.bfloat16)

    def zeros_f32(shape: tuple[int, ...]) -> mx.array:
        return mx.zeros(shape, dtype=mx.float32)

    tensors: Dict[str, mx.array] = {
        "tok_embeddings.weight": bf16((vocab_size, dim)),
        "norm.weight": ones((dim,)),
        "wide_residual_readout.read_logit": zeros_f32((3,)),
        "output.weight": bf16((vocab_size, dim)),
        # Dummy vision & qscale keys that converter MUST drop
        "vision_encoder.ln_pre.weight": ones((16,)),
        "patch_merger.merging_layer.weight": bf16((16, 16)),
        "output.qscale_weight": mx.ones((1,), dtype=mx.float32),
    }

    # Sublayer 0 (block 0): M (GDP linear attention, no FFN)
    # Note: wk, wv, k_conv1d, v_conv1d are expanded by num_householder (=3).
    qk_dim = gdp_qk_heads * gdp_qk_dim
    v_dim = gdp_v_heads * gdp_v_dim
    k_h_dim = qk_dim * 3
    v_h_dim = v_dim * 3
    tensors.update(
        {
            "layers.0.attention_connection.reader.read_logit": zeros_f32((3,)),
            "layers.0.attention_connection.writer.write_logit": zeros_f32((3,)),
            "layers.0.attention_connection.writer.discount.retention_logit": zeros_f32((3,)),
            "layers.0.attention_norm.weight": ones((dim,)),
            "layers.0.attention.wq.weight": bf16((qk_dim, dim)),
            "layers.0.attention.wk.weight": bf16((k_h_dim, dim)),
            "layers.0.attention.wv.weight": bf16((v_h_dim, dim)),
            "layers.0.attention.wo_gate.weight": bf16((v_dim, dim)),
            "layers.0.attention.w_decay.weight": bf16((gdp_v_heads, dim)),
            "layers.0.attention.w_beta.weight": bf16((gdp_v_heads * 3, dim)),
            "layers.0.attention.decay.A_log": zeros_f32((gdp_v_heads,)),
            "layers.0.attention.decay.dt_bias": zeros_f32((gdp_v_heads,)),
            "layers.0.attention.q_conv1d.weight": bf16((qk_dim, k_conv)),
            "layers.0.attention.k_conv1d.weight": bf16((k_h_dim, k_conv)),
            "layers.0.attention.v_conv1d.weight": bf16((v_h_dim, k_conv)),
            "layers.0.attention.o_norm.weight": ones((v_dim,)),
            "layers.0.attention.wo.weight": bf16((dim, v_dim)),
        }
    )

    # Sublayer 1 (block 1): * (Sparse MQA + DSA)
    tensors.update(
        {
            "layers.1.attention_connection.reader.read_logit": zeros_f32((3,)),
            "layers.1.attention_connection.writer.write_logit": zeros_f32((3,)),
            "layers.1.attention_connection.writer.discount.retention_logit": zeros_f32((3,)),
            "layers.1.attention_norm.weight": ones((dim,)),
            "layers.1.attention.wq.weight": bf16((n_heads * head_dim, dim)),
            "layers.1.attention.wk.weight": bf16((n_kv_heads * head_dim, dim)),
            "layers.1.attention.wv.weight": bf16((n_kv_heads * head_dim, dim)),
            "layers.1.attention.wo.weight": bf16((dim, n_heads * head_dim)),
            "layers.1.attention.indexer.q_input_norm.weight": ones((dim,)),
            "layers.1.attention.indexer.q_input_norm.bias": mx.zeros((dim,), dtype=mx.bfloat16),
            "layers.1.attention.indexer.wq_b.weight": bf16((idx_heads * idx_dim, dim)),
            "layers.1.attention.indexer.wk.weight": bf16((idx_dim, dim)),
            "layers.1.attention.indexer.k_norm.weight": ones((idx_dim,)),
            "layers.1.attention.indexer.k_norm.bias": mx.zeros((idx_dim,), dtype=mx.bfloat16),
            "layers.1.attention.indexer.weights_proj.weight": bf16((idx_heads, dim)),
        }
    )

    # Sublayer 2 (block 1): E (Shortcut Latent MoE with native OCP MXFP4 experts)
    tensors.update(
        {
            "layers.2.ffn_connection.reader.read_logit": zeros_f32((3,)),
            "layers.2.ffn_connection.writer.write_logit": zeros_f32((3,)),
            "layers.2.ffn_connection.writer.discount.retention_logit": zeros_f32((3,)),
            "layers.2.ffn_norm.weight": ones((dim,)),
            "layers.2.shortcut_moe_reader.read_logit": zeros_f32((3,)),
            "layers.2.shortcut_moe_pre_norm.weight": ones((dim,)),
            "layers.2.gate.weight": bf16((n_experts, dim)),
            "layers.2.router_biases": mx.array([2.0, 1.5, -1.5, -2.0], dtype=mx.float32),
            "layers.2.routed_expert_down_proj.weight": bf16((expert_latent, dim)),
            "layers.2.routed_expert_norm.weight": ones((expert_latent,)),
            "layers.2.routed_expert_up_proj.weight": bf16((dim, expert_latent)),
            "layers.2.shared_experts.w1.weight": bf16((expert_hidden, dim)),
            "layers.2.shared_experts.w2.weight": bf16((dim, expert_hidden)),
        }
    )
    for eid in range(n_experts):
        w1_u8, s1 = _quantize_mxfp4_native(bf16((expert_hidden, expert_latent)))
        w2_u8, s2 = _quantize_mxfp4_native(bf16((expert_latent, expert_hidden)))
        tensors[f"layers.2.experts.{eid}.w1.weight"] = w1_u8
        tensors[f"layers.2.experts.{eid}.w1.weight_scale"] = s1
        tensors[f"layers.2.experts.{eid}.w2.weight"] = w2_u8
        tensors[f"layers.2.experts.{eid}.w2.weight_scale"] = s2

    # Complete MTP layer 0 (Sparse MQA + DSA + Shortcut Latent MoE + MXFP4 experts)
    tensors.update(
        {
            "mtp_norm_e.weight": ones((dim,)),
            "mtp_norm_h.weight": ones((dim,)),
            "mtp_linear.weight": bf16((dim, dim * 2)),
            "mtp_linear.qscale_weight": mx.ones((1,), dtype=mx.float32),
            "mtp_norm.weight": ones((dim,)),
            "mtp_layers.0.attention_norm.weight": ones((dim,)),
            "mtp_layers.0.ffn_norm.weight": ones((dim,)),
            "mtp_layers.0.shortcut_moe_pre_norm.weight": ones((dim,)),
            "mtp_layers.0.attention.wq.weight": bf16((n_heads * head_dim, dim)),
            "mtp_layers.0.attention.wk.weight": bf16((n_kv_heads * head_dim, dim)),
            "mtp_layers.0.attention.wv.weight": bf16((n_kv_heads * head_dim, dim)),
            "mtp_layers.0.attention.wo.weight": bf16((dim, n_heads * head_dim)),
            "mtp_layers.0.attention.indexer.q_input_norm.weight": ones((dim,)),
            "mtp_layers.0.attention.indexer.q_input_norm.bias": mx.zeros((dim,), dtype=mx.bfloat16),
            "mtp_layers.0.attention.indexer.wq_b.weight": bf16((idx_heads * idx_dim, dim)),
            "mtp_layers.0.attention.indexer.wk.weight": bf16((idx_dim, dim)),
            "mtp_layers.0.attention.indexer.k_norm.weight": ones((idx_dim,)),
            "mtp_layers.0.attention.indexer.k_norm.bias": mx.zeros((idx_dim,), dtype=mx.bfloat16),
            "mtp_layers.0.attention.indexer.weights_proj.weight": bf16((idx_heads, dim)),
            "mtp_layers.0.gate.weight": bf16((n_experts, dim)),
            "mtp_layers.0.router_biases": mx.array([2.0, 1.5, -1.5, -2.0], dtype=mx.float32),
            "mtp_layers.0.routed_expert_down_proj.weight": bf16((expert_latent, dim)),
            "mtp_layers.0.routed_expert_norm.weight": ones((expert_latent,)),
            "mtp_layers.0.routed_expert_up_proj.weight": bf16((dim, expert_latent)),
            "mtp_layers.0.shared_experts.w1.weight": bf16((expert_hidden, dim)),
            "mtp_layers.0.shared_experts.w2.weight": bf16((dim, expert_hidden)),
        }
    )
    for eid in range(n_experts):
        w1_u8, s1 = _quantize_mxfp4_native(bf16((expert_hidden, expert_latent)))
        w2_u8, s2 = _quantize_mxfp4_native(bf16((expert_latent, expert_hidden)))
        tensors[f"mtp_layers.0.experts.{eid}.w1.weight"] = w1_u8
        tensors[f"mtp_layers.0.experts.{eid}.w1.weight_scale"] = s1
        tensors[f"mtp_layers.0.experts.{eid}.w2.weight"] = w2_u8
        tensors[f"mtp_layers.0.experts.{eid}.w2.weight_scale"] = s2

    # Split across 2 consolidated shards so multi-shard expert stacking is exercised!
    keys = sorted(tensors.keys())
    half = len(keys) // 2
    s1_name = "consolidated-00001-of-00002.safetensors"
    s2_name = "consolidated-00002-of-00002.safetensors"
    shard1 = {k: tensors[k] for k in keys[:half]}
    shard2 = {k: tensors[k] for k in keys[half:]}
    mx.eval(*shard1.values(), *shard2.values())
    mx.save_safetensors(str(dst / s1_name), shard1)
    mx.save_safetensors(str(dst / s2_name), shard2)

    weight_map = {k: s1_name for k in shard1}
    weight_map.update({k: s2_name for k in shard2})
    (dst / "consolidated.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}, indent=2),
        encoding="utf-8",
    )
    if REAL_TEKKEN_JSON.is_file():
        (dst / "tekken.json").symlink_to(REAL_TEKKEN_JSON)
    return dst


@pytest.mark.skipif(
    not (TINY_NEMOCHONK_DIR / "params.json").is_file(),
    reason="NemoChonk-Tiny-100M fixture not present ($OMLX_TINY_NEMOCHONK_DIR unset or missing)",
)
@pytest.mark.parametrize("trunk_bits", [16, 8])
def test_convert_tiny_100m_end_to_end(tmp_path: Path, trunk_bits: int) -> None:
    apply_mistral_large5_patch()
    set_mtp_active_standalone(False)

    out_dir = tmp_path / f"tiny-bits{trunk_bits}"
    rc = convert_main(
        [
            str(TINY_NEMOCHONK_DIR),
            str(out_dir),
            "--trunk-bits",
            str(trunk_bits),
            "--group-size",
            "64",
        ]
    )
    assert rc == 0

    # Output artifacts & config structure
    assert (out_dir / "config.json").is_file()
    assert (out_dir / "model.safetensors.index.json").is_file()
    assert (out_dir / "tekken.json").is_file()
    assert not (out_dir / "tekken.json").is_symlink()

    cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert cfg["model_type"] == "mistral_large5"
    assert cfg["experts_mxfp4"] is True
    # Tiny-100M only has partial stub mtp keys, so converter cleanly zeros mtp_num_hidden_layers
    assert cfg["mtp_num_hidden_layers"] == 0
    if trunk_bits == 8:
        assert cfg["quantization"] == {"group_size": 64, "bits": 8, "mode": "affine"}
    else:
        assert "quantization" not in cfg

    idx = json.loads((out_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wm = idx["weight_map"]
    # Vision & qscale keys must be gone; routed experts must be pre-stacked MXFP4
    assert not any(k.startswith(("vision_encoder.", "patch_merger.", "mtp.")) for k in wm)
    assert not any(k.endswith((".qscale_weight", ".qscale_act")) for k in wm)
    assert "model.layers.2.mlp.experts.w1.weight" in wm
    assert "model.layers.2.mlp.experts.w1.scales" in wm
    assert "model.layers.0.self_attn.conv1d.weight" in wm

    if trunk_bits == 8:
        assert "model.embed_tokens.scales" in wm
        assert "lm_head.scales" in wm
        assert "model.layers.0.self_attn.wq.scales" in wm
        assert "model.layers.2.mlp.shared_experts.w1.scales" in wm
        assert "model.layers.2.mlp.routed_expert_down_proj.scales" in wm
        # Sensitive tensors MUST NOT be quantized
        assert "model.layers.0.self_attn.w_decay.scales" not in wm
        assert "model.layers.0.self_attn.w_beta.scales" not in wm
        assert "model.layers.2.mlp.gate.scales" not in wm
        assert "model.layers.2.self_attn.indexer.weights_proj.scales" not in wm
    else:
        assert "model.embed_tokens.scales" not in wm
        assert "lm_head.scales" not in wm

    # Discovery & Admin API checks
    assert is_mistral_large5_dir(out_dir)
    assert detect_model_type(out_dir) == "llm"
    assert _missing_weight_shards(out_dir) is None
    assert _read_model_context_length(out_dir) == 1048576
    assert detect_thinking_default(out_dir) is True
    assert detect_reasoning_effort(out_dir) == ["low", "high", "max"]
    assert _is_listed_model_folder(out_dir) is True
    assert _model_config(SimpleNamespace(model_path=str(out_dir)))["model_type"] == "mistral_large5"
    mtp_compat, _ = _mtp_compat_for_model({"model_path": str(out_dir), "type": "llm"})
    assert mtp_compat is False

    # Load both converted & raw models via lm_load_compat and verify forward parity
    raw_model, _ = lm_load_compat(str(TINY_NEMOCHONK_DIR))
    conv_model, conv_tok = lm_load_compat(str(out_dir))
    assert isinstance(conv_tok.detokenizer, TekkenStreamingDetokenizer)

    # Verify runtime module types
    assert isinstance(conv_model.model.layers[2].mlp.experts.w1, MXFP4SwitchLinear)
    assert isinstance(conv_model.model.layers[2].mlp.gate, nn.Linear)
    assert not isinstance(conv_model.model.layers[2].mlp.gate, nn.QuantizedLinear)
    if trunk_bits == 8:
        assert isinstance(conv_model.model.embed_tokens, nn.QuantizedEmbedding)
        assert isinstance(conv_model.lm_head, nn.QuantizedLinear)
        assert isinstance(conv_model.model.layers[0].self_attn.wq, nn.QuantizedLinear)
        assert not isinstance(
            conv_model.model.layers[0].self_attn.w_decay, nn.QuantizedLinear
        )
    else:
        assert isinstance(conv_model.model.embed_tokens, nn.Embedding)
        assert not isinstance(conv_model.model.embed_tokens, nn.QuantizedEmbedding)
        assert isinstance(conv_model.lm_head, nn.Linear)
        assert not isinstance(conv_model.lm_head, nn.QuantizedLinear)

    tokens = mx.array([[1, 34, 21424, 35, 100, 200, 300]], dtype=mx.int32)
    raw_logits = raw_model(tokens)
    conv_logits = conv_model(tokens)
    mx.eval(raw_logits, conv_logits)

    assert raw_logits.shape == conv_logits.shape
    assert conv_logits.dtype == mx.float32
    cos = _cosine_similarity(raw_logits, conv_logits)
    if trunk_bits == 16:
        max_diff = float(mx.max(mx.abs(raw_logits - conv_logits)).item())
        assert max_diff < 1e-4, f"trunk-bits=16 mismatch: max_diff={max_diff}"
    else:
        assert not bool(mx.any(mx.isnan(conv_logits)).item())
        # Verify >0.999 per-module cosine parity across every block type on identical inputs
        # (Tiny-100M has untrained random MoE router weights, so multi-layer top-k routing
        # flips on 1e-3 perturbations while every quantized module itself is >0.9998 accurate).
        x_probe = mx.random.normal((1, 7, 192), key=mx.random.key(0)).astype(mx.bfloat16)
        assert _cosine_similarity(raw_model.model.embed_tokens(tokens), conv_model.model.embed_tokens(tokens)) > 0.999
        assert _cosine_similarity(raw_model.layers[0].self_attn(x_probe), conv_model.layers[0].self_attn(x_probe)) > 0.999
        assert _cosine_similarity(raw_model.layers[0].mlp(x_probe), conv_model.layers[0].mlp(x_probe)) > 0.999
        assert _cosine_similarity(raw_model.layers[2].self_attn(x_probe, mask="causal"), conv_model.layers[2].self_attn(x_probe, mask="causal")) > 0.999
        assert _cosine_similarity(raw_model.layers[2].mlp(x_probe, x_probe), conv_model.layers[2].mlp(x_probe, x_probe)) > 0.999
        assert _cosine_similarity(raw_model.project_logits(x_probe), conv_model.project_logits(x_probe)) > 0.999
        assert cos > 0.75, f"trunk-bits=8 end-to-end cosine unexpectedly low: {cos:.6f}"


def test_convert_full_mtp_checkpoint_bits8_bits16_and_no_mtp(tmp_path: Path) -> None:
    apply_mistral_large5_patch()
    apply_ml5_mtp()

    src_dir = _build_native_full_mtp_checkpoint(tmp_path / "native-full-mtp")
    assert is_mistral_large5_dir(src_dir)

    # 1. Convert with --trunk-bits 16 (keep MTP) and --trunk-bits 8 (keep MTP)
    dst16 = tmp_path / "conv-mtp-bits16"
    dst8 = tmp_path / "conv-mtp-bits8"
    dst_no_mtp = tmp_path / "conv-no-mtp-bits8"

    s16 = convert_checkpoint(src_dir, dst16, trunk_bits=16, keep_mtp=True)
    s8 = convert_checkpoint(src_dir, dst8, trunk_bits=8, group_size=64, keep_mtp=True)
    s_no = convert_checkpoint(src_dir, dst_no_mtp, trunk_bits=8, group_size=64, keep_mtp=False)

    assert s16["mtp_included"] is True
    assert s8["mtp_included"] is True
    assert s_no["mtp_included"] is False

    # --no-mtp must omit mtp.* weights & zero mtp_num_hidden_layers
    cfg_no = load_mistral_large5_config(dst_no_mtp)
    assert cfg_no["mtp_num_hidden_layers"] == 0
    assert _has_mtp_heads(cfg_no) is False
    idx_no = json.loads((dst_no_mtp / "model.safetensors.index.json").read_text())
    assert not any(k.startswith("mtp.") for k in idx_no["weight_map"])

    # With MTP kept, discovery/admin/model_loading all report MTP compatible
    for d in (dst16, dst8):
        cfg = load_mistral_large5_config(d)
        assert cfg["mtp_num_hidden_layers"] == 1
        assert _has_mtp_heads(cfg) is True
        assert lightning_mtp_supported(d) is True
        mtp_compat, _ = _mtp_compat_for_model({"model_path": str(d), "type": "llm"})
        assert mtp_compat is True

    # Load native, converted-16, and converted-8 with MTP enabled and compare forward + MTP logits
    import mlx_lm.utils as mlx_utils

    from omlx.utils.model_loading import (
        _patch_mlx_lm_load_config,
        _patch_mlx_lm_load_model,
    )

    _patch_mlx_lm_load_config()
    _patch_mlx_lm_load_model()

    set_mtp_active_standalone(True)
    try:
        raw_model, _ = mlx_utils.load_model(src_dir, strict=True)
        m16, _ = mlx_utils.load_model(dst16, strict=True)
        m8, _ = mlx_utils.load_model(dst8, strict=True)
    finally:
        set_mtp_active_standalone(False)

    assert hasattr(m16, "mtp") and hasattr(m8, "mtp")
    assert isinstance(m8.mtp.eagle_linear, nn.QuantizedLinear)
    assert isinstance(m8.mtp.layers[0].self_attn.wq, nn.QuantizedLinear)
    assert isinstance(m8.mtp.layers[0].mlp.experts.w1, MXFP4SwitchLinear)
    assert not isinstance(m8.mtp.layers[0].mlp.gate, nn.QuantizedLinear)
    assert not isinstance(
        m8.mtp.layers[0].self_attn.indexer.weights_proj, nn.QuantizedLinear
    )

    tokens = mx.array([[1, 5, 17, 42, 99, 12]], dtype=mx.int32)
    next_tok = mx.array([[7]], dtype=mx.int32)

    raw_logits, raw_h = raw_model(tokens, return_hidden=True)
    l16, h16 = m16(tokens, return_hidden=True)
    l8, h8 = m8(tokens, return_hidden=True)

    raw_mtp_logits = raw_model.mtp_forward(raw_h[:, -1:, :], next_tok, mtp_cache=raw_model.make_mtp_cache())
    m16_mtp_logits = m16.mtp_forward(h16[:, -1:, :], next_tok, mtp_cache=m16.make_mtp_cache())
    m8_mtp_logits = m8.mtp_forward(h8[:, -1:, :], next_tok, mtp_cache=m8.make_mtp_cache())
    mx.eval(raw_logits, l16, l8, raw_mtp_logits, m16_mtp_logits, m8_mtp_logits)

    # trunk-bits 16 must match native to floating-point precision
    assert float(mx.max(mx.abs(raw_logits - l16)).item()) < 1e-4
    assert float(mx.max(mx.abs(raw_mtp_logits - m16_mtp_logits)).item()) < 1e-4

    # trunk-bits 8 must preserve strong cosine similarity on both trunk & MTP head
    assert _cosine_similarity(raw_logits, l8) > 0.995
    assert _cosine_similarity(raw_mtp_logits, m8_mtp_logits) > 0.995
