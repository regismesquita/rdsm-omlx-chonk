# SPDX-License-Identifier: Apache-2.0
"""Configuration parsing and ModelArgs for Mistral 5 / NemoChonk (`mistral_large5`).

Supports both:
- Official Mistral-native checkpoints (`params.json`, no `config.json`), such as
  `mistralai/NemoChonk-Nano-95B-A7B-Preview` and `NemoChonk-Flash-422B-A24B-Preview`.
- Community HuggingFace-converted checkpoints (`config.json` with `model_type` in
  `{"mistral_large5", "nemochonk", "nemochonk_text"}` or nested `text_config`).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from mlx_lm.models.base import BaseModelArgs

MISTRAL_LARGE5_MODEL_TYPES = frozenset(
    {"mistral_large5", "nemochonk", "nemochonk_text"}
)
MISTRAL_LARGE5_ARCHITECTURES = frozenset(
    {
        "MistralLarge5ForCausalLM",
        "MistralLarge5ForConditionalGeneration",
        "NemoChonkForConditionalGeneration",
    }
)

_HYBRID_MIXER_SYMBOLS: dict[str, str] = {
    "M": "linear_attention",
    "*": "full_attention",
}
_HYBRID_FFN_SYMBOLS: dict[str, str] = {
    "-": "dense",
    "E": "moe",
}


def parse_hybrid_layer_pattern(pattern: str) -> tuple[list[str], list[str]]:
    """Split a Megatron hybrid layer pattern into per-block `(mixer_types, ffn_types)`.

    Each character is a sublayer:
    - `M`: Gated DeltaProduct (`linear_attention`)
    - `*`: Sparse MQA + DSA (`full_attention`)
    - `-`: Dense clamped squared-ReLU FFN (`dense`)
    - `E`: Shortcut latent MoE (`moe`)

    An FFN symbol attaches to the immediately preceding mixer; a mixer followed
    by another mixer has `"none"` for its FFN.
    """
    mixers: list[str] = []
    ffns: list[str] = []
    for index, symbol in enumerate(pattern):
        if symbol in _HYBRID_MIXER_SYMBOLS:
            mixers.append(_HYBRID_MIXER_SYMBOLS[symbol])
            ffns.append("none")
        elif symbol in _HYBRID_FFN_SYMBOLS and ffns and ffns[-1] == "none":
            ffns[-1] = _HYBRID_FFN_SYMBOLS[symbol]
        else:
            raise ValueError(
                f"Unexpected {symbol!r} at position {index} of hybrid_layer_pattern "
                f"{pattern!r}: expected mixer (M or *) followed by at most one FFN (- or E)."
            )
    return mixers, ffns


def blocks_of_sublayers(pattern: str) -> list[int]:
    """Map each sublayer index in `pattern` to its decoder block index (`0..N_blocks-1`)."""
    blocks: list[int] = []
    block = -1
    for symbol in pattern:
        if symbol in _HYBRID_MIXER_SYMBOLS:
            block += 1
        blocks.append(block)
    return blocks


def _expand_pattern_list(values: list[str], target_len: int) -> list[str]:
    if len(values) == target_len:
        return list(values)
    if len(values) == 1:
        return values * target_len
    if target_len % len(values) == 0:
        return values * (target_len // len(values))
    raise ValueError(f"Cannot expand pattern of length {len(values)} to {target_len}")


def _resolve_dsa_sharing_pattern(
    dsa: dict[str, Any] | None,
    pattern: str,
    layer_types: list[str],
) -> list[str]:
    """Return per-block DSA mode list (`'F'` full, `'S'` shared, `'D'` off)."""
    if not dsa or not dsa.get("topk"):
        return ["D"] * len(layer_types)
    sharing_str = dsa.get("sharing")
    if isinstance(sharing_str, str) and sharing_str:
        sublayer_sharing = _expand_pattern_list(sharing_str.split(","), len(pattern))
        block_sharing = [
            mode
            for mode, ch in zip(sublayer_sharing, pattern, strict=True)
            if ch in _HYBRID_MIXER_SYMBOLS
        ]
        mapping = {"full": "F", "shared": "S", "off": "D"}
        return [mapping[mode] for mode in block_sharing]
    return ["F" if lt == "full_attention" else "D" for lt in layer_types]


def is_mistral_large5_dir(model_path: Path | str) -> bool:
    """Return True if `model_path` holds a Mistral 5 / NemoChonk checkpoint."""
    path = Path(model_path)
    if not path.is_dir():
        return False

    config_file = path / "config.json"
    if config_file.is_file():
        try:
            with open(config_file, encoding="utf-8") as f:
                cfg = json.load(f)
        except Exception:  # noqa: BLE001
            cfg = None
        if isinstance(cfg, dict):
            mt = cfg.get("model_type")
            if isinstance(mt, str) and mt in MISTRAL_LARGE5_MODEL_TYPES:
                return True
            archs = cfg.get("architectures")
            if isinstance(archs, list) and any(
                isinstance(a, str) and a in MISTRAL_LARGE5_ARCHITECTURES for a in archs
            ):
                return True
            text_cfg = cfg.get("text_config")
            if isinstance(text_cfg, dict):
                tmt = text_cfg.get("model_type")
                if isinstance(tmt, str) and tmt in MISTRAL_LARGE5_MODEL_TYPES:
                    return True

    params_file = path / "params.json"
    if params_file.is_file():
        try:
            with open(params_file, encoding="utf-8") as f:
                params = json.load(f)
        except Exception:  # noqa: BLE001
            return False
        if isinstance(params, dict):
            pattern = params.get("hybrid_layer_pattern")
            return (
                isinstance(pattern, str)
                and bool(pattern)
                and isinstance(params.get("gdp"), dict)
            )

    return False


def normalize_params_dict(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize a Mistral-native `params.json` or HF `config.json` into MLX config dict.

    CRITICAL: Mistral's FP8 `quantization` metadata block is NEVER copied into the
    returned dict's `"quantization"` key, because `mlx_lm` interprets top-level
    `"quantization"` as an MLX weight quantization recipe for all `nn.Linear` layers.
    Instead, packed MXFP4 routed experts are signaled via `"experts_mxfp4": True`.
    """
    # Unwrap HF multimodal wrapper (e.g., NemoChonkForConditionalGeneration or Pixtral wrapper)
    if isinstance(raw.get("text_config"), dict):
        outer = raw
        src = dict(raw["text_config"])
        for k in ("bos_token_id", "eos_token_id", "pad_token_id", "tie_word_embeddings"):
            if k in outer and k not in src:
                src[k] = outer[k]
    else:
        src = dict(raw)

    # Detect Mistral-native params.json layout vs already-normalized HF dict
    is_native = "dim" in src and isinstance(src.get("gdp"), dict)

    pattern = src.get("hybrid_layer_pattern")
    if not pattern:
        raise ValueError("MistralLarge5 config requires 'hybrid_layer_pattern'")
    layer_types, ffn_layer_types = parse_hybrid_layer_pattern(pattern)
    num_blocks = len(layer_types)

    if is_native:
        hidden_size = int(src["dim"])
        intermediate_size = int(src["hidden_dim"])
        num_attention_heads = int(src["n_heads"])
        num_key_value_heads = int(src["n_kv_heads"])
        head_dim = int(src["head_dim"])
        vocab_size = int(src["vocab_size"])
        rms_norm_eps = float(src.get("norm_eps", 1e-5))
        tie_word_embeddings = bool(src.get("tied_embeddings", False))
        max_position_embeddings = int(
            max(
                src.get("max_position_embeddings") or 0,
                src.get("max_seq_len") or 128_000,
            )
        )
        rope_theta = float(src.get("rope_theta", 10000.0))

        gdp = src["gdp"]
        decay = gdp.get("decay") or {
            "activation": "softplus",
            "lower_bound": gdp.get("decay_lower_bound"),
        }
        linear_num_key_heads = int(gdp["n_qk_heads"])
        linear_num_value_heads = int(gdp["n_v_heads"])
        linear_key_head_dim = int(gdp["qk_head_dim"])
        linear_value_head_dim = int(gdp["v_head_dim"])
        linear_conv_kernel_dim = int(gdp["conv_kernel_size"])
        linear_num_householder = int(gdp["num_householder"])
        linear_decay_lower_bound = (
            float(decay["lower_bound"]) if decay.get("lower_bound") is not None else None
        )

        wide_res = (src.get("residual") or {}).get("wide_residual") or {}
        num_residual_streams = int(wide_res.get("num_residuals", 3))
        wide_residual_max_forget = float(
            (wide_res.get("retention") or {}).get("max_forget", 0.1)
        )

        moe = src["moe"]
        n_routed_experts = int(moe["num_experts"])
        num_experts_per_tok = int(moe["num_experts_per_tok"])
        moe_intermediate_size = int(moe["expert_hidden_dim"])
        moe_latent_size = int(moe["expert_latent_dim"])
        n_shared_experts = int(moe.get("num_shared_experts", 1))
        routed_scaling_factor = float(moe.get("routed_scale", 1.0))
        use_load_balancing_bias = bool(moe.get("use_load_balancing_bias", True))
        router_bias_space = str(moe.get("router_bias_space", "score"))
        renorm_strategy = str(moe.get("renorm_strategy", "NORMALIZED_SIGMOID"))
        scoring_func = "sigmoid" if "SIGMOID" in renorm_strategy else "softmax"
        norm_topk_prob = renorm_strategy in ("NORMALIZED_SIGMOID", "WEIGHTS")
        shortcut_moe_pos1 = bool(moe.get("shortcut_moe_pos1", True))
        expert_latent_rms_norm = bool(moe.get("expert_latent_rms_norm", True))

        dsa = src.get("dsa")
        index_topk = int(dsa["topk"]) if dsa and dsa.get("topk") else None
        index_n_heads = int(dsa["n_heads"]) if dsa and dsa.get("n_heads") else 0
        index_head_dim = int(dsa["head_dim"]) if dsa and dsa.get("head_dim") else 0
        indexer_norm_eps = float(dsa.get("norm_eps", 1e-6)) if dsa else 1e-6
        index_topk_pattern = _resolve_dsa_sharing_pattern(dsa, pattern, layer_types)

        ffn_type = str(src.get("ffn_type", "squared_relu"))
        clamp_scale = float(src.get("squared_relu_tanh_clamp_scale", 16.0))
        unemb_logits_in_fp32 = bool(src.get("unemb_logits_in_fp32", True))
        converted = src.get("converted") or {}
        experts_mxfp4 = bool(
            converted.get("PackMxfp4RoutedExperts", False)
            or moe.get("experts_fake_quant") == "mxfp4"
        )
        bos_token_id = int(src.get("bos_token_id", 1))
        eos_token_id = int(src.get("eos_token_id", 2))
        pad_token_id = int(src.get("pad_token_id", 11))

        mtp_raw = src.get("mtp")
        if isinstance(mtp_raw, dict) and int(mtp_raw.get("n_layers", 0) or 0) > 0:
            mtp_num_hidden_layers = int(mtp_raw["n_layers"])
            mtp_depth = int(mtp_raw.get("depth", 3) or 3)
            mtp_norm_strategy = str(mtp_raw.get("norm_strategy", "megatron"))
            mtp_is_moe = bool(mtp_raw.get("is_moe", True))
            mtp_shortcut_moe = bool(mtp_raw.get("shortcut_moe", shortcut_moe_pos1))
            mtp_dsa = mtp_raw.get("dsa") if isinstance(mtp_raw.get("dsa"), dict) else dsa
            mtp_index_topk = (
                int(mtp_dsa["topk"])
                if mtp_dsa and mtp_dsa.get("topk")
                else index_topk
            )
            mtp_index_n_heads = (
                int(mtp_dsa["n_heads"])
                if mtp_dsa and mtp_dsa.get("n_heads")
                else index_n_heads
            )
            mtp_index_head_dim = (
                int(mtp_dsa["head_dim"])
                if mtp_dsa and mtp_dsa.get("head_dim")
                else index_head_dim
            )
            mtp_indexer_norm_eps = (
                float(mtp_dsa.get("norm_eps", indexer_norm_eps))
                if mtp_dsa
                else indexer_norm_eps
            )
        else:
            mtp_num_hidden_layers = 0
            mtp_depth = 3
            mtp_norm_strategy = "megatron"
            mtp_is_moe = True
            mtp_shortcut_moe = shortcut_moe_pos1
            mtp_index_topk = index_topk
            mtp_index_n_heads = index_n_heads
            mtp_index_head_dim = index_head_dim
            mtp_indexer_norm_eps = indexer_norm_eps
    else:
        hidden_size = int(src["hidden_size"])
        intermediate_size = int(src["intermediate_size"])
        num_attention_heads = int(src["num_attention_heads"])
        num_key_value_heads = int(src["num_key_value_heads"])
        head_dim = int(src["head_dim"])
        vocab_size = int(src["vocab_size"])
        rms_norm_eps = float(src.get("rms_norm_eps", 1e-5))
        tie_word_embeddings = bool(src.get("tie_word_embeddings", False))
        max_position_embeddings = int(src.get("max_position_embeddings", 1048576))
        rope_theta = float(src.get("rope_theta", 10000.0))

        linear_num_key_heads = int(
            src.get("linear_num_key_heads", src.get("gdp_n_qk_heads", 24))
        )
        linear_num_value_heads = int(
            src.get("linear_num_value_heads", src.get("gdp_n_v_heads", 24))
        )
        linear_key_head_dim = int(
            src.get("linear_key_head_dim", src.get("gdp_qk_head_dim", 128))
        )
        linear_value_head_dim = int(
            src.get("linear_value_head_dim", src.get("gdp_v_head_dim", 64))
        )
        linear_conv_kernel_dim = int(
            src.get("linear_conv_kernel_dim", src.get("gdp_conv_kernel_size", 4))
        )
        linear_num_householder = int(
            src.get("linear_num_householder", src.get("gdp_num_householder", 3))
        )
        lb = src.get("linear_decay_lower_bound", src.get("gdp_decay_lower_bound"))
        linear_decay_lower_bound = float(lb) if lb is not None else None

        num_residual_streams = int(
            src.get("num_residual_streams", src.get("wide_residual_num_residuals", 3))
        )
        wide_residual_max_forget = float(
            src.get("wide_residual_max_forget", 0.1)
        )

        n_routed_experts = int(
            src.get("n_routed_experts", src.get("moe_num_experts", 512))
        )
        num_experts_per_tok = int(
            src.get("num_experts_per_tok", src.get("moe_num_experts_per_tok", 10))
        )
        moe_intermediate_size = int(
            src.get("moe_intermediate_size", src.get("moe_expert_hidden_dim", 4096))
        )
        moe_latent_size = int(
            src.get("moe_latent_size", src.get("moe_expert_latent_dim", 768))
        )
        n_shared_experts = int(
            src.get("n_shared_experts", src.get("moe_num_shared_experts", 1))
        )
        routed_scaling_factor = float(
            src.get("routed_scaling_factor", src.get("moe_routed_scale", 3.16))
        )
        use_load_balancing_bias = bool(src.get("use_load_balancing_bias", True))
        router_bias_space = str(
            src.get("router_bias_space", src.get("moe_router_bias_space", "score"))
        )
        scoring_func = str(src.get("scoring_func", "sigmoid"))
        norm_topk_prob = bool(src.get("norm_topk_prob", True))
        shortcut_moe_pos1 = bool(
            src.get("shortcut_moe_pos1", src.get("moe_shortcut_pos1", True))
        )
        expert_latent_rms_norm = bool(
            src.get("expert_latent_rms_norm", src.get("moe_expert_latent_rms_norm", True))
        )

        index_topk_val = src.get("index_topk", src.get("dsa_topk"))
        index_topk = int(index_topk_val) if index_topk_val else None
        index_n_heads = int(src.get("index_n_heads", src.get("dsa_n_heads", 4)))
        index_head_dim = int(src.get("index_head_dim", src.get("dsa_head_dim", 128)))
        indexer_norm_eps = float(
            src.get("indexer_norm_eps", src.get("dsa_norm_eps", 1e-6))
        )
        index_topk_pattern = src.get("index_topk_pattern") or [
            "F" if (index_topk and lt == "full_attention") else "D"
            for lt in layer_types
        ]

        ffn_type = str(src.get("ffn_type", "squared_relu"))
        clamp_scale = float(
            src.get(
                "activation_tanh_clamp_scale",
                src.get("squared_relu_tanh_clamp_scale", 16.0),
            )
        )
        unemb_logits_in_fp32 = bool(src.get("unemb_logits_in_fp32", True))
        experts_mxfp4 = bool(
            src.get("experts_mxfp4", src.get("moe_packed_mxfp4", False))
        )
        bos_token_id = int(src.get("bos_token_id", 1))
        eos_token_id = int(src.get("eos_token_id", 2))
        pad_token_id = int(src.get("pad_token_id", 11))

        mtp_raw = src.get("mtp") if isinstance(src.get("mtp"), dict) else {}
        mtp_num_hidden_layers = int(
            src.get(
                "mtp_num_hidden_layers",
                src.get("num_nextn_predict_layers", mtp_raw.get("n_layers", 0)),
            )
            or 0
        )
        mtp_depth = int(src.get("mtp_depth", mtp_raw.get("depth", 3)) or 3)
        mtp_norm_strategy = str(
            src.get("mtp_norm_strategy", mtp_raw.get("norm_strategy", "megatron"))
        )
        mtp_is_moe = bool(src.get("mtp_is_moe", mtp_raw.get("is_moe", True)))
        mtp_shortcut_moe = bool(
            src.get(
                "mtp_shortcut_moe",
                mtp_raw.get("shortcut_moe", shortcut_moe_pos1),
            )
        )
        mtp_dsa = mtp_raw.get("dsa") if isinstance(mtp_raw.get("dsa"), dict) else {}
        mtp_topk_val = src.get("mtp_index_topk", mtp_dsa.get("topk", index_topk))
        mtp_index_topk = int(mtp_topk_val) if mtp_topk_val else index_topk
        mtp_index_n_heads = int(
            src.get("mtp_index_n_heads", mtp_dsa.get("n_heads", index_n_heads))
            or index_n_heads
        )
        mtp_index_head_dim = int(
            src.get("mtp_index_head_dim", mtp_dsa.get("head_dim", index_head_dim))
            or index_head_dim
        )
        mtp_indexer_norm_eps = float(
            src.get(
                "mtp_indexer_norm_eps",
                mtp_dsa.get("norm_eps", indexer_norm_eps),
            )
        )

    result: dict[str, Any] = {
        "model_type": "mistral_large5",
        "architectures": ["MistralLarge5ForCausalLM"],
        "hidden_size": hidden_size,
        "num_hidden_layers": num_blocks,
        "intermediate_size": intermediate_size,
        "num_attention_heads": num_attention_heads,
        "num_key_value_heads": num_key_value_heads,
        "head_dim": head_dim,
        "vocab_size": vocab_size,
        "rms_norm_eps": rms_norm_eps,
        "tie_word_embeddings": tie_word_embeddings,
        "max_position_embeddings": max_position_embeddings,
        "rope_theta": rope_theta,
        "bos_token_id": bos_token_id,
        "eos_token_id": eos_token_id,
        "pad_token_id": pad_token_id,
        # Hybrid pattern
        "hybrid_layer_pattern": pattern,
        "layer_types": layer_types,
        "ffn_layer_types": ffn_layer_types,
        # Wide residual
        "num_residual_streams": num_residual_streams,
        "wide_residual_max_forget": wide_residual_max_forget,
        # GDP linear attention
        "linear_num_key_heads": linear_num_key_heads,
        "linear_num_value_heads": linear_num_value_heads,
        "linear_key_head_dim": linear_key_head_dim,
        "linear_value_head_dim": linear_value_head_dim,
        "linear_conv_kernel_dim": linear_conv_kernel_dim,
        "linear_num_householder": linear_num_householder,
        "linear_decay_lower_bound": linear_decay_lower_bound,
        # DSA sparse MQA
        "index_topk": index_topk,
        "index_n_heads": index_n_heads,
        "index_head_dim": index_head_dim,
        "indexer_norm_eps": indexer_norm_eps,
        "index_topk_pattern": index_topk_pattern,
        # Shortcut latent MoE
        "n_routed_experts": n_routed_experts,
        "num_experts_per_tok": num_experts_per_tok,
        "moe_intermediate_size": moe_intermediate_size,
        "moe_latent_size": moe_latent_size,
        "n_shared_experts": n_shared_experts,
        "routed_scaling_factor": routed_scaling_factor,
        "use_load_balancing_bias": use_load_balancing_bias,
        "router_bias_space": router_bias_space,
        "scoring_func": scoring_func,
        "norm_topk_prob": norm_topk_prob,
        "shortcut_moe_pos1": shortcut_moe_pos1,
        "expert_latent_rms_norm": expert_latent_rms_norm,
        # Activation & head precision
        "ffn_type": ffn_type,
        "squared_relu_tanh_clamp_scale": clamp_scale,
        "unemb_logits_in_fp32": unemb_logits_in_fp32,
        "experts_mxfp4": experts_mxfp4,
        # MTP speculative draft head
        "mtp_num_hidden_layers": mtp_num_hidden_layers,
        "mtp_depth": mtp_depth,
        "mtp_norm_strategy": mtp_norm_strategy,
        "mtp_is_moe": mtp_is_moe,
        "mtp_shortcut_moe": mtp_shortcut_moe,
        "mtp_index_topk": mtp_index_topk,
        "mtp_index_n_heads": mtp_index_n_heads,
        "mtp_index_head_dim": mtp_index_head_dim,
        "mtp_indexer_norm_eps": mtp_indexer_norm_eps,
    }

    # Preserve normalized vision_config when present (raw params.json["vision_encoder"]
    # or HF config.json["vision_config"]).
    vis_raw = None
    if isinstance(raw.get("vision_encoder"), dict):
        vis_raw = dict(raw["vision_encoder"])
    elif isinstance(raw.get("vision_config"), dict):
        vis_raw = dict(raw["vision_config"])
    elif isinstance(src.get("vision_encoder"), dict):
        vis_raw = dict(src["vision_encoder"])
    elif isinstance(src.get("vision_config"), dict):
        vis_raw = dict(src["vision_config"])

    if vis_raw is not None:
        vis_norm = dict(vis_raw)
        vis_norm.setdefault("text_hidden_size", hidden_size)
        vis_norm.setdefault("rms_norm_eps", rms_norm_eps)
        for k in (
            "spatial_merge_size",
            "add_pre_mm_projector_layer_norm",
            "adapter_bias",
            "projector_gelu_tanh_approximate",
            "image_token_id",
            "image_break_token_id",
            "image_end_token_id",
            "mm_projector_id",
        ):
            if k not in vis_norm and k in raw and raw[k] is not None:
                vis_norm[k] = raw[k]
        if "image_token_id" not in vis_norm and "image_token_index" in raw:
            vis_norm["image_token_id"] = int(raw["image_token_index"])
        result["vision_config"] = vis_norm
        result["image_token_index"] = int(vis_norm.get("image_token_id", 10))

    # Preserve genuine MLX quantization config if an MLX-requantized checkpoint provides one
    # (never Mistral's FP8 qformat_weight block!).
    qcfg = src.get("quantization") or src.get("quantization_config")
    if isinstance(qcfg, dict) and "bits" in qcfg and "qformat_weight" not in qcfg:
        result["quantization"] = qcfg

    return result


def _read_checkpoint_tensor_names(path: Path) -> set[str]:
    """Return tensor key names from index JSON or safetensors headers without loading weights."""
    for idx_name in ("consolidated.safetensors.index.json", "model.safetensors.index.json"):
        idx_file = path / idx_name
        if idx_file.is_file():
            try:
                with open(idx_file, encoding="utf-8") as f:
                    data = json.load(f)
                wm = data.get("weight_map")
                if isinstance(wm, dict) and wm:
                    return set(wm.keys())
            except Exception:  # noqa: BLE001
                pass

    names: set[str] = set()
    for sf in sorted(path.glob("*.safetensors")):
        try:
            with open(sf, "rb") as f:
                header_len = int.from_bytes(f.read(8), "little")
                header = json.loads(f.read(header_len).decode("utf-8"))
            if isinstance(header, dict):
                names.update(k for k in header.keys() if k != "__metadata__")
        except Exception:  # noqa: BLE001
            continue
    return names


def has_mistral_large5_vision(model_path: Path | str) -> bool:
    """Return True iff `model_path` is a Mistral 5 checkpoint with BOTH vision config
    AND complete vision encoder weights (patch_conv + transformer layer 0).

    Routes raw multimodal checkpoints (e.g. `NemoChonk-Nano-95B-A7B-Preview`) to VLM,
    while keeping text-only checkpoints (e.g. `-Q8` conversions or partial stubs) on LLM.
    """
    path = Path(model_path)
    if not is_mistral_large5_dir(path):
        return False

    try:
        cfg = load_mistral_large5_config(path)
    except Exception:  # noqa: BLE001
        return False

    if not isinstance(cfg.get("vision_config"), dict) or not cfg["vision_config"]:
        return False

    keys = _read_checkpoint_tensor_names(path)
    if not keys:
        return False

    has_patch_conv = any(
        k in keys
        for k in (
            "vision_encoder.patch_conv.weight",
            "mm_embeddings.vision_encoder.patch_conv.weight",
            "vision_tower.patch_conv.weight",
            "vision_tower.vision_encoder.patch_conv.weight",
        )
    )
    has_layer0 = any(
        k in keys
        for k in (
            "vision_encoder.transformer.layers.0.attention.wq.weight",
            "mm_embeddings.vision_encoder.transformer.layers.0.attention.wq.weight",
            "vision_tower.transformer.layers.0.attention.wq.weight",
            "vision_tower.transformer.layers.0.attention.q_proj.weight",
            "vision_tower.vision_encoder.transformer.layers.0.attention.wq.weight",
        )
    )
    return has_patch_conv and has_layer0


def load_mistral_large5_config(model_path: Path | str) -> dict[str, Any]:
    """Load and normalize `params.json` (or `config.json`) from `model_path`."""
    path = Path(model_path)
    config_file = path / "config.json"
    params_file = path / "params.json"
    if config_file.is_file():
        with open(config_file, encoding="utf-8") as f:
            raw = json.load(f)
    elif params_file.is_file():
        with open(params_file, encoding="utf-8") as f:
            raw = json.load(f)
    else:
        raise FileNotFoundError(
            f"Neither config.json nor params.json found in {path}"
        )
    return normalize_params_dict(raw)


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str = "mistral_large5"
    hidden_size: int = 3072
    num_hidden_layers: int = 40
    intermediate_size: int = 12288
    num_attention_heads: int = 16
    num_key_value_heads: int = 1
    head_dim: int = 256
    vocab_size: int = 262144
    rms_norm_eps: float = 1e-5
    tie_word_embeddings: bool = False
    max_position_embeddings: int = 1048576
    rope_theta: float = 10000.0
    bos_token_id: int = 1
    eos_token_id: int = 2
    pad_token_id: int = 11

    # Hybrid layer pattern
    hybrid_layer_pattern: str = (
        "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
    )
    layer_types: Optional[list[str]] = None
    ffn_layer_types: Optional[list[str]] = None

    # Wide residual
    num_residual_streams: int = 3
    wide_residual_max_forget: float = 0.1

    # GDP linear attention
    linear_num_key_heads: int = 24
    linear_num_value_heads: int = 24
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 64
    linear_conv_kernel_dim: int = 4
    linear_num_householder: int = 3
    linear_decay_lower_bound: Optional[float] = None

    # DSA sparse MQA
    index_topk: Optional[int] = 2048
    index_n_heads: int = 4
    index_head_dim: int = 128
    indexer_norm_eps: float = 1e-6
    index_topk_pattern: Optional[list[str]] = None

    # Shortcut latent MoE
    n_routed_experts: int = 512
    num_experts_per_tok: int = 10
    moe_intermediate_size: int = 4096
    moe_latent_size: int = 768
    n_shared_experts: int = 1
    routed_scaling_factor: float = 3.16
    use_load_balancing_bias: bool = True
    router_bias_space: str = "score"
    scoring_func: str = "sigmoid"
    norm_topk_prob: bool = True
    shortcut_moe_pos1: bool = True
    expert_latent_rms_norm: bool = True

    # Activation & output precision
    ffn_type: str = "squared_relu"
    squared_relu_tanh_clamp_scale: float = 16.0
    unemb_logits_in_fp32: bool = True
    experts_mxfp4: bool = True

    # MTP speculative draft head
    mtp_num_hidden_layers: int = 0
    mtp_depth: int = 3
    mtp_norm_strategy: str = "megatron"
    mtp_is_moe: bool = True
    mtp_shortcut_moe: bool = True
    mtp_index_topk: Optional[int] = None
    mtp_index_n_heads: int = 4
    mtp_index_head_dim: int = 128
    mtp_indexer_norm_eps: float = 1e-6

    # Optional multimodal vision config (Pixtral ViT + PatchMerger + Adapter)
    vision_config: Optional[dict[str, Any]] = field(default=None)
    image_token_index: int = 10

    # Optional MLX quantization dict (only when MLX-quantized, never Mistral FP8)
    quantization: Optional[dict[str, Any]] = field(default=None)

    def __post_init__(self) -> None:
        if self.layer_types is None or self.ffn_layer_types is None:
            self.layer_types, self.ffn_layer_types = parse_hybrid_layer_pattern(
                self.hybrid_layer_pattern
            )
        self.num_hidden_layers = len(self.layer_types)
        if self.index_topk_pattern is None:
            self.index_topk_pattern = [
                "F" if (self.index_topk and lt == "full_attention") else "D"
                for lt in self.layer_types
            ]
        if self.linear_num_key_heads != self.linear_num_value_heads:
            raise ValueError(
                "MistralLarge5 GDP requires linear_num_key_heads == linear_num_value_heads, "
                f"got {self.linear_num_key_heads} vs {self.linear_num_value_heads}"
            )
        if self.router_bias_space not in ("score", "logit"):
            raise ValueError(
                f"Unsupported router_bias_space={self.router_bias_space!r}; "
                "expected 'score' or 'logit'"
            )

    @classmethod
    def from_dict(cls, params: dict[str, Any]) -> "ModelArgs":
        if (
            "dim" in params
            or isinstance(params.get("text_config"), dict)
            or params.get("model_type") in ("nemochonk", "nemochonk_text")
        ):
            params = normalize_params_dict(params)
        return super().from_dict(params)
