# SPDX-License-Identifier: Apache-2.0
"""Native MTP (Multi-Token Prediction) speculative draft head for Mistral 5 / NemoChonk.

Implements ``MistralLarge5MTP`` matching Mistral's official vLLM reference
(``vllm/models/mistral/mistral_large5/nvidia/mtp.py``):
- Single residual stream (NO 3-stream wide residual).
- Megatron input fusion (``norm_strategy="megatron"``):
  ``eagle_linear(concat([norm_e(embed(next_ids)), norm_h(prev_hidden)], axis=-1))``
  (also supports ``norm_strategy="eagle"`` without ``norm_e`` / ``norm_h``).
- 1 (or ``mtp_num_hidden_layers``) decoder block(s) with:
  - ``MistralSparseMQAAttention`` + DSA Lightning Indexer (``topk=2048``, NoPE)
    backed by ``DSAKVCache`` (exact ``trim`` on rejected speculative tokens).
  - ``MistralLatentMoE`` with pre-attention single-stream shortcut (``shortcut_norm``
    only, no ``shortcut_wide_residual``) and native OCP MXFP4 routed experts, or
    ``ClampedReLU2FeedForward`` when ``mtp_is_moe=False``.
- Final ``mtp_norm`` -> shared ``lm_head`` (with FP32 unembedding when configured).
- Sequential depth-k chaining (default ``depth=3``) integrated with oMLX's
  ``omlx/patches/mlx_lm_mtp/batch_generator.py`` and ``prompt_priming.py``.

Engine / trunk rollback integration:
- Wraps ``MistralGDPAttention.__call__`` using a thread-local ``n_confirmed`` flag
  so ``MistralLarge5Model`` and ``MistralLarge5DecoderLayer`` remain completely
  unwrapped and retain any kernel/fusion optimizations applied to ``model.py``.
- During verify windows (``0 < n_confirmed < S``), linear GDP layers snapshot
  pre-forward zero-copy ``(conv_state, ssm_state)`` refs and stash the mixer input.
  On full accept, stashes are dropped with zero extra compute; on partial/full
  rejection, ``Model.mtp_partial_rollback`` trims the 8 DSA ``DSAKVCache`` /
  ``BatchDSAKVCache`` layers by ``num_drafts - accepted`` and restores + replays
  the ``1 + accepted`` kept tokens on the 32 GDP layers.
"""

from __future__ import annotations

import contextlib
import copy
import logging
import re
import sys
import threading
import weakref
from typing import Any, Dict, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.gated_delta import normalize_qk

from .cache import DSAKVCache
from .config import ModelArgs
from .model import (
    ClampedReLU2FeedForward,
    MistralLatentMoE,
    MistralSparseMQAAttention,
    _map_ml5_sublayer_rest,
)

try:
    from .model import _get_gdp_mega_kernel
except Exception:  # noqa: BLE001
    _get_gdp_mega_kernel = None

logger = logging.getLogger(__name__)

_MARKER = "_omlx_ml5_mtp"
_MTP_LAYER_RE = re.compile(r"^mtp_layers\.(\d+)\.(.+)$")
_MTP_EXPERT_WEIGHT_RE = re.compile(
    r"^mtp\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(w1|w2)\.(weight|weight_scale)$"
)

# Thread-local n_confirmed carrier so verify-window GDP rollback capture works
# without replacing MistralLarge5Model.__call__ or MistralLarge5DecoderLayer.__call__.
_MTP_N_CONFIRMED = threading.local()

# Thread-local projection capture so GDP rollback replays ONLY the tiny conv+delta
# state update (~0.3 ms across 32 layers) instead of re-reading 3.66 GB of GDP
# projection weights (~8.1 ms per rejection cycle!).
_MTP_PROJ_CAPTURE = threading.local()

# Lossless draft-only quantization constants (target model lm_head stays 100%
# untouched BF16 + exact FP32 accumulation; every emitted token is verified by
# the exact target model). Empirically measured on real 95B [262144, 3072]:
#   BF16->FP32 lm_head: 3.77 ms | Q4(gs=64) draft lm_head: 1.04 ms (3.62x faster,
#   100.0% top-1 on confident tokens, 97.7% on hard near-ties, 35 ms build, 453 MB).
#   Q8(gs=64) draft-only mtp linears: -0.21 ms/step, -88 MB RAM, ~99.5% fidelity.
_DRAFT_LM_HEAD_MIN_VOCAB = 65536
_DRAFT_LM_HEAD_BITS = 4
_DRAFT_LM_HEAD_GROUP_SIZE = 64
_DRAFT_MTP_LINEAR_BITS = 8
_DRAFT_MTP_LINEAR_GROUP_SIZE = 64
_DRAFT_LM_HEAD_CACHE: Dict[int, Tuple[int, nn.QuantizedLinear]] = {}

# Standalone activation flag fallback (used by unit tests when called directly
# outside omlx.patches.mlx_lm_mtp).
_MTP_ACTIVE_STANDALONE = False


def set_mtp_active_standalone(active: bool) -> None:
    global _MTP_ACTIVE_STANDALONE
    _MTP_ACTIVE_STANDALONE = bool(active)


def _is_active() -> bool:
    try:
        from ..mlx_lm_mtp import is_mtp_active

        return bool(is_mtp_active()) or _MTP_ACTIVE_STANDALONE
    except Exception:  # noqa: BLE001
        return _MTP_ACTIVE_STANDALONE


def _get_depth_settings(args: ModelArgs) -> Tuple[int, bool]:
    default_depth = int(getattr(args, "mtp_depth", 3) or 3)
    try:
        from ..mlx_lm_mtp import get_mtp_depth, is_mtp_depth_fixed

        return int(get_mtp_depth() or default_depth), bool(is_mtp_depth_fixed())
    except Exception:  # noqa: BLE001
        return default_depth, False


def _is_ours(cls: Any, attr: str) -> bool:
    return getattr(cls.__dict__.get(attr, None), _MARKER, False)


def _make_mtp_layer_args(args: ModelArgs) -> ModelArgs:
    """Build a copy of `args` whose DSA settings reflect `params.json["mtp"]["dsa"]`."""
    mtp_args = copy.copy(args)
    if getattr(args, "mtp_index_topk", None) is not None:
        mtp_args.index_topk = int(args.mtp_index_topk)
    if getattr(args, "mtp_index_n_heads", None):
        mtp_args.index_n_heads = int(args.mtp_index_n_heads)
    if getattr(args, "mtp_index_head_dim", None):
        mtp_args.index_head_dim = int(args.mtp_index_head_dim)
    if getattr(args, "mtp_indexer_norm_eps", None) is not None:
        mtp_args.indexer_norm_eps = float(args.mtp_indexer_norm_eps)
    return mtp_args


class MistralLarge5MTPDecoderLayer(nn.Module):
    """Single-residual-stream SparseMQA + DSA + Shortcut Latent MoE block for ML5 MTP."""

    def __init__(self, args: ModelArgs) -> None:
        super().__init__()
        mtp_args = _make_mtp_layer_args(args)
        self.is_moe = bool(getattr(args, "mtp_is_moe", True))
        self.has_shortcut = bool(getattr(args, "mtp_shortcut_moe", True))

        self.input_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(
            args.hidden_size, eps=args.rms_norm_eps
        )

        use_sparse = mtp_args.index_topk is not None
        self.self_attn = MistralSparseMQAAttention(
            mtp_args,
            use_sparse=use_sparse,
            has_indexer=use_sparse,
        )

        if self.is_moe:
            mlp = MistralLatentMoE(mtp_args)
            # MTP runs on a single residual stream — no 3-stream wide residual reader.
            if "shortcut_wide_residual" in mlp:
                del mlp["shortcut_wide_residual"]
            if not self.has_shortcut and "shortcut_norm" in mlp:
                del mlp["shortcut_norm"]
            self.mlp: nn.Module = mlp
        else:
            self.mlp = ClampedReLU2FeedForward(
                hidden_size=args.hidden_size,
                intermediate_size=args.intermediate_size,
                clamp_scale=args.squared_relu_tanh_clamp_scale,
            )

    def __call__(
        self,
        hidden_states: mx.array,
        residual: Optional[mx.array],
        mask: Any = None,
        cache: Optional[Any] = None,
    ) -> Tuple[mx.array, mx.array]:
        if residual is None:
            residual = hidden_states
            normed_attn = self.input_layernorm(hidden_states)
        else:
            residual = residual + hidden_states
            normed_attn = self.input_layernorm(residual)

        shortcut_in = residual if self.has_shortcut else None
        attn_out = self.self_attn(normed_attn, mask=mask, cache=cache)
        residual = residual + attn_out
        normed_ffn = self.post_attention_layernorm(residual)

        if self.is_moe:
            if self.has_shortcut:
                assert shortcut_in is not None
                routed_in = self.mlp.shortcut_norm(shortcut_in)
            else:
                routed_in = normed_ffn
            ffn_out = self.mlp(normed_ffn, routed_in)
        else:
            ffn_out = self.mlp(normed_ffn)
        return ffn_out, residual


class MistralLarge5MTP(nn.Module):
    """Sequential Multi-Token Prediction head for Mistral 5 / NemoChonk."""

    def __init__(self, args: ModelArgs) -> None:
        super().__init__()
        self.args = args
        hidden_size = args.hidden_size
        norm_strategy = str(getattr(args, "mtp_norm_strategy", "megatron"))
        self.norm_strategy = norm_strategy

        if norm_strategy == "megatron":
            self.norm_e: Optional[nn.RMSNorm] = nn.RMSNorm(
                hidden_size, eps=args.rms_norm_eps
            )
            self.norm_h: Optional[nn.RMSNorm] = nn.RMSNorm(
                hidden_size, eps=args.rms_norm_eps
            )
        elif norm_strategy == "eagle":
            self.norm_e = None
            self.norm_h = None
        else:
            raise ValueError(
                f"Unsupported MistralLarge5 MTP norm_strategy={norm_strategy!r}; "
                "expected 'megatron' or 'eagle'"
            )

        self.eagle_linear = nn.Linear(hidden_size * 2, hidden_size, bias=False)
        n_layers = max(1, int(getattr(args, "mtp_num_hidden_layers", 1) or 1))
        self.layers = [MistralLarge5MTPDecoderLayer(args) for _ in range(n_layers)]
        self.norm = nn.RMSNorm(hidden_size, eps=args.rms_norm_eps)

    def __call__(
        self,
        hidden_states: mx.array,
        next_token_ids: mx.array,
        embed_tokens: nn.Embedding,
        cache: Optional[List[Any]] = None,
        inputs_embeds: Optional[mx.array] = None,
    ) -> mx.array:
        if inputs_embeds is None:
            inputs_embeds = embed_tokens(next_token_ids)
        if self.norm_e is not None:
            assert self.norm_h is not None
            inputs_embeds = self.norm_e(inputs_embeds)
            hidden_states = self.norm_h(hidden_states)

        x = self.eagle_linear(mx.concatenate([inputs_embeds, hidden_states], axis=-1))
        if cache is None:
            cache = [None] * len(self.layers)

        mask = create_attention_mask(x, cache[0] if cache else None)
        residual: Optional[mx.array] = None
        for layer, c in zip(self.layers, cache):
            x, residual = layer(x, residual, mask=mask, cache=c)

        if residual is not None:
            x = x + residual
        return self.norm(x)


def map_ml5_mtp_weight_name(
    raw_name: str,
    *,
    shortcut_moe: bool = True,
) -> Optional[str]:
    """Map a Mistral-native ``mtp_*`` (or already-mapped ``mtp.*``) key to MLX path.

    Returns ``None`` for non-MTP keys or dropped FP8/fake-quant metadata keys.
    """
    if raw_name.endswith((".qscale_weight", ".qscale_act")):
        return None
    if ".image_tokens_fake_quantizer" in raw_name:
        return None
    if raw_name.startswith("mtp."):
        return raw_name
    if not raw_name.startswith("mtp_"):
        return None
    if ".shortcut_moe_" in raw_name and not shortcut_moe:
        raise ValueError(
            f"Checkpoint contains {raw_name!r}, but config does not set "
            "mtp_shortcut_moe=True."
        )
    if raw_name.startswith("mtp_linear."):
        return "mtp.eagle_linear." + raw_name.removeprefix("mtp_linear.")
    if raw_name.startswith("mtp_norm."):
        return "mtp.norm." + raw_name.removeprefix("mtp_norm.")
    if raw_name.startswith("mtp_norm_e."):
        return "mtp.norm_e." + raw_name.removeprefix("mtp_norm_e.")
    if raw_name.startswith("mtp_norm_h."):
        return "mtp.norm_h." + raw_name.removeprefix("mtp_norm_h.")

    match = _MTP_LAYER_RE.match(raw_name)
    if match is None:
        return None
    layer_idx = int(match.group(1))
    subname = _map_ml5_sublayer_rest(match.group(2))
    return f"mtp.layers.{layer_idx}.{subname}"


def sanitize_mtp_weights(
    weights: Dict[str, mx.array],
    args: ModelArgs,
) -> Dict[str, mx.array]:
    """Sanitize and stack Mistral 5 MTP checkpoint weights into ``mtp.*`` MLX layout.

    Handles both Mistral-native consolidated checkpoints (``mtp_*`` with per-expert
    OCP MXFP4 ``uint8`` weights + E8M0 ``uint8`` scales) and pre-mapped MLX
    checkpoints (``mtp.*``).
    """
    shortcut_moe = bool(getattr(args, "mtp_shortcut_moe", True))
    mapped: Dict[str, mx.array] = {}
    expert_buckets: Dict[Tuple[int, str, str], Dict[int, mx.array]] = {}

    for raw_name, tensor in weights.items():
        name = map_ml5_mtp_weight_name(raw_name, shortcut_moe=shortcut_moe)
        if name is None:
            continue

        exp_m = _MTP_EXPERT_WEIGHT_RE.match(name)
        if exp_m is not None:
            layer_idx = int(exp_m.group(1))
            exp_id = int(exp_m.group(2))
            proj = exp_m.group(3)
            kind = exp_m.group(4)
            expert_buckets.setdefault((layer_idx, proj, kind), {})[exp_id] = tensor
            continue

        mapped[name] = tensor

    num_experts = args.n_routed_experts
    for (layer_idx, proj, kind), by_eid in expert_buckets.items():
        if len(by_eid) != num_experts:
            raise ValueError(
                f"MTP layer {layer_idx} experts.{proj}.{kind}: expected "
                f"{num_experts} experts, found {len(by_eid)}"
            )
        stacked = mx.stack([by_eid[e] for e in range(num_experts)], axis=0)
        target_prefix = f"mtp.layers.{layer_idx}.mlp.experts.{proj}"
        if kind == "weight":
            if stacked.dtype == mx.uint8:
                # OCP MXFP4 uint8 [E, N, K//2] -> MLX mxfp4 uint32 [E, N, K//8]
                stacked = mx.contiguous(stacked).view(mx.uint32)
            mapped[f"{target_prefix}.weight"] = stacked
        else:
            mapped[f"{target_prefix}.scales"] = mx.contiguous(stacked)

    # Support pre-stacked MXFP4 MTP checkpoints too.
    for key in list(mapped.keys()):
        if (
            ".mlp.experts." in key
            and key.endswith(".weight")
            and mapped[key].dtype == mx.uint8
        ):
            mapped[key] = mx.contiguous(mapped[key]).view(mx.uint32)
        elif ".mlp.experts." in key and key.endswith(".weight_scale"):
            new_key = key[: -len(".weight_scale")] + ".scales"
            mapped[new_key] = mapped.pop(key)

    return mapped


def _should_use_fast_draft(model: Any) -> bool:
    """Whether to enable lossless in-memory draft-only quantization for this model.

    Engages automatically on large-vocab BF16/FP16 checkpoints (e.g. real 95B
    with vocab=262144) so tiny-vocab unit parity tests stay bit-exact against
    their BF16/FP32 reference unless they opt in via ``_omlx_mtp_fast_draft``.
    """
    override = getattr(model, "_omlx_mtp_fast_draft", None)
    if override is not None:
        return bool(override)
    lm_head = getattr(model, "lm_head", None)
    if (
        getattr(model.args, "tie_word_embeddings", False)
        or type(lm_head) is not nn.Linear
        or "bias" in lm_head
        or lm_head.weight.dtype not in (mx.bfloat16, mx.float16)
    ):
        return False
    vocab, in_dims = int(lm_head.weight.shape[0]), int(lm_head.weight.shape[1])
    return vocab >= _DRAFT_LM_HEAD_MIN_VOCAB and in_dims % _DRAFT_LM_HEAD_GROUP_SIZE == 0


def _quantize_draft_mtp_linears_once(model: Any) -> None:
    """In-memory Q8(gs=64) quantization of draft-only BF16/FP16 MTP linears.

    Only touches ``model.mtp`` (never the target trunk or target ``lm_head``).
    Keeps routers (``gate``), ``indexer.weights_proj``, norms, and native OCP
    MXFP4 routed experts untouched. Frees ~88 MB RAM on 95B and cuts per-step
    MTP layer latency while preserving near-exact draft fidelity.
    """
    mtp = getattr(model, "mtp", None)
    if mtp is None or getattr(mtp, "_omlx_draft_linears_quantized", False):
        return
    if not _should_use_fast_draft(model):
        return

    gs = _DRAFT_MTP_LINEAR_GROUP_SIZE
    bits = _DRAFT_MTP_LINEAR_BITS

    def _maybe_q(parent: Any, attr: str) -> bool:
        lin = getattr(parent, attr, None)
        if (
            type(lin) is not nn.Linear
            or "bias" in lin
            or lin.weight.dtype not in (mx.bfloat16, mx.float16)
            or int(lin.weight.shape[1]) % gs != 0
        ):
            return False
        setattr(parent, attr, nn.QuantizedLinear.from_linear(lin, group_size=gs, bits=bits))
        return True

    changed = _maybe_q(mtp, "eagle_linear")
    for layer in getattr(mtp, "layers", ()):
        attn = getattr(layer, "self_attn", None)
        if attn is not None:
            attn_changed = False
            for attr in ("wq", "wk", "wv", "o_proj"):
                attn_changed |= _maybe_q(attn, attr)
            idx = getattr(attn, "indexer", None)
            if idx is not None:
                for attr in ("wq_b", "wk"):
                    attn_changed |= _maybe_q(idx, attr)
            if attn_changed:
                for k in list(attn.__dict__.keys()):
                    if k.startswith("_fused_"):
                        delattr(attn, k)
                changed = True

        mlp = getattr(layer, "mlp", None)
        if mlp is not None:
            mlp_changed = False
            if getattr(layer, "is_moe", False):
                for attr in ("routed_expert_down_proj", "routed_expert_up_proj"):
                    mlp_changed |= _maybe_q(mlp, attr)
                shared = getattr(mlp, "shared_experts", None)
                if shared is not None:
                    for attr in ("w1", "w2"):
                        mlp_changed |= _maybe_q(shared, attr)
            else:
                for attr in ("w1", "w2"):
                    mlp_changed |= _maybe_q(mlp, attr)
            if mlp_changed:
                for k in list(mlp.__dict__.keys()):
                    if k.startswith("_fused_"):
                        delattr(mlp, k)
                changed = True

    mtp._omlx_draft_linears_quantized = True
    if changed:
        mx.eval(mtp.parameters())


def _get_draft_lm_head(model: Any) -> Optional[nn.QuantizedLinear]:
    """Return a cached draft-only Q4(gs=64) copy of ``model.lm_head`` (100% lossless).

    The target ``model.lm_head`` remains completely untouched BF16 with exact
    FP32 accumulation; every generated token is still verified by the exact
    target model. Stored outside ``model``'s module tree (cleaned up via
    ``weakref.finalize``) so ``model.parameters()`` is unchanged.
    """
    if not _should_use_fast_draft(model):
        return None
    lm_head = getattr(model, "lm_head", None)
    if (
        getattr(model.args, "tie_word_embeddings", False)
        or type(lm_head) is not nn.Linear
        or "bias" in lm_head
        or lm_head.weight.dtype not in (mx.bfloat16, mx.float16)
    ):
        return None

    w = lm_head.weight
    rows, in_dims = int(w.shape[0]), int(w.shape[1])
    gs = int(getattr(model, "_omlx_mtp_draft_lm_head_group_size", _DRAFT_LM_HEAD_GROUP_SIZE))
    bits = int(getattr(model, "_omlx_mtp_draft_lm_head_bits", _DRAFT_LM_HEAD_BITS))
    if in_dims % gs != 0:
        return None

    head_id = id(lm_head)
    weight_id = id(w)
    cached = _DRAFT_LM_HEAD_CACHE.get(head_id)
    if cached is not None and cached[0] == weight_id:
        return cached[1]

    parts = []
    chunk = 16384
    for start in range(0, rows, chunk):
        end = min(rows, start + chunk)
        part = mx.quantize(w[start:end], group_size=gs, bits=bits, mode="affine")
        mx.eval(part)
        parts.append(part)

    ql = nn.QuantizedLinear(in_dims, rows, bias=False, group_size=gs, bits=bits, mode="affine")
    ql.weight, ql.scales, ql.biases = (
        mx.concatenate([p[i] for p in parts], axis=0) for i in range(3)
    )
    mx.eval(ql.parameters())
    _DRAFT_LM_HEAD_CACHE[head_id] = (weight_id, ql)
    weakref.finalize(lm_head, _DRAFT_LM_HEAD_CACHE.pop, head_id, None)
    return ql


def _project_draft_logits(model: Any, hidden: mx.array) -> mx.array:
    """Project MTP hidden states to draft logits (uses draft-only Q4 lm_head when eligible)."""
    draft_head = _get_draft_lm_head(model)
    if draft_head is not None:
        logits = draft_head(hidden)
        if getattr(model.args, "unemb_logits_in_fp32", True):
            logits = logits.astype(mx.float32)
        return logits
    return _project_logits(model, hidden)


def _project_logits(model: Any, hidden: mx.array) -> mx.array:
    """Shared LM-head projection respecting ``tie_word_embeddings`` & ``unemb_logits_in_fp32``."""
    project = getattr(model, "project_logits", None)
    if callable(project):
        return project(hidden)

    args = model.args
    if args.tie_word_embeddings:
        embed = model.model.embed_tokens
        if args.unemb_logits_in_fp32:
            if not isinstance(embed, nn.QuantizedEmbedding):
                return mx.matmul(
                    hidden.astype(mx.float32),
                    embed.weight.astype(mx.float32).T,
                )
            return embed.as_linear(hidden).astype(mx.float32)
        return embed.as_linear(hidden)

    lm_head = model.lm_head
    if (
        args.unemb_logits_in_fp32
        and isinstance(lm_head, nn.Linear)
        and not isinstance(lm_head, nn.QuantizedLinear)
    ):
        return mx.matmul(
            hidden.astype(mx.float32),
            lm_head.weight.astype(mx.float32).T,
        )
    logits = lm_head(hidden)
    if args.unemb_logits_in_fp32:
        logits = logits.astype(mx.float32)
    return logits


def _replay_gdp_state_only(
    attn: Any,
    proj_cap: Tuple[Optional[mx.array], mx.array, mx.array, mx.array, mx.array],
    conv0: Optional[mx.array],
    ssm0: Optional[mx.array],
    keep: int,
    cache: Any,
) -> None:
    """Replay ONLY the conv1d + Householder delta state update for `keep` tokens.

    Reads zero GDP projection weights (`wq/wk/wv/wo_gate/w_decay/w_beta/o_proj`),
    skipping 3.66 GB/reject of BF16 DRAM traffic on 95B (~0.3 ms vs ~8.1 ms).
    """
    full_proj, mixed_qkv, gate, decay_logits, beta_logits = proj_cap
    B = mixed_qkv.shape[0]
    H = attn.num_k_heads
    R = attn.num_householder
    Dk = attn.head_k_dim
    Dv = attn.head_v_dim
    dtype = mixed_qkv.dtype
    n_keep = attn.conv_kernel_size - 1

    cs = conv0 if conv0 is not None else mx.zeros((B, n_keep, attn.conv_dim), dtype=dtype)
    ss = ssm0 if ssm0 is not None else mx.zeros((B, H, Dv, Dk), dtype=mx.float32)

    # Fast path: exact 95B Metal mega-kernel looped `keep` times (0.28–0.55 ms / 32 layers).
    if (
        _get_gdp_mega_kernel is not None
        and Dk == 128
        and Dv == 64
        and R == 3
        and attn.conv_kernel_size == 4
        and mx.default_device() == mx.gpu
        and mx.metal.is_available()
        and dtype in (mx.bfloat16, mx.float16, mx.float32)
        and attn.conv1d.weight.dtype == dtype
        and attn.o_norm.weight.dtype == dtype
        and hasattr(attn, "_get_fp32_decay_params")
    ):
        if full_proj is not None:
            proj_seq = full_proj[:, :keep, :]
        else:
            proj_seq = mx.concatenate(
                [
                    mixed_qkv[:, :keep, :],
                    gate[:, :keep, :],
                    decay_logits[:, :keep, :],
                    beta_logits[:, :keep, :],
                ],
                axis=-1,
            )
        conv_w = attn.conv1d.weight
        cw_cached = getattr(attn, "_cached_conv_w2d", None)
        if cw_cached is not None and cw_cached[1] == id(conv_w):
            conv_w2d = cw_cached[0]
        else:
            conv_w2d = mx.contiguous(conv_w.reshape(attn.conv_dim, 4))
            object.__setattr__(attn, "_cached_conv_w2d", (conv_w2d, id(conv_w)))

        a_log_f32, dt_bias_f32, params_arr = attn._get_fp32_decay_params()
        kern = _get_gdp_mega_kernel()
        for s in range(keep):
            _, cs, ss = kern(
                inputs=[
                    mx.contiguous(proj_seq[:, s, :]),
                    mx.contiguous(cs),
                    conv_w2d,
                    a_log_f32,
                    dt_bias_f32,
                    attn.o_norm.weight,
                    mx.contiguous(ss),
                    params_arr,
                ],
                template=[
                    ("InT", dtype),
                    ("H", H),
                    ("HAS_LB", attn.decay_lower_bound is not None),
                ],
                grid=(H * 256, B, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[
                    (B, attn.output_dim),
                    (B, 3, attn.conv_dim),
                    (B, H, Dv, Dk),
                ],
                output_dtypes=[dtype, dtype, mx.float32],
            )
        cache[0] = cs
        cache[1] = ss
        cache.advance(keep)
        return

    # General projection-free state-only replay (CPU or arbitrary dims).
    qkv_k = mixed_qkv[:, :keep, :]
    dec_k = decay_logits[:, :keep, :]
    beta_k = beta_logits[:, :keep, :]

    conv_input = mx.concatenate([cs, qkv_k], axis=1)
    cache[0] = mx.contiguous(conv_input[:, -n_keep:, :])

    conv_out = nn.silu(attn.conv1d(conv_input))
    q_raw, k_raw, v_raw = mx.split(
        conv_out, [attn.q_dim, attn.q_dim + attn.k_dim], axis=-1
    )
    q = q_raw.reshape(B, keep, H, Dk)
    k = k_raw.reshape(B, keep, H, R, Dk)
    v = v_raw.reshape(B, keep, H, R, Dv)

    q, k = normalize_qk(q, k, inv_scale=Dk**-0.5, eps=1e-6)

    log_decay = -mx.exp(attn.A_log.astype(mx.float32)) * nn.softplus(
        dec_k.astype(mx.float32) + attn.dt_bias.astype(mx.float32)
    )
    if attn.decay_lower_bound is not None:
        log_decay = mx.maximum(log_decay, attn.decay_lower_bound)
    g_tok = mx.exp(log_decay)
    beta_tok = mx.sigmoid(beta_k.astype(mx.float32)).reshape(B, keep, H, R)

    if R > 1:
        q_zeros = mx.zeros((B, keep, R - 1, H, Dk), dtype=q.dtype)
        q_exp = mx.concatenate([q_zeros, q[:, :, None, :, :]], axis=2).reshape(
            B, keep * R, H, Dk
        )
        k_exp = k.swapaxes(2, 3).reshape(B, keep * R, H, Dk)
        v_exp = v.swapaxes(2, 3).reshape(B, keep * R, H, Dv)
        g_ones = mx.ones((B, keep, R - 1, H), dtype=mx.float32)
        g_exp = mx.concatenate([g_tok[:, :, None, :], g_ones], axis=2).reshape(
            B, keep * R, H
        )
        beta_exp = beta_tok.swapaxes(2, 3).reshape(B, keep * R, H)
    else:
        q_exp = q
        k_exp = k.reshape(B, keep, H, Dk)
        v_exp = v.reshape(B, keep, H, Dv)
        g_exp = g_tok
        beta_exp = beta_tok.reshape(B, keep, H)

    _, new_ss = attn._run_delta_steps(q_exp, k_exp, v_exp, g_exp, beta_exp, ss, None)
    cache[1] = new_ss
    cache.advance(keep)


def _patch_gdp_attention(ml5: Any) -> None:
    """Wrap ``MistralGDPAttention`` to capture verify projections & rollback state."""
    cls = ml5.MistralGDPAttention
    if hasattr(cls, "_project_inputs") and not _is_ours(cls, "_project_inputs"):
        orig_project_inputs = cls._project_inputs

        def _project_inputs(self, x: mx.array):
            res = orig_project_inputs(self, x)
            if getattr(_MTP_PROJ_CAPTURE, "armed", False):
                _MTP_PROJ_CAPTURE.captured = res
            return res

        setattr(_project_inputs, _MARKER, True)
        cls._project_inputs = _project_inputs

    if _is_ours(cls, "__call__"):
        return

    orig_call = cls.__call__

    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Any] = None,
        n_confirmed: int = 0,
    ) -> mx.array:
        eff_confirmed = int(n_confirmed or getattr(_MTP_N_CONFIRMED, "value", 0) or 0)
        seq_len = x.shape[1]
        if cache is not None and 0 < eff_confirmed < seq_len:
            conv0 = cache[0]
            ssm0 = cache[1]
            lengths0 = getattr(cache, "lengths", None)
            lp0 = getattr(cache, "left_padding", None)
            prev_tl = getattr(_MTP_N_CONFIRMED, "value", 0)
            prev_armed = getattr(_MTP_PROJ_CAPTURE, "armed", False)
            prev_cap = getattr(_MTP_PROJ_CAPTURE, "captured", None)
            _MTP_N_CONFIRMED.value = 0
            _MTP_PROJ_CAPTURE.armed = mask is None and lengths0 is None
            _MTP_PROJ_CAPTURE.captured = None
            try:
                out = orig_call(self, x, mask=mask, cache=cache)
                proj_cap = _MTP_PROJ_CAPTURE.captured
            finally:
                _MTP_N_CONFIRMED.value = prev_tl
                _MTP_PROJ_CAPTURE.armed = prev_armed
                _MTP_PROJ_CAPTURE.captured = prev_cap
            cache.rollback_state = (conv0, ssm0)
            cache._mtp_draft_stash = (x, lengths0, lp0, proj_cap)
            return out
        return orig_call(self, x, mask=mask, cache=cache)

    setattr(__call__, _MARKER, True)
    cls.__call__ = __call__


def _patch_model(ml5: Any) -> None:
    """Attach MTP head construction, forward/verify hooks, rollback, and sanitize to ``Model``."""
    Model = ml5.Model

    # 1. __init__ wrap (one-shot to avoid double-init chains)
    if not getattr(Model, "_omlx_ml5_mtp_init", False):
        orig_init = Model.__init__

        def __init__(self, args: ModelArgs) -> None:
            orig_init(self, args)
            n_mtp = int(getattr(args, "mtp_num_hidden_layers", 0) or 0)
            active = bool(n_mtp > 0 and _is_active())
            self._omlx_mtp_decode_enabled = active
            if active:
                self.mtp = MistralLarge5MTP(args)
                depth, fixed = _get_depth_settings(args)
                self._omlx_mtp_chain = True
                self._omlx_mtp_depth = depth
                self._omlx_mtp_depth_fixed = fixed
                # MistralLarge5Model.__call__ already applies wide_residual_readout +
                # final RMSNorm (`self.model.norm`), so `return_hidden` returns
                # post-norm hidden states directly.
                self._omlx_mtp_head_hidden_normed = True

        Model.__init__ = __init__
        Model._omlx_ml5_mtp_init = True

    # 2. __call__ with return_hidden, n_confirmed, inputs_embeds, skip_logits, and prompt priming capture
    if not _is_ours(Model, "__call__"):
        orig_call = Model.__call__

        def __call__(
            self,
            inputs: Optional[mx.array] = None,
            cache: Optional[List[Any]] = None,
            input_embeddings: Optional[mx.array] = None,
            inputs_embeds: Optional[mx.array] = None,
            return_hidden: bool = False,
            n_confirmed: int = 0,
            skip_logits: bool = False,
        ):
            embeds = inputs_embeds if inputs_embeds is not None else input_embeddings
            if (
                not return_hidden
                and not n_confirmed
                and not skip_logits
                and not getattr(self, "_omlx_mtp_decode_enabled", False)
            ):
                return orig_call(
                    self,
                    inputs,
                    cache=cache,
                    input_embeddings=embeds,
                )

            prev_tl = getattr(_MTP_N_CONFIRMED, "value", 0)
            if n_confirmed:
                _MTP_N_CONFIRMED.value = int(n_confirmed)
            try:
                out = self.model(
                    inputs,
                    cache=cache,
                    input_embeddings=embeds,
                )
            finally:
                if n_confirmed:
                    _MTP_N_CONFIRMED.value = prev_tl

            if (
                not return_hidden
                and not n_confirmed
                and embeds is None
                and inputs is not None
                and getattr(self, "_omlx_mtp_decode_enabled", False)
            ):
                try:
                    from ..mlx_lm_mtp import prompt_priming

                    prompt_priming.maybe_capture(self, inputs, out, cache)
                except Exception:  # noqa: BLE001
                    logger.debug(
                        "MistralLarge5 MTP prompt-priming capture failed",
                        exc_info=True,
                    )

            if skip_logits:
                if return_hidden:
                    return out, out
                return out

            logits = _project_logits(self, out)
            if return_hidden:
                return logits, out
            return logits

        setattr(__call__, _MARKER, True)
        Model.__call__ = __call__

    # 3. mtp_forward
    if not _is_ours(Model, "mtp_forward"):
        def mtp_forward(
            self,
            hidden_states: mx.array,
            next_token_ids: mx.array,
            mtp_cache: Optional[List[Any]] = None,
            return_hidden: bool = False,
            logits_keep: int = 0,
        ):
            _quantize_draft_mtp_linears_once(self)
            mtp_out = self.mtp(
                hidden_states,
                next_token_ids,
                self.model.embed_tokens,
                mtp_cache,
            )
            logits_source = (
                mtp_out[:, -logits_keep:, :]
                if (logits_keep and mtp_out.shape[1] > logits_keep)
                else mtp_out
            )
            logits = _project_draft_logits(self, logits_source)
            if return_hidden:
                return logits, mtp_out
            return logits

        setattr(mtp_forward, _MARKER, True)
        # MistralLarge5MTP only reads its own DSAKVCache, never the backbone cache,
        # so BatchGenerator can async-dispatch the next draft chain before host
        # cache rollback runs (overlaps GPU draft work with rollback bookkeeping).
        mtp_forward._omlx_head_cache_only = True
        Model.mtp_forward = mtp_forward

    # 4. make_mtp_cache
    if not _is_ours(Model, "make_mtp_cache"):
        def make_mtp_cache(self) -> List[DSAKVCache]:
            if hasattr(self, "mtp"):
                return [DSAKVCache() for _ in self.mtp.layers]
            return []

        setattr(make_mtp_cache, _MARKER, True)
        Model.make_mtp_cache = make_mtp_cache

    # 5. mtp_partial_rollback + rollback_speculative_cache
    if not _is_ours(Model, "mtp_partial_rollback"):
        def mtp_partial_rollback(
            self,
            cache: List[Any],
            accepted: int,
            num_drafts: int,
        ) -> bool:
            """Roll back backbone hybrid cache after verifying `[confirmed, d1..dk]`.

            - Full accept (`accepted == num_drafts`): clears stashed refs, no recompute.
            - Partial/full reject (`accepted < num_drafts`):
              - Trims the 8 DSA `DSAKVCache`/`BatchDSAKVCache` layers by `num_drafts - accepted`.
              - Restores pre-window `(conv_state, ssm_state)` on the 32 GDP `ArraysCache`
                layers and replays the `1 + accepted` kept tokens through `layer.self_attn`.
            """
            layers = self.layers
            if len(cache) != len(layers):
                return False

            trim_n = int(num_drafts) - int(accepted)
            keep = 1 + int(accepted)
            if keep < 1:
                return False

            # Validate every layer before mutating any cache entry.
            for layer, c in zip(layers, cache):
                if layer.is_linear:
                    if trim_n > 0 and (
                        getattr(c, "rollback_state", None) is None
                        or getattr(c, "_mtp_draft_stash", None) is None
                    ):
                        return False
                else:
                    if trim_n > 0 and not (
                        hasattr(c, "is_trimmable") and c.is_trimmable()
                    ):
                        return False

            if trim_n <= 0:
                for layer, c in zip(layers, cache):
                    if layer.is_linear:
                        c.rollback_state = None
                        c._mtp_draft_stash = None
                return True

            prev_tl = getattr(_MTP_N_CONFIRMED, "value", 0)
            _MTP_N_CONFIRMED.value = 0
            try:
                for layer, c in zip(layers, cache):
                    if layer.is_linear:
                        conv0, ssm0 = c.rollback_state
                        stash = c._mtp_draft_stash
                        if len(stash) == 4:
                            x_stash, lengths0, lp0, proj_cap = stash
                        else:
                            x_stash, lengths0, lp0 = stash
                            proj_cap = None
                        c[0] = conv0
                        c[1] = ssm0
                        c.lengths = lengths0
                        c.left_padding = lp0
                        c.rollback_state = None
                        c._mtp_draft_stash = None
                        if proj_cap is not None and lengths0 is None:
                            _replay_gdp_state_only(
                                layer.self_attn, proj_cap, conv0, ssm0, keep, c
                            )
                        else:
                            layer.self_attn(x_stash[:, :keep], mask=None, cache=c)
                    else:
                        c.trim(trim_n)
            finally:
                _MTP_N_CONFIRMED.value = prev_tl
            return True

        setattr(mtp_partial_rollback, _MARKER, True)
        Model.mtp_partial_rollback = mtp_partial_rollback

    if not _is_ours(Model, "rollback_speculative_cache"):
        def rollback_speculative_cache(
            self,
            caches: List[Any],
            gdn_states: Any,
            accepted: int,
            block_size: int,
        ) -> int:
            del gdn_states
            accepted_int = int(accepted)
            if not self.mtp_partial_rollback(caches, accepted_int, int(block_size) - 1):
                raise RuntimeError(
                    "mistral_large5 cache rejected the speculative rollback"
                )
            return accepted_int

        setattr(rollback_speculative_cache, _MARKER, True)
        Model.rollback_speculative_cache = rollback_speculative_cache

    # 6. sanitize: preserve + remap + stack mtp_* / mtp.* when self.mtp is attached
    if not _is_ours(Model, "sanitize"):
        orig_sanitize = Model.sanitize

        def sanitize(self, weights: Dict[str, mx.array]) -> Dict[str, mx.array]:
            has_mtp = hasattr(self, "mtp")
            has_mtp_w = any(k.startswith(("mtp_", "mtp.")) for k in weights)
            if has_mtp and not has_mtp_w:
                logger.warning(
                    "MistralLarge5 MTP head attached, but checkpoint has no mtp_* "
                    "weights; detaching MTP head."
                )
                with contextlib.suppress(Exception):
                    del self.mtp
                self._omlx_mtp_decode_enabled = False
                self._omlx_mtp_chain = False
                has_mtp = False

            if not has_mtp:
                return orig_sanitize(self, weights)

            mtp_raw = {k: v for k, v in weights.items() if k.startswith(("mtp_", "mtp."))}
            base_raw = {
                k: v for k, v in weights.items() if not k.startswith(("mtp_", "mtp."))
            }
            out = orig_sanitize(self, base_raw)
            out.update(sanitize_mtp_weights(mtp_raw, self.args))
            return out

        setattr(sanitize, _MARKER, True)
        Model.sanitize = sanitize


def apply() -> bool:
    """Apply the Mistral 5 / NemoChonk MTP patches to the live ``mistral_large5`` module.

    Idempotent and self-healing; safe to invoke repeatedly from
    ``omlx.patches.mlx_lm_mtp.apply_mlx_lm_mtp_patch()``.
    """
    ml5 = sys.modules.get("mlx_lm.models.mistral_large5")
    if ml5 is None:
        try:
            from . import model as ml5
        except Exception as exc:  # noqa: BLE001
            logger.debug("mistral_large5 model module unavailable: %s", exc)
            return False

    if not hasattr(ml5, "Model") or not hasattr(ml5, "MistralGDPAttention"):
        return False

    ml5.MistralLarge5MTPDecoderLayer = MistralLarge5MTPDecoderLayer
    ml5.MistralLarge5MTP = MistralLarge5MTP

    _patch_gdp_attention(ml5)
    _patch_model(ml5)

    if not getattr(ml5.Model, "_omlx_mtp_patched", False):
        ml5.Model._omlx_mtp_patched = "patch"
        logger.info(
            "Mistral 5 / NemoChonk (mistral_large5) MTP patch applied "
            "(depth-k chaining, DSAKVCache head, GDP partial rollback)"
        )
    return True


apply_mistral_large5_mtp_patch = apply

__all__ = [
    "MistralLarge5MTP",
    "MistralLarge5MTPDecoderLayer",
    "apply",
    "apply_mistral_large5_mtp_patch",
    "map_ml5_mtp_weight_name",
    "sanitize_mtp_weights",
    "set_mtp_active_standalone",
]
