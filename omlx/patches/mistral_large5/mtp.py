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
from typing import Any, Dict, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.base import create_attention_mask

from .cache import DSAKVCache
from .config import ModelArgs
from .model import (
    ClampedReLU2FeedForward,
    MistralLatentMoE,
    MistralSparseMQAAttention,
    _map_ml5_sublayer_rest,
)

logger = logging.getLogger(__name__)

_MARKER = "_omlx_ml5_mtp"
_MTP_LAYER_RE = re.compile(r"^mtp_layers\.(\d+)\.(.+)$")
_MTP_EXPERT_WEIGHT_RE = re.compile(
    r"^mtp\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(w1|w2)\.(weight|weight_scale)$"
)

# Thread-local n_confirmed carrier so verify-window GDP rollback capture works
# without replacing MistralLarge5Model.__call__ or MistralLarge5DecoderLayer.__call__.
_MTP_N_CONFIRMED = threading.local()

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


def _patch_gdp_attention(ml5: Any) -> None:
    """Wrap ``MistralGDPAttention.__call__`` to stash rollback state on verify windows."""
    cls = ml5.MistralGDPAttention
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
            # Clear thread-local before calling into orig_call in case anything recurses.
            prev_tl = getattr(_MTP_N_CONFIRMED, "value", 0)
            _MTP_N_CONFIRMED.value = 0
            try:
                out = orig_call(self, x, mask=mask, cache=cache)
            finally:
                _MTP_N_CONFIRMED.value = prev_tl
            cache.rollback_state = (conv0, ssm0)
            cache._mtp_draft_stash = (x, lengths0, lp0)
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

    # 2. __call__ with return_hidden, n_confirmed, and prompt priming capture
    if not _is_ours(Model, "__call__"):
        orig_call = Model.__call__

        def __call__(
            self,
            inputs: mx.array,
            cache: Optional[List[Any]] = None,
            input_embeddings: Optional[mx.array] = None,
            return_hidden: bool = False,
            n_confirmed: int = 0,
        ):
            if (
                not return_hidden
                and not n_confirmed
                and not getattr(self, "_omlx_mtp_decode_enabled", False)
            ):
                return orig_call(
                    self,
                    inputs,
                    cache=cache,
                    input_embeddings=input_embeddings,
                )

            prev_tl = getattr(_MTP_N_CONFIRMED, "value", 0)
            if n_confirmed:
                _MTP_N_CONFIRMED.value = int(n_confirmed)
            try:
                out = self.model(
                    inputs,
                    cache=cache,
                    input_embeddings=input_embeddings,
                )
            finally:
                if n_confirmed:
                    _MTP_N_CONFIRMED.value = prev_tl

            if not return_hidden and not n_confirmed and input_embeddings is None:
                try:
                    from ..mlx_lm_mtp import prompt_priming

                    prompt_priming.maybe_capture(self, inputs, out, cache)
                except Exception:  # noqa: BLE001
                    logger.debug(
                        "MistralLarge5 MTP prompt-priming capture failed",
                        exc_info=True,
                    )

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
            logits = _project_logits(self, logits_source)
            if return_hidden:
                return logits, mtp_out
            return logits

        setattr(mtp_forward, _MARKER, True)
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
                        x_stash, lengths0, lp0 = c._mtp_draft_stash
                        c[0] = conv0
                        c[1] = ssm0
                        c.lengths = lengths0
                        c.left_padding = lp0
                        c.rollback_state = None
                        c._mtp_draft_stash = None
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
