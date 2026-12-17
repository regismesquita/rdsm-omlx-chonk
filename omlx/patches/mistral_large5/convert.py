# SPDX-License-Identifier: Apache-2.0
"""Single-pass streaming converter for Mistral 5 / NemoChonk checkpoints.

Converts Mistral-native consolidated checkpoints (``params.json`` +
``consolidated-*.safetensors`` + ``tekken.json``) into standard MLX sharded
checkpoints (``config.json`` + ``model-*-of-*.safetensors`` +
``model.safetensors.index.json`` + ``tekken.json``):

- Pre-stacks all routed experts per MoE layer losslessly into 3D MLX OCP MXFP4
  tensors (``model.layers.{b}.mlp.experts.w{1,2}.{weight,scales}`` and
  ``mtp.layers.{l}.mlp.experts.w{1,2}.{weight,scales}`` — ``uint32`` packed +
  ``uint8`` E8M0 scales, zero dequant/requant!).
- Merges GDP ``q_conv1d`` / ``k_conv1d`` / ``v_conv1d`` into ``conv1d.weight``
  with shape ``[C, K, 1]``.
- Drops ``*.qscale_weight``, ``*.qscale_act``, ``*.image_tokens_fake_quantizer*``,
  vision encoder/projector weights, and (when ``--no-mtp``) MTP weights.
- Optionally quantizes BF16 trunk (and MTP trunk) linear/embedding projections
  to affine 8-bit (``--trunk-bits 8 --group-size 64``) while keeping sensitive
  tensors (norms, wide-residual logits, GDP ``w_decay``/``w_beta``/``A_log``/
  ``dt_bias``/``conv1d``, DSA ``indexer.weights_proj``, MoE ``gate``/
  ``router_biases``) in BF16/FP32.
- Streams tensor-by-tensor directly from memory-mapped safetensors shards so
  peak RAM stays tiny (~1-2 GB even on the 95B model).

Usage::

    python -m omlx.patches.mistral_large5.convert <src_dir> <dst_dir> \\
        --trunk-bits 8 --group-size 64
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import mmap
import re
import shutil
import struct
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import mlx.core as mx
import numpy as np

from .config import blocks_of_sublayers, load_mistral_large5_config
from .model import _map_ml5_sublayer_rest
from .mtp import map_ml5_mtp_weight_name

logger = logging.getLogger(__name__)

_SUBLAYER_RE = re.compile(r"^layers\.(\d+)\.(.+)$")
_EXPERT_WEIGHT_RE = re.compile(
    r"^(model|mtp)\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(w1|w2)\.(weight|weight_scale)$"
)
_PRE_STACKED_EXPERT_RE = re.compile(
    r"^(model|mtp)\.layers\.(\d+)\.mlp\.experts\.(w1|w2)\.(weight|scales|weight_scale)$"
)

_VISION_DROP_PREFIXES = (
    "vision_encoder.",
    "patch_merger.",
    "pre_mm_projector_norm.",
    "vision_language_adapter.",
    "mm_embeddings.vision_encoder.",
    "mm_embeddings.patch_merger.",
    "mm_embeddings.pre_mm_projector_norm.",
    "mm_embeddings.vision_language_adapter.",
)

# Exact trunk / MTP projections quantized when --trunk-bits 8 is selected.
# Sensitive tensors (all norms, wide-residual logits, GDP w_decay/w_beta/A_log/
# dt_bias/conv1d, DSA indexer.weights_proj, MoE gate/router_biases, and routed
# MXFP4 experts) are intentionally excluded and kept in BF16/FP32/MXFP4.
_QUANTIZE_EXACT_NAMES = frozenset(
    {
        "model.embed_tokens.weight",
        "lm_head.weight",
        "mtp.eagle_linear.weight",
    }
)
_QUANTIZE_SUFFIXES = (
    ".self_attn.wq.weight",
    ".self_attn.wk.weight",
    ".self_attn.wv.weight",
    ".self_attn.wo_gate.weight",
    ".self_attn.o_proj.weight",
    ".self_attn.indexer.wq_b.weight",
    ".self_attn.indexer.wk.weight",
    ".mlp.w1.weight",
    ".mlp.w2.weight",
    ".mlp.shared_experts.w1.weight",
    ".mlp.shared_experts.w2.weight",
    ".mlp.routed_expert_down_proj.weight",
    ".mlp.routed_expert_up_proj.weight",
)

# Safetensors dtype code -> (numpy dtype, MLX dtype, itemsize)
_SAFETENSORS_DTYPE_MAP: Dict[str, Tuple[Any, mx.Dtype, int]] = {
    "BF16": (np.uint16, mx.bfloat16, 2),
    "F16": (np.float16, mx.float16, 2),
    "F32": (np.float32, mx.float32, 4),
    "F64": (np.float64, mx.float32, 8),
    "U8": (np.uint8, mx.uint8, 1),
    "I8": (np.int8, mx.int8, 1),
    "U16": (np.uint16, mx.uint16, 2),
    "I16": (np.int16, mx.int16, 2),
    "U32": (np.uint32, mx.uint32, 4),
    "I32": (np.int32, mx.int32, 4),
    "U64": (np.uint64, mx.uint64, 8),
    "I64": (np.int64, mx.int64, 8),
    "BOOL": (np.bool_, mx.bool_, 1),
}


def should_quantize_trunk_tensor(
    mapped_name: str,
    tensor: mx.array,
    *,
    trunk_bits: int,
    group_size: int,
) -> bool:
    """Return True if ``mapped_name`` should be affine-quantized for ``trunk_bits``."""
    if trunk_bits != 8:
        return False
    if tensor.ndim != 2 or tensor.shape[-1] % group_size != 0:
        return False
    if tensor.dtype not in (mx.bfloat16, mx.float16, mx.float32):
        return False
    if mapped_name in _QUANTIZE_EXACT_NAMES:
        return True
    return mapped_name.endswith(_QUANTIZE_SUFFIXES)


def _tensor_nbytes(arr: mx.array) -> int:
    return int(arr.nbytes)


def _discover_source_shards(src: Path) -> Tuple[List[Path], Optional[Dict[str, str]]]:
    """Return ``(shard_paths, weight_map_or_none)`` from ``src``."""
    for index_name in (
        "consolidated.safetensors.index.json",
        "model.safetensors.index.json",
    ):
        idx_path = src / index_name
        if idx_path.is_file():
            data = json.loads(idx_path.read_text(encoding="utf-8"))
            weight_map = data.get("weight_map")
            if isinstance(weight_map, dict) and weight_map:
                shard_names = sorted(set(weight_map.values()))
                shards = [src / s for s in shard_names]
                missing = [s.name for s in shards if not s.is_file()]
                if missing:
                    raise FileNotFoundError(
                        f"Missing safetensors shard(s) referenced by {index_name}: {missing}"
                    )
                return shards, weight_map

    for pattern in ("consolidated-*.safetensors", "model-*.safetensors"):
        shards = sorted(src.glob(pattern))
        if shards:
            return shards, None

    for single in ("consolidated.safetensors", "model.safetensors"):
        p = src / single
        if p.is_file():
            return [p], None

    shards = sorted(src.glob("*.safetensors"))
    if shards:
        return shards, None

    raise FileNotFoundError(f"No safetensors shards found in {src}")


class _ShardMmap:
    """Read-only mmap handle for a single safetensors file."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._fp = open(path, "rb")
        self._mm = mmap.mmap(self._fp.fileno(), 0, access=mmap.ACCESS_READ)
        header_len = struct.unpack("<Q", self._mm[:8])[0]
        self._data_offset = 8 + header_len
        header = json.loads(self._mm[8 : 8 + header_len].decode("utf-8"))
        self.meta: Dict[str, Dict[str, Any]] = {
            k: v for k, v in header.items() if k != "__metadata__"
        }

    def read_raw(self, key: str) -> Tuple[memoryview, str, List[int]]:
        info = self.meta[key]
        start, end = info["data_offsets"]
        view = memoryview(self._mm)[
            self._data_offset + start : self._data_offset + end
        ]
        return view, str(info["dtype"]), [int(d) for d in info["shape"]]

    def read_mlx(self, key: str) -> mx.array:
        view, dtype_str, shape = self.read_raw(key)
        try:
            np_dtype, mx_dtype, _ = _SAFETENSORS_DTYPE_MAP[dtype_str]
        except KeyError as exc:
            raise ValueError(
                f"Unsupported safetensors dtype {dtype_str!r} for {key!r}"
            ) from exc
        arr_np = np.frombuffer(view, dtype=np_dtype).reshape(shape)
        if dtype_str == "BF16":
            return mx.array(np.array(arr_np, copy=True)).view(mx.bfloat16)
        if dtype_str == "F64":
            return mx.array(arr_np.astype(np.float32))
        return mx.array(np.array(arr_np, copy=True), dtype=mx_dtype)

    def close(self) -> None:
        try:
            self._mm.close()
        finally:
            self._fp.close()


class _SafetensorsStore:
    """Lazy multi-shard tensor store using read-only mmaps (low peak RAM)."""

    def __init__(self, src: Path) -> None:
        self.src = src
        shards, weight_map = _discover_source_shards(src)
        self._shards: Dict[str, _ShardMmap] = {}
        self.key_to_shard: Dict[str, str] = {}

        if weight_map is not None:
            for shard_path in shards:
                self._shards[shard_path.name] = _ShardMmap(shard_path)
            for key, shard_name in weight_map.items():
                self.key_to_shard[key] = shard_name
        else:
            for shard_path in shards:
                sm = _ShardMmap(shard_path)
                self._shards[shard_path.name] = sm
                for key in sm.meta:
                    self.key_to_shard[key] = shard_path.name

    def keys(self) -> Iterable[str]:
        return self.key_to_shard.keys()

    def read_raw(self, key: str) -> Tuple[memoryview, str, List[int]]:
        return self._shards[self.key_to_shard[key]].read_raw(key)

    def read_mlx(self, key: str) -> mx.array:
        return self._shards[self.key_to_shard[key]].read_mlx(key)

    def close(self) -> None:
        for sm in self._shards.values():
            sm.close()
        self._shards.clear()

    def __enter__(self) -> "_SafetensorsStore":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


class _ShardWriter:
    """Buffers converted tensors and flushes fixed-size safetensors shards."""

    def __init__(self, dst: Path, max_shard_bytes: int) -> None:
        self.dst = dst
        self.max_shard_bytes = max(int(max_shard_bytes), 1)
        self._buf: Dict[str, mx.array] = {}
        self._buf_bytes = 0
        self._tmp_shards: List[Tuple[Path, List[str]]] = []
        self.total_bytes = 0
        self.total_tensors = 0

    def add(self, name: str, tensor: mx.array) -> None:
        nbytes = _tensor_nbytes(tensor)
        if self._buf and self._buf_bytes + nbytes > self.max_shard_bytes:
            self.flush()
        self._buf[name] = tensor
        self._buf_bytes += nbytes
        self.total_bytes += nbytes
        self.total_tensors += 1

    def flush(self) -> None:
        if not self._buf:
            return
        idx = len(self._tmp_shards) + 1
        tmp_path = self.dst / f"model-tmp-{idx:05d}.safetensors"
        mx.eval(*self._buf.values())
        mx.save_safetensors(str(tmp_path), self._buf, metadata={"format": "mlx"})
        self._tmp_shards.append((tmp_path, list(self._buf.keys())))
        self._buf.clear()
        self._buf_bytes = 0
        mx.clear_cache()
        gc.collect()

    def finalize(self) -> Tuple[List[str], Dict[str, str]]:
        self.flush()
        total_shards = len(self._tmp_shards)
        if total_shards == 0:
            raise RuntimeError("No tensors were written during conversion.")
        shard_names: List[str] = []
        weight_map: Dict[str, str] = {}
        for idx, (tmp_path, keys) in enumerate(self._tmp_shards, start=1):
            final_name = f"model-{idx:05d}-of-{total_shards:05d}.safetensors"
            final_path = self.dst / final_name
            tmp_path.rename(final_path)
            shard_names.append(final_name)
            for key in keys:
                weight_map[key] = final_name
        index_payload = {
            "metadata": {"total_size": self.total_bytes},
            "weight_map": weight_map,
        }
        (self.dst / "model.safetensors.index.json").write_text(
            json.dumps(index_payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return shard_names, weight_map


def _map_raw_key(
    raw_name: str,
    *,
    already_mapped: bool,
    sublayer_blocks: List[int],
    tie_word_embeddings: bool,
    keep_mtp: bool,
    mtp_shortcut_moe: bool,
) -> Optional[str]:
    """Map one source tensor key to canonical MLX layout, or ``None`` to drop it."""
    if raw_name.startswith(_VISION_DROP_PREFIXES):
        return None
    if raw_name.endswith((".qscale_weight", ".qscale_act")):
        return None
    if ".image_tokens_fake_quantizer" in raw_name:
        return None

    if raw_name.startswith(("mtp_", "mtp.")):
        if not keep_mtp:
            return None
        return map_ml5_mtp_weight_name(raw_name, shortcut_moe=mtp_shortcut_moe)

    if already_mapped:
        return raw_name
    if raw_name in ("tok_embeddings.weight", "mm_embeddings.tok_embeddings.weight"):
        return "model.embed_tokens.weight"
    if raw_name == "norm.weight":
        return "model.norm.weight"
    if raw_name == "output.weight":
        return None if tie_word_embeddings else "lm_head.weight"
    if raw_name == "wide_residual_readout.read_logit":
        return "model.wide_residual_readout.read_logit"

    m = _SUBLAYER_RE.match(raw_name)
    if m is not None:
        sub_idx = int(m.group(1))
        if sub_idx >= len(sublayer_blocks):
            raise ValueError(
                f"Sublayer index {sub_idx} in {raw_name!r} exceeds "
                f"hybrid_layer_pattern length {len(sublayer_blocks)}"
            )
        block_idx = sublayer_blocks[sub_idx]
        rest = _map_ml5_sublayer_rest(m.group(2))
        return f"model.layers.{block_idx}.{rest}"

    return raw_name


def _stack_expert_group(
    store: _SafetensorsStore,
    by_eid: Dict[int, str],
    num_experts: int,
    kind: str,
    label: str,
) -> mx.array:
    """Stack per-expert raw safetensors directly into one 3D MLX array."""
    if len(by_eid) != num_experts:
        raise ValueError(
            f"{label}: expected {num_experts} experts, found {len(by_eid)}"
        )

    first_view, dtype_str, shape = store.read_raw(by_eid[0])
    first_view.release()

    if dtype_str == "U8":
        buf = np.empty((num_experts, *shape), dtype=np.uint8)
        for eid in range(num_experts):
            v, dt, sh = store.read_raw(by_eid[eid])
            try:
                if dt != "U8" or sh != shape:
                    raise ValueError(
                        f"{label} expert {eid}: dtype/shape mismatch ({dt} {sh} vs U8 {shape})"
                    )
                buf[eid] = np.frombuffer(v, dtype=np.uint8).reshape(shape)
            finally:
                v.release()
        arr = mx.array(buf)
        if kind == "weight":
            # OCP MXFP4 uint8 [E, N, K//2] -> MLX mxfp4 uint32 [E, N, K//8]
            return mx.contiguous(arr).view(mx.uint32)
        return mx.contiguous(arr)

    tensors = [store.read_mlx(by_eid[e]) for e in range(num_experts)]
    return mx.contiguous(mx.stack(tensors, axis=0))


def _emit_tensor(
    writer: _ShardWriter,
    mapped_name: str,
    tensor: mx.array,
    *,
    trunk_bits: int,
    group_size: int,
    stats: Dict[str, int],
) -> None:
    """Emit one tensor, optionally affine-quantizing eligible trunk projections."""
    if should_quantize_trunk_tensor(
        mapped_name, tensor, trunk_bits=trunk_bits, group_size=group_size
    ):
        stem = mapped_name[: -len(".weight")]
        w_q, scales, biases = mx.quantize(
            tensor, group_size=group_size, bits=trunk_bits, mode="affine"
        )
        writer.add(f"{stem}.weight", w_q)
        writer.add(f"{stem}.scales", scales)
        writer.add(f"{stem}.biases", biases)
        stats["quantized_linears"] += 1
        return

    writer.add(mapped_name, tensor)
    stats["unquantized_tensors"] += 1


def _copy_tokenizer_files(src: Path, dst: Path) -> List[str]:
    copied: List[str] = []
    for fname in (
        "tekken.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
        "generation_config.json",
    ):
        src_file = src / fname
        if src_file.is_file():
            shutil.copy2(src_file, dst / fname, follow_symlinks=True)
            copied.append(fname)
    return copied


def convert_checkpoint(
    src_dir: str | Path,
    dst_dir: str | Path,
    *,
    trunk_bits: int = 8,
    group_size: int = 64,
    keep_mtp: bool = True,
    max_shard_size_gb: float = 5.0,
) -> Dict[str, Any]:
    """Convert a Mistral 5 / NemoChonk checkpoint into MLX sharded format.

    Returns a summary dictionary with output paths, tensor counts, byte size,
    MTP status, and elapsed seconds.
    """
    if trunk_bits not in (8, 16):
        raise ValueError(f"Unsupported trunk_bits={trunk_bits}; expected 8 or 16")
    if group_size not in (32, 64, 128):
        raise ValueError(f"Unsupported group_size={group_size}; expected 32, 64, or 128")

    t0 = time.perf_counter()
    src = Path(src_dir)
    dst = Path(dst_dir)
    if not src.is_dir():
        raise FileNotFoundError(f"Source directory not found: {src}")
    dst.mkdir(parents=True, exist_ok=True)

    config = load_mistral_large5_config(src)
    # Strip any prior quantization metadata before emitting our new recipe.
    config.pop("quantization", None)
    config.pop("quantization_config", None)

    pattern = str(config["hybrid_layer_pattern"])
    sublayer_blocks = blocks_of_sublayers(pattern)
    num_blocks = int(config["num_hidden_layers"])
    num_experts = int(config["n_routed_experts"])
    tie_word_embeddings = bool(config.get("tie_word_embeddings", False))
    mtp_layers_cfg = int(config.get("mtp_num_hidden_layers", 0) or 0)
    mtp_shortcut_moe = bool(config.get("mtp_shortcut_moe", True))

    with _SafetensorsStore(src) as store:
        all_raw_keys = list(store.keys())
        already_mapped = any(
            k.startswith("model.layers.") for k in all_raw_keys
        ) and not any(k.startswith("layers.") for k in all_raw_keys)

        # Partition keys into logical groups so we convert and flush one block at a time.
        top_keys: Dict[str, str] = {}
        block_keys: Dict[int, Dict[str, str]] = defaultdict(dict)
        block_experts: Dict[Tuple[int, str, str], Dict[int, str]] = defaultdict(dict)
        mtp_top_keys: Dict[str, str] = {}
        mtp_layer_keys: Dict[int, Dict[str, str]] = defaultdict(dict)
        mtp_experts: Dict[Tuple[int, str, str], Dict[int, str]] = defaultdict(dict)

        effective_keep_mtp = bool(keep_mtp and mtp_layers_cfg > 0)

        for raw_name in all_raw_keys:
            mapped = _map_raw_key(
                raw_name,
                already_mapped=already_mapped,
                sublayer_blocks=sublayer_blocks,
                tie_word_embeddings=tie_word_embeddings,
                keep_mtp=effective_keep_mtp,
                mtp_shortcut_moe=mtp_shortcut_moe,
            )
            if mapped is None:
                continue

            exp_m = _EXPERT_WEIGHT_RE.match(mapped)
            if exp_m is not None:
                scope, layer_s, exp_s, proj, kind = exp_m.groups()
                layer_idx = int(layer_s)
                exp_id = int(exp_s)
                if scope == "model":
                    block_experts[(layer_idx, proj, kind)][exp_id] = raw_name
                else:
                    mtp_experts[(layer_idx, proj, kind)][exp_id] = raw_name
                continue

            if mapped.startswith("model.layers."):
                parts = mapped.split(".", 3)
                block_idx = int(parts[2])
                block_keys[block_idx][mapped] = raw_name
            elif mapped.startswith("mtp.layers."):
                parts = mapped.split(".", 3)
                layer_idx = int(parts[2])
                mtp_layer_keys[layer_idx][mapped] = raw_name
            elif mapped.startswith("mtp."):
                mtp_top_keys[mapped] = raw_name
            else:
                top_keys[mapped] = raw_name

        # Guard against partial MTP stubs (e.g., tiny synthetic test checkpoints
        # that declare mtp.n_layers=1 in params.json but omit mtp_layers.0 attention/MLP).
        mtp_present = False
        if effective_keep_mtp:
            has_all_mtp_layers = all(
                f"mtp.layers.{l}.self_attn.wq.weight" in mtp_layer_keys.get(l, {})
                for l in range(mtp_layers_cfg)
            )
            if has_all_mtp_layers:
                mtp_present = True
            else:
                logger.warning(
                    "Source checkpoint %s declares mtp_num_hidden_layers=%d but lacks "
                    "complete MTP layer weights; omitting incomplete MTP stub tensors "
                    "and setting mtp_num_hidden_layers=0 in output config.json.",
                    src,
                    mtp_layers_cfg,
                )
                mtp_top_keys.clear()
                mtp_layer_keys.clear()
                mtp_experts.clear()

        writer = _ShardWriter(dst, int(max_shard_size_gb * (1024**3)))
        stats = {
            "quantized_linears": 0,
            "unquantized_tensors": 0,
            "mxfp4_expert_tensors": 0,
        }

        # 1. Top-level weights (embed_tokens, norm, wide_residual_readout, lm_head)
        for mapped_name in sorted(top_keys):
            arr = store.read_mlx(top_keys[mapped_name])
            _emit_tensor(
                writer,
                mapped_name,
                arr,
                trunk_bits=trunk_bits,
                group_size=group_size,
                stats=stats,
            )

        # 2. Decoder blocks 0..num_blocks-1 (one block at a time for low peak RAM)
        for b in range(num_blocks):
            bmap = block_keys.get(b, {})
            prefix = f"model.layers.{b}.self_attn"
            qk = f"{prefix}.q_conv1d.weight"
            kk = f"{prefix}.k_conv1d.weight"
            vk = f"{prefix}.v_conv1d.weight"
            ck = f"{prefix}.conv1d.weight"

            if qk in bmap and kk in bmap and vk in bmap:
                w_conv = mx.concatenate(
                    [
                        store.read_mlx(bmap[qk]),
                        store.read_mlx(bmap[kk]),
                        store.read_mlx(bmap[vk]),
                    ],
                    axis=0,
                )
                if w_conv.ndim == 2:
                    w_conv = w_conv[..., None]
                _emit_tensor(
                    writer,
                    ck,
                    mx.contiguous(w_conv),
                    trunk_bits=trunk_bits,
                    group_size=group_size,
                    stats=stats,
                )
                skip_conv = {qk, kk, vk}
            else:
                skip_conv = set()

            for mapped_name in sorted(bmap):
                if mapped_name in skip_conv:
                    continue
                arr = store.read_mlx(bmap[mapped_name])
                if mapped_name == ck and arr.ndim == 2:
                    arr = arr[..., None]
                pre_exp = _PRE_STACKED_EXPERT_RE.match(mapped_name)
                if pre_exp is not None:
                    scope, layer_s, proj, kind = pre_exp.groups()
                    out_prefix = f"{scope}.layers.{layer_s}.mlp.experts.{proj}"
                    if kind == "weight":
                        if arr.dtype == mx.uint8:
                            arr = mx.contiguous(arr).view(mx.uint32)
                        writer.add(f"{out_prefix}.weight", arr)
                        stats["mxfp4_expert_tensors"] += 1
                    else:
                        writer.add(f"{out_prefix}.scales", mx.contiguous(arr))
                        stats["mxfp4_expert_tensors"] += 1
                    continue
                _emit_tensor(
                    writer,
                    mapped_name,
                    arr,
                    trunk_bits=trunk_bits,
                    group_size=group_size,
                    stats=stats,
                )

            # Stack per-expert MXFP4 weights/scales for this block
            for proj in ("w1", "w2"):
                for kind in ("weight", "weight_scale"):
                    by_eid = block_experts.get((b, proj, kind))
                    if not by_eid:
                        continue
                    target_key = (
                        f"model.layers.{b}.mlp.experts.{proj}."
                        f"{'weight' if kind == 'weight' else 'scales'}"
                    )
                    stacked = _stack_expert_group(
                        store,
                        by_eid,
                        num_experts=num_experts,
                        kind=kind,
                        label=f"model.layers.{b}.mlp.experts.{proj}.{kind}",
                    )
                    writer.add(target_key, stacked)
                    stats["mxfp4_expert_tensors"] += 1

        # 3. Optional MTP layers
        if mtp_present:
            for mapped_name in sorted(mtp_top_keys):
                arr = store.read_mlx(mtp_top_keys[mapped_name])
                _emit_tensor(
                    writer,
                    mapped_name,
                    arr,
                    trunk_bits=trunk_bits,
                    group_size=group_size,
                    stats=stats,
                )
            for l_idx in range(mtp_layers_cfg):
                lmap = mtp_layer_keys.get(l_idx, {})
                for mapped_name in sorted(lmap):
                    arr = store.read_mlx(lmap[mapped_name])
                    pre_exp = _PRE_STACKED_EXPERT_RE.match(mapped_name)
                    if pre_exp is not None:
                        scope, layer_s, proj, kind = pre_exp.groups()
                        out_prefix = f"{scope}.layers.{layer_s}.mlp.experts.{proj}"
                        if kind == "weight":
                            if arr.dtype == mx.uint8:
                                arr = mx.contiguous(arr).view(mx.uint32)
                            writer.add(f"{out_prefix}.weight", arr)
                            stats["mxfp4_expert_tensors"] += 1
                        else:
                            writer.add(f"{out_prefix}.scales", mx.contiguous(arr))
                            stats["mxfp4_expert_tensors"] += 1
                        continue
                    _emit_tensor(
                        writer,
                        mapped_name,
                        arr,
                        trunk_bits=trunk_bits,
                        group_size=group_size,
                        stats=stats,
                    )
                for proj in ("w1", "w2"):
                    for kind in ("weight", "weight_scale"):
                        by_eid = mtp_experts.get((l_idx, proj, kind))
                        if not by_eid:
                            continue
                        target_key = (
                            f"mtp.layers.{l_idx}.mlp.experts.{proj}."
                            f"{'weight' if kind == 'weight' else 'scales'}"
                        )
                        stacked = _stack_expert_group(
                            store,
                            by_eid,
                            num_experts=num_experts,
                            kind=kind,
                            label=f"mtp.layers.{l_idx}.mlp.experts.{proj}.{kind}",
                        )
                        writer.add(target_key, stacked)
                        stats["mxfp4_expert_tensors"] += 1

        shard_names, weight_map = writer.finalize()

    # 4. Write normalized config.json and copy tokenizer files
    if not mtp_present:
        config["mtp_num_hidden_layers"] = 0
    if trunk_bits == 8:
        quant_spec = {
            "group_size": int(group_size),
            "bits": 8,
            "mode": "affine",
        }
        config["quantization"] = quant_spec
        config["quantization_config"] = dict(quant_spec)

    (dst / "config.json").write_text(
        json.dumps(config, indent=2) + "\n",
        encoding="utf-8",
    )
    copied_files = _copy_tokenizer_files(src, dst)

    elapsed = time.perf_counter() - t0
    summary = {
        "src": str(src),
        "dst": str(dst),
        "trunk_bits": trunk_bits,
        "group_size": group_size,
        "mtp_included": mtp_present,
        "num_shards": len(shard_names),
        "total_tensors": len(weight_map),
        "total_bytes": writer.total_bytes,
        "copied_files": copied_files,
        "elapsed_s": round(elapsed, 3),
        **stats,
    }
    return summary


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Single-pass streaming converter for Mistral 5 / NemoChonk checkpoints "
            "(lossless MXFP4 experts + optional affine 8-bit trunk)."
        )
    )
    parser.add_argument("src_dir", type=Path, help="Source Mistral-native checkpoint directory")
    parser.add_argument("dst_dir", type=Path, help="Destination MLX checkpoint directory")
    parser.add_argument(
        "--trunk-bits",
        type=int,
        choices=(8, 16),
        default=8,
        help="Precision for trunk linear/embedding weights (8=affine 8-bit, 16=BF16). Default: 8",
    )
    parser.add_argument(
        "--group-size",
        type=int,
        choices=(32, 64, 128),
        default=64,
        help="Affine quantization group size when --trunk-bits 8. Default: 64",
    )
    mtp_group = parser.add_mutually_exclusive_group()
    mtp_group.add_argument(
        "--keep-mtp",
        dest="keep_mtp",
        action="store_true",
        default=True,
        help="Preserve and convert MTP speculative draft head weights (default).",
    )
    mtp_group.add_argument(
        "--no-mtp",
        dest="keep_mtp",
        action="store_false",
        help="Drop MTP weights and set mtp_num_hidden_layers=0.",
    )
    parser.add_argument(
        "--max-shard-size-gb",
        type=float,
        default=5.0,
        help="Maximum output safetensors shard size in GiB. Default: 5.0",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = _build_arg_parser().parse_args(argv)
    summary = convert_checkpoint(
        args.src_dir,
        args.dst_dir,
        trunk_bits=args.trunk_bits,
        group_size=args.group_size,
        keep_mtp=args.keep_mtp,
        max_shard_size_gb=args.max_shard_size_gb,
    )
    gb = summary["total_bytes"] / (1024**3)
    print(
        f"Converted {summary['src']} -> {summary['dst']} "
        f"(trunk_bits={summary['trunk_bits']}, group_size={summary['group_size']}, "
        f"mtp={summary['mtp_included']}): "
        f"{summary['total_tensors']} tensors, {summary['num_shards']} shard(s), "
        f"{gb:.2f} GiB in {summary['elapsed_s']:.2f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
