# SPDX-License-Identifier: Apache-2.0
"""Multimodal Pixtral processor and low-peak-RAM VLM loader for Mistral 5 / NemoChonk."""

from __future__ import annotations

import fcntl
import json
import logging
from pathlib import Path
from typing import Any, Dict, List

import mlx.core as mx
import mlx.nn as nn

from .config import ModelArgs, load_mistral_large5_config
from .tokenizer import (
    MISTRAL_V15_CHAT_TEMPLATE,
    THINK_END_TOKEN,
    THINK_START_TOKEN,
    TekkenStreamingDetokenizer,
    configure_mistral_large5_tokenizer,
    load_mistral_large5_tokenizer,
    parse_tool_call,
    register_mistral_large5_tool_parser,
    tool_call_end,
    tool_call_start,
)

logger = logging.getLogger(__name__)

_SHARD_DROP_SUFFIXES = (".qscale_weight", ".qscale_act")


def _read_vision_processor_params(model_path: Path) -> Dict[str, Any]:
    """Extract Pixtral image/patch parameters from params.json, config.json, or tekken.json."""
    vision_cfg: Dict[str, Any] = {}
    for fname, subkey in (
        ("params.json", "vision_encoder"),
        ("config.json", "vision_config"),
    ):
        fpath = model_path / fname
        if fpath.is_file():
            try:
                raw = json.loads(fpath.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                continue
            if isinstance(raw, dict):
                sub = raw.get(subkey)
                if isinstance(sub, dict):
                    vision_cfg = sub
                    break

    tekken_img: Dict[str, Any] = {}
    tekken_path = model_path / "tekken.json"
    if tekken_path.is_file():
        try:
            tdata = json.loads(tekken_path.read_text(encoding="utf-8"))
            if isinstance(tdata, dict) and isinstance(tdata.get("image"), dict):
                tekken_img = tdata["image"]
        except Exception:  # noqa: BLE001
            pass

    proc_cfg: Dict[str, Any] = {}
    proc_cfg_path = model_path / "processor_config.json"
    if proc_cfg_path.is_file():
        try:
            pdata = json.loads(proc_cfg_path.read_text(encoding="utf-8"))
            if isinstance(pdata, dict):
                proc_cfg = pdata
        except Exception:  # noqa: BLE001
            pass

    patch_size = int(
        proc_cfg.get("patch_size")
        or vision_cfg.get("patch_size")
        or tekken_img.get("image_patch_size")
        or 14
    )
    spatial_merge_size = int(
        proc_cfg.get("spatial_merge_size")
        or vision_cfg.get("spatial_merge_size")
        or tekken_img.get("spatial_merge_size")
        or 2
    )
    max_image_size = int(
        vision_cfg.get("max_image_size")
        or vision_cfg.get("image_size")
        or tekken_img.get("max_image_size")
        or 1540
    )
    return {
        "patch_size": patch_size,
        "spatial_merge_size": spatial_merge_size,
        "max_image_size": max_image_size,
        "image_token": str(proc_cfg.get("image_token", "[IMG]")),
        "image_break_token": str(proc_cfg.get("image_break_token", "[IMG_BREAK]")),
        "image_end_token": str(proc_cfg.get("image_end_token", "[IMG_END]")),
    }


def load_mistral_large5_processor(
    model_path: str | Path,
    *,
    trust_remote_code: bool = False,
) -> Any:
    """Build a ``Mistral3Processor`` backed by our Tekken v15 tokenizer & PixtralImageProcessor.

    Works directly on raw Mistral checkpoints (``params.json`` + ``tekken.json``)
    as well as HF-converted directories without requiring ``processor_config.json``
    or ``preprocessor_config.json``.
    """
    del trust_remote_code
    from mlx_vlm.models.mistral3.processing_mistral3 import Mistral3Processor
    from mlx_vlm.models.pixtral.image_processing_pixtral import PixtralImageProcessor

    path = Path(model_path)
    register_mistral_large5_tool_parser()

    tokenizer = load_mistral_large5_tokenizer(path)
    configure_mistral_large5_tokenizer(tokenizer, path)
    # Attach explicit protocol attributes directly on the HF tokenizer so
    # VLMBatchedEngine's deep-copied self._tokenizer carries them across threads.
    tokenizer.chat_template = MISTRAL_V15_CHAT_TEMPLATE
    tokenizer.has_thinking = True
    tokenizer.think_start = THINK_START_TOKEN
    tokenizer.think_end = THINK_END_TOKEN
    tokenizer.has_tool_calling = True
    tokenizer.tool_call_start = tool_call_start
    tokenizer.tool_call_end = tool_call_end
    tokenizer.tool_parser = parse_tool_call

    vparams = _read_vision_processor_params(path)
    preproc_path = path / "preprocessor_config.json"
    if preproc_path.is_file():
        image_processor = PixtralImageProcessor.from_pretrained(str(path))
    else:
        image_processor = PixtralImageProcessor(
            size={"longest_edge": vparams["max_image_size"]},
            patch_size={
                "height": vparams["patch_size"],
                "width": vparams["patch_size"],
            },
        )

    processor = Mistral3Processor(
        image_processor=image_processor,
        tokenizer=tokenizer,
        patch_size=vparams["patch_size"],
        spatial_merge_size=vparams["spatial_merge_size"],
        image_token=vparams["image_token"],
        image_break_token=vparams["image_break_token"],
        image_end_token=vparams["image_end_token"],
        chat_template=MISTRAL_V15_CHAT_TEMPLATE,
    )
    processor.detokenizer = TekkenStreamingDetokenizer(tokenizer, path)
    return processor


def _resolve_vlm_weight_files(model_path: Path) -> List[Path]:
    """Return safetensors shard paths for either MLX or Mistral-native checkpoints."""
    for pattern in ("model-*.safetensors", "consolidated-*.safetensors"):
        shards = sorted(model_path.glob(pattern))
        if shards:
            return shards
    for single in ("model.safetensors", "consolidated.safetensors"):
        p = model_path / single
        if p.is_file():
            return [p]
    shards = sorted(model_path.glob("*.safetensors"))
    if shards:
        return shards
    raise FileNotFoundError(f"No safetensors shards found in {model_path}")


def _load_shard_nocache(path: Path) -> Dict[str, mx.array]:
    """Load one safetensors shard bypassing the unified macOS file cache."""
    with path.open("rb") as reader:
        nocache = getattr(fcntl, "F_NOCACHE", None)
        if nocache is not None:
            try:
                fcntl.fcntl(reader.fileno(), nocache, 1)
            except OSError:
                pass
        values = mx.load(reader)
        mx.eval(values)
    return values


def _apply_optional_quantization(
    model: nn.Module,
    weights: Dict[str, mx.array],
    config: Dict[str, Any],
) -> None:
    """Apply MLX quantization from ``config['quantization']`` if present."""
    quantization = config.get("quantization")
    if not isinstance(quantization, dict) or "bits" not in quantization:
        return

    import mlx_lm.utils as mlx_utils

    def class_predicate(p: str, m: nn.Module) -> Any:
        if p in quantization:
            return quantization[p]
        if not hasattr(m, "to_quantized"):
            return False
        if f"{p}.scales" not in weights:
            return False
        return mlx_utils.infer_quant_config(p, m, weights)

    nn.quantize(
        model,
        group_size=int(quantization.get("group_size", 64)),
        bits=int(quantization["bits"]),
        mode=str(quantization.get("mode", "affine")),
        class_predicate=class_predicate,
    )


def load_vlm(
    model_path: str | Path,
    *,
    lazy: bool = False,
    trust_remote_code: bool = False,
) -> tuple[Any, Any]:
    """Load a Mistral 5 / NemoChonk VLM checkpoint (raw or MLX-converted) + processor.

    Streams shards with ``F_NOCACHE`` (when not lazy), drops unused qscale/fake-quant
    tensors (and MTP tensors when MTP is inactive) per shard to minimize peak RAM,
    and attaches the full ``MistralLarge5VLMModel`` (Pixtral vision tower + fused
    M5 Max language model + optional Lightning MTP head).
    """
    from . import apply_mistral_large5_patch
    from .vision import MistralLarge5VLMModel

    apply_mistral_large5_patch()

    path = Path(model_path)
    cfg = load_mistral_large5_config(path)
    args = ModelArgs.from_dict(cfg)
    vlm_model = MistralLarge5VLMModel(args)

    keep_mtp = hasattr(vlm_model.language_model, "mtp")
    shards = _resolve_vlm_weight_files(path)

    weights: Dict[str, mx.array] = {}
    for shard in shards:
        shard_tensors = mx.load(str(shard)) if lazy else _load_shard_nocache(shard)
        for key, value in shard_tensors.items():
            if key.endswith(_SHARD_DROP_SUFFIXES):
                continue
            if ".image_tokens_fake_quantizer" in key:
                continue
            if not keep_mtp and key.startswith(
                ("mtp_", "mtp.", "language_model.mtp.")
            ):
                continue
            weights[key] = value

    weights = vlm_model.sanitize(weights)
    _apply_optional_quantization(vlm_model, weights, cfg)
    vlm_model.eval()
    vlm_model.load_weights(list(weights.items()), strict=True)
    if not lazy:
        mx.eval(vlm_model.parameters())

    processor = load_mistral_large5_processor(
        path, trust_remote_code=trust_remote_code
    )
    return vlm_model, processor


__all__ = [
    "load_mistral_large5_processor",
    "load_vlm",
]
