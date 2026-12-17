# SPDX-License-Identifier: Apache-2.0
"""Mistral 5 / NemoChonk (`mistral_large5`) architecture patch for oMLX."""

from __future__ import annotations

import logging
import sys
import types

from .cache import BatchDSAKVCache, DSAKVCache
from .config import (
    MISTRAL_LARGE5_ARCHITECTURES,
    MISTRAL_LARGE5_MODEL_TYPES,
    ModelArgs,
    blocks_of_sublayers,
    has_mistral_large5_vision,
    is_mistral_large5_dir,
    load_mistral_large5_config,
    normalize_params_dict,
    parse_hybrid_layer_pattern,
)

logger = logging.getLogger(__name__)

_APPLIED = False


def apply_mistral_large5_patch() -> bool:
    """Register `mistral_large5` (and aliases `nemochonk`, `nemochonk_text`) in `mlx_lm` & `mlx_vlm`."""
    global _APPLIED
    if _APPLIED:
        return False

    import mlx_lm.models
    import mlx_lm.models.cache as mlx_cache

    from . import model as ml5_model

    for alias in ("mistral_large5", "nemochonk", "nemochonk_text"):
        sys.modules[f"mlx_lm.models.{alias}"] = ml5_model
        setattr(mlx_lm.models, alias, ml5_model)

    # Register custom DSA cache classes on mlx_lm.models.cache for prompt cache round-trips.
    setattr(mlx_cache, "DSAKVCache", DSAKVCache)
    setattr(mlx_cache, "BatchDSAKVCache", BatchDSAKVCache)

    # Register tool parser if tokenizer module provides one.
    try:
        import mlx_lm.tool_parsers

        from . import tokenizer as ml5_tokenizer

        if hasattr(ml5_tokenizer, "parse_tool_call"):
            for alias in ("mistral_large5", "nemochonk"):
                sys.modules[f"mlx_lm.tool_parsers.{alias}"] = ml5_tokenizer
                setattr(mlx_lm.tool_parsers, alias, ml5_tokenizer)
    except ImportError:
        pass

    # Register VLM module & multimodal message format in mlx_vlm when available.
    try:
        from mlx_vlm import prompt_utils

        from . import vision as ml5_vision

        vlm_mod = types.ModuleType("mlx_vlm.models.mistral_large5")
        vlm_mod.Model = ml5_vision.MistralLarge5VLMModel
        vlm_mod.ModelConfig = ml5_vision.MistralLarge5VLMConfig
        vlm_mod.ModelArgs = ModelArgs
        vlm_mod.VisionConfig = ml5_vision.VisionConfig
        for alias in ("mistral_large5", "nemochonk", "nemochonk_text"):
            sys.modules[f"mlx_vlm.models.{alias}"] = vlm_mod
            prompt_utils.MODEL_CONFIG.setdefault(
                alias, prompt_utils.MessageFormat.LIST_WITH_IMAGE_FIRST
            )
    except ImportError:
        pass

    _APPLIED = True
    logger.info("Registered mistral_large5 (NemoChonk) model patch in mlx_lm & mlx_vlm")
    return True


def is_applied() -> bool:
    return _APPLIED


__all__ = [
    "BatchDSAKVCache",
    "DSAKVCache",
    "MISTRAL_LARGE5_ARCHITECTURES",
    "MISTRAL_LARGE5_MODEL_TYPES",
    "ModelArgs",
    "apply_mistral_large5_patch",
    "blocks_of_sublayers",
    "has_mistral_large5_vision",
    "is_applied",
    "is_mistral_large5_dir",
    "load_mistral_large5_config",
    "normalize_params_dict",
    "parse_hybrid_layer_pattern",
]
