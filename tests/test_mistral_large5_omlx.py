# SPDX-License-Identifier: Apache-2.0
"""Integration tests for Mistral 5 / NemoChonk (`mistral_large5`) oMLX plumbing."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import pytest
from mlx_lm.models.cache import ArraysCache

from omlx.api.thinking import ThinkingParser, extract_thinking, normalize_think_tags
from omlx.api.tool_calling import parse_tool_calls
from omlx.cache.hybrid_cache import ModelCacheConfig
from omlx.cache.type_handlers import CacheType
from omlx.cache.type_registry import CacheTypeRegistry
from omlx.model_discovery import (
    _is_model_dir,
    _missing_weight_shards,
    _read_model_context_length,
    detect_model_type,
    detect_reasoning_effort,
    detect_thinking_default,
    discover_models,
)
from omlx.patches.mistral_large5 import (
    BatchDSAKVCache,
    DSAKVCache,
    is_mistral_large5_dir,
    load_mistral_large5_config,
)
from omlx.patches.mistral_large5.tokenizer import (
    MISTRAL_V15_CHAT_TEMPLATE,
    TekkenStreamingDetokenizer,
    configure_mistral_large5_tokenizer,
    get_mistral_large5_tokenizer_kwargs,
    load_mistral_large5_tokenizer,
    parse_tool_call,
    tool_call_end,
    tool_call_start,
)
from omlx.reasoning_effort import apply_chat_template_with_reasoning_effort_fallback
from omlx.scheduler import _KNOWN_SLICEABLE_CACHE_TYPES
from omlx.utils.model_loading import (
    _config_model_type,
    _patch_mlx_lm_load_config,
    _resolve_consolidated_weight_files,
)
from omlx.utils.tokenizer import get_tokenizer_config

REAL_NEMOCHONK_DIR = Path(
    os.environ.get(
        "OMLX_NEMOCHONK_DIR",
        str(Path.home() / ".omlx/models/mistralai/NemoChonk-Nano-95B-A7B-Preview"),
    )
)


def _sample_params_json() -> dict:
    return {
        "dim": 256,
        "n_layers": 10,
        "head_dim": 64,
        "hidden_dim": 512,
        "n_heads": 4,
        "n_kv_heads": 1,
        "norm_eps": 1e-5,
        "vocab_size": 262144,
        "tied_embeddings": False,
        "max_position_embeddings": 1048576,
        "nope": "nope",
        "hybrid_layer_pattern": "M-M*EMEM-",
        "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": 16.0,
        "unemb_logits_in_fp32": True,
        "gdp": {
            "n_qk_heads": 4,
            "n_v_heads": 4,
            "qk_head_dim": 64,
            "v_head_dim": 32,
            "conv_kernel_size": 4,
            "output_gate": "mamba2",
            "decay": {"activation": "softplus", "lower_bound": None},
            "num_householder": 3,
        },
        "dsa": {
            "topk": 64,
            "n_heads": 2,
            "head_dim": 32,
            "rope_head_dim": 0,
            "match_nope": True,
            "norm_eps": 1e-6,
            "sharing": "off,off,off,full,off,off,off,off,off",
        },
        "moe": {
            "num_experts": 16,
            "num_experts_per_tok": 2,
            "routed_scale": 3.16,
            "expert_hidden_dim": 256,
            "num_shared_experts": 1,
            "expert_latent_dim": 128,
            "expert_latent_rms_norm": True,
            "shortcut_moe_pos1": True,
            "experts_fake_quant": "mxfp4",
            "renorm_strategy": "NORMALIZED_SIGMOID",
            "use_load_balancing_bias": True,
            "router_bias_space": "score",
        },
        "residual": {
            "wide_residual": {
                "num_residuals": 3,
                "wide_embedding": False,
                "retention": {"init": 0.999, "max_forget": 0.1},
            }
        },
        "quantization": {
            "qscheme_act": "BLOCK",
            "qformat_weight": "fp8_e4m3",
            "qscheme_weight": "BLOCK",
            "block_size_out": 1,
            "block_size_in": 32,
        },
        "converted": {"PackMxfp4RoutedExperts": True},
    }


def _make_native_checkpoint(tmp_path: Path, *, write_shards: tuple[int, ...] = (1, 2)) -> Path:
    model_dir = tmp_path / "NemoChonk-Synthetic"
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "params.json").write_text(
        json.dumps(_sample_params_json()), encoding="utf-8"
    )
    index = {
        "metadata": {},
        "weight_map": {
            "tok_embeddings.weight": "consolidated-00001-of-00002.safetensors",
            "output.weight": "consolidated-00002-of-00002.safetensors",
        },
    }
    (model_dir / "consolidated.safetensors.index.json").write_text(
        json.dumps(index), encoding="utf-8"
    )
    for idx in write_shards:
        shard = model_dir / f"consolidated-{idx:05d}-of-00002.safetensors"
        mx.save_safetensors(str(shard), {f"dummy_{idx}": mx.zeros((2, 2), dtype=mx.bfloat16)})
    return model_dir


def test_discovery_native_params_and_consolidated_shards(tmp_path: Path) -> None:
    model_dir = _make_native_checkpoint(tmp_path, write_shards=(1, 2))
    assert not (model_dir / "config.json").exists()
    assert is_mistral_large5_dir(model_dir)
    assert _is_model_dir(model_dir)
    assert _missing_weight_shards(model_dir) is None
    assert detect_model_type(model_dir) == "llm"
    assert _read_model_context_length(model_dir) == 1048576
    assert detect_thinking_default(model_dir) is True
    assert detect_reasoning_effort(model_dir) == ["low", "high", "max"]

    models = discover_models(tmp_path)
    assert "NemoChonk-Synthetic" in models
    discovered = models["NemoChonk-Synthetic"]
    assert discovered.model_type == "llm"
    assert discovered.engine_type == "batched"
    assert discovered.config_model_type == "mistral_large5"
    assert discovered.model_context_length == 1048576
    assert discovered.thinking_default is True
    assert discovered.reasoning_efforts == ["low", "high", "max"]


def test_discovery_skips_incomplete_consolidated_download(tmp_path: Path) -> None:
    # Missing shard 2 -> must be flagged incomplete and excluded from discovery
    partial_dir = _make_native_checkpoint(tmp_path, write_shards=(1,))
    missing = _missing_weight_shards(partial_dir)
    assert missing is not None
    count, examples, manifest = missing
    assert count == 1
    assert examples == ["consolidated-00002-of-00002.safetensors"]
    assert manifest == "consolidated.safetensors.index.json"

    models = discover_models(tmp_path)
    assert "NemoChonk-Synthetic" not in models

    # Zero shards present (like an actively starting download) -> also flagged incomplete
    empty_dir = _make_native_checkpoint(tmp_path / "empty", write_shards=())
    missing_empty = _missing_weight_shards(empty_dir)
    assert missing_empty is not None
    assert missing_empty[0] == 2


def test_discovery_hf_nemochonk_with_vision_routes_to_llm(tmp_path: Path) -> None:
    hf_dir = tmp_path / "NemoChonk-HF"
    hf_dir.mkdir()
    (hf_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "nemochonk",
                "architectures": ["NemoChonkForConditionalGeneration"],
                "vision_config": {"hidden_size": 2048},
                "text_config": {"model_type": "nemochonk_text", "max_position_embeddings": 1048576},
            }
        ),
        encoding="utf-8",
    )
    assert detect_model_type(hf_dir) == "llm"


def test_model_loading_params_config_and_consolidated_shards(tmp_path: Path) -> None:
    model_dir = _make_native_checkpoint(tmp_path, write_shards=(1, 2))
    assert _config_model_type(model_dir) == "mistral_large5"

    _patch_mlx_lm_load_config()
    import mlx_lm.utils as lm_utils

    cfg = lm_utils.load_config(model_dir)
    assert cfg["model_type"] == "mistral_large5"
    assert cfg["hidden_size"] == 256
    assert cfg["max_position_embeddings"] == 1048576
    # Must NOT copy Mistral's FP8 metadata into top-level MLX `quantization`
    assert "quantization" not in cfg
    # Must not create config.json on disk
    assert not (model_dir / "config.json").exists()

    shards = _resolve_consolidated_weight_files(model_dir)
    assert [s.name for s in shards] == [
        "consolidated-00001-of-00002.safetensors",
        "consolidated-00002-of-00002.safetensors",
    ]


def test_engine_pool_accepts_params_only_mistral_large5_dir(tmp_path: Path) -> None:
    from omlx.engine_pool import EnginePool
    from omlx.exceptions import ModelNotFoundError

    model_dir = _make_native_checkpoint(tmp_path, write_shards=(1, 2))
    assert not (model_dir / "config.json").exists()

    pool = EnginePool()
    pool.discover_models([tmp_path])
    assert "NemoChonk-Synthetic" in pool._entries
    entry = pool._entries["NemoChonk-Synthetic"]

    # Must NOT drop or raise when config.json is absent but params.json is valid
    pool._raise_if_model_path_missing_locked("NemoChonk-Synthetic", entry)
    assert "NemoChonk-Synthetic" in pool._entries

    # Removing params.json must trigger ModelNotFoundError and evict stale entry
    (model_dir / "params.json").unlink()
    with pytest.raises(ModelNotFoundError):
        pool._raise_if_model_path_missing_locked("NemoChonk-Synthetic", entry)
    assert "NemoChonk-Synthetic" not in pool._entries


def test_admin_api_lists_params_only_mistral_large5_without_error(tmp_path: Path) -> None:
    import asyncio
    from omlx.admin import routes as admin_routes
    from omlx.engine.transformers_engine import (
        transformers_engine_note,
        transformers_engine_problem,
    )
    from omlx.engine_pool import EnginePool
    from omlx.model_settings import ModelSettingsManager
    from omlx.settings import init_settings

    # Place under an org subdir (like mistralai/NemoChonk-Nano-95B-A7B-Preview)
    org_dir = tmp_path / "models" / "mistralai"
    model_dir = _make_native_checkpoint(org_dir, write_shards=(1, 2))
    assert not (model_dir / "config.json").exists()

    # 1. transformers_engine helpers must not raise FileNotFoundError
    problem = transformers_engine_problem("batched", True, str(model_dir))
    assert "config.json" in problem
    assert transformers_engine_note(str(model_dir)) == ""
    assert admin_routes._is_listed_model_folder(model_dir) is True

    # 2. Full Admin API list_models & list_hf_models & get_model_defaults
    pool = EnginePool()
    pool.discover_models([tmp_path / "models"])
    assert "NemoChonk-Synthetic" in pool._entries

    settings = init_settings(base_path=tmp_path / "base")
    settings.model.model_dirs = [str(tmp_path / "models")]
    settings.model.model_dir = str(tmp_path / "models")
    settings.huggingface.hf_cache_enabled = False
    msm = ModelSettingsManager(base_path=tmp_path / "base")

    prev_state = admin_routes._get_server_state
    prev_pool = admin_routes._get_engine_pool
    prev_settings = admin_routes._get_global_settings
    prev_msm = admin_routes._get_settings_manager
    try:
        admin_routes._get_server_state = lambda: SimpleNamespace(
            is_multimodel=True, default_model=None
        )
        admin_routes._get_engine_pool = lambda: pool
        admin_routes._get_global_settings = lambda: settings
        admin_routes._get_settings_manager = lambda: msm

        listed = asyncio.run(admin_routes.list_models(is_admin=True))
        ids = [m["id"] for m in listed["models"]]
        assert "NemoChonk-Synthetic" in ids

        hf_listed = asyncio.run(admin_routes.list_hf_models(is_admin=True))
        hf_names = [m["name"] for m in hf_listed["models"]]
        assert "NemoChonk-Synthetic" in hf_names

        defaults = asyncio.run(
            admin_routes.get_generation_config("NemoChonk-Synthetic", is_admin=True)
        )
        assert defaults["max_context_window"] == 1048576
    finally:
        admin_routes._get_server_state = prev_state
        admin_routes._get_engine_pool = prev_pool
        admin_routes._get_global_settings = prev_settings
        admin_routes._get_settings_manager = prev_msm


def test_thinking_parser_mistral_brackets_streaming_and_nonstreaming() -> None:
    assert normalize_think_tags("[THINK]abc[/THINK]xyz") == "<think>abc</think>xyz"

    thinking, content = extract_thinking("[THINK]step 1\nstep 2[/THINK]Final answer.")
    assert thinking == "step 1\nstep 2"
    assert content == "Final answer."

    # Implicit close when [TOOL_CALLS] starts inside unclosed [THINK]
    t_tc, c_tc = extract_thinking(
        '[THINK]Need weather[TOOL_CALLS]get_weather[ARGS]{"city":"Paris"}'
    )
    assert t_tc == "Need weather"
    assert c_tc == '[TOOL_CALLS]get_weather[ARGS]{"city":"Paris"}'

    # Streaming with tags split mid-token across chunks
    parser = ThinkingParser()
    chunks = ["[THI", "NK]Let me ", "check", "[/TH", "INK]Here is ", "the answer."]
    t_parts, c_parts = [], []
    for ch in chunks:
        td, cd = parser.feed(ch)
        t_parts.append(td)
        c_parts.append(cd)
    td, cd = parser.finish()
    t_parts.append(td)
    c_parts.append(cd)
    assert "".join(t_parts) == "Let me check"
    assert "".join(c_parts) == "Here is the answer."

    # Streaming implicit close on [TOOL_CALLS]
    parser2 = ThinkingParser()
    t2, c2 = [], []
    for ch in ["[THINK]Checking", "[TOOL_", "CALLS]fn[ARGS]{}"]:
        td, cd = parser2.feed(ch)
        t2.append(td)
        c2.append(cd)
    td, cd = parser2.finish(has_tool_calls=True)
    t2.append(td)
    c2.append(cd)
    assert "".join(t2) == "Checking"
    assert "".join(c2) == "[TOOL_CALLS]fn[ARGS]{}"


def test_tool_call_parsing_mistral_large5() -> None:
    # Direct parser tests
    single = parse_tool_call('get_weather[ARGS]{"city": "Paris"}')
    assert single == {"name": "get_weather", "arguments": {"city": "Paris"}}

    parallel = parse_tool_call(
        'ns.tool_a[ARGS]{"x": 1}[TOOL_CALLS]tool-b{"y": "hi"}'
    )
    assert parallel == [
        {"name": "ns.tool_a", "arguments": {"x": 1}},
        {"name": "tool-b", "arguments": {"y": "hi"}},
    ]

    with_id = parse_tool_call('get_weather[CALL_ID]abc123456[ARGS]{"city": "NYC"}')
    assert with_id == {
        "name": "get_weather",
        "arguments": {"city": "NYC"},
        "id": "abc123456",
    }

    # End-to-end via omlx.api.tool_calling.parse_tool_calls
    fake_tok = SimpleNamespace(
        has_tool_calling=True,
        tool_call_start=tool_call_start,
        tool_call_end=tool_call_end,
        tool_parser=parse_tool_call,
        chat_template=MISTRAL_V15_CHAT_TEMPLATE,
    )
    raw = (
        '[THINK]I should check both cities.[/THINK]'
        'Checking now.'
        '[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}'
        '[TOOL_CALLS]get_weather[ARGS]{"city": "London"}'
    )
    cleaned, calls = parse_tool_calls(raw, fake_tok)
    assert cleaned == "Checking now."
    assert calls is not None and len(calls) == 2
    assert calls[0].function.name == "get_weather"
    assert json.loads(calls[0].function.arguments) == {"city": "Paris"}
    assert json.loads(calls[1].function.arguments) == {"city": "London"}


def test_hybrid_cache_registry_and_dsakvcache_roundtrip() -> None:
    assert "DSAKVCache" in _KNOWN_SLICEABLE_CACHE_TYPES
    assert CacheTypeRegistry.get_handler_by_class_name("DSAKVCache").cache_type == CacheType.DSA_KVCACHE
    assert CacheTypeRegistry.get_handler_by_class_name("BatchDSAKVCache").cache_type == CacheType.BATCH_DSA_KVCACHE

    # Build a 40-layer hybrid cache (32 ArraysCache + 8 DSAKVCache)
    dsa_indices = {3, 7, 12, 17, 22, 27, 32, 36}
    caches = [
        DSAKVCache() if i in dsa_indices else ArraysCache(size=2)
        for i in range(40)
    ]
    model_cache_cfg = ModelCacheConfig.from_cache_list(caches, model_name="mistral_large5")
    assert model_cache_cfg.is_hybrid is True
    assert model_cache_cfg.num_layers == 40
    assert model_cache_cfg.sliceable_layer_count == 8
    assert model_cache_cfg.get_sliceable_layers() == sorted(dsa_indices)

    # Single-sequence DSAKVCache handler round-trip: extract -> slice -> concat -> reconstruct
    dsa = DSAKVCache()
    k = mx.arange(1 * 1 * 8 * 16, dtype=mx.bfloat16).reshape(1, 1, 8, 16)
    v = (mx.arange(1 * 1 * 8 * 16, dtype=mx.bfloat16) + 100).reshape(1, 1, 8, 16)
    ik = (mx.arange(1 * 1 * 8 * 8, dtype=mx.bfloat16) + 200).reshape(1, 1, 8, 8)
    dsa.update_and_fetch(k, v, ik)

    handler = CacheTypeRegistry.get_handler(CacheType.DSA_KVCACHE)
    assert handler.supports_block_slicing is True
    state = handler.extract_state(dsa)
    assert handler.get_seq_len(state) == 8

    block0 = handler.slice_state(state, 0, 4)
    block1 = handler.slice_state(state, 4, 8)
    assert block0 is not None and block1 is not None
    assert block0["keys"].shape == (1, 1, 4, 16)
    assert block0["indexer_keys"].shape == (1, 1, 4, 8)

    merged = handler.concatenate_states([block0, block1])
    restored = handler.reconstruct_cache(merged)
    assert isinstance(restored, DSAKVCache)
    assert restored.offset == 8
    rk, rv, rik = restored.fetch()
    assert mx.array_equal(rk, k)
    assert mx.array_equal(rv, v)
    assert rik is not None and mx.array_equal(rik, ik)

    # BatchDSAKVCache handler round-trip
    dsa2 = DSAKVCache()
    dsa2.update_and_fetch(k[:, :, :5, :], v[:, :, :5, :], ik[:, :, :5, :])
    batch = DSAKVCache.merge([dsa, dsa2])
    assert isinstance(batch, BatchDSAKVCache)

    b_handler = CacheTypeRegistry.get_handler(CacheType.BATCH_DSA_KVCACHE)
    assert b_handler.supports_block_slicing is False
    b_state = b_handler.extract_state(batch)
    b_restored = b_handler.reconstruct_cache(b_state)
    assert isinstance(b_restored, BatchDSAKVCache)
    assert b_restored._idx == batch._idx
    bk1, bv1, bik1 = batch.fetch()
    bk2, bv2, bik2 = b_restored.fetch()
    assert mx.array_equal(bk1, bk2)
    assert mx.array_equal(bv1, bv2)
    assert bik1 is not None and bik2 is not None and mx.array_equal(bik1, bik2)


@pytest.mark.skipif(
    not (REAL_NEMOCHONK_DIR / "tekken.json").is_file(),
    reason="Real NemoChonk tekken.json not present on disk",
)
def test_real_nemochonk_tekken_v15_and_params_readonly() -> None:
    # Strictly read-only inspection of the live downloaded metadata
    assert is_mistral_large5_dir(REAL_NEMOCHONK_DIR)
    cfg = load_mistral_large5_config(REAL_NEMOCHONK_DIR)
    assert cfg["model_type"] == "mistral_large5"
    assert cfg["num_hidden_layers"] == 40
    assert cfg["hidden_size"] == 3072
    assert cfg["max_position_embeddings"] == 1048576
    assert "quantization" not in cfg
    assert detect_model_type(REAL_NEMOCHONK_DIR) == "vlm"
    assert detect_thinking_default(REAL_NEMOCHONK_DIR) is True
    assert detect_reasoning_effort(REAL_NEMOCHONK_DIR) == ["low", "high", "max"]

    tok_cfg = get_tokenizer_config(str(REAL_NEMOCHONK_DIR))
    assert tok_cfg["tool_parser_type"] == "mistral_large5"
    assert tok_cfg["bos_token"] == "<s>"
    assert tok_cfg["eos_token"] == "</s>"

    tok = load_mistral_large5_tokenizer(REAL_NEMOCHONK_DIR)
    assert tok.bos_token_id == 1
    assert tok.eos_token_id == 2
    assert tok.pad_token_id == 11
    assert tok.unk_token_id == 0

    specials = (
        "<s></s>[INST][/INST][AVAILABLE_TOOLS][/AVAILABLE_TOOLS]"
        "[TOOL_RESULTS][/TOOL_RESULTS][TOOL_CALLS][IMG]<pad>"
        "[SYSTEM_PROMPT][/SYSTEM_PROMPT][ARGS][CALL_ID]"
        "[THINK][/THINK][MODEL_SETTINGS][/MODEL_SETTINGS]"
    )
    assert tok.encode(specials, add_special_tokens=False) == [
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 17, 18, 32, 33, 34, 35, 36, 37
    ]

    # Verify exact token-ID parity with mistral-common v15 encoder
    from mistral_common.protocol.instruct.messages import (
        AssistantMessage,
        SystemMessage,
        ThinkChunk,
        ToolMessage,
        UserMessage,
    )
    from mistral_common.protocol.instruct.request import ChatCompletionRequest
    from mistral_common.protocol.instruct.tool_calls import (
        Function,
        FunctionCall,
        Tool,
        ToolCall,
    )
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

    messages = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Weather in Paris?"},
        {
            "role": "assistant",
            "reasoning_content": "Calling tool.",
            "content": "",
            "tool_calls": [
                {
                    "id": "abc123456",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"city": "Paris"}',
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "abc123456", "content": '{"temp": 20}'},
        {"role": "user", "content": "Thanks!"},
    ]
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                },
            },
        }
    ]

    for effort in ("low", "high", "max"):
        rendered = apply_chat_template_with_reasoning_effort_fallback(
            tok,
            messages,
            {
                "tools": tools,
                "tokenize": False,
                "add_generation_prompt": True,
                "reasoning_effort": effort,
            },
        )
        ours = tok.encode(rendered, add_special_tokens=False)

        mt = MistralTokenizer.from_file(str(REAL_NEMOCHONK_DIR / "tekken.json"))
        req = ChatCompletionRequest(
            messages=[
                SystemMessage(content="You are helpful."),
                UserMessage(content="Weather in Paris?"),
                AssistantMessage(
                    content=[ThinkChunk(thinking="Calling tool.")],
                    tool_calls=[
                        ToolCall(
                            id="abc123456",
                            function=FunctionCall(
                                name="get_weather", arguments='{"city": "Paris"}'
                            ),
                        )
                    ],
                ),
                ToolMessage(
                    name="get_weather", tool_call_id="abc123456", content='{"temp": 20}'
                ),
                UserMessage(content="Thanks!"),
            ],
            tools=[
                Tool(
                    function=Function(
                        name="get_weather",
                        description="Get weather",
                        parameters={
                            "type": "object",
                            "properties": {"city": {"type": "string"}},
                        },
                    )
                )
            ],
            reasoning_effort=effort,
        )
        ref = mt.encode_chat_completion(req).tokens
        assert ours == ref, f"Token mismatch for reasoning_effort={effort}"

    # Verify streaming detokenizer is upgraded to O(1) TekkenStreamingDetokenizer
    # and preserves [THINK], [/THINK], [TOOL_CALLS], [ARGS] and multi-byte UTF-8.
    from mlx_lm.tokenizer_utils import load as mlx_load_tokenizer

    tw = mlx_load_tokenizer(
        REAL_NEMOCHONK_DIR,
        tokenizer_config_extra=get_mistral_large5_tokenizer_kwargs(REAL_NEMOCHONK_DIR),
        eos_token_ids=[2],
    )
    configure_mistral_large5_tokenizer(tw, REAL_NEMOCHONK_DIR)
    assert tw.has_thinking is True
    assert tw.think_start == "[THINK]"
    assert tw.think_end == "[/THINK]"
    detok = tw.detokenizer
    assert isinstance(detok, TekkenStreamingDetokenizer)
    detok.reset()
    ids = [34, 21424, 35, 9] + tw.encode("fn", add_special_tokens=False) + [32] + tw.encode("{}", add_special_tokens=False)
    out = []
    for tid in ids:
        detok.add_token(tid)
        out.append(detok.last_segment)
    detok.finalize()
    out.append(detok.last_segment)
    assert "".join(out) == "[THINK]Hello[/THINK][TOOL_CALLS]fn[ARGS]{}"
    assert detok.text == "[THINK]Hello[/THINK][TOOL_CALLS]fn[ARGS]{}"

    # Multi-byte UTF-8 split across raw single-byte tokens (e.g. 🚀 = F0 9F 9A 80 -> ranks 240,159,154,128 -> IDs +1000)
    rocket_bytes = "🚀日本語 café".encode("utf-8")
    byte_token_ids = [1000 + b for b in rocket_bytes]
    detok_utf8 = tw.detokenizer
    chunks = []
    for tid in byte_token_ids:
        detok_utf8.add_token(tid)
        seg = detok_utf8.last_segment
        assert "\ufffd" not in seg
        chunks.append(seg)
    detok_utf8.finalize()
    chunks.append(detok_utf8.last_segment)
    assert "".join(chunks) == "🚀日本語 café"
    assert detok_utf8.text == "🚀日本語 café"

    # Concurrent copies must not share streaming state
    detok_a = tw.detokenizer
    detok_b = tw.detokenizer
    detok_a.add_token(34)
    detok_b.add_token(35)
    assert detok_a.last_segment == "[THINK]"
    assert detok_b.last_segment == "[/THINK]"

    # Verify O(1) speed over 5,000 tokens (NaiveStreamingDetokenizer would take >5s!)
    import time

    sample_ids = tw.encode("The quick brown fox jumps over the lazy dog. ", add_special_tokens=False)
    long_ids = (sample_ids * ((5000 // len(sample_ids)) + 1))[:5000]
    detok_perf = tw.detokenizer
    t0 = time.perf_counter()
    for tid in long_ids:
        detok_perf.add_token(tid)
        _ = detok_perf.last_segment
    detok_perf.finalize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 200.0, f"TekkenStreamingDetokenizer too slow: {elapsed_ms:.2f}ms for 5000 tokens"
    assert detok_perf.text == tw.decode(long_ids, skip_special_tokens=False)


def test_native_reasoning_continue_final_and_mid_system() -> None:
    from jinja2 import Template

    from omlx.api.utils import (
        cache_reasoning_output,
        chat_template_preserves_mid_system,
        uses_native_reasoning_content,
    )
    from omlx.patches.mistral_large5.tokenizer import MISTRAL_V15_CHAT_TEMPLATE

    for mt in ("mistral_large5", "nemochonk", "nemochonk_text"):
        assert (
            uses_native_reasoning_content(
                "NemoChonk-Nano-95B-A7B-Preview",
                config_model_type=mt,
                engine_model_type=mt,
            )
            is True
        )
    assert (
        cache_reasoning_output(None, native_reasoning=True, chat_template_kwargs=None)
        is True
    )

    tpl = Template(MISTRAL_V15_CHAT_TEMPLATE)

    class _TemplateTok:
        chat_template = MISTRAL_V15_CHAT_TEMPLATE
        bos_token = "<s>"
        eos_token = "</s>"

        def apply_chat_template(
            self,
            messages,
            *,
            tools=None,
            tokenize=False,
            add_generation_prompt=False,
            continue_final_message=False,
            **kwargs,
        ):
            del tokenize, add_generation_prompt
            return tpl.render(
                messages=messages,
                tools=tools,
                bos_token=self.bos_token,
                eos_token=self.eos_token,
                continue_final_message=continue_final_message,
                **kwargs,
            )

    tok = _TemplateTok()
    assert chat_template_preserves_mid_system(
        tok, preceding_role="user", placement="tail"
    )
    assert chat_template_preserves_mid_system(
        tok, preceding_role="tool", placement="tail"
    )

    # Multi-turn prefix stability with leading system + reasoning_content + tool + mid-system
    t1 = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hello"},
    ]
    t2 = t1 + [
        {
            "role": "assistant",
            "reasoning_content": "plan",
            "content": "",
            "tool_calls": [
                {"function": {"name": "Read", "arguments": {"path": "a.py"}}}
            ],
        },
        {"role": "tool", "content": "ok"},
        {"role": "system", "content": "reminder"},
        {"role": "user", "content": "next"},
    ]
    p1 = tok.apply_chat_template(t1)
    p2 = tok.apply_chat_template(t2)
    assert p2.startswith(p1)
    assert "[THINK]plan[/THINK]" in p2
    assert p2.index("[SYSTEM_PROMPT]reminder[/SYSTEM_PROMPT]") > p2.index(
        "[/TOOL_RESULTS]"
    )

    # continue_final_message=True omits trailing </s> on the final assistant turn
    partial_msgs = t1 + [
        {"role": "assistant", "reasoning_content": "step 1", "content": "partial"}
    ]
    normal = tok.apply_chat_template(partial_msgs, continue_final_message=False)
    cont = tok.apply_chat_template(partial_msgs, continue_final_message=True)
    assert normal.endswith("partial</s>")
    assert cont.endswith("partial")
    assert normal == cont + "</s>"


def test_vlm_dual_routing_registration_and_adapter_multimodal_prefill(
    tmp_path: Path,
) -> None:
    import sys

    from mlx_vlm import prompt_utils
    from PIL import Image

    from omlx.engine.vlm import _read_config_model_type
    from omlx.models.vlm import _SKIP_LOGITS_MODEL_TYPES, VLMModelAdapter
    from omlx.patches.mistral_large5 import (
        ModelArgs,
        apply_mistral_large5_patch,
        has_mistral_large5_vision,
        normalize_params_dict,
    )
    from omlx.patches.mistral_large5.vision import MistralLarge5VLMModel

    apply_mistral_large5_patch()
    assert "mlx_vlm.models.mistral_large5" in sys.modules
    assert (
        prompt_utils.MODEL_CONFIG.get("mistral_large5")
        == prompt_utils.MessageFormat.LIST_WITH_IMAGE_FIRST
    )
    assert "mistral_large5" in _SKIP_LOGITS_MODEL_TYPES

    # 1. Dual routing: partial vision stub -> llm; complete vision weights -> vlm
    stub_dir = _make_native_checkpoint(tmp_path / "stub", write_shards=(1, 2))
    params_with_vis = _sample_params_json()
    params_with_vis["vision_encoder"] = {
        "image_token_id": 10,
        "image_break_token_id": 12,
        "image_end_token_id": 13,
        "intermediate_size": 128,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "mm_projector_id": "patch_merge",
        "spatial_merge_size": 2,
        "hidden_size": 64,
        "num_channels": 3,
        "image_size": 56,
        "max_image_size": 56,
        "patch_size": 14,
        "rope_theta": 10000.0,
        "add_pre_mm_projector_layer_norm": True,
        "adapter_bias": False,
        "projector_gelu_tanh_approximate": True,
    }
    (stub_dir / "params.json").write_text(
        json.dumps(params_with_vis), encoding="utf-8"
    )
    assert has_mistral_large5_vision(stub_dir) is False
    assert detect_model_type(stub_dir) == "llm"
    assert _read_config_model_type(stub_dir) == "mistral_large5"

    vlm_dir = _make_native_checkpoint(tmp_path / "full_vlm", write_shards=(1, 2))
    (vlm_dir / "params.json").write_text(
        json.dumps(params_with_vis), encoding="utf-8"
    )
    full_idx = json.loads((vlm_dir / "consolidated.safetensors.index.json").read_text())
    full_idx["weight_map"]["vision_encoder.patch_conv.weight"] = (
        "consolidated-00001-of-00002.safetensors"
    )
    full_idx["weight_map"]["vision_encoder.transformer.layers.0.attention.wq.weight"] = (
        "consolidated-00001-of-00002.safetensors"
    )
    (vlm_dir / "consolidated.safetensors.index.json").write_text(
        json.dumps(full_idx), encoding="utf-8"
    )
    assert has_mistral_large5_vision(vlm_dir) is True
    assert detect_model_type(vlm_dir) == "vlm"

    # 2. VLMModelAdapter multimodal prefill + VisionFeatureSSDCache + skip_lm_head + decode
    cfg_dict = normalize_params_dict(params_with_vis)
    cfg_dict["experts_mxfp4"] = False
    vlm_model = MistralLarge5VLMModel(ModelArgs.from_dict(cfg_dict))
    adapter = VLMModelAdapter(vlm_model)
    assert adapter.model_type == "mistral_large5"
    assert adapter.supports_skip_lm_head is True

    # 56x56 image with patch=14, merge=2 -> 2x2 = 4 [IMG] tokens
    pixel_values = mx.zeros((1, 3, 56, 56), dtype=mx.bfloat16)
    image_sizes = mx.array([[56, 56]], dtype=mx.int32)
    input_ids = mx.array([[1, 3, 10, 10, 12, 10, 10, 13, 42, 4]], dtype=mx.int32)

    img_feats = vlm_model.encode_images(pixel_values, image_sizes=image_sizes)
    emb_direct = adapter.get_input_embeddings(
        input_ids, pixel_values, image_sizes=image_sizes
    )
    emb_cached = adapter.get_input_embeddings(
        input_ids,
        pixel_values,
        image_sizes=image_sizes,
        cached_image_features=img_feats,
    )
    mx.eval(img_feats, emb_direct.inputs_embeds, emb_cached.inputs_embeds)
    assert img_feats.shape == (4, cfg_dict["hidden_size"])
    assert mx.array_equal(emb_direct.inputs_embeds, emb_cached.inputs_embeds)

    cache = adapter.make_cache()
    # Intermediate cache-only chunk skips lm_head
    skip_out = adapter(
        input_ids[:, :6],
        cache=cache,
        skip_lm_head=True,
        inputs_embeds=emb_direct.inputs_embeds[:, :6, :],
    )
    # Final prefill chunk computes vocab logits
    logits = adapter(
        input_ids[:, 6:],
        cache=cache,
        inputs_embeds=emb_direct.inputs_embeds[:, 6:, :],
    )
    # Subsequent T=1 text decode
    next_id = mx.argmax(logits[:, -1:, :], axis=-1).astype(mx.int32)
    dec_logits = adapter(next_id, cache=cache)
    mx.eval(skip_out, logits, dec_logits)
    assert skip_out.shape == (1, 6, cfg_dict["hidden_size"])
    assert logits.shape == (1, 4, cfg_dict["vocab_size"])
    assert dec_logits.shape == (1, 1, cfg_dict["vocab_size"])

    # 3. Processor [IMG] expansion & TekkenStreamingDetokenizer on real tekken.json (if present)
    if (REAL_NEMOCHONK_DIR / "tekken.json").is_file():
        from mlx_vlm.utils import prepare_inputs

        from omlx.patches.mistral_large5.processing import (
            load_mistral_large5_processor,
        )
        from omlx.utils.tokenizer import create_streaming_detokenizer

        proc = load_mistral_large5_processor(REAL_NEMOCHONK_DIR)
        msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": "What is in this image?"},
                ],
            }
        ]
        prompt = proc.tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True
        )
        assert "[IMG]" in prompt
        img = Image.new("RGB", (56, 84), color=(10, 20, 30))
        prep = prepare_inputs(proc, images=[img], prompts=[prompt])
        ids = prep["input_ids"][0].tolist()
        # 84x56 -> 3x2 merged grid -> 6 [IMG], 2 [IMG_BREAK], 1 [IMG_END]
        assert ids.count(10) == 6
        assert ids.count(12) == 2
        assert ids.count(13) == 1
        assert prep["pixel_values"].shape == (1, 3, 84, 56)

        d1 = create_streaming_detokenizer(proc.tokenizer, REAL_NEMOCHONK_DIR)
        d2 = create_streaming_detokenizer(proc.tokenizer, REAL_NEMOCHONK_DIR)
        assert isinstance(d1, TekkenStreamingDetokenizer)
        assert isinstance(d2, TekkenStreamingDetokenizer)
        assert d1 is not d2
