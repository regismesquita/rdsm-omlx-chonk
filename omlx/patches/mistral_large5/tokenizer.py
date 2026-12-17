# SPDX-License-Identifier: Apache-2.0
"""Tekken v15 tokenizer, chat template, and tool-call parser for Mistral 5 / NemoChonk."""

from __future__ import annotations

import base64
import codecs
import json
import logging
import re
import sys
from pathlib import Path
from typing import Any

from mlx_lm.tokenizer_utils import StreamingDetokenizer

from .config import is_mistral_large5_dir

logger = logging.getLogger(__name__)

# mlx_lm.tool_parsers interface attributes
tool_call_start = "[TOOL_CALLS]"
tool_call_end = ""

# Special token IDs from tekken.json (v15 / n4-v6)
UNK_TOKEN_ID = 0
BOS_TOKEN_ID = 1
EOS_TOKEN_ID = 2
INST_START_ID = 3
INST_END_ID = 4
TOOLS_START_ID = 5
TOOLS_END_ID = 6
TOOL_RESULTS_START_ID = 7
TOOL_RESULTS_END_ID = 8
TOOL_CALLS_ID = 9
IMG_TOKEN_ID = 10
PAD_TOKEN_ID = 11
IMG_BREAK_ID = 12
IMG_END_ID = 13
SYSTEM_PROMPT_START_ID = 17
SYSTEM_PROMPT_END_ID = 18
ARGS_TOKEN_ID = 32
CALL_ID_TOKEN_ID = 33
THINK_START_ID = 34
THINK_END_ID = 35
MODEL_SETTINGS_START_ID = 36
MODEL_SETTINGS_END_ID = 37

THINK_START_TOKEN = "[THINK]"
THINK_END_TOKEN = "[/THINK]"

# Exact Mistral v15 wire format verified against mistral-common's v15 encoder:
#   <s>[SYSTEM_PROMPT]...[/SYSTEM_PROMPT]
#   [AVAILABLE_TOOLS][...][/AVAILABLE_TOOLS]
#   [MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]
#   [INST]...[/INST][THINK]...[/THINK]...([TOOL_CALLS]fn[ARGS]{...})</s>
#   [TOOL_RESULTS]...[/TOOL_RESULTS]
MISTRAL_V15_CHAT_TEMPLATE = (
    "{%- set ns = namespace(leading_system_parts=[], seen_non_system=false, effort='high') -%}"
    "{%- if reasoning_effort is defined and reasoning_effort is not none -%}"
    "{%- set raw_eff = (reasoning_effort | string | lower | trim) -%}"
    "{%- if raw_eff in ['low', 'off', 'none', 'minimal'] -%}"
    "{%- set ns.effort = 'low' -%}"
    "{%- elif raw_eff in ['max', 'xhigh', 'maximum', 'ultra'] -%}"
    "{%- set ns.effort = 'max' -%}"
    "{%- else -%}"
    "{%- set ns.effort = 'high' -%}"
    "{%- endif -%}"
    "{%- elif enable_thinking is defined and enable_thinking is not none and not enable_thinking -%}"
    "{%- set ns.effort = 'low' -%}"
    "{%- endif -%}"
    "{%- for message in messages -%}"
    "{%- if not ns.seen_non_system and message['role'] in ['system', 'developer'] -%}"
    "{%- if message['content'] is string -%}"
    "{%- set ns.leading_system_parts = ns.leading_system_parts + [message['content']] -%}"
    "{%- elif message['content'] is iterable -%}"
    "{%- set pns = namespace(text='') -%}"
    "{%- for part in message['content'] -%}"
    "{%- if part is mapping and part.get('type') == 'text' -%}"
    "{%- set pns.text = pns.text + (part.get('text') or '') -%}"
    "{%- elif part is string -%}"
    "{%- set pns.text = pns.text + part -%}"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- if pns.text -%}"
    "{%- set ns.leading_system_parts = ns.leading_system_parts + [pns.text] -%}"
    "{%- endif -%}"
    "{%- endif -%}"
    "{%- else -%}"
    "{%- set ns.seen_non_system = true -%}"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{{- bos_token or '<s>' -}}"
    "{%- if ns.leading_system_parts -%}"
    "{{- '[SYSTEM_PROMPT]' + (ns.leading_system_parts | join('\\n\\n')) + '[/SYSTEM_PROMPT]' -}}"
    "{%- endif -%}"
    "{%- if tools is defined and tools -%}"
    "{{- '[AVAILABLE_TOOLS]' + (tools | tojson) + '[/AVAILABLE_TOOLS]' -}}"
    "{%- endif -%}"
    "{{- '[MODEL_SETTINGS]{\"reasoning_effort\": \"' + ns.effort + '\"}[/MODEL_SETTINGS]' -}}"
    "{%- set emit = namespace(seen_non_system=false) -%}"
    "{%- for message in messages -%}"
    "{%- if not emit.seen_non_system and message['role'] in ['system', 'developer'] -%}"
    "{%- elif message['role'] in ['system', 'developer'] -%}"
    "{{- '[SYSTEM_PROMPT]' -}}"
    "{%- if message['content'] is string -%}"
    "{{- message['content'] -}}"
    "{%- elif message['content'] is iterable -%}"
    "{%- for part in message['content'] -%}"
    "{%- if part is mapping and part.get('type') == 'text' -%}"
    "{{- part.get('text') or '' -}}"
    "{%- elif part is string -%}"
    "{{- part -}}"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- endif -%}"
    "{{- '[/SYSTEM_PROMPT]' -}}"
    "{%- elif message['role'] == 'user' -%}"
    "{%- set emit.seen_non_system = true -%}"
    "{{- '[INST]' -}}"
    "{%- if message['content'] is string -%}"
    "{{- message['content'] -}}"
    "{%- elif message['content'] is iterable -%}"
    "{%- for part in message['content'] -%}"
    "{%- if part is mapping -%}"
    "{%- if part.get('type') == 'text' -%}"
    "{{- part.get('text') or '' -}}"
    "{%- elif part.get('type') in ['image', 'image_url'] -%}"
    "{{- '[IMG]' -}}"
    "{%- endif -%}"
    "{%- elif part is string -%}"
    "{{- part -}}"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- endif -%}"
    "{{- '[/INST]' -}}"
    "{%- elif message['role'] == 'assistant' -%}"
    "{%- set emit.seen_non_system = true -%}"
    "{%- set reasoning = message.get('reasoning_content') or message.get('reasoning') -%}"
    "{%- if reasoning -%}"
    "{{- '[THINK]' + reasoning + '[/THINK]' -}}"
    "{%- endif -%}"
    "{%- if message.get('content') is string and message['content'] -%}"
    "{{- message['content'] -}}"
    "{%- elif message.get('content') is iterable and message['content'] is not string -%}"
    "{%- for part in message['content'] -%}"
    "{%- if part is mapping and part.get('type') == 'thinking' -%}"
    "{{- '[THINK]' + (part.get('thinking') or '') + '[/THINK]' -}}"
    "{%- elif part is mapping and part.get('type') == 'text' -%}"
    "{{- part.get('text') or '' -}}"
    "{%- elif part is string -%}"
    "{{- part -}}"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- endif -%}"
    "{%- if message.get('tool_calls') -%}"
    "{%- for tc in message['tool_calls'] -%}"
    "{%- set fn = tc.get('function', tc) -%}"
    "{%- set fn_name = fn.get('name', '') -%}"
    "{%- set fn_args = fn.get('arguments', {}) -%}"
    "{%- if fn_args is string -%}"
    "{%- set args_str = fn_args -%}"
    "{%- else -%}"
    "{%- set args_str = fn_args | tojson -%}"
    "{%- endif -%}"
    "{{- '[TOOL_CALLS]' + fn_name + '[ARGS]' + args_str -}}"
    "{%- endfor -%}"
    "{%- endif -%}"
    "{%- if not (loop.last and continue_final_message is defined and continue_final_message) -%}"
    "{{- eos_token or '</s>' -}}"
    "{%- endif -%}"
    "{%- elif message['role'] == 'tool' -%}"
    "{%- set emit.seen_non_system = true -%}"
    "{{- '[TOOL_RESULTS]' -}}"
    "{%- if message['content'] is string -%}"
    "{{- message['content'] -}}"
    "{%- elif message['content'] is iterable -%}"
    "{%- for part in message['content'] -%}"
    "{%- if part is mapping and part.get('type') == 'text' -%}"
    "{{- part.get('text') or '' -}}"
    "{%- elif part is mapping and part.get('type') in ['image', 'image_url'] -%}"
    "{{- '[IMG]' -}}"
    "{%- elif part is string -%}"
    "{{- part -}}"
    "{%- else -%}"
    "{{- part | tojson -}}"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- elif message.get('content') is not none -%}"
    "{{- message['content'] | tojson -}}"
    "{%- endif -%}"
    "{{- '[/TOOL_RESULTS]' -}}"
    "{%- endif -%}"
    "{%- endfor -%}"
)

# Header regex matching:
#   - `fn_name[ARGS]{...}` or `fn_name[CALL_ID]abc123456[ARGS]{...}`
#   - fallback `fn_name{...}` (when `[ARGS]` is omitted before JSON object)
# Allows dotted, colon-namespaced, hyphenated, and slashed tool names.
_TOOL_HEADER_ARGS_RE = re.compile(
    r"(?:\[CALL_ID\]\s*([A-Za-z0-9]{9})\s+)?"
    r"([\w.:/-]+)\s*"
    r"(?:\[CALL_ID\]\s*([A-Za-z0-9_-]+)\s*)?"
    r"\[ARGS\]\s*"
)
_TOOL_HEADER_BARE_RE = re.compile(
    r"(?:\[CALL_ID\]\s*([A-Za-z0-9]{9})\s+)?"
    r"([\w.:/-]+)\s*"
    r"(?:\[CALL_ID\]\s*([A-Za-z0-9_-]+)\s*)?"
    r"(?=\{)"
)


def _parse_json_calls(text: str) -> list[dict[str, Any]]:
    """Parse JSON list `[{"name": ..., "arguments": ...}]` fallback."""
    stripped = text.strip()
    if not stripped.startswith("["):
        return []
    try:
        payload = json.loads(stripped)
    except json.JSONDecodeError:
        return []
    if not isinstance(payload, list):
        return []
    calls: list[dict[str, Any]] = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        name = item.get("name")
        arguments = item.get("arguments", {})
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                arguments = None
        if not isinstance(name, str) or not isinstance(arguments, dict):
            raise ValueError(f"Could not parse tool call from: {text}")
        entry: dict[str, Any] = {"name": name, "arguments": arguments}
        if isinstance(item.get("id"), str):
            entry["id"] = item["id"]
        calls.append(entry)
    return calls


def _parse_header_calls(text: str) -> list[dict[str, Any]]:
    """Parse Mistral v11/v15 `fn[ARGS]{...}` or fallback `fn{...}` tool calls."""
    decoder = json.JSONDecoder()
    calls: list[dict[str, Any]] = []
    pos = 0
    length = len(text)

    while pos < length:
        # Skip whitespace or repeated [TOOL_CALLS] separators if passed unsplit.
        while pos < length and text[pos].isspace():
            pos += 1
        if text.startswith(tool_call_start, pos):
            pos += len(tool_call_start)
            continue
        if pos >= length:
            break

        m_args = _TOOL_HEADER_ARGS_RE.search(text, pos)
        m_bare = _TOOL_HEADER_BARE_RE.search(text, pos)

        match = None
        if m_args is not None and (m_bare is None or m_args.start() <= m_bare.start()):
            match = m_args
        elif m_bare is not None:
            match = m_bare

        if match is None:
            break

        call_id = match.group(1) or match.group(3)
        name = match.group(2)
        arg_pos = match.end()
        try:
            arguments, end_pos = decoder.raw_decode(text, arg_pos)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Could not parse tool call arguments from: {text}") from exc

        if not isinstance(arguments, dict):
            raise ValueError(f"Tool call arguments must be a JSON object: {text}")

        entry: dict[str, Any] = {"name": name, "arguments": arguments}
        if call_id:
            entry["id"] = call_id
        calls.append(entry)
        pos = end_pos

    return calls


def parse_tool_call(text: str, tools: Any | None = None) -> dict[str, Any] | list[dict[str, Any]]:
    """Parse one or more Mistral 5 / NemoChonk tool calls.

    Compatible with ``mlx_lm.tool_parsers`` and ``omlx.api.tool_calling``.
    """
    calls = _parse_json_calls(text) or _parse_header_calls(text)
    if not calls:
        raise ValueError(f"Could not parse tool call from: {text}")
    return calls[0] if len(calls) == 1 else calls


def is_mistral_large5_tekken_dir(model_path: str | Path) -> bool:
    """True when *model_path* is a Mistral 5 / NemoChonk checkpoint."""
    try:
        path = Path(model_path)
    except (TypeError, ValueError):
        return False
    return is_mistral_large5_dir(path)


def register_mistral_large5_tool_parser() -> bool:
    """Idempotently register this module under ``mlx_lm.tool_parsers.{mistral_large5,nemochonk}``."""
    try:
        import mlx_lm.tool_parsers
    except ImportError:
        return False
    this_mod = sys.modules[__name__]
    for alias in ("mistral_large5", "nemochonk"):
        sys.modules[f"mlx_lm.tool_parsers.{alias}"] = this_mod
        setattr(mlx_lm.tool_parsers, alias, this_mod)
    return True


def get_mistral_large5_tokenizer_kwargs(model_path: str | Path) -> dict[str, Any]:
    """Return tokenizer_config overrides for Mistral 5 / NemoChonk checkpoints.

    Mistral-native checkpoints ship ``tekken.json`` (v15) without
    ``tokenizer_config.json`` or ``chat_template.jinja``. Transformers 5.25+
    loads ``tekken.json`` into a fast Rust ``TokenizersBackend`` with exact BPE
    and special token IDs (0..999), but leaves ``bos_token``, ``eos_token``,
    ``pad_token``, ``unk_token``, and ``chat_template`` unset. Supplying them
    here (when no custom ``chat_template.jinja`` / ``tokenizer_config.json``
    overrides them) makes both ``mlx_lm`` and ``omlx`` work end-to-end.
    """
    register_mistral_large5_tool_parser()
    path = Path(model_path)
    kwargs: dict[str, Any] = {
        "tool_parser_type": "mistral_large5",
    }

    has_hf_tok_cfg = (path / "tokenizer_config.json").is_file()
    has_jinja = (path / "chat_template.jinja").is_file()
    has_tekken = (path / "tekken.json").is_file()

    if has_tekken and not has_hf_tok_cfg:
        kwargs["bos_token"] = "<s>"
        kwargs["eos_token"] = "</s>"
        kwargs["pad_token"] = "<pad>"
        kwargs["unk_token"] = "<unk>"
        if not has_jinja:
            kwargs["chat_template"] = MISTRAL_V15_CHAT_TEMPLATE
    elif has_hf_tok_cfg and not has_jinja:
        # HF-converted checkpoints may already have a chat_template; check first.
        try:
            tc = json.loads((path / "tokenizer_config.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            tc = {}
        if isinstance(tc, dict) and not tc.get("chat_template"):
            kwargs["chat_template"] = MISTRAL_V15_CHAT_TEMPLATE

    return kwargs


class TekkenStreamingDetokenizer(StreamingDetokenizer):
    """O(1)-per-token incremental streaming detokenizer for Tekken v15 checkpoints.

    Replaces ``mlx_lm``'s ``NaiveStreamingDetokenizer`` (which is O(N^2) because
    it re-decodes the entire line on every token when ``tokenizer.json`` is
    absent). Shares a single immutable ``_token_bytes`` table across per-request
    ``copy.copy()`` instances and decodes UTF-8 incrementally in C via
    ``codecs.getincrementaldecoder('utf-8')``, preserving all special tokens
    (including ``[THINK]``, ``[/THINK]``, ``[TOOL_CALLS]``, ``[ARGS]``) verbatim.
    """

    def __init__(
        self,
        tokenizer: Any,
        tekken_path: str | Path | None = None,
    ) -> None:
        super().__init__()
        self._token_bytes: tuple[bytes, ...] = self._build_token_bytes(
            tokenizer, tekken_path
        )
        self.reset()

    @staticmethod
    def _build_token_bytes(
        tokenizer: Any,
        tekken_path: str | Path | None,
    ) -> tuple[bytes, ...]:
        path = Path(tekken_path) if tekken_path is not None else None
        if path is not None and path.is_dir():
            path = path / "tekken.json"

        if path is not None and path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            cfg = data.get("config") or {}
            num_special = int(cfg.get("default_num_special_tokens", 1000))
            special_entries = data.get("special_tokens") or []
            vocab_entries = data.get("vocab") or []

            max_id = max(
                int(cfg.get("num_vocab_tokens", 0)) - 1,
                max((int(e["rank"]) for e in special_entries), default=-1),
                max((num_special + int(e["rank"]) for e in vocab_entries), default=-1),
            )
            table: list[bytes] = [b""] * (max_id + 1)
            for entry in special_entries:
                rank = int(entry["rank"])
                table[rank] = str(entry["token_str"]).encode("utf-8")
            for entry in vocab_entries:
                tid = num_special + int(entry["rank"])
                table[tid] = base64.b64decode(entry["token_bytes"])
            return tuple(table)

        # Fallback: derive raw byte table from HuggingFace tokenizer vocab.
        vocab = tokenizer.get_vocab()
        max_id = max(vocab.values(), default=-1)
        table = [b""] * (max_id + 1)
        added = set(getattr(tokenizer, "added_tokens_encoder", {}).values())
        byte_decoder = {v: k for k, v in _bytes_to_unicode().items()}
        for tok_str, tid in vocab.items():
            if tid in added:
                table[tid] = tok_str.encode("utf-8")
            else:
                try:
                    table[tid] = bytes(byte_decoder[ch] for ch in tok_str)
                except KeyError:
                    table[tid] = tok_str.encode("utf-8")
        return tuple(table)

    def reset(self) -> None:
        self.offset = 0
        self.tokens: list[int] = []
        self._parts: list[str] = []
        self._pending: list[str] = []
        self._text_len: int = 0
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

    def add_token(self, token: int) -> None:
        tid = int(token)
        self.tokens.append(tid)
        if 0 <= tid < len(self._token_bytes):
            raw = self._token_bytes[tid]
            if raw:
                chunk = self._decoder.decode(raw, final=False)
                if chunk:
                    self._parts.append(chunk)
                    self._pending.append(chunk)
                    self._text_len += len(chunk)

    def finalize(self) -> None:
        tail = self._decoder.decode(b"", final=True)
        if tail:
            self._parts.append(tail)
            self._pending.append(tail)
            self._text_len += len(tail)

    @property
    def text(self) -> str:
        return "".join(self._parts)

    @property
    def last_segment(self) -> str:
        if self._pending:
            segment = "".join(self._pending)
            self._pending.clear()
            self.offset = self._text_len
            return segment
        if self.offset < self._text_len:
            full = self.text
            segment = full[self.offset :]
            self.offset = len(full)
            return segment
        return ""


def configure_mistral_large5_tokenizer(
    tokenizer: Any,
    model_path: str | Path | None = None,
) -> Any:
    """Ensure special tokens, chat template, and think/tool hooks are populated."""
    inner = getattr(tokenizer, "_tokenizer", tokenizer)

    if getattr(inner, "bos_token", None) is None:
        inner.bos_token = "<s>"
    if getattr(inner, "eos_token", None) is None:
        inner.eos_token = "</s>"
    if getattr(inner, "pad_token", None) is None:
        inner.pad_token = "<pad>"
    if getattr(inner, "unk_token", None) is None:
        inner.unk_token = "<unk>"
    if getattr(inner, "chat_template", None) is None:
        inner.chat_template = MISTRAL_V15_CHAT_TEMPLATE

    # Ensure TokenizerWrapper-level thinking & tool parser attributes are wired.
    if hasattr(tokenizer, "_eos_token_ids"):
        eos_ids = getattr(tokenizer, "_eos_token_ids", None)
        if not eos_ids:
            tokenizer._eos_token_ids = {EOS_TOKEN_ID}
    if getattr(tokenizer, "think_start", None) is None:
        try:
            tokenizer.think_start = THINK_START_TOKEN
            tokenizer.think_end = THINK_END_TOKEN
        except AttributeError:
            pass
    if getattr(tokenizer, "tool_parser", None) is None and hasattr(tokenizer, "_tool_parser"):
        tokenizer._tool_parser = parse_tool_call
        tokenizer._tool_call_start = tool_call_start
        tokenizer._tool_call_end = tool_call_end

    # Replace O(N^2) NaiveStreamingDetokenizer on TokenizerWrapper with O(1) Tekken detokenizer.
    if hasattr(tokenizer, "_detokenizer") and not isinstance(
        getattr(tokenizer, "_detokenizer", None), TekkenStreamingDetokenizer
    ):
        tekken_hint = model_path or getattr(inner, "name_or_path", None)
        try:
            tokenizer._detokenizer = TekkenStreamingDetokenizer(
                inner, tekken_path=tekken_hint
            )
        except Exception as exc:
            logger.debug("Could not install TekkenStreamingDetokenizer: %s", exc)

    return tokenizer


def _bytes_to_unicode() -> dict[int, str]:
    """GPT-2 / HuggingFace ByteLevel bijection from raw bytes 0..255 to unicode."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


def _reconstruct_bpe_merges(
    byte_to_rank: dict[bytes, int],
    byte_encoder: dict[int, str],
) -> list[tuple[str, str]]:
    """Reconstruct ordered BPE merge pairs from a tiktoken/Tekken byte-rank table."""
    merges: list[tuple[str, str]] = []
    # Sort tokens by rank (ascending) skipping single-byte base tokens (len == 1).
    ranked = sorted(byte_to_rank.items(), key=lambda kv: kv[1])
    for token_bytes, _rank in ranked:
        if len(token_bytes) < 2:
            continue
        # Find the lowest-rank binary split (left, right) that produces token_bytes.
        best_pair: tuple[bytes, bytes] | None = None
        best_score: tuple[int, int] | None = None
        for split in range(1, len(token_bytes)):
            left = token_bytes[:split]
            right = token_bytes[split:]
            lr = byte_to_rank.get(left)
            rr = byte_to_rank.get(right)
            if lr is not None and rr is not None:
                score = (max(lr, rr), min(lr, rr))
                if best_score is None or score < best_score:
                    best_score = score
                    best_pair = (left, right)
        if best_pair is not None:
            left_str = "".join(byte_encoder[b] for b in best_pair[0])
            right_str = "".join(byte_encoder[b] for b in best_pair[1])
            merges.append((left_str, right_str))
    return merges


def build_tokenizer_from_tekken_json(tekken_path: str | Path) -> Any:
    """Fallback builder constructing a ``PreTrainedTokenizerFast`` directly from ``tekken.json``.

    Used only when ``AutoTokenizer.from_pretrained`` cannot natively load
    ``tekken.json`` v15.
    """
    from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    data = json.loads(Path(tekken_path).read_text(encoding="utf-8"))
    cfg = data["config"]
    num_special = int(cfg.get("default_num_special_tokens", 1000))
    pattern = cfg["pattern"]
    byte_encoder = _bytes_to_unicode()

    vocab: dict[str, int] = {}
    special_entries = data.get("special_tokens", [])
    special_tokens_list: list[AddedToken] = []
    for entry in special_entries:
        rank = int(entry["rank"])
        tok_str = entry["token_str"]
        vocab[tok_str] = rank
        is_ctrl = bool(entry.get("is_control", True))
        special_tokens_list.append(
            AddedToken(
                tok_str,
                single_word=False,
                lstrip=False,
                rstrip=False,
                normalized=False,
                special=is_ctrl,
            )
        )

    byte_to_rank: dict[bytes, int] = {}
    for entry in data.get("vocab", []):
        rank = int(entry["rank"])
        raw = base64.b64decode(entry["token_bytes"])
        byte_to_rank[raw] = rank
        tok_str = "".join(byte_encoder[b] for b in raw)
        vocab[tok_str] = num_special + rank

    merges = _reconstruct_bpe_merges(byte_to_rank, byte_encoder)

    tok = Tokenizer(models.BPE(vocab=vocab, merges=merges, ignore_merges=False))
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(pattern), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tok.decoder = decoders.ByteLevel()
    if special_tokens_list:
        tok.add_special_tokens(special_tokens_list)

    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        bos_token="<s>",
        eos_token="</s>",
        pad_token="<pad>",
        unk_token="<unk>",
        chat_template=MISTRAL_V15_CHAT_TEMPLATE,
        clean_up_tokenization_spaces=False,
    )
    return fast


def load_mistral_large5_tokenizer(
    model_path: str | Path,
    **kwargs: Any,
) -> Any:
    """Load a fast Tekken v15 tokenizer for a Mistral 5 / NemoChonk directory."""
    from transformers import AutoTokenizer

    path = Path(model_path)
    merged_kwargs = {**get_mistral_large5_tokenizer_kwargs(path), **kwargs}
    try:
        tok = AutoTokenizer.from_pretrained(str(path), **merged_kwargs)
    except Exception as exc:
        tekken_file = path / "tekken.json"
        if not tekken_file.is_file():
            raise
        logger.warning(
            "AutoTokenizer failed on %s (%s); falling back to direct tekken.json builder",
            path,
            exc,
        )
        tok = build_tokenizer_from_tekken_json(tekken_file)
    return configure_mistral_large5_tokenizer(tok, path)


__all__ = [
    "MISTRAL_V15_CHAT_TEMPLATE",
    "THINK_END_ID",
    "THINK_END_TOKEN",
    "THINK_START_ID",
    "THINK_START_TOKEN",
    "TekkenStreamingDetokenizer",
    "build_tokenizer_from_tekken_json",
    "configure_mistral_large5_tokenizer",
    "get_mistral_large5_tokenizer_kwargs",
    "is_mistral_large5_tekken_dir",
    "load_mistral_large5_tokenizer",
    "parse_tool_call",
    "register_mistral_large5_tool_parser",
    "tool_call_end",
    "tool_call_start",
]
