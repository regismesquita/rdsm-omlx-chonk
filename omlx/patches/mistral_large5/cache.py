# SPDX-License-Identifier: Apache-2.0
"""Synchronized KV + Indexer-K caches for Mistral 5 / NemoChonk DSA attention layers.

Provides:
- `DSAKVCache`: single-sequence cache storing `(keys, values, indexer_keys)` with
  a shared `offset` and block-slicing / trim support.
- `BatchDSAKVCache`: batched counterpart mirroring `mlx_lm.models.cache.BatchKVCache`
  so `BatchGenerator` and `omlx`'s continuous batching work seamlessly across
  concurrent requests with different prompt lengths.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import mlx.core as mx
from mlx_lm.models.base import create_causal_mask
from mlx_lm.models.cache import _BaseCache, create_attention_mask, dynamic_roll


class DSAKVCache(_BaseCache):
    """Synchronized MQA KV + Lightning Indexer K cache for a single sequence."""

    step: int = 256

    def __init__(self) -> None:
        self.keys: Optional[mx.array] = None
        self.values: Optional[mx.array] = None
        self.indexer_keys: Optional[mx.array] = None
        self.offset: int = 0

    def update_and_fetch(
        self,
        keys: mx.array,
        values: mx.array,
        indexer_keys: Optional[mx.array] = None,
    ) -> Tuple[mx.array, mx.array, Optional[mx.array]]:
        prev = self.offset
        num_steps = keys.shape[2]
        if self.keys is None or (prev + num_steps) > self.keys.shape[2]:
            B, n_kv_heads, _, k_head_dim = keys.shape
            v_head_dim = values.shape[3]
            n_steps = (self.step + num_steps - 1) // self.step
            alloc = n_steps * self.step
            new_k = mx.zeros((B, n_kv_heads, alloc, k_head_dim), keys.dtype)
            new_v = mx.zeros((B, n_kv_heads, alloc, v_head_dim), values.dtype)
            if indexer_keys is not None:
                ik_heads = indexer_keys.shape[1]
                ik_dim = indexer_keys.shape[3]
                new_ik = mx.zeros((B, ik_heads, alloc, ik_dim), indexer_keys.dtype)
            else:
                new_ik = None

            if self.keys is not None:
                if prev % self.step != 0:
                    self.keys = self.keys[..., :prev, :]
                    self.values = self.values[..., :prev, :]
                    if self.indexer_keys is not None:
                        self.indexer_keys = self.indexer_keys[..., :prev, :]
                self.keys = mx.concatenate([self.keys, new_k], axis=2)
                self.values = mx.concatenate([self.values, new_v], axis=2)
                if new_ik is not None:
                    if self.indexer_keys is not None:
                        self.indexer_keys = mx.concatenate(
                            [self.indexer_keys, new_ik], axis=2
                        )
                    else:
                        pad_prev = mx.zeros(
                            (B, new_ik.shape[1], prev, new_ik.shape[3]),
                            new_ik.dtype,
                        )
                        self.indexer_keys = mx.concatenate([pad_prev, new_ik], axis=2)
            else:
                self.keys = new_k
                self.values = new_v
                self.indexer_keys = new_ik

        self.offset += num_steps
        self.keys[..., prev : self.offset, :] = keys
        self.values[..., prev : self.offset, :] = values
        if indexer_keys is not None:
            if self.indexer_keys is None:
                B, ik_heads, _, ik_dim = indexer_keys.shape
                self.indexer_keys = mx.zeros(
                    (B, ik_heads, self.keys.shape[2], ik_dim), indexer_keys.dtype
                )
            self.indexer_keys[..., prev : self.offset, :] = indexer_keys
        return self.fetch()

    def fetch(self) -> Tuple[mx.array, mx.array, Optional[mx.array]]:
        if self.keys is None:
            raise ValueError("DSAKVCache is empty")
        if self.offset < self.keys.shape[2]:
            k = self.keys[..., : self.offset, :]
            v = self.values[..., : self.offset, :]
            ik = (
                self.indexer_keys[..., : self.offset, :]
                if self.indexer_keys is not None
                else None
            )
            return k, v, ik
        return self.keys, self.values, self.indexer_keys

    def keys_and_values(self) -> Tuple[mx.array, mx.array]:
        k, v, _ = self.fetch()
        return k, v

    def size(self) -> int:
        return self.offset

    @property
    def state(self):
        if self.keys is None or self.offset == 0:
            return (None, None, None)
        return self.fetch()

    @state.setter
    def state(self, v):
        if len(v) == 3:
            keys, values, indexer_keys = v
            offset = int(keys.shape[2]) if keys is not None else 0
        elif len(v) == 4:
            keys, values, indexer_keys, offset = v
            offset = int(offset)
        else:
            raise ValueError(f"Expected 3- or 4-tuple for DSAKVCache.state, got {len(v)}")
        self.keys = keys
        self.values = values
        self.indexer_keys = indexer_keys
        self.offset = offset

    @property
    def meta_state(self):
        return (self.offset,)

    @meta_state.setter
    def meta_state(self, v):
        if v:
            self.offset = int(v[0])

    def is_trimmable(self) -> bool:
        return True

    def trim(self, n: int) -> int:
        n = min(self.offset, n)
        self.offset -= n
        return n

    def make_mask(self, *args, **kwargs):
        return create_attention_mask(*args, offset=self.offset, **kwargs)

    @classmethod
    def merge(cls, caches: List["DSAKVCache"]) -> "BatchDSAKVCache":
        return BatchDSAKVCache.merge(caches)

    def to_batch(self, left_padding: int = 0) -> "BatchDSAKVCache":
        batch_cache = BatchDSAKVCache([left_padding])
        if self.keys is not None and self.offset > 0:
            k, v, ik = self.fetch()
            if left_padding > 0:
                pad = [(0, 0), (0, 0), (left_padding, 0), (0, 0)]
                k = mx.pad(k, pad)
                v = mx.pad(v, pad)
                if ik is not None:
                    ik = mx.pad(ik, pad)
            batch_cache.keys = k
            batch_cache.values = v
            batch_cache.indexer_keys = ik
            batch_cache._idx = k.shape[2]
            batch_cache.offset = mx.array([self.offset])
        return batch_cache

    def empty(self) -> bool:
        return self.keys is None or self.offset == 0

    @property
    def nbytes(self) -> int:
        if self.keys is None:
            return 0
        total = self.keys.nbytes + self.values.nbytes
        if self.indexer_keys is not None:
            total += self.indexer_keys.nbytes
        return total


class BatchDSAKVCache(_BaseCache):
    """Batched synchronized MQA KV + Lightning Indexer K cache for `BatchGenerator`."""

    step: int = 256

    def __init__(self, left_padding: List[int]) -> None:
        self.keys: Optional[mx.array] = None
        self.values: Optional[mx.array] = None
        self.indexer_keys: Optional[mx.array] = None
        self.left_padding: mx.array = mx.array(left_padding)
        self.offset: mx.array = mx.array([-lp for lp in left_padding])
        self._idx: int = 0
        self._right_padding: Optional[mx.array] = None

    def update_and_fetch(
        self,
        keys: mx.array,
        values: mx.array,
        indexer_keys: Optional[mx.array] = None,
    ) -> Tuple[mx.array, mx.array, Optional[mx.array]]:
        prev = self._idx
        num_steps = keys.shape[2]
        if self.keys is None or (prev + num_steps) > self.keys.shape[2]:
            B, n_kv_heads, _, k_head_dim = keys.shape
            v_head_dim = values.shape[3]
            n_steps = (self.step + num_steps - 1) // self.step
            alloc = n_steps * self.step
            new_k = mx.zeros((B, n_kv_heads, alloc, k_head_dim), keys.dtype)
            new_v = mx.zeros((B, n_kv_heads, alloc, v_head_dim), values.dtype)
            if indexer_keys is not None:
                ik_heads = indexer_keys.shape[1]
                ik_dim = indexer_keys.shape[3]
                new_ik = mx.zeros((B, ik_heads, alloc, ik_dim), indexer_keys.dtype)
            else:
                new_ik = None

            if self.keys is not None:
                if prev % self.step != 0:
                    self.keys = self.keys[..., :prev, :]
                    self.values = self.values[..., :prev, :]
                    if self.indexer_keys is not None:
                        self.indexer_keys = self.indexer_keys[..., :prev, :]
                self.keys = mx.concatenate([self.keys, new_k], axis=2)
                self.values = mx.concatenate([self.values, new_v], axis=2)
                if new_ik is not None:
                    if self.indexer_keys is not None:
                        self.indexer_keys = mx.concatenate(
                            [self.indexer_keys, new_ik], axis=2
                        )
                    else:
                        pad_prev = mx.zeros(
                            (B, new_ik.shape[1], prev, new_ik.shape[3]),
                            new_ik.dtype,
                        )
                        self.indexer_keys = mx.concatenate([pad_prev, new_ik], axis=2)
            else:
                self.keys = new_k
                self.values = new_v
                self.indexer_keys = new_ik

        self.offset = self.offset + num_steps
        self._idx += num_steps
        self.keys[..., prev : self._idx, :] = keys
        self.values[..., prev : self._idx, :] = values
        if indexer_keys is not None:
            if self.indexer_keys is None:
                B, ik_heads, _, ik_dim = indexer_keys.shape
                self.indexer_keys = mx.zeros(
                    (B, ik_heads, self.keys.shape[2], ik_dim), indexer_keys.dtype
                )
            self.indexer_keys[..., prev : self._idx, :] = indexer_keys
        return self.fetch()

    def fetch(self) -> Tuple[mx.array, mx.array, Optional[mx.array]]:
        if self.keys is None:
            raise ValueError("BatchDSAKVCache is empty")
        k = self.keys[..., : self._idx, :]
        v = self.values[..., : self._idx, :]
        ik = (
            self.indexer_keys[..., : self._idx, :]
            if self.indexer_keys is not None
            else None
        )
        return k, v, ik

    def keys_and_values(self) -> Tuple[mx.array, mx.array]:
        k, v, _ = self.fetch()
        return k, v

    def prepare(self, *, left_padding=None, lengths=None, right_padding=None):
        del lengths
        if left_padding is not None:
            if self.keys is not None:
                raise ValueError(
                    "Left padding can only be added to an empty BatchDSAKVCache"
                )
            left_padding_arr = mx.array(left_padding)
            self.left_padding = self.left_padding + left_padding_arr
            self.offset = self.offset - left_padding_arr

        if right_padding is not None and max(right_padding) > 0:
            self._right_padding = mx.array(right_padding)

    def finalize(self):
        if self._right_padding is not None:
            padding = self._right_padding
            if self.keys is not None:
                self.keys = dynamic_roll(self.keys, padding[:, None], axis=2)
                self.values = dynamic_roll(self.values, padding[:, None], axis=2)
                if self.indexer_keys is not None:
                    self.indexer_keys = dynamic_roll(
                        self.indexer_keys, padding[:, None], axis=2
                    )
            self.offset = self.offset - padding
            self.left_padding = self.left_padding + padding
            self._right_padding = None

    @property
    def state(self):
        if self.keys is None:
            return (None, None, None, self.offset, self.left_padding)
        k, v, ik = self.fetch()
        return (k, v, ik, self.offset, self.left_padding)

    @state.setter
    def state(self, v):
        if len(v) == 5:
            keys, values, indexer_keys, offset, left_padding = v
            idx = int(keys.shape[2]) if keys is not None else 0
        elif len(v) == 6:
            keys, values, indexer_keys, offset, left_padding, idx = v
            idx = int(idx)
        else:
            raise ValueError(
                f"Expected 5- or 6-tuple for BatchDSAKVCache.state, got {len(v)}"
            )
        self.keys = keys
        self.values = values
        self.indexer_keys = indexer_keys
        self.offset = offset
        self.left_padding = left_padding
        self._idx = idx
        self._right_padding = None

    @property
    def meta_state(self):
        return (self._idx,)

    @meta_state.setter
    def meta_state(self, v):
        if v:
            self._idx = int(v[0])

    def is_trimmable(self) -> bool:
        return True

    def trim(self, n: int) -> int:
        n = min(self._idx, n)
        self._idx -= n
        self.offset = self.offset - n
        return n

    def make_mask(self, N: int, return_array: bool = False, **kwargs):
        del return_array
        return create_causal_mask(
            N, offset=self._idx, left_padding=self.left_padding, **kwargs
        )

    def filter(self, batch_indices):
        if self.keys is not None:
            self.keys = self.keys[batch_indices]
            self.values = self.values[batch_indices]
            if self.indexer_keys is not None:
                self.indexer_keys = self.indexer_keys[batch_indices]
        self.offset = self.offset[batch_indices]
        self.left_padding = self.left_padding[batch_indices]

        min_left_pad = min(self.left_padding.tolist())
        if min_left_pad > 0:
            if self.keys is not None:
                self.keys = self.keys[..., min_left_pad:, :]
                self.values = self.values[..., min_left_pad:, :]
                if self.indexer_keys is not None:
                    self.indexer_keys = self.indexer_keys[..., min_left_pad:, :]
            self._idx -= min_left_pad
            self.left_padding = self.left_padding - min_left_pad

    def extend(self, other: "BatchDSAKVCache"):
        if self.keys is None and other.keys is None:
            self.left_padding = mx.concatenate([self.left_padding, other.left_padding])
            self.offset = mx.concatenate([self.offset, other.offset])
            return

        max_idx = max(self._idx, other._idx)
        L1 = self.keys.shape[2] if self.keys is not None else 0
        L2 = other.keys.shape[2] if other.keys is not None else 0
        max_size = max(L1, L2)

        ref = self if self.keys is not None else other
        assert ref.keys is not None and ref.values is not None
        H = ref.keys.shape[1]
        D = ref.keys.shape[3]
        M = ref.values.shape[3]
        dtype = ref.keys.dtype

        ik_ref = (
            self.indexer_keys
            if self.indexer_keys is not None
            else other.indexer_keys
        )
        has_ik = ik_ref is not None
        if has_ik:
            H_ik = ik_ref.shape[1]
            D_ik = ik_ref.shape[3]
            ik_dtype = ik_ref.dtype

        def pad(c: "BatchDSAKVCache"):
            k, v, ik = c.keys, c.values, c.indexer_keys
            Bc = c.offset.shape[0]
            if k is None:
                k = mx.zeros((Bc, H, 0, D), dtype=dtype)
                v = mx.zeros((Bc, H, 0, M), dtype=dtype)
            if has_ik and ik is None:
                ik = mx.zeros((Bc, H_ik, k.shape[2], D_ik), dtype=ik_dtype)
            left = max_idx - c._idx
            right = max_size - k.shape[2] - left
            if right < 0:
                k = k[..., :right, :]
                v = v[..., :right, :]
                if has_ik:
                    ik = ik[..., :right, :]
                right = 0
            if left != 0 or right != 0:
                pad_width = [(0, 0), (0, 0), (left, right), (0, 0)]
                k = mx.pad(k, pad_width)
                v = mx.pad(v, pad_width)
                if has_ik:
                    ik = mx.pad(ik, pad_width)
            left_padding = c.left_padding + left
            return k, v, ik, c.offset, left_padding

        p1 = pad(self)
        p2 = pad(other)
        self.keys = mx.concatenate([p1[0], p2[0]], axis=0)
        self.values = mx.concatenate([p1[1], p2[1]], axis=0)
        if has_ik:
            self.indexer_keys = mx.concatenate([p1[2], p2[2]], axis=0)
        else:
            self.indexer_keys = None
        self.offset = mx.concatenate([p1[3], p2[3]], axis=0)
        self.left_padding = mx.concatenate([p1[4], p2[4]], axis=0)
        self._idx = max_idx

    def extract(self, idx: int) -> DSAKVCache:
        cache = DSAKVCache()
        if self.keys is None or self._idx == 0:
            return cache
        mx.eval(self.left_padding)
        padding = int(self.left_padding.tolist()[idx])
        cache.keys = mx.contiguous(self.keys[idx : idx + 1, :, padding : self._idx])
        cache.values = mx.contiguous(
            self.values[idx : idx + 1, :, padding : self._idx]
        )
        if self.indexer_keys is not None:
            cache.indexer_keys = mx.contiguous(
                self.indexer_keys[idx : idx + 1, :, padding : self._idx]
            )
        cache.offset = int(cache.keys.shape[2])
        return cache

    @classmethod
    def merge(cls, caches: List[DSAKVCache]) -> "BatchDSAKVCache":
        lengths = [c.size() for c in caches]
        max_length = max(lengths)
        if max_length == 0:
            return cls([0] * len(caches))

        padding = [max_length - length for length in lengths]
        B = len(caches)
        non_empty = [c for c in caches if c.keys is not None and c.offset > 0]
        H = max(c.keys.shape[1] for c in non_empty)
        Dk = max(c.keys.shape[3] for c in non_empty)
        Dv = max(c.values.shape[3] for c in non_empty)
        dt = non_empty[0].keys.dtype

        keys = mx.zeros((B, H, max_length, Dk), dtype=dt)
        values = mx.zeros((B, H, max_length, Dv), dtype=dt)

        ik_non_empty = [c for c in non_empty if c.indexer_keys is not None]
        indexer_keys = None
        if ik_non_empty:
            H_ik = max(c.indexer_keys.shape[1] for c in ik_non_empty)
            D_ik = max(c.indexer_keys.shape[3] for c in ik_non_empty)
            ik_dt = ik_non_empty[0].indexer_keys.dtype
            indexer_keys = mx.zeros((B, H_ik, max_length, D_ik), dtype=ik_dt)

        for i, (p, c) in enumerate(zip(padding, caches)):
            if c.keys is None or c.offset == 0:
                continue
            keys[i : i + 1, :, p : p + c.offset] = c.keys[..., : c.offset, :]
            values[i : i + 1, :, p : p + c.offset] = c.values[..., : c.offset, :]
            if indexer_keys is not None and c.indexer_keys is not None:
                indexer_keys[i : i + 1, :, p : p + c.offset] = c.indexer_keys[
                    ..., : c.offset, :
                ]

        cache = cls(padding)
        cache.keys = keys
        cache.values = values
        cache.indexer_keys = indexer_keys
        cache.offset = cache.offset + max_length
        cache._idx = max_length
        return cache

    def size(self) -> int:
        return self._idx

    def empty(self) -> bool:
        return self.keys is None or self._idx == 0

    @property
    def nbytes(self) -> int:
        if self.keys is None:
            return 0
        total = self.keys.nbytes + self.values.nbytes
        if self.indexer_keys is not None:
            total += self.indexer_keys.nbytes
        return total
