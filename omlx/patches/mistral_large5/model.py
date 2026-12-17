# SPDX-License-Identifier: Apache-2.0
"""MLX model implementation for Mistral 5 / NemoChonk (`mistral_large5`).

Implements the complete architecture of `mistralai/NemoChonk-Nano-95B-A7B-Preview`
and `mistralai/NemoChonk-Flash-422B-A24B-Preview`:
- 3-stream Wide Residual Connections (`WideResidualConnection` / `WideResidualReadout`)
- Hybrid Gated DeltaProduct (`GDP`, 3 Householder updates/token) linear-attention
  blocks (`M`) using MLX's Metal `gated_delta_kernel` via exact 3x-step expansion
- DeepSeek-style Sparse MQA (`*`, NoPE) with Lightning Indexer (`LayerNorm` w/ bias,
  ReLU scoring, top-k sparse selection) and synchronized `DSAKVCache` / `BatchDSAKVCache`
- Non-gated Clamped Squared-ReLU (`relu(16 * tanh(x / 16))^2`) dense FFNs (`-`)
- Shortcut Latent MoE (`E`, pre-mixer shortcut read, FP32 `NORMALIZED_SIGMOID` router
  with score/logit-space load-balancing bias, 512 native OCP MXFP4 routed experts via
  `QuantizedSwitchLinear(mode="mxfp4", group_size=32, bits=4)`, post-mixer shared expert)
- FP32 LM head (`unemb_logits_in_fp32`)
"""

from __future__ import annotations

import re
from functools import lru_cache, partial
from typing import Any, Dict, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.base import (
    create_attention_mask,
    create_causal_mask,
    create_ssm_mask,
)
from mlx_lm.models.cache import ArraysCache
from mlx_lm.models.gated_delta import (
    gated_delta_kernel,
    gated_delta_ops,
    normalize_qk,
)
from mlx_lm.models.switch_layers import (
    QuantizedSwitchLinear,
    SwitchLinear,
    _gather_sort,
    _scatter_unsort,
)

from .cache import BatchDSAKVCache, DSAKVCache
from .config import ModelArgs, blocks_of_sublayers

try:
    from omlx.custom_kernels.attention.gated_delta import (
        gated_delta_pipelined as _gated_delta_pipelined,
        gated_delta_pipelined_supported as _gated_delta_pipelined_supported,
    )
except Exception:  # noqa: BLE001
    _gated_delta_pipelined = None
    _gated_delta_pipelined_supported = None

try:
    from omlx.custom_kernels.sparse_index import fast as _sparse_index_fast
except Exception:  # noqa: BLE001
    _sparse_index_fast = None

try:
    from omlx.custom_kernels.quant_matmul import fast as _quant_matmul_fast
except Exception:  # noqa: BLE001
    _quant_matmul_fast = None

try:
    from omlx.patches.glm_moe_dsa.indexer_nax import (
        indexer_scores_nax as _indexer_scores_nax,
        max_rows_per_call as _nax_max_rows_per_call,
        nax_indexer_available as _nax_indexer_available,
    )
except Exception:  # noqa: BLE001
    _indexer_scores_nax = None
    _nax_max_rows_per_call = None
    _nax_indexer_available = None

_DSA_NATIVE_TOPKS = (512, 2048)
_NAX_INDEXER_MIN_ROWS = 8
_DSA_SPARSE_MICRO_CHUNK = 16
# Below S <= topk * 16 (~32k for topk=2048), Flash SDPA over a chunked bool mask
# beats gathering [B, cL, topk, D] K/V copies by up to 2.5x on M5 Max; above that,
# O(L * topk) gather wins in both speed and memory through 1M context.
_DSA_GATHER_MIN_RATIO = 16
_GDP_PIPELINED_MIN_STEPS = 12
_GDP_SMEM16_MAX_STEPS = 128

_SUBLAYER_RE = re.compile(r"^layers\.(\d+)\.(.+)$")
_CONNECTION_LOGIT_RE = re.compile(
    r"^(attention|ffn|shortcut_moe)"
    r"(?:_connection\.(?:reader\.|writer\.|writer\.discount\.)|_reader\.)"
    r"(read|write|retention)_logit$"
)
_EXPERT_WEIGHT_RE = re.compile(
    r"^model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(w1|w2)\.(weight|weight_scale)$"
)
_DROP_PREFIXES = (
    "mtp_",
    "mtp.",
    "vision_encoder.",
    "patch_merger.",
    "pre_mm_projector_norm.",
    "vision_language_adapter.",
    "mm_embeddings.vision_encoder.",
    "mm_embeddings.patch_merger.",
    "mm_embeddings.pre_mm_projector_norm.",
    "mm_embeddings.vision_language_adapter.",
)

# Chunk query rows for long-context sparse prefill so indexer/mask memory stays bounded.
_DSA_PREFILL_QUERY_CHUNK = 128
# Chunk vocab rows for BF16->FP32 lm_head during large-M prefill to avoid 3.2 GB temps.
_FP32_LINEAR_CHUNK_ROWS = 16384


# ---------------------------------------------------------------------------
# Custom Metal Kernels & Compiled Elementwise Helpers (Apple Silicon decode)
# ---------------------------------------------------------------------------

_METAL_COMMON_HEADER = """
#include <metal_stdlib>
using namespace metal;

template <typename T>
inline float conv4_silu_elem(
    const device T* s0,
    const device T* s1,
    const device T* s2,
    const device T* xn,
    const device T* wc,
    device T* so0,
    device T* so1,
    device T* so2,
    size_t c
) {
    float a0 = float(s0[c]);
    float a1 = float(s1[c]);
    float a2 = float(s2[c]);
    float a3 = float(xn[c]);
    so0[c] = (T)a1;
    so1[c] = (T)a2;
    so2[c] = (T)a3;
    size_t woff = c * 4;
    float acc = a0 * float(wc[woff + 0])
              + a1 * float(wc[woff + 1])
              + a2 * float(wc[woff + 2])
              + a3 * float(wc[woff + 3]);
    float yc = float((T)acc);
    float ys = yc / (1.0f + exp(-yc));
    return float((T)ys);
}

// File-scope OCP E2M1 MXFP4 lookup table in Metal constant memory cache
// (exact IEEE FP32 values, ~2x faster than per-nibble bit-manipulation decode).
constant float E2M1_LUT[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

inline float4 decode_e2m1_4(uint packed16) {
    return float4(
        E2M1_LUT[packed16 & 0xFu],
        E2M1_LUT[(packed16 >> 4) & 0xFu],
        E2M1_LUT[(packed16 >> 8) & 0xFu],
        E2M1_LUT[(packed16 >> 12) & 0xFu]
    );
}
"""


@lru_cache(maxsize=8)
def _get_bf16_gemv_kernel(out_type: str, rows_per_sg: int, n_sg: int):
    """JIT Metal GEMV reading BF16 weights directly with exact FP32 accumulation."""
    src = f"""
    constexpr int R_SG = {rows_per_sg};
    constexpr int N_SG = {n_sg};
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint tg_row = threadgroup_position_in_grid.x;
    const uint m_idx = threadgroup_position_in_grid.y;

    const uint row0 = (tg_row * N_SG + sg) * R_SG;
    if (row0 >= N) return;

    const uint K4 = K >> 2;
    const device vec<InT, 4>* x4 = (const device vec<InT, 4>*)(x + (size_t)m_idx * K);

    const device vec<bfloat, 4>* w_ptrs[R_SG];
    #pragma unroll
    for (int r = 0; r < R_SG; ++r) {{
        uint rr = min(row0 + (uint)r, N - 1u);
        w_ptrs[r] = (const device vec<bfloat, 4>*)(w + (size_t)rr * K);
    }}

    float acc[R_SG];
    #pragma unroll
    for (int r = 0; r < R_SG; ++r) acc[r] = 0.0f;

    for (uint k4 = lane; k4 < K4; k4 += 32) {{
        float4 xv = float4(x4[k4]);
        #pragma unroll
        for (int r = 0; r < R_SG; ++r) {{
            float4 wv = float4(w_ptrs[r][k4]);
            acc[r] = fma(xv.x, wv.x, acc[r]);
            acc[r] = fma(xv.y, wv.y, acc[r]);
            acc[r] = fma(xv.z, wv.z, acc[r]);
            acc[r] = fma(xv.w, wv.w, acc[r]);
        }}
    }}

    #pragma unroll
    for (int r = 0; r < R_SG; ++r) {{
        float sum = simd_sum(acc[r]);
        if (lane == 0 && (row0 + (uint)r) < N) {{
            out[(size_t)m_idx * N + row0 + (uint)r] = ({out_type})sum;
        }}
    }}
    """
    return mx.fast.metal_kernel(
        name=f"ml5_bf16_gemv_{out_type}_r{rows_per_sg}_s{n_sg}",
        input_names=["x", "w"],
        output_names=["out"],
        source=src,
        header=_METAL_COMMON_HEADER,
    )


@lru_cache(maxsize=4)
def _get_bf16_gemv_mr_kernel(out_type: str, rows_per_sg: int = 2, n_sg: int = 4):
    """Unified single-shader multi-row BF16 GEMV for M=2..6 (zero per-M recompile!).

    Reads each weight row once into registers across all M rows with compile-time
    unrolled register accumulators per M branch (hits ~551-555 GB/s on 262k lm_head
    at M=2..5 and ~514 GB/s at M=6 with zero cold JIT recompile when MTP depth varies).
    """

    def _branch(m_val: int) -> str:
        return f"""
        const device vec<InT, 4>* x_ptrs[{m_val}];
        #pragma unroll
        for (int m = 0; m < {m_val}; ++m) {{
            x_ptrs[m] = (const device vec<InT, 4>*)(x + (size_t)m * K);
        }}
        float acc[{m_val}][R_SG];
        #pragma unroll
        for (int m = 0; m < {m_val}; ++m)
            #pragma unroll
            for (int r = 0; r < R_SG; ++r)
                acc[m][r] = 0.0f;
        for (uint k4 = lane; k4 < K4; k4 += 32) {{
            float4 xv[{m_val}];
            #pragma unroll
            for (int m = 0; m < {m_val}; ++m) {{
                xv[m] = float4(x_ptrs[m][k4]);
            }}
            #pragma unroll
            for (int r = 0; r < R_SG; ++r) {{
                float4 wv = float4(w_ptrs[r][k4]);
                #pragma unroll
                for (int m = 0; m < {m_val}; ++m) {{
                    acc[m][r] = fma(xv[m].x, wv.x, acc[m][r]);
                    acc[m][r] = fma(xv[m].y, wv.y, acc[m][r]);
                    acc[m][r] = fma(xv[m].z, wv.z, acc[m][r]);
                    acc[m][r] = fma(xv[m].w, wv.w, acc[m][r]);
                }}
            }}
        }}
        #pragma unroll
        for (int m = 0; m < {m_val}; ++m) {{
            #pragma unroll
            for (int r = 0; r < R_SG; ++r) {{
                float sum = simd_sum(acc[m][r]);
                if (lane == 0 && (row0 + (uint)r) < N) {{
                    out[(size_t)m * N + row0 + (uint)r] = ({out_type})sum;
                }}
            }}
        }}
        """

    src = f"""
    constexpr int R_SG = {rows_per_sg};
    constexpr int N_SG = {n_sg};
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint tg_row = threadgroup_position_in_grid.x;
    const uint M = x_shape[0];

    const uint row0 = (tg_row * N_SG + sg) * R_SG;
    if (row0 >= N) return;

    const uint K4 = K >> 2;
    const device vec<bfloat, 4>* w_ptrs[R_SG];
    #pragma unroll
    for (int r = 0; r < R_SG; ++r) {{
        uint rr = min(row0 + (uint)r, N - 1u);
        w_ptrs[r] = (const device vec<bfloat, 4>*)(w + (size_t)rr * K);
    }}

    if (M == 2) {{ {_branch(2)} }}
    else if (M == 3) {{ {_branch(3)} }}
    else if (M == 4) {{ {_branch(4)} }}
    else if (M == 5) {{ {_branch(5)} }}
    else {{ {_branch(6)} }}
    """
    return mx.fast.metal_kernel(
        name=f"ml5_bf16_gemv_mr_u6_{out_type}_r{rows_per_sg}_s{n_sg}",
        input_names=["x", "w"],
        output_names=["out"],
        source=src,
        header=_METAL_COMMON_HEADER,
    )


def bf16_fp32_linear(x: mx.array, weight: mx.array) -> mx.array:
    """Compute `x.float() @ weight.float().T` without materializing a full FP32 weight copy.

    On Metal GPU for BF16 weights with small batch/decode (`M <= 8`, `K % 32 == 0`),
    dispatches a fused Metal GEMV kernel that streams BF16 weights directly and
    accumulates in exact IEEE FP32 (eliminating the 3.22 GB per-token temporary
    allocation on the 262k vocab `lm_head` and 28 MoE routers). For `2 <= M <= 6`
    (MTP verify windows up to depth 5), uses a single unified single-W-load multi-row
    kernel reading `weight` once into registers across all `M` rows with zero per-M
    shader recompilation.
    """
    N, K = weight.shape
    M = x.size // K if K > 0 else 0
    if (
        weight.dtype == mx.bfloat16
        and weight.ndim == 2
        and M > 0
        and mx.default_device() == mx.gpu
        and mx.metal.is_available()
    ):
        if M <= 8 and K % 32 == 0 and x.dtype in (mx.bfloat16, mx.float16, mx.float32):
            if 2 <= M <= 6:
                r_sg = 2
                n_sg = 4
                rows_per_tg = r_sg * n_sg
                num_tg = (N + rows_per_tg - 1) // rows_per_tg
                kern = _get_bf16_gemv_mr_kernel("float", r_sg, n_sg)
                out = kern(
                    inputs=[mx.contiguous(x.reshape(M, K)), mx.contiguous(weight)],
                    template=[("InT", x.dtype), ("N", N), ("K", K)],
                    grid=(num_tg * n_sg * 32, 1, 1),
                    threadgroup=(n_sg * 32, 1, 1),
                    output_shapes=[(M, N)],
                    output_dtypes=[mx.float32],
                )[0]
                return out.reshape(*x.shape[:-1], N)
            r_sg = 8 if N >= 8192 else 4
            n_sg = 4
            rows_per_tg = r_sg * n_sg
            num_tg = (N + rows_per_tg - 1) // rows_per_tg
            kern = _get_bf16_gemv_kernel("float", r_sg, n_sg)
            out = kern(
                inputs=[mx.contiguous(x.reshape(M, K)), mx.contiguous(weight)],
                template=[("InT", x.dtype), ("N", N), ("K", K)],
                grid=(num_tg * n_sg * 32, M, 1),
                threadgroup=(n_sg * 32, 1, 1),
                output_shapes=[(M, N)],
                output_dtypes=[mx.float32],
            )[0]
            return out.reshape(*x.shape[:-1], N)
        if N >= 32768:
            x32 = x.astype(mx.float32)
            chunks = [
                mx.matmul(
                    x32,
                    weight[s : min(s + _FP32_LINEAR_CHUNK_ROWS, N)].astype(mx.float32).T,
                )
                for s in range(0, N, _FP32_LINEAR_CHUNK_ROWS)
            ]
            return mx.concatenate(chunks, axis=-1)
    return mx.matmul(
        x.astype(mx.float32),
        weight.T if weight.dtype == mx.float32 else weight.astype(mx.float32).T,
    )


def _bf16_gemv_bf16_out(x: mx.array, weight: mx.array) -> mx.array:
    """Fast BF16-weight GEMV returning BF16 for decode (`M <= 4`, `K % 32 == 0`)."""
    N, K = weight.shape
    M = x.size // K
    r_sg, n_sg = 4, 4
    rows_per_tg = r_sg * n_sg
    num_tg = (N + rows_per_tg - 1) // rows_per_tg
    kern = _get_bf16_gemv_kernel("bfloat", r_sg, n_sg)
    out = kern(
        inputs=[mx.contiguous(x.reshape(M, K)), weight],
        template=[("InT", x.dtype), ("N", N), ("K", K)],
        grid=(num_tg * n_sg * 32, M, 1),
        threadgroup=(n_sg * 32, 1, 1),
        output_shapes=[(M, N)],
        output_dtypes=[mx.bfloat16],
    )[0]
    return out.reshape(*x.shape[:-1], N)


@lru_cache(maxsize=1)
def _get_gdp_mega_kernel():
    """Mega-fused T=1 GDP kernel: conv1d(K=4)+silu+shift + L2-norm + decay/beta + 3-step Householder + RMSNormGated."""
    src = """
    constexpr int DV_PER_SG = 8; // 8 simdgroups * 8 dv rows = 64
    const uint lane = thread_index_in_simdgroup;      // 0..31
    const uint sg   = simdgroup_index_in_threadgroup; // 0..7
    const uint h    = threadgroup_position_in_grid.x;
    const uint b    = threadgroup_position_in_grid.y;

    constexpr uint Q_DIM = H * 128;
    constexpr uint K_DIM = H * 3 * 128;
    constexpr uint V_DIM = H * 3 * 64;
    constexpr uint CONV_DIM = Q_DIM + K_DIM + V_DIM;
    constexpr uint OUT_DIM = H * 64;
    constexpr uint PROJ_DIM = CONV_DIM + OUT_DIM + H + H * 3;

    const device InT* p_b   = proj + (size_t)b * PROJ_DIM;
    const device InT* cs_in = conv_st_in + (size_t)b * 3 * CONV_DIM;
    device InT* cs_out      = conv_st_out + (size_t)b * 3 * CONV_DIM;

    const device InT* s0 = cs_in;
    const device InT* s1 = cs_in + CONV_DIM;
    const device InT* s2 = cs_in + 2 * CONV_DIM;
    device InT* so0 = cs_out;
    device InT* so1 = cs_out + CONV_DIM;
    device InT* so2 = cs_out + 2 * CONV_DIM;

    threadgroup float4 qk_s[4][32]; // [0]=q, [1]=k0, [2]=k1, [3]=k2
    threadgroup float  v_s[3][64];  // v0, v1, v2
    threadgroup float  y_s[64];     // readout y

    if (sg < 4) {
        size_t base_c = (sg == 0)
            ? (size_t)h * 128
            : (size_t)Q_DIM + ((size_t)h * 3 + (sg - 1)) * 128;
        size_t c0 = base_c + lane * 4;
        float4 vec4;
        vec4.x = conv4_silu_elem(s0, s1, s2, p_b, conv_w, so0, so1, so2, c0 + 0);
        vec4.y = conv4_silu_elem(s0, s1, s2, p_b, conv_w, so0, so1, so2, c0 + 1);
        vec4.z = conv4_silu_elem(s0, s1, s2, p_b, conv_w, so0, so1, so2, c0 + 2);
        vec4.w = conv4_silu_elem(s0, s1, s2, p_b, conv_w, so0, so1, so2, c0 + 3);

        float ss = simd_sum(dot(vec4, vec4));
        float scale = rsqrt(ss + 1e-6f);
        if (sg == 0) scale *= 0.08838834764831845f; // 128**-0.5
        qk_s[sg][lane] = float4(vec<InT, 4>(vec4 * scale));
    } else if (sg < 7) {
        uint r = sg - 4;
        size_t base_v = (size_t)Q_DIM + K_DIM + ((size_t)h * 3 + r) * 64;
        v_s[r][lane]      = conv4_silu_elem(s0, s1, s2, p_b, conv_w, so0, so1, so2, base_v + lane);
        v_s[r][lane + 32] = conv4_silu_elem(s0, s1, s2, p_b, conv_w, so0, so1, so2, base_v + lane + 32);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 qv  = qk_s[0][lane];
    float4 k0v = qk_s[1][lane];
    float4 k1v = qk_s[2][lane];
    float4 k2v = qk_s[3][lane];

    const uint DECAY_OFF = CONV_DIM + OUT_DIM;
    const uint BETA_OFF  = DECAY_OFF + H;
    float dl = float(p_b[DECAY_OFF + h]) + dt_bias[h];
    float sp = (dl > 20.0f) ? dl : log(1.0f + exp(dl));
    float log_g = -exp(A_log[h]) * sp;
    if (HAS_LB) {
        log_g = max(log_g, params[0]);
    }
    float g = exp(log_g);

    float b0 = 1.0f / (1.0f + exp(-float(p_b[BETA_OFF + h * 3 + 0])));
    float b1 = 1.0f / (1.0f + exp(-float(p_b[BETA_OFF + h * 3 + 1])));
    float b2 = 1.0f / (1.0f + exp(-float(p_b[BETA_OFF + h * 3 + 2])));

    const size_t st_head = ((size_t)b * H + h) * 64 * 128;
    const device float4* s_in4  = (const device float4*)(ssm_st_in  + st_head);
    device float4*       s_out4 = (device float4*)(ssm_st_out + st_head);

    const uint dv0 = sg * DV_PER_SG;
    #pragma unroll
    for (int r = 0; r < DV_PER_SG; ++r) {
        uint dv = dv0 + (uint)r;
        size_t row_off = (size_t)dv * 32 + lane;
        float4 sv = s_in4[row_off] * g;

        float vp0 = simd_sum(dot(sv, k0v));
        sv = fma(float4((v_s[0][dv] - vp0) * b0), k0v, sv);

        float vp1 = simd_sum(dot(sv, k1v));
        sv = fma(float4((v_s[1][dv] - vp1) * b1), k1v, sv);

        float vp2 = simd_sum(dot(sv, k2v));
        sv = fma(float4((v_s[2][dv] - vp2) * b2), k2v, sv);

        s_out4[row_off] = sv;

        float yv = simd_sum(dot(sv, qv));
        if (lane == 0) {
            y_s[dv] = float((InT)yv);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        const device InT* gate_h = p_b + CONV_DIM + h * 64;
        const device InT* nw_h   = o_norm_w + h * 64;
        device InT* out_h        = out + (size_t)b * OUT_DIM + h * 64;

        uint i0 = lane;
        uint i1 = lane + 32;
        float g0 = float(gate_h[i0]);
        float g1 = float(gate_h[i1]);
        float x0 = float((InT)(y_s[i0] * (g0 / (1.0f + exp(-g0)))));
        float x1 = float((InT)(y_s[i1] * (g1 / (1.0f + exp(-g1)))));

        float ss = simd_sum(x0 * x0 + x1 * x1);
        float inv_rms = rsqrt(ss * (1.0f / 64.0f) + params[1]);

        out_h[i0] = (InT)(x0 * inv_rms * float(nw_h[i0]));
        out_h[i1] = (InT)(x1 * inv_rms * float(nw_h[i1]));
    }
    """
    return mx.fast.metal_kernel(
        name="ml5_gdp_t1_mega_fused",
        input_names=[
            "proj",
            "conv_st_in",
            "conv_w",
            "A_log",
            "dt_bias",
            "o_norm_w",
            "ssm_st_in",
            "params",
        ],
        output_names=["out", "conv_st_out", "ssm_st_out"],
        source=src,
        header=_METAL_COMMON_HEADER,
    )


@lru_cache(maxsize=1)
def _get_gdp_mega_mt_kernel():
    """Runtime-T multi-token (T=2..6) mega-fused GDP kernel for MTP verify windows.

    Uses runtime `T_STEPS = proj_shape[1]` (single compiled shader across all
    verify window lengths — zero cold JIT recompile when MTP depth varies).
    Loads `ssm_state`, `conv_state`, `conv_w`, `A_log`, `dt_bias`, and `o_norm_w`
    once into registers and loops `t = 0..T_STEPS-1` executing conv1d+silu+shift,
    L2-norm, decay/beta, 3-step Householder update, and RMSNormGated in 1 dispatch.
    """
    src = """
    constexpr int DV_PER_SG = 8; // 8 simdgroups * 8 dv rows = 64
    const uint lane = thread_index_in_simdgroup;      // 0..31
    const uint sg   = simdgroup_index_in_threadgroup; // 0..7
    const uint h    = threadgroup_position_in_grid.x;
    const uint b    = threadgroup_position_in_grid.y;
    const uint T_STEPS = proj_shape[1];

    constexpr uint Q_DIM = H * 128;
    constexpr uint K_DIM = H * 3 * 128;
    constexpr uint V_DIM = H * 3 * 64;
    constexpr uint CONV_DIM = Q_DIM + K_DIM + V_DIM;
    constexpr uint OUT_DIM = H * 64;
    constexpr uint PROJ_DIM = CONV_DIM + OUT_DIM + H + H * 3;
    constexpr uint DECAY_OFF = CONV_DIM + OUT_DIM;
    constexpr uint BETA_OFF  = DECAY_OFF + H;

    const device InT* cs_in = conv_st_in + (size_t)b * 3 * CONV_DIM;
    device InT* cs_out      = conv_st_out + (size_t)b * 3 * CONV_DIM;

    const device InT* s0_init = cs_in;
    const device InT* s1_init = cs_in + CONV_DIM;
    const device InT* s2_init = cs_in + 2 * CONV_DIM;
    device InT* so0 = cs_out;
    device InT* so1 = cs_out + CONV_DIM;
    device InT* so2 = cs_out + 2 * CONV_DIM;

    const size_t st_head = ((size_t)b * H + h) * 64 * 128;
    const device float4* s_in4  = (const device float4*)(ssm_st_in  + st_head);
    device float4*       s_out4 = (device float4*)(ssm_st_out + st_head);
    const uint dv0 = sg * DV_PER_SG;
    float4 sv[DV_PER_SG];
    #pragma unroll
    for (int r = 0; r < DV_PER_SG; ++r) {
        sv[r] = s_in4[(size_t)(dv0 + (uint)r) * 32 + lane];
    }

    float cs0_4[4], cs1_4[4], cs2_4[4];
    float cw_4[4][4];
    size_t c0_qk = 0;
    float cs0_v0 = 0.0f, cs1_v0 = 0.0f, cs2_v0 = 0.0f;
    float cs0_v1 = 0.0f, cs1_v1 = 0.0f, cs2_v1 = 0.0f;
    float cw_v0[4], cw_v1[4];
    size_t cv0 = 0, cv1 = 0;

    if (sg < 4) {
        size_t base_c = (sg == 0)
            ? (size_t)h * 128
            : (size_t)Q_DIM + ((size_t)h * 3 + (sg - 1)) * 128;
        c0_qk = base_c + lane * 4;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            size_t c = c0_qk + j;
            cs0_4[j] = float(s0_init[c]);
            cs1_4[j] = float(s1_init[c]);
            cs2_4[j] = float(s2_init[c]);
            size_t wo = c * 4;
            cw_4[j][0] = float(conv_w[wo + 0]);
            cw_4[j][1] = float(conv_w[wo + 1]);
            cw_4[j][2] = float(conv_w[wo + 2]);
            cw_4[j][3] = float(conv_w[wo + 3]);
        }
    } else if (sg < 7) {
        uint r = sg - 4;
        size_t base_v = (size_t)Q_DIM + K_DIM + ((size_t)h * 3 + r) * 64;
        cv0 = base_v + lane;
        cv1 = base_v + lane + 32;
        cs0_v0 = float(s0_init[cv0]); cs1_v0 = float(s1_init[cv0]); cs2_v0 = float(s2_init[cv0]);
        cs0_v1 = float(s0_init[cv1]); cs1_v1 = float(s1_init[cv1]); cs2_v1 = float(s2_init[cv1]);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            cw_v0[j] = float(conv_w[cv0 * 4 + j]);
            cw_v1[j] = float(conv_w[cv1 * 4 + j]);
        }
    }

    const float a_exp = exp(A_log[h]);
    const float dt_b  = dt_bias[h];
    float nw0 = 0.0f, nw1 = 0.0f;
    if (sg == 0) {
        const device InT* nw_h = o_norm_w + h * 64;
        nw0 = float(nw_h[lane]);
        nw1 = float(nw_h[lane + 32]);
    }

    threadgroup float4 qk_s[4][32];
    threadgroup float  v_s[3][64];
    threadgroup float  y_s[64];

    for (uint t = 0; t < T_STEPS; ++t) {
        const device InT* p_bt = proj + ((size_t)b * T_STEPS + t) * PROJ_DIM;

        if (sg < 4) {
            float vals[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float a3 = float(p_bt[c0_qk + j]);
                float acc = cs0_4[j] * cw_4[j][0]
                          + cs1_4[j] * cw_4[j][1]
                          + cs2_4[j] * cw_4[j][2]
                          + a3       * cw_4[j][3];
                cs0_4[j] = cs1_4[j];
                cs1_4[j] = cs2_4[j];
                cs2_4[j] = a3;
                float yc = float((InT)acc);
                float ys = yc / (1.0f + exp(-yc));
                vals[j] = float((InT)ys);
            }
            float4 vec4 = float4(vals[0], vals[1], vals[2], vals[3]);
            float ss = simd_sum(dot(vec4, vec4));
            float scale = rsqrt(ss + 1e-6f);
            if (sg == 0) scale *= 0.08838834764831845f; // 128**-0.5
            qk_s[sg][lane] = float4(vec<InT, 4>(vec4 * scale));
        } else if (sg < 7) {
            uint r = sg - 4;
            float a3_0 = float(p_bt[cv0]);
            float acc0 = cs0_v0 * cw_v0[0] + cs1_v0 * cw_v0[1] + cs2_v0 * cw_v0[2] + a3_0 * cw_v0[3];
            cs0_v0 = cs1_v0; cs1_v0 = cs2_v0; cs2_v0 = a3_0;
            float yc0 = float((InT)acc0);
            v_s[r][lane] = float((InT)(yc0 / (1.0f + exp(-yc0))));

            float a3_1 = float(p_bt[cv1]);
            float acc1 = cs0_v1 * cw_v1[0] + cs1_v1 * cw_v1[1] + cs2_v1 * cw_v1[2] + a3_1 * cw_v1[3];
            cs0_v1 = cs1_v1; cs1_v1 = cs2_v1; cs2_v1 = a3_1;
            float yc1 = float((InT)acc1);
            v_s[r][lane + 32] = float((InT)(yc1 / (1.0f + exp(-yc1))));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float4 qv  = qk_s[0][lane];
        float4 k0v = qk_s[1][lane];
        float4 k1v = qk_s[2][lane];
        float4 k2v = qk_s[3][lane];

        float dl = float(p_bt[DECAY_OFF + h]) + dt_b;
        float sp = (dl > 20.0f) ? dl : log(1.0f + exp(dl));
        float log_g = -a_exp * sp;
        if (HAS_LB) {
            log_g = max(log_g, params[0]);
        }
        float g = exp(log_g);

        float b0 = 1.0f / (1.0f + exp(-float(p_bt[BETA_OFF + h * 3 + 0])));
        float b1 = 1.0f / (1.0f + exp(-float(p_bt[BETA_OFF + h * 3 + 1])));
        float b2 = 1.0f / (1.0f + exp(-float(p_bt[BETA_OFF + h * 3 + 2])));

        #pragma unroll
        for (int r = 0; r < DV_PER_SG; ++r) {
            uint dv = dv0 + (uint)r;
            float4 s = sv[r] * g;
            float vp0 = simd_sum(dot(s, k0v));
            s = fma(float4((v_s[0][dv] - vp0) * b0), k0v, s);
            float vp1 = simd_sum(dot(s, k1v));
            s = fma(float4((v_s[1][dv] - vp1) * b1), k1v, s);
            float vp2 = simd_sum(dot(s, k2v));
            s = fma(float4((v_s[2][dv] - vp2) * b2), k2v, s);
            sv[r] = s;

            float yv = simd_sum(dot(s, qv));
            if (lane == 0) {
                y_s[dv] = float((InT)yv);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0) {
            const device InT* gate_h = p_bt + CONV_DIM + h * 64;
            device InT* out_h = out + ((size_t)b * T_STEPS + t) * OUT_DIM + h * 64;
            uint i0 = lane;
            uint i1 = lane + 32;
            float g0 = float(gate_h[i0]);
            float g1 = float(gate_h[i1]);
            float x0 = float((InT)(y_s[i0] * (g0 / (1.0f + exp(-g0)))));
            float x1 = float((InT)(y_s[i1] * (g1 / (1.0f + exp(-g1)))));
            float ss = simd_sum(x0 * x0 + x1 * x1);
            float inv_rms = rsqrt(ss * (1.0f / 64.0f) + params[1]);
            out_h[i0] = (InT)(x0 * inv_rms * nw0);
            out_h[i1] = (InT)(x1 * inv_rms * nw1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (int r = 0; r < DV_PER_SG; ++r) {
        s_out4[(size_t)(dv0 + (uint)r) * 32 + lane] = sv[r];
    }
    if (sg < 4) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            size_t c = c0_qk + j;
            so0[c] = (InT)cs0_4[j];
            so1[c] = (InT)cs1_4[j];
            so2[c] = (InT)cs2_4[j];
        }
    } else if (sg < 7) {
        so0[cv0] = (InT)cs0_v0; so1[cv0] = (InT)cs1_v0; so2[cv0] = (InT)cs2_v0;
        so0[cv1] = (InT)cs0_v1; so1[cv1] = (InT)cs1_v1; so2[cv1] = (InT)cs2_v1;
    }
    """
    return mx.fast.metal_kernel(
        name="ml5_gdp_mt_mega_fused",
        input_names=[
            "proj",
            "conv_st_in",
            "conv_w",
            "A_log",
            "dt_bias",
            "o_norm_w",
            "ssm_st_in",
            "params",
        ],
        output_names=["out", "conv_st_out", "ssm_st_out"],
        source=src,
        header=_METAL_COMMON_HEADER,
    )


@lru_cache(maxsize=1)
def _get_gdp_prefill16_kernel():
    """16-row smem-staged 8-lane register-resident T>1 GDP prefill Metal kernel.

    Stages L2-normalized [q, k0, k1, k2] once per 16 value rows in threadgroup memory
    (4 simdgroups = 128 threads) and executes R=3 Householder updates + readout in
    registers without 3x step expansion (`q_zeros`/`g_ones`/`swapaxes`).
    """
    src = """
    // Grid: (128, DV/16, B*HV), threadgroup: (128, 1, 1)
    const uint sg = simdgroup_index_in_threadgroup;   // 0..3
    const uint lane = thread_index_in_simdgroup;      // 0..31
    const uint row_in_sg = lane >> 3;                 // 0..3
    const uint rlane = lane & 7;                      // 0..7
    const uint v_row = threadgroup_position_in_grid.y * 16 + sg * 4 + row_in_sg;
    const uint bh = threadgroup_position_in_grid.z;

    const uint T = q_shape[1];
    const uint HV = q_shape[2];
    const uint B_HV = q_shape[0] * HV;
    if (bh >= B_HV) return;

    const uint b = bh / HV;
    const uint h = bh % HV;

    const size_t state_row_off = ((size_t)bh * DV + v_row) * DK;
    float s[K_PER_LANE];
    #pragma unroll
    for (uint c = 0; c < K_CHUNKS; ++c) {
        const size_t base = state_row_off + c * 32 + rlane * 4;
        float4 sv = *((const device float4*)(state_in + base));
        s[c * 4 + 0] = sv.x;
        s[c * 4 + 1] = sv.y;
        s[c * 4 + 2] = sv.z;
        s[c * 4 + 3] = sv.w;
    }

    threadgroup float4 qk_s[4][32]; // [0]=q, [1..3]=k0..k2 (DK=128)
    const float q_scale = rsqrt(float(DK));
    const float eps = 1e-6f;

    for (uint t = 0; t < T; ++t) {
        const size_t bth = ((size_t)b * T + t) * HV + h;
        if (HAS_MASK && !mask[(size_t)b * T + t]) {
            if (rlane == 0) {
                y[bth * DV + v_row] = T_IO(0.0f);
            }
            continue;
        }

        {
            const device vec<T_IO, 4>* src4 = (sg == 0)
                ? (const device vec<T_IO, 4>*)(q + bth * DK)
                : (const device vec<T_IO, 4>*)(k + (bth * H_STEPS + (sg - 1)) * DK);
            float4 v4 = float4(src4[lane]);
            float sq = simd_sum(dot(v4, v4));
            float inv = rsqrt(sq + eps);
            if (sg == 0) inv *= q_scale;
            qk_s[sg][lane] = v4 * inv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float g_val = g[bth];
        #pragma unroll
        for (uint ki = 0; ki < K_PER_LANE; ++ki) {
            s[ki] *= g_val;
        }

        #pragma unroll
        for (uint m = 0; m < H_STEPS; ++m) {
            const size_t bthm = bth * H_STEPS + m;
            float kv[K_PER_LANE];
            float pred = 0.0f;
            #pragma unroll
            for (uint c = 0; c < K_CHUNKS; ++c) {
                float4 k4 = qk_s[m + 1][c * 8 + rlane];
                kv[c * 4 + 0] = k4.x;
                kv[c * 4 + 1] = k4.y;
                kv[c * 4 + 2] = k4.z;
                kv[c * 4 + 3] = k4.w;
                pred = fma(s[c * 4 + 0], k4.x, pred);
                pred = fma(s[c * 4 + 1], k4.y, pred);
                pred = fma(s[c * 4 + 2], k4.z, pred);
                pred = fma(s[c * 4 + 3], k4.w, pred);
            }
            pred += simd_shuffle_xor(pred, 4);
            pred += simd_shuffle_xor(pred, 2);
            pred += simd_shuffle_xor(pred, 1);

            float delta = beta[bthm] * (float(v[bthm * DV + v_row]) - pred);
            #pragma unroll
            for (uint ki = 0; ki < K_PER_LANE; ++ki) {
                s[ki] = fma(delta, kv[ki], s[ki]);
            }
        }

        float acc = 0.0f;
        #pragma unroll
        for (uint c = 0; c < K_CHUNKS; ++c) {
            float4 q4 = qk_s[0][c * 8 + rlane];
            acc = fma(s[c * 4 + 0], q4.x, acc);
            acc = fma(s[c * 4 + 1], q4.y, acc);
            acc = fma(s[c * 4 + 2], q4.z, acc);
            acc = fma(s[c * 4 + 3], q4.w, acc);
        }
        acc += simd_shuffle_xor(acc, 4);
        acc += simd_shuffle_xor(acc, 2);
        acc += simd_shuffle_xor(acc, 1);
        if (rlane == 0) {
            y[bth * DV + v_row] = T_IO(acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint c = 0; c < K_CHUNKS; ++c) {
        const size_t base = state_row_off + c * 32 + rlane * 4;
        *((device float4*)(state_out + base)) = float4(
            s[c * 4 + 0], s[c * 4 + 1], s[c * 4 + 2], s[c * 4 + 3]
        );
    }
    """
    return mx.fast.metal_kernel(
        name="ml5_gdp_prefill16_smem",
        input_names=["q", "k", "v", "g", "beta", "state_in", "mask"],
        output_names=["y", "state_out"],
        source=src,
        header=_METAL_COMMON_HEADER,
    )


@lru_cache(maxsize=1)
def _get_wr_read_normed_kernel():
    """Fused 3-stream WideResidual read + RMSNorm in 1 Metal dispatch."""
    src = """
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint m = threadgroup_position_in_grid.x;

    const device InT* st = streams + (size_t)m * 3 * D;
    const float a0 = alpha[0], a1 = alpha[1], a2 = alpha[2];

    float ss = 0.0f;
    for (uint d = tid; d < D; d += 256) {
        float v = float(st[0 * D + d]) * a0
                + float(st[1 * D + d]) * a1
                + float(st[2 * D + d]) * a2;
        float vr = float((OutT)v);
        ss = fma(vr, vr, ss);
    }
    ss = simd_sum(ss);
    threadgroup float sg_ss[8];
    if (lane == 0) sg_ss[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float tot = (lane < 8) ? sg_ss[lane] : 0.0f;
        tot = simd_sum(tot);
        if (lane == 0) sg_ss[0] = rsqrt(tot / float(D) + eps[0]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = sg_ss[0];

    device OutT* o = out + (size_t)m * D;
    for (uint d = tid; d < D; d += 256) {
        float v = float(st[0 * D + d]) * a0
                + float(st[1 * D + d]) * a1
                + float(st[2 * D + d]) * a2;
        float vr = float((OutT)v);
        o[d] = (OutT)(vr * inv_rms * float(norm_w[d]));
    }
    """
    return mx.fast.metal_kernel(
        name="ml5_wr_read_normed_s3",
        input_names=["streams", "alpha", "norm_w", "eps"],
        output_names=["out"],
        source=src,
        header=_METAL_COMMON_HEADER,
    )


@lru_cache(maxsize=1)
def _get_wr_read_pair_normed_kernel():
    """Fused dual 3-stream WideResidual read + RMSNorm (attention + shortcut MoE) in 1 dispatch."""
    src = """
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint m = threadgroup_position_in_grid.x;

    const device InT* st = streams + (size_t)m * 3 * D;
    const float a0 = alpha1[0], a1 = alpha1[1], a2 = alpha1[2];
    const float b0 = alpha2[0], b1 = alpha2[1], b2 = alpha2[2];

    float ss1 = 0.0f, ss2 = 0.0f;
    for (uint d = tid; d < D; d += 256) {
        float s0 = float(st[0 * D + d]);
        float s1 = float(st[1 * D + d]);
        float s2 = float(st[2 * D + d]);
        float v1 = float((OutT)(s0 * a0 + s1 * a1 + s2 * a2));
        float v2 = float((OutT)(s0 * b0 + s1 * b1 + s2 * b2));
        ss1 = fma(v1, v1, ss1);
        ss2 = fma(v2, v2, ss2);
    }
    ss1 = simd_sum(ss1);
    ss2 = simd_sum(ss2);
    threadgroup float sg_ss1[8];
    threadgroup float sg_ss2[8];
    if (lane == 0) {
        sg_ss1[sg] = ss1;
        sg_ss2[sg] = ss2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float t1 = simd_sum((lane < 8) ? sg_ss1[lane] : 0.0f);
        float t2 = simd_sum((lane < 8) ? sg_ss2[lane] : 0.0f);
        if (lane == 0) {
            sg_ss1[0] = rsqrt(t1 / float(D) + eps[0]);
            sg_ss2[0] = rsqrt(t2 / float(D) + eps[1]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv1 = sg_ss1[0];
    const float inv2 = sg_ss2[0];

    device OutT* o1 = out1 + (size_t)m * D;
    device OutT* o2 = out2 + (size_t)m * D;
    for (uint d = tid; d < D; d += 256) {
        float s0 = float(st[0 * D + d]);
        float s1 = float(st[1 * D + d]);
        float s2 = float(st[2 * D + d]);
        float v1 = float((OutT)(s0 * a0 + s1 * a1 + s2 * a2));
        float v2 = float((OutT)(s0 * b0 + s1 * b1 + s2 * b2));
        o1[d] = (OutT)(v1 * inv1 * float(norm_w1[d]));
        o2[d] = (OutT)(v2 * inv2 * float(norm_w2[d]));
    }
    """
    return mx.fast.metal_kernel(
        name="ml5_wr_read_pair_normed_s3",
        input_names=["streams", "alpha1", "norm_w1", "alpha2", "norm_w2", "eps"],
        output_names=["out1", "out2"],
        source=src,
        header=_METAL_COMMON_HEADER,
    )


@lru_cache(maxsize=1)
def _get_wr_write_kernel():
    """Fused 3-stream WideResidual write in 1 Metal dispatch."""
    src = """
    const uint d = thread_position_in_grid.x;
    const uint m = thread_position_in_grid.y;
    if (d >= D) return;
    const size_t sb = (size_t)m * 3 * D;
    const float u = float(update[(size_t)m * D + d]);
    #pragma unroll
    for (uint s = 0; s < 3; ++s) {
        float v = float(streams[sb + s * D + d]) * ret[s] + u * ww[s];
        out[sb + s * D + d] = (InT)v;
    }
    """
    return mx.fast.metal_kernel(
        name="ml5_wr_write_s3",
        input_names=["streams", "update", "ret", "ww"],
        output_names=["out"],
        source=src,
        header=_METAL_COMMON_HEADER,
    )


@lru_cache(maxsize=1)
def _get_wr_write_and_read_normed_kernel():
    """Fused 3-stream WideResidual write + immediate next-branch read_normed in 1 dispatch."""
    src = """
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint m = threadgroup_position_in_grid.x;

    const device InT* st = streams + (size_t)m * 3 * D;
    const device InT* up = update + (size_t)m * D;
    device InT* st_out   = streams_out + (size_t)m * 3 * D;

    const float r0 = ret[0], r1 = ret[1], r2 = ret[2];
    const float w0 = ww[0],  w1 = ww[1],  w2 = ww[2];
    const float a0 = alpha[0], a1 = alpha[1], a2 = alpha[2];

    float ss = 0.0f;
    for (uint d = tid; d < D; d += 256) {
        float u = float(up[d]);
        InT n0 = (InT)(float(st[0 * D + d]) * r0 + u * w0);
        InT n1 = (InT)(float(st[1 * D + d]) * r1 + u * w1);
        InT n2 = (InT)(float(st[2 * D + d]) * r2 + u * w2);
        st_out[0 * D + d] = n0;
        st_out[1 * D + d] = n1;
        st_out[2 * D + d] = n2;
        float v = float((OutT)(float(n0) * a0 + float(n1) * a1 + float(n2) * a2));
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    threadgroup float sg_ss[8];
    if (lane == 0) sg_ss[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float tot = simd_sum((lane < 8) ? sg_ss[lane] : 0.0f);
        if (lane == 0) sg_ss[0] = rsqrt(tot / float(D) + eps[0]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = sg_ss[0];

    device OutT* o = read_out + (size_t)m * D;
    for (uint d = tid; d < D; d += 256) {
        float v = float((OutT)(
            float(st_out[0 * D + d]) * a0
          + float(st_out[1 * D + d]) * a1
          + float(st_out[2 * D + d]) * a2
        ));
        o[d] = (OutT)(v * inv_rms * float(norm_w[d]));
    }
    """
    return mx.fast.metal_kernel(
        name="ml5_wr_write_read_normed_s3",
        input_names=["streams", "update", "ret", "ww", "alpha", "norm_w", "eps"],
        output_names=["streams_out", "read_out"],
        source=src,
        header=_METAL_COMMON_HEADER,
    )


def _is_plain_linear(mod: nn.Module) -> bool:
    return (
        isinstance(mod, nn.Linear)
        and not isinstance(mod, nn.QuantizedLinear)
        and "bias" not in mod
    )


def _is_quant_linear_nobias(mod: nn.Module) -> bool:
    return isinstance(mod, nn.QuantizedLinear) and "bias" not in mod


def _fuse_plain_linears_zero_copy(
    owner: nn.Module,
    cache_attr: str,
    linears: Tuple[nn.Linear, ...],
) -> Optional[mx.array]:
    """Lazily concatenate plain `nn.Linear` weights along axis=0 and slice back zero-copy.

    Keeps `owner.parameters()` 100% unchanged and adds 0 bytes of steady-state RAM.
    Automatically rebuilds if any linear's `.weight` object identity changes.
    """
    if not all(_is_plain_linear(m) for m in linears):
        return None
    dtypes = {m.weight.dtype for m in linears}
    if len(dtypes) != 1:
        return None

    ids = tuple(id(m.weight) for m in linears)
    cached = getattr(owner, cache_attr, None)
    if cached is not None and cached[1] == ids:
        return cached[0]

    fused = mx.concatenate([m.weight for m in linears], axis=0)
    offset = 0
    new_ids = []
    for m in linears:
        rows = m.weight.shape[0]
        sl = fused[offset : offset + rows]
        m.weight = sl
        new_ids.append(id(sl))
        offset += rows
    object.__setattr__(owner, cache_attr, (fused, tuple(new_ids)))
    return fused


def _fuse_quant_linears_zero_copy(
    owner: nn.Module,
    cache_attr: str,
    qlinears: Tuple[nn.QuantizedLinear, ...],
) -> Optional[Tuple[mx.array, mx.array, Optional[mx.array], int, int, str]]:
    """Lazily fuse matching `nn.QuantizedLinear` projections zero-copy (for oQ4e/quantized models)."""
    if not all(_is_quant_linear_nobias(m) for m in qlinears):
        return None
    cfgs = {(m.group_size, m.bits, getattr(m, "mode", "affine")) for m in qlinears}
    if len(cfgs) != 1:
        return None
    has_biases = {("biases" in m and m.biases is not None) for m in qlinears}
    if len(has_biases) != 1:
        return None
    use_biases = next(iter(has_biases))

    ids = tuple(id(m.weight) for m in qlinears)
    cached = getattr(owner, cache_attr, None)
    if cached is not None and cached[1] == ids:
        return cached[0]

    fw = mx.concatenate([m.weight for m in qlinears], axis=0)
    fs = mx.concatenate([m.scales for m in qlinears], axis=0)
    fb = mx.concatenate([m.biases for m in qlinears], axis=0) if use_biases else None
    offset = 0
    new_ids = []
    for m in qlinears:
        rows = m.weight.shape[0]
        sw = fw[offset : offset + rows]
        m.weight = sw
        m.scales = fs[offset : offset + rows]
        if fb is not None:
            m.biases = fb[offset : offset + rows]
        new_ids.append(id(sw))
        offset += rows
    gs, bits, mode = next(iter(cfgs))
    payload = (fw, fs, fb, gs, bits, mode)
    object.__setattr__(owner, cache_attr, (payload, tuple(new_ids)))
    return payload


@lru_cache(maxsize=1)
def _get_bf16_gemv_crelu2_kernel():
    """Fused BF16-weight GEMV + Mistral 5 clamped_relu2 activation for T=1 decode."""
    src = """
    constexpr int R_SG = 4;
    constexpr int N_SG = 4;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint tg_row = threadgroup_position_in_grid.x;
    const uint m_idx = threadgroup_position_in_grid.y;

    const uint row0 = (tg_row * N_SG + sg) * R_SG;
    if (row0 >= N) return;

    const uint K4 = K >> 2;
    const device vec<InT, 4>* x4 = (const device vec<InT, 4>*)(x + (size_t)m_idx * K);

    const device vec<bfloat, 4>* w_ptrs[R_SG];
    #pragma unroll
    for (int r = 0; r < R_SG; ++r) {
        uint rr = min(row0 + (uint)r, N - 1u);
        w_ptrs[r] = (const device vec<bfloat, 4>*)(w + (size_t)rr * K);
    }

    float acc[R_SG] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k4 = lane; k4 < K4; k4 += 32) {
        float4 xv = float4(x4[k4]);
        #pragma unroll
        for (int r = 0; r < R_SG; ++r) {
            float4 wv = float4(w_ptrs[r][k4]);
            acc[r] = fma(xv.x, wv.x, acc[r]);
            acc[r] = fma(xv.y, wv.y, acc[r]);
            acc[r] = fma(xv.z, wv.z, acc[r]);
            acc[r] = fma(xv.w, wv.w, acc[r]);
        }
    }

    const float cs = clamp_scale[0];
    const float inv_c = 1.0f / cs;
    #pragma unroll
    for (int r = 0; r < R_SG; ++r) {
        float val = simd_sum(acc[r]);
        if (lane == 0 && (row0 + (uint)r) < N) {
            float c = cs * tanh(float((bfloat)val) * inv_c);
            bfloat ct = (bfloat)c;
            float cf = max(float(ct), 0.0f);
            out[(size_t)m_idx * N + row0 + (uint)r] = (bfloat)(cf * cf);
        }
    }
    """
    return mx.fast.metal_kernel(
        name="ml5_bf16_gemv_crelu2",
        input_names=["x", "w", "clamp_scale"],
        output_names=["out"],
        source=src,
        header=_METAL_COMMON_HEADER,
    )


@mx.compile
def _route_sigmoid_score_t1(
    logits: mx.array, bias: mx.array, k: int, scale: float
) -> Tuple[mx.array, mx.array]:
    scores = mx.sigmoid(logits)
    keys = scores + bias
    inds = mx.argpartition(keys, kth=-k, axis=-1)[..., -k:]
    weights = mx.take_along_axis(scores, inds, axis=-1)
    weights = weights / mx.sum(weights, axis=-1, keepdims=True)
    return inds, weights * scale


@mx.compile
def _route_sigmoid_logit_t1(
    logits: mx.array, bias: mx.array, k: int, scale: float
) -> Tuple[mx.array, mx.array]:
    scores = mx.sigmoid(logits)
    keys = logits + bias
    inds = mx.argpartition(keys, kth=-k, axis=-1)[..., -k:]
    weights = mx.take_along_axis(scores, inds, axis=-1)
    weights = weights / mx.sum(weights, axis=-1, keepdims=True)
    return inds, weights * scale


@partial(mx.compile, shapeless=True)
def clamped_relu2(x: mx.array, clamp_scale: float = 16.0) -> mx.array:
    """Mistral 5 tanh-clamped squared ReLU: `relu(c * tanh(x.float() / c)).to(x.dtype)^2`."""
    clamped = (clamp_scale * mx.tanh(x.astype(mx.float32) / clamp_scale)).astype(
        x.dtype
    )
    return mx.square(mx.maximum(clamped, 0))


@partial(mx.compile, shapeless=True)
def _rms_norm_gated_compiled(
    x_4d: mx.array,
    gate_4d: mx.array,
    weight_4d: mx.array,
    eps: float,
) -> mx.array:
    gated = (x_4d.astype(mx.float32) * nn.silu(gate_4d.astype(mx.float32))).astype(
        x_4d.dtype
    )
    return mx.fast.rms_norm(gated, None, eps) * weight_4d


@partial(mx.compile, shapeless=True)
def _moe_weighted_sum_compiled(out: mx.array, weights: mx.array) -> mx.array:
    return mx.sum(out.astype(mx.float32) * weights[..., None], axis=-2).astype(out.dtype)


@partial(mx.compile, shapeless=True)
def _indexer_score_compiled(
    iq: mx.array, ik_t: mx.array, iw: mx.array
) -> mx.array:
    dots = mx.maximum(mx.matmul(iq, ik_t).astype(mx.float32), 0.0)
    return mx.sum(dots * iw, axis=1, keepdims=True)


class WideResidualReadout(nn.Module):
    """Static sigmoid-weighted readout from `num_residuals` parallel residual streams."""

    def __init__(self, num_residuals: int = 3) -> None:
        super().__init__()
        self.num_residuals = num_residuals
        self.read_logit = mx.zeros((num_residuals,), dtype=mx.float32)

    def _get_read_alpha(self) -> mx.array:
        rl = self.read_logit
        cached = getattr(self, "_cached_read_alpha", None)
        if cached is not None and cached[1] == id(rl):
            return cached[0]
        alpha = mx.sigmoid(rl.astype(mx.float32))
        object.__setattr__(self, "_cached_read_alpha", (alpha, id(rl)))
        return alpha

    def read(self, streams: mx.array, out_dtype: Optional[mx.Dtype] = None) -> mx.array:
        # streams: [B, T, S, D]
        factors = self._get_read_alpha()
        mixed = mx.sum(streams.astype(mx.float32) * factors[:, None], axis=-2)
        return mixed.astype(out_dtype if out_dtype is not None else streams.dtype)

    def read_normed(self, streams: mx.array, norm: nn.RMSNorm) -> mx.array:
        if (
            self.num_residuals == 3
            and mx.default_device() == mx.gpu
            and mx.metal.is_available()
            and streams.dtype in (mx.bfloat16, mx.float16, mx.float32)
            and norm.weight.dtype in (mx.bfloat16, mx.float16, mx.float32)
        ):
            B, T, _, D = streams.shape
            M = B * T
            eps_arr = getattr(norm, "_ml5_eps_arr", None)
            if eps_arr is None:
                eps_arr = mx.array([float(norm.eps)], dtype=mx.float32)
                object.__setattr__(norm, "_ml5_eps_arr", eps_arr)
            kern = _get_wr_read_normed_kernel()
            out = kern(
                inputs=[
                    mx.contiguous(streams.reshape(M, 3, D)),
                    self._get_read_alpha(),
                    norm.weight,
                    eps_arr,
                ],
                template=[("InT", streams.dtype), ("OutT", norm.weight.dtype), ("D", D)],
                grid=(M * 256, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(M, D)],
                output_dtypes=[norm.weight.dtype],
            )[0]
            return out.reshape(B, T, D)
        return norm(self.read(streams, out_dtype=norm.weight.dtype))


class WideResidualConnection(WideResidualReadout):
    """Reads a sublayer's input from wide streams and writes its output back."""

    def __init__(self, num_residuals: int = 3, max_forget: float = 0.1) -> None:
        super().__init__(num_residuals)
        self.max_forget = float(max_forget)
        self.write_logit = mx.zeros((num_residuals,), dtype=mx.float32)
        self.retention_logit = mx.zeros((num_residuals,), dtype=mx.float32)

    def _get_write_factors(self) -> Tuple[mx.array, mx.array]:
        wl = self.write_logit
        rl = self.retention_logit
        cached = getattr(self, "_cached_write_factors", None)
        key = (id(wl), id(rl))
        if cached is not None and cached[1] == key:
            return cached[0]
        write_w = 2.0 * mx.sigmoid(wl.astype(mx.float32))
        retention = 1.0 - self.max_forget * mx.sigmoid(-rl.astype(mx.float32))
        pair = (retention, write_w)
        object.__setattr__(self, "_cached_write_factors", (pair, key))
        return pair

    def write(self, streams: mx.array, update: mx.array) -> mx.array:
        # streams: [B, T, S, D], update: [B, T, D]
        retention, write_w = self._get_write_factors()
        if (
            self.num_residuals == 3
            and mx.default_device() == mx.gpu
            and mx.metal.is_available()
            and streams.dtype == update.dtype
            and streams.dtype in (mx.bfloat16, mx.float16, mx.float32)
        ):
            B, T, _, D = streams.shape
            M = B * T
            kern = _get_wr_write_kernel()
            tg = min(256, D)
            grid_x = ((D + tg - 1) // tg) * tg
            out = kern(
                inputs=[
                    mx.contiguous(streams.reshape(M, 3, D)),
                    mx.contiguous(update.reshape(M, D)),
                    retention,
                    write_w,
                ],
                template=[("InT", streams.dtype), ("D", D)],
                grid=(grid_x, M, 1),
                threadgroup=(tg, 1, 1),
                output_shapes=[(M, 3, D)],
                output_dtypes=[streams.dtype],
            )[0]
            return out.reshape(B, T, 3, D)
        updated = (
            streams.astype(mx.float32) * retention[:, None]
            + update.astype(mx.float32)[..., None, :] * write_w[:, None]
        )
        return updated.astype(streams.dtype)

    def write_and_read_normed(
        self,
        streams: mx.array,
        update: mx.array,
        next_reader: WideResidualReadout,
        next_norm: nn.RMSNorm,
    ) -> Tuple[mx.array, mx.array]:
        """Fused `streams = self.write(streams, update); h = next_reader.read_normed(streams, next_norm)`."""
        if (
            self.num_residuals == 3
            and next_reader.num_residuals == 3
            and mx.default_device() == mx.gpu
            and mx.metal.is_available()
            and streams.dtype == update.dtype
            and streams.dtype in (mx.bfloat16, mx.float16, mx.float32)
            and next_norm.weight.dtype in (mx.bfloat16, mx.float16, mx.float32)
        ):
            B, T, _, D = streams.shape
            M = B * T
            retention, write_w = self._get_write_factors()
            eps_arr = getattr(next_norm, "_ml5_eps_arr", None)
            if eps_arr is None:
                eps_arr = mx.array([float(next_norm.eps)], dtype=mx.float32)
                object.__setattr__(next_norm, "_ml5_eps_arr", eps_arr)
            kern = _get_wr_write_and_read_normed_kernel()
            streams_out, read_out = kern(
                inputs=[
                    mx.contiguous(streams.reshape(M, 3, D)),
                    mx.contiguous(update.reshape(M, D)),
                    retention,
                    write_w,
                    next_reader._get_read_alpha(),
                    next_norm.weight,
                    eps_arr,
                ],
                template=[
                    ("InT", streams.dtype),
                    ("OutT", next_norm.weight.dtype),
                    ("D", D),
                ],
                grid=(M * 256, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(M, 3, D), (M, D)],
                output_dtypes=[streams.dtype, next_norm.weight.dtype],
            )
            return streams_out.reshape(B, T, 3, D), read_out.reshape(B, T, D)
        streams = self.write(streams, update)
        return streams, next_reader.read_normed(streams, next_norm)


def _wide_residual_read_pair_normed(
    streams: mx.array,
    reader1: WideResidualReadout,
    norm1: nn.RMSNorm,
    reader2: WideResidualReadout,
    norm2: nn.RMSNorm,
) -> Tuple[mx.array, mx.array]:
    """Fused dual WideResidual read+RMSNorm on the same `streams` (mixer + shortcut MoE)."""
    if (
        reader1.num_residuals == 3
        and reader2.num_residuals == 3
        and mx.default_device() == mx.gpu
        and mx.metal.is_available()
        and streams.dtype in (mx.bfloat16, mx.float16, mx.float32)
        and norm1.weight.dtype == norm2.weight.dtype
        and norm1.weight.dtype in (mx.bfloat16, mx.float16, mx.float32)
    ):
        B, T, _, D = streams.shape
        M = B * T
        eps_pair = getattr(reader1, "_ml5_eps_pair", None)
        eps_key = (float(norm1.eps), float(norm2.eps))
        if eps_pair is None or eps_pair[1] != eps_key:
            eps_arr = mx.array([eps_key[0], eps_key[1]], dtype=mx.float32)
            object.__setattr__(reader1, "_ml5_eps_pair", (eps_arr, eps_key))
        else:
            eps_arr = eps_pair[0]
        kern = _get_wr_read_pair_normed_kernel()
        o1, o2 = kern(
            inputs=[
                mx.contiguous(streams.reshape(M, 3, D)),
                reader1._get_read_alpha(),
                norm1.weight,
                reader2._get_read_alpha(),
                norm2.weight,
                eps_arr,
            ],
            template=[
                ("InT", streams.dtype),
                ("OutT", norm1.weight.dtype),
                ("D", D),
            ],
            grid=(M * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(M, D), (M, D)],
            output_dtypes=[norm1.weight.dtype, norm2.weight.dtype],
        )
        return o1.reshape(B, T, D), o2.reshape(B, T, D)
    return (
        reader1.read_normed(streams, norm1),
        reader2.read_normed(streams, norm2),
    )


class MistralRMSNormGated(nn.Module):
    """Mamba2-style gated group RMSNorm with `norm_before_gate=False` and SiLU gate.

    Computes `rms_norm_per_group(x * silu(gate), group_size=head_v_dim, eps) * weight`.
    """

    def __init__(
        self, hidden_size: int, group_size: int, eps: float = 1e-5
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.group_size = group_size
        self.num_groups = hidden_size // group_size
        self.eps = float(eps)
        self.weight = mx.ones((hidden_size,))

    def __call__(self, x: mx.array, gate: mx.array) -> mx.array:
        # x, gate: [B, T, hidden_size]
        B, T, D = x.shape
        out_4d = _rms_norm_gated_compiled(
            x.reshape(B, T, self.num_groups, self.group_size),
            gate.reshape(B, T, self.num_groups, self.group_size),
            self.weight.reshape(1, 1, self.num_groups, self.group_size),
            self.eps,
        )
        return out_4d.reshape(B, T, D)


class ClampedReLU2FeedForward(nn.Module):
    """Non-gated 2-matrix MLP with clamped squared-ReLU activation."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        clamp_scale: float = 16.0,
    ) -> None:
        super().__init__()
        self.clamp_scale = float(clamp_scale)
        self.w1 = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.w2 = nn.Linear(intermediate_size, hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        if (
            x.ndim == 3
            and x.shape[1] == 1
            and x.shape[0] <= 4
            and x.dtype == mx.bfloat16
            and _is_plain_linear(self.w1)
            and self.w1.weight.dtype == mx.bfloat16
            and self.w1.weight.shape[1] % 32 == 0
            and mx.default_device() == mx.gpu
            and mx.metal.is_available()
        ):
            B, _, K = x.shape
            N = self.w1.weight.shape[0]
            cs_arr = getattr(self, "_ml5_cs_arr", None)
            if cs_arr is None:
                cs_arr = mx.array([self.clamp_scale], dtype=mx.float32)
                object.__setattr__(self, "_ml5_cs_arr", cs_arr)
            num_tg = (N + 15) // 16
            kern = _get_bf16_gemv_crelu2_kernel()
            h = kern(
                inputs=[mx.contiguous(x.reshape(B, K)), self.w1.weight, cs_arr],
                template=[("InT", x.dtype), ("N", N), ("K", K)],
                grid=(num_tg * 128, B, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(B, N)],
                output_dtypes=[mx.bfloat16],
            )[0].reshape(B, 1, N)
            return self.w2(h)
        return self.w2(clamped_relu2(self.w1(x), self.clamp_scale))


class MXFP4SwitchLinear(QuantizedSwitchLinear):
    """Zero-allocation-init `QuantizedSwitchLinear` for native OCP MXFP4 checkpoints.

    Avoids allocating 512-expert FP32 random tensors during `Model.__init__` before
    `load_weights` populates the pre-packed `uint32` weights and `uint8` E8M0 scales.
    """

    def __init__(
        self,
        input_dims: int,
        output_dims: int,
        num_experts: int,
        group_size: int = 32,
        bits: int = 4,
    ) -> None:
        nn.Module.__init__(self)
        self.group_size = group_size
        self.bits = bits
        self.mode = "mxfp4"
        self.weight = mx.zeros(
            (num_experts, output_dims, input_dims // 8), dtype=mx.uint32
        )
        self.scales = mx.zeros(
            (num_experts, output_dims, input_dims // group_size), dtype=mx.uint8
        )
        self.biases = None
        self.global_scale = None
        self.freeze()


@lru_cache(maxsize=1)
def _get_moe_group_indices_kernel():
    """Runtime-T grouping of [T, top_k] expert indices (T <= 6, T*top_k <= 64) into deduplicated slots."""
    src = """
    const uint tid = thread_index_in_threadgroup;
    const uint T = inds_shape[0];
    const uint TOPK = inds_shape[1];
    const uint total = T * TOPK;
    if (tid == 0) {
        int n_u = 0;
        int eids[64];
        uint masks[64];
        int slots[64 * 8];
        for (uint i = 0; i < total; ++i) {
            int eid = (int)inds[i];
            uint t = i / TOPK;
            uint tbit = 1u << t;
            int found = -1;
            for (int u = 0; u < n_u; ++u) {
                if (eids[u] == eid && (masks[u] & tbit) == 0u) {
                    found = u;
                    break;
                }
            }
            if (found < 0) {
                found = n_u++;
                eids[found] = eid;
                masks[found] = 0u;
            }
            masks[found] |= tbit;
            slots[found * 8 + t] = (int)i;
        }
        for (uint u = 0; u < total; ++u) {
            if ((int)u < n_u) {
                u_experts[u] = eids[u];
                u_masks[u] = masks[u];
                for (int t = 0; t < 8; ++t) {
                    u_slots[u * 8 + t] = slots[u * 8 + t];
                }
            } else {
                u_experts[u] = -1;
                u_masks[u] = 0u;
                for (int t = 0; t < 8; ++t) {
                    u_slots[u * 8 + t] = 0;
                }
            }
        }
    }
    """
    return mx.fast.metal_kernel(
        name="ml5_moe_group_indices_rt",
        input_names=["inds"],
        output_names=["u_experts", "u_masks", "u_slots"],
        source=src,
        header=_METAL_COMMON_HEADER,
    )


@lru_cache(maxsize=4)
def _get_mxfp4_t1_kernel(apply_crelu2: bool, rows_per_sg: int = 4, n_sg: int = 4):
    """Direct T=1 OCP MXFP4 SwitchMLP GEMV kernel with constant-cache E2M1 LUT & fused clamped_relu2."""
    epilogue = (
        """
        const float cs = clamp_scale[0];
        const float inv_cs = 1.0f / cs;
        #pragma unroll
        for (int r = 0; r < R_SG; ++r) {
            uint rr = row0 + (uint)r;
            float _s = simd_sum(a[r]);
            if (lane == 0 && rr < N) {
                float _c = cs * tanh(float((bfloat)_s) * inv_cs);
                bfloat _ct = (bfloat)_c;
                float _cf = max(float(_ct), 0.0f);
                out[(size_t)slot * N + rr] = (bfloat)(_cf * _cf);
            }
        }
        """
        if apply_crelu2
        else """
        #pragma unroll
        for (int r = 0; r < R_SG; ++r) {
            uint rr = row0 + (uint)r;
            float _s = simd_sum(a[r]);
            if (lane == 0 && rr < N) {
                out[(size_t)slot * N + rr] = (bfloat)_s;
            }
        }
        """
    )
    inputs = (
        ["x", "w", "scales", "inds", "clamp_scale"]
        if apply_crelu2
        else ["x", "w", "scales", "inds"]
    )
    x_off = "0" if apply_crelu2 else "(size_t)slot * K"
    src = f"""
    constexpr int R_SG = {rows_per_sg};
    constexpr int N_SG = {n_sg};
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint tg_row = threadgroup_position_in_grid.x;
    const uint slot = threadgroup_position_in_grid.y;

    const uint row0 = (tg_row * N_SG + sg) * R_SG;
    if (row0 >= N) return;

    const uint eid = inds[slot];
    constexpr uint K8 = K >> 3;
    constexpr uint K32 = K >> 5;
    const size_t w_exp_off = (size_t)eid * N * K8;
    const size_t s_exp_off = (size_t)eid * N * K32;

    const device uint32_t* w_ptrs[R_SG];
    const device uint8_t*  s_ptrs[R_SG];
    #pragma unroll
    for (int r = 0; r < R_SG; ++r) {{
        uint rr = min(row0 + (uint)r, N - 1u);
        w_ptrs[r] = w + w_exp_off + (size_t)rr * K8;
        s_ptrs[r] = scales + s_exp_off + (size_t)rr * K32;
    }}

    float a[R_SG];
    #pragma unroll
    for (int r = 0; r < R_SG; ++r) a[r] = 0.0f;

    const device vec<bfloat, 4>* xp = (const device vec<bfloat, 4>*)(x + {x_off});
    for (uint k8 = lane; k8 < K8; k8 += 32) {{
        uint g = k8 >> 2;
        uint k4 = k8 << 1;
        float4 xlo = float4(xp[k4]), xhi = float4(xp[k4 + 1]);
        #pragma unroll
        for (int r = 0; r < R_SG; ++r) {{
            uint32_t pk = w_ptrs[r][k8];
            float sc = as_type<float>((uint32_t)s_ptrs[r][g] << 23);
            float4 wlo = decode_e2m1_4(pk & 0xFFFFu);
            float4 whi = decode_e2m1_4(pk >> 16);
            a[r] = fma(dot(xlo, wlo) + dot(xhi, whi), sc, a[r]);
        }}
    }}

    {epilogue}
    """
    return mx.fast.metal_kernel(
        name=f"ml5_mxfp4_t1_{'w1' if apply_crelu2 else 'w2'}_r{rows_per_sg}_s{n_sg}",
        input_names=inputs,
        output_names=["out"],
        source=src,
        header=_METAL_COMMON_HEADER,
    )


@lru_cache(maxsize=4)
def _get_mxfp4_dedup_kernel(apply_crelu2: bool, rows_per_sg: int = 4, n_sg: int = 4):
    """Deduplicated multi-token (T=2..6) OCP MXFP4 SwitchMLP GEMV kernel.

    Loads each unique routed expert's packed uint32 weights and uint8 E8M0 scales
    EXACTLY ONCE from DRAM across all 1..6 tokens sharing that expert (cutting
    MXFP4 expert DRAM reads by 15-40% on MTP verify windows), using constant-cache
    E2M1_LUT and fusing clamped_relu2 into the w1 epilogue.
    """
    epilogue = (
        """
        const float cs = clamp_scale[0];
        const float inv_cs = 1.0f / cs;
        #define STORE_OUT(slot_idx, val) { \\
            float _s = simd_sum(val); \\
            if (lane == 0 && rr < N) { \\
                float _c = cs * tanh(float((bfloat)_s) * inv_cs); \\
                bfloat _ct = (bfloat)_c; \\
                float _cf = max(float(_ct), 0.0f); \\
                out[(size_t)(slot_idx) * N + rr] = (bfloat)(_cf * _cf); \\
            } \\
        }
        """
        if apply_crelu2
        else """
        #define STORE_OUT(slot_idx, val) { \\
            float _s = simd_sum(val); \\
            if (lane == 0 && rr < N) { \\
                out[(size_t)(slot_idx) * N + rr] = (bfloat)_s; \\
            } \\
        }
        """
    )
    inputs = (
        ["x", "w", "scales", "u_experts", "u_masks", "u_slots", "clamp_scale"]
        if apply_crelu2
        else ["x", "w", "scales", "u_experts", "u_masks", "u_slots"]
    )
    x_idx_expr = "t" if apply_crelu2 else "slot"

    def _loop_body(cnt: int) -> str:
        loads = "\n".join(
            f"float4 x{c}lo = float4(xp{c}[k4]), x{c}hi = float4(xp{c}[k4 + 1]);"
            for c in range(cnt)
        )
        dots = "\n".join(
            f"a{c}[r] = fma(dot(x{c}lo, wlo) + dot(x{c}hi, whi), sc, a{c}[r]);"
            for c in range(cnt)
        )
        return f"""
        for (uint k8 = lane; k8 < K8; k8 += 32) {{
            uint g = k8 >> 2;
            uint k4 = k8 << 1;
            {loads}
            #pragma unroll
            for (int r = 0; r < R_SG; ++r) {{
                uint32_t pk = w_ptrs[r][k8];
                float sc = as_type<float>((uint32_t)s_ptrs[r][g] << 23);
                float4 wlo = decode_e2m1_4(pk & 0xFFFFu);
                float4 whi = decode_e2m1_4(pk >> 16);
                {dots}
            }}
        }}
        """

    src = f"""
    constexpr int R_SG = {rows_per_sg};
    constexpr int N_SG = {n_sg};
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint tg_row = threadgroup_position_in_grid.x;
    const uint u_idx = threadgroup_position_in_grid.y;

    int eid = u_experts[u_idx];
    if (eid < 0) return;
    uint mask = u_masks[u_idx];
    if (mask == 0u) return;

    const uint row0 = (tg_row * N_SG + sg) * R_SG;
    if (row0 >= N) return;

    int s0 = -1, s1 = -1, s2 = -1, s3 = -1, s4 = -1, s5 = -1;
    int x0 = 0, x1 = 0, x2 = 0, x3 = 0, x4 = 0, x5 = 0;
    int cnt = 0;
    for (int t = 0; t < 6; ++t) {{
        if ((mask >> t) & 1u) {{
            int slot = u_slots[u_idx * 8 + t];
            int xi = {x_idx_expr};
            if (cnt == 0) {{ s0 = slot; x0 = xi; }}
            else if (cnt == 1) {{ s1 = slot; x1 = xi; }}
            else if (cnt == 2) {{ s2 = slot; x2 = xi; }}
            else if (cnt == 3) {{ s3 = slot; x3 = xi; }}
            else if (cnt == 4) {{ s4 = slot; x4 = xi; }}
            else {{ s5 = slot; x5 = xi; }}
            cnt++;
        }}
    }}

    constexpr uint K8 = K >> 3;
    constexpr uint K32 = K >> 5;
    const size_t w_exp_off = (size_t)eid * N * K8;
    const size_t s_exp_off = (size_t)eid * N * K32;

    const device uint32_t* w_ptrs[R_SG];
    const device uint8_t*  s_ptrs[R_SG];
    #pragma unroll
    for (int r = 0; r < R_SG; ++r) {{
        uint rr = min(row0 + (uint)r, N - 1u);
        w_ptrs[r] = w + w_exp_off + (size_t)rr * K8;
        s_ptrs[r] = scales + s_exp_off + (size_t)rr * K32;
    }}

    float a0[R_SG], a1[R_SG], a2[R_SG], a3[R_SG], a4[R_SG], a5[R_SG];
    #pragma unroll
    for (int r = 0; r < R_SG; ++r) {{
        a0[r] = 0.0f; a1[r] = 0.0f; a2[r] = 0.0f;
        a3[r] = 0.0f; a4[r] = 0.0f; a5[r] = 0.0f;
    }}

    const device vec<bfloat, 4>* xp0 = (const device vec<bfloat, 4>*)(x + (size_t)x0 * K);
    const device vec<bfloat, 4>* xp1 = (const device vec<bfloat, 4>*)(x + (size_t)x1 * K);
    const device vec<bfloat, 4>* xp2 = (const device vec<bfloat, 4>*)(x + (size_t)x2 * K);
    const device vec<bfloat, 4>* xp3 = (const device vec<bfloat, 4>*)(x + (size_t)x3 * K);
    const device vec<bfloat, 4>* xp4 = (const device vec<bfloat, 4>*)(x + (size_t)x4 * K);
    const device vec<bfloat, 4>* xp5 = (const device vec<bfloat, 4>*)(x + (size_t)x5 * K);

    if (cnt == 1) {{ {_loop_body(1)} }}
    else if (cnt == 2) {{ {_loop_body(2)} }}
    else if (cnt == 3) {{ {_loop_body(3)} }}
    else if (cnt == 4) {{ {_loop_body(4)} }}
    else if (cnt == 5) {{ {_loop_body(5)} }}
    else {{ {_loop_body(6)} }}

    {epilogue}
    #pragma unroll
    for (int r = 0; r < R_SG; ++r) {{
        uint rr = row0 + (uint)r;
        STORE_OUT(s0, a0[r]);
        if (cnt >= 2) {{ STORE_OUT(s1, a1[r]); }}
        if (cnt >= 3) {{ STORE_OUT(s2, a2[r]); }}
        if (cnt >= 4) {{ STORE_OUT(s3, a3[r]); }}
        if (cnt >= 5) {{ STORE_OUT(s4, a4[r]); }}
        if (cnt >= 6) {{ STORE_OUT(s5, a5[r]); }}
    }}
    #undef STORE_OUT
    """
    return mx.fast.metal_kernel(
        name=f"ml5_mxfp4_dedup6_{'w1' if apply_crelu2 else 'w2'}_r{rows_per_sg}_s{n_sg}",
        input_names=inputs,
        output_names=["out"],
        source=src,
        header=_METAL_COMMON_HEADER,
    )


class MistralSwitchMLP(nn.Module):
    """Non-gated 2-matrix SwitchMLP (`w1`, `w2`) with clamped squared-ReLU."""

    def __init__(
        self,
        input_dims: int,
        hidden_dims: int,
        num_experts: int,
        clamp_scale: float = 16.0,
        mxfp4: bool = True,
    ) -> None:
        super().__init__()
        self.clamp_scale = float(clamp_scale)
        if mxfp4:
            self.w1: nn.Module = MXFP4SwitchLinear(
                input_dims, hidden_dims, num_experts, group_size=32, bits=4
            )
            self.w2: nn.Module = MXFP4SwitchLinear(
                hidden_dims, input_dims, num_experts, group_size=32, bits=4
            )
        else:
            self.w1 = SwitchLinear(input_dims, hidden_dims, num_experts, bias=False)
            self.w2 = SwitchLinear(hidden_dims, input_dims, num_experts, bias=False)

    def __call__(
        self,
        x: mx.array,
        indices: mx.array,
        weights: Optional[mx.array] = None,
    ) -> mx.array:
        # x: [B, T, latent_dim], indices: [B, T, top_k]
        # Fast OCP MXFP4 decode & MTP verify path (B=1, 1 <= T <= 6):
        # - T=1: direct constant-cache LUT MXFP4 GEMV + fused clamped_relu2 (no grouping overhead)
        # - T=2..6: runtime-T expert deduplication + LUT MXFP4 GEMV + fused clamped_relu2
        if (
            x.ndim == 3
            and x.shape[0] == 1
            and 1 <= x.shape[1] <= 6
            and x.dtype == mx.bfloat16
            and indices.ndim == 3
            and indices.shape[0] == 1
            and indices.shape[1] == x.shape[1]
            and indices.shape[1] * indices.shape[2] <= 64
            and isinstance(self.w1, QuantizedSwitchLinear)
            and isinstance(self.w2, QuantizedSwitchLinear)
            and getattr(self.w1, "mode", None) == "mxfp4"
            and getattr(self.w2, "mode", None) == "mxfp4"
            and self.w1.bits == 4
            and self.w2.bits == 4
            and self.w1.group_size == 32
            and self.w2.group_size == 32
            and x.shape[2] % 32 == 0
            and self.w1.weight.shape[1] % 32 == 0
            and mx.default_device() == mx.gpu
            and mx.metal.is_available()
        ):
            T = x.shape[1]
            L = x.shape[2]
            top_k = indices.shape[2]
            I = self.w1.weight.shape[1]
            cs_arr = getattr(self, "_ml5_cs_arr", None)
            if cs_arr is None:
                cs_arr = mx.array([self.clamp_scale], dtype=mx.float32)
                object.__setattr__(self, "_ml5_cs_arr", cs_arr)
            if T == 1:
                inds_u32 = mx.contiguous(
                    mx.stop_gradient(indices).reshape(top_k).astype(mx.uint32)
                )
                h = _get_mxfp4_t1_kernel(True, 4, 4)(
                    inputs=[
                        mx.contiguous(x.reshape(L)),
                        self.w1.weight,
                        self.w1.scales,
                        inds_u32,
                        cs_arr,
                    ],
                    template=[("N", I), ("K", L)],
                    grid=(((I + 15) // 16) * 128, top_k, 1),
                    threadgroup=(128, 1, 1),
                    output_shapes=[(top_k, I)],
                    output_dtypes=[mx.bfloat16],
                )[0]
                out = _get_mxfp4_t1_kernel(False, 4, 4)(
                    inputs=[
                        h,
                        self.w2.weight,
                        self.w2.scales,
                        inds_u32,
                    ],
                    template=[("N", L), ("K", I)],
                    grid=(((L + 15) // 16) * 128, top_k, 1),
                    threadgroup=(128, 1, 1),
                    output_shapes=[(top_k, L)],
                    output_dtypes=[mx.bfloat16],
                )[0].reshape(1, 1, top_k, L)
            else:
                total = T * top_k
                inds_u32 = mx.contiguous(
                    mx.stop_gradient(indices).reshape(T, top_k).astype(mx.uint32)
                )
                ue, um, us = _get_moe_group_indices_kernel()(
                    inputs=[inds_u32],
                    grid=(32, 1, 1),
                    threadgroup=(32, 1, 1),
                    output_shapes=[(total,), (total,), (total, 8)],
                    output_dtypes=[mx.int32, mx.uint32, mx.int32],
                )
                h = _get_mxfp4_dedup_kernel(True, 4, 4)(
                    inputs=[
                        mx.contiguous(x.reshape(T, L)),
                        self.w1.weight,
                        self.w1.scales,
                        ue,
                        um,
                        us,
                        cs_arr,
                    ],
                    template=[("N", I), ("K", L)],
                    grid=(((I + 15) // 16) * 128, total, 1),
                    threadgroup=(128, 1, 1),
                    output_shapes=[(total, I)],
                    output_dtypes=[mx.bfloat16],
                )[0]
                out = _get_mxfp4_dedup_kernel(False, 4, 4)(
                    inputs=[
                        h,
                        self.w2.weight,
                        self.w2.scales,
                        ue,
                        um,
                        us,
                    ],
                    template=[("N", L), ("K", I)],
                    grid=(((L + 15) // 16) * 128, total, 1),
                    threadgroup=(128, 1, 1),
                    output_shapes=[(total, L)],
                    output_dtypes=[mx.bfloat16],
                )[0].reshape(1, T, top_k, L)
            if weights is not None:
                return _moe_weighted_sum_compiled(out, weights)
            return out

        in_dtype = x.dtype
        x = mx.expand_dims(x, (-2, -3))
        indices = mx.stop_gradient(indices)
        do_sort = indices.size >= 64
        idx = indices
        inv_order = None
        if do_sort:
            x, idx, inv_order = _gather_sort(x, indices)
        h = clamped_relu2(self.w1(x, idx, sorted_indices=do_sort), self.clamp_scale)
        out = self.w2(h, idx, sorted_indices=do_sort)
        if (
            weights is not None
            and do_sort
            and inv_order is not None
            and _quant_matmul_fast is not None
            and mx.default_device() == mx.gpu
            and mx.metal.is_available()
            and out.dtype in (mx.float16, mx.bfloat16)
            and weights.dtype == mx.float32
            and _quant_matmul_fast.has_symbol("moe_weighted_sum")
            and weights.shape[-1] in _quant_matmul_fast.moe_weighted_sum_top_ks()
        ):
            return _quant_matmul_fast.moe_weighted_sum(out, inv_order, weights)
        if do_sort:
            out = _scatter_unsort(out, inv_order, indices.shape)
        out = out.squeeze(-2)
        if weights is not None:
            return _moe_weighted_sum_compiled(out, weights)
        return out


class MistralLatentMoE(nn.Module):
    """Shortcut Latent MoE: pre-mixer routed experts in latent space + post-mixer shared expert."""

    def __init__(self, args: ModelArgs) -> None:
        super().__init__()
        D = args.hidden_size
        L = args.moe_latent_size
        E = args.n_routed_experts
        I = args.moe_intermediate_size

        self.num_experts = E
        self.top_k = args.num_experts_per_tok
        self.routed_scaling_factor = float(args.routed_scaling_factor)
        self.scoring_func = args.scoring_func
        self.norm_topk_prob = bool(args.norm_topk_prob)
        self.router_bias_space = args.router_bias_space

        self.shortcut_wide_residual = WideResidualReadout(args.num_residual_streams)
        self.shortcut_norm = nn.RMSNorm(D, eps=args.rms_norm_eps)

        self.gate = nn.Linear(D, E, bias=False)
        if args.use_load_balancing_bias:
            self.router_biases: Optional[mx.array] = mx.zeros((E,), dtype=mx.float32)
        else:
            self.router_biases = None

        self.routed_expert_down_proj = nn.Linear(D, L, bias=False)
        self.routed_expert_norm = nn.RMSNorm(L, eps=args.rms_norm_eps)
        self.routed_expert_up_proj = nn.Linear(L, D, bias=False)

        self.experts = MistralSwitchMLP(
            input_dims=L,
            hidden_dims=I,
            num_experts=E,
            clamp_scale=args.squared_relu_tanh_clamp_scale,
            mxfp4=args.experts_mxfp4,
        )
        self.shared_experts = ClampedReLU2FeedForward(
            hidden_size=D,
            intermediate_size=I * args.n_shared_experts,
            clamp_scale=args.squared_relu_tanh_clamp_scale,
        )

    def _compute_router_logits(self, shortcut_in: mx.array) -> mx.array:
        # Match vLLM GateLinear(force_fp32_compute=True) for unquantized router weights.
        if _is_plain_linear(self.gate):
            return bf16_fp32_linear(shortcut_in, self.gate.weight)
        return self.gate(shortcut_in).astype(mx.float32)

    def _compute_router_and_latent(
        self, shortcut_in: mx.array
    ) -> Tuple[mx.array, mx.array]:
        """Compute FP32 router logits + latent_in in 1 fused Metal GEMV during decode."""
        K = shortcut_in.shape[-1]
        M = shortcut_in.size // K if K > 0 else 0
        if (
            M <= 8
            and K % 32 == 0
            and mx.default_device() == mx.gpu
            and mx.metal.is_available()
        ):
            fused_w = _fuse_plain_linears_zero_copy(
                self, "_fused_gate_down", (self.gate, self.routed_expert_down_proj)
            )
            if fused_w is not None and fused_w.dtype == mx.bfloat16:
                combined = bf16_fp32_linear(shortcut_in, fused_w)
                logits = combined[..., : self.num_experts]
                latent_in = combined[..., self.num_experts :].astype(shortcut_in.dtype)
                return logits, latent_in
        return (
            self._compute_router_logits(shortcut_in),
            self.routed_expert_down_proj(shortcut_in),
        )

    def __call__(self, ffn_in: mx.array, shortcut_in: mx.array) -> mx.array:
        # 1. FP32 router + latent down-projection on pre-mixer shortcut input
        logits, latent_in = self._compute_router_and_latent(shortcut_in)
        k = self.top_k
        if (
            logits.ndim == 3
            and 1 <= logits.shape[1] <= 6
            and logits.shape[0] * logits.shape[1] <= 8
            and self.scoring_func == "sigmoid"
            and self.norm_topk_prob
            and self.router_biases is not None
        ):
            rb = self.router_biases
            rb_cached = getattr(self, "_cached_rb_f32", None)
            if rb_cached is not None and rb_cached[1] == id(rb):
                bias = rb_cached[0]
            else:
                bias = rb.astype(mx.float32)
                object.__setattr__(self, "_cached_rb_f32", (bias, id(rb)))
            if self.router_bias_space == "logit":
                inds, weights = _route_sigmoid_logit_t1(
                    logits, bias, k, self.routed_scaling_factor
                )
            else:
                inds, weights = _route_sigmoid_score_t1(
                    logits, bias, k, self.routed_scaling_factor
                )
        else:
            if self.scoring_func == "sigmoid":
                scores = mx.sigmoid(logits)
            else:
                scores = mx.softmax(logits, axis=-1)

            if self.router_biases is not None:
                bias = self.router_biases.astype(mx.float32)
                if self.router_bias_space == "logit":
                    keys = logits + bias
                else:
                    keys = scores + bias
            else:
                keys = scores

            inds = mx.argpartition(keys, kth=-k, axis=-1)[..., -k:]
            # Weights are gathered from UNBIASED scores, normalized, then scaled by routed_scale.
            weights = mx.take_along_axis(scores, inds, axis=-1)
            if self.norm_topk_prob:
                weights = weights / mx.sum(weights, axis=-1, keepdims=True)
            weights = weights * self.routed_scaling_factor

        # 2. Latent routed experts
        routed_latent = self.experts(latent_in, inds, weights=weights)  # [B, T, L]
        routed_latent = self.routed_expert_norm(routed_latent)
        routed_out = self.routed_expert_up_proj(routed_latent)

        # 3. Post-mixer shared expert
        shared_out = self.shared_experts(ffn_in)
        return routed_out + shared_out


class MistralGDPAttention(nn.Module):
    """Gated DeltaProduct (GDP) linear-attention layer with `num_householder` updates/token."""

    def __init__(self, args: ModelArgs) -> None:
        super().__init__()
        self.hidden_size = args.hidden_size
        self.num_k_heads = args.linear_num_key_heads
        self.num_v_heads = args.linear_num_value_heads
        self.head_k_dim = args.linear_key_head_dim
        self.head_v_dim = args.linear_value_head_dim
        self.conv_kernel_size = args.linear_conv_kernel_dim
        self.num_householder = args.linear_num_householder
        self.decay_lower_bound = args.linear_decay_lower_bound

        self.q_dim = self.num_k_heads * self.head_k_dim
        self.k_dim = self.num_k_heads * self.num_householder * self.head_k_dim
        self.v_dim = self.num_v_heads * self.num_householder * self.head_v_dim
        self.output_dim = self.num_v_heads * self.head_v_dim
        self.conv_dim = self.q_dim + self.k_dim + self.v_dim

        self.wq = nn.Linear(self.hidden_size, self.q_dim, bias=False)
        self.wk = nn.Linear(self.hidden_size, self.k_dim, bias=False)
        self.wv = nn.Linear(self.hidden_size, self.v_dim, bias=False)
        self.wo_gate = nn.Linear(self.hidden_size, self.output_dim, bias=False)
        self.w_decay = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.w_beta = nn.Linear(
            self.hidden_size, self.num_v_heads * self.num_householder, bias=False
        )

        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            bias=False,
            padding=0,
        )

        self.A_log = mx.zeros((self.num_v_heads,))
        self.dt_bias = mx.zeros((self.num_v_heads,))

        self.o_norm = MistralRMSNormGated(
            self.output_dim,
            group_size=self.head_v_dim,
            eps=args.rms_norm_eps,
        )
        self.o_proj = nn.Linear(self.output_dim, self.hidden_size, bias=False)

    def _run_delta_steps(
        self,
        q: mx.array,
        k: mx.array,
        v: mx.array,
        g: mx.array,
        beta: mx.array,
        state: mx.array,
        mask: Optional[mx.array],
    ) -> Tuple[mx.array, mx.array]:
        if mx.default_device() == mx.gpu and mx.metal.is_available():
            if (
                mask is None
                and q.shape[1] >= _GDP_PIPELINED_MIN_STEPS
                and _gated_delta_pipelined is not None
                and _gated_delta_pipelined_supported is not None
                and _gated_delta_pipelined_supported(q, k, v)
            ):
                return _gated_delta_pipelined(q, k, v, g, beta, state)
            if self.head_k_dim >= 32 and self.head_k_dim % 32 == 0:
                return gated_delta_kernel(q, k, v, g, beta, state, mask)
        return gated_delta_ops(q, k, v, g, beta, state, mask)

    def _get_fp32_decay_params(self) -> Tuple[mx.array, mx.array, mx.array]:
        a_log = self.A_log
        dt_bias = self.dt_bias
        key = (id(a_log), id(dt_bias))
        cached = getattr(self, "_cached_fp32_decay", None)
        if cached is not None and cached[1] == key:
            return cached[0]
        lb = float(self.decay_lower_bound) if self.decay_lower_bound is not None else 0.0
        payload = (
            a_log.astype(mx.float32),
            dt_bias.astype(mx.float32),
            mx.array([lb, float(self.o_norm.eps)], dtype=mx.float32),
        )
        object.__setattr__(self, "_cached_fp32_decay", (payload, key))
        return payload

    def _project_inputs(
        self, x: mx.array
    ) -> Tuple[Optional[mx.array], mx.array, mx.array, mx.array, mx.array]:
        """Project inputs into `(full_proj_or_None, mixed_qkv, gate, decay_logits, beta_logits)`.

        Lazily fuses all 6 plain projections zero-copy (or fuses the 4 quantized
        projections + 2 unquantized scalar projections for quantized checkpoints).
        """
        o_conv = self.conv_dim
        o_gate = o_conv + self.output_dim
        o_dec = o_gate + self.num_v_heads

        fused_w = _fuse_plain_linears_zero_copy(
            self,
            "_fused_in_proj_plain",
            (self.wq, self.wk, self.wv, self.wo_gate, self.w_decay, self.w_beta),
        )
        if fused_w is not None:
            B, T, K = x.shape
            if (
                T == 1
                and B <= 4
                and K % 32 == 0
                and x.dtype == mx.bfloat16
                and fused_w.dtype == mx.bfloat16
                and mx.default_device() == mx.gpu
                and mx.metal.is_available()
            ):
                proj = _bf16_gemv_bf16_out(x, fused_w)
            else:
                proj = mx.matmul(x, fused_w.T)
            return (
                proj,
                proj[..., :o_conv],
                proj[..., o_conv:o_gate],
                proj[..., o_gate:o_dec],
                proj[..., o_dec:],
            )

        qpayload = _fuse_quant_linears_zero_copy(
            self,
            "_fused_in_proj_quant",
            (self.wq, self.wk, self.wv, self.wo_gate),
        )
        if qpayload is not None:
            fw, fs, fb, gs, bits, mode = qpayload
            qkvg = mx.quantized_matmul(
                x, fw, scales=fs, biases=fb, transpose=True, group_size=gs, bits=bits, mode=mode
            )
            mixed_qkv = qkvg[..., :o_conv]
            gate = qkvg[..., o_conv:]
        else:
            q_proj = self.wq(x)
            k_proj = self.wk(x)
            v_proj = self.wv(x)
            mixed_qkv = mx.concatenate([q_proj, k_proj, v_proj], axis=-1)
            gate = self.wo_gate(x)

        db_w = _fuse_plain_linears_zero_copy(
            self, "_fused_decay_beta", (self.w_decay, self.w_beta)
        )
        if db_w is not None:
            db = mx.matmul(x, db_w.T)
            decay_logits = db[..., : self.num_v_heads]
            beta_logits = db[..., self.num_v_heads :]
        else:
            decay_logits = self.w_decay(x)
            beta_logits = self.w_beta(x)

        return None, mixed_qkv, gate, decay_logits, beta_logits

    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Any] = None,
    ) -> mx.array:
        B, T, _ = x.shape
        H = self.num_k_heads
        R = self.num_householder
        Dk = self.head_k_dim
        Dv = self.head_v_dim

        full_proj, mixed_qkv, gate, decay_logits, beta_logits = self._project_inputs(x)

        # Ultra-fast 3-dispatch mega-fused Metal decode / MTP-verify path
        # (1 <= T <= 6, Dk=128, Dv=64, R=3, K_conv=4):
        # runs conv1d+silu+shift + L2-norm + decay/beta + 3-step Householder + RMSNormGated in 1 kernel!
        if (
            1 <= T <= 6
            and mask is None
            and Dk == 128
            and Dv == 64
            and R == 3
            and self.conv_kernel_size == 4
            and mx.default_device() == mx.gpu
            and mx.metal.is_available()
            and x.dtype in (mx.bfloat16, mx.float16, mx.float32)
            and self.conv1d.weight.dtype == x.dtype
            and self.o_norm.weight.dtype == x.dtype
            and (cache is None or getattr(cache, "lengths", None) is None)
        ):
            if full_proj is None:
                proj_seq = mx.concatenate(
                    [mixed_qkv, gate, decay_logits, beta_logits], axis=-1
                )
            else:
                proj_seq = full_proj
            conv_state = (
                cache[0]
                if (cache is not None and cache[0] is not None)
                else mx.zeros((B, 3, self.conv_dim), dtype=x.dtype)
            )
            ssm_state = (
                cache[1]
                if (cache is not None and cache[1] is not None)
                else mx.zeros((B, H, Dv, Dk), dtype=mx.float32)
            )
            conv_w = self.conv1d.weight
            cw_cached = getattr(self, "_cached_conv_w2d", None)
            if cw_cached is not None and cw_cached[1] == id(conv_w):
                conv_w2d = cw_cached[0]
            else:
                conv_w2d = mx.contiguous(conv_w.reshape(self.conv_dim, 4))
                object.__setattr__(self, "_cached_conv_w2d", (conv_w2d, id(conv_w)))

            a_log_f32, dt_bias_f32, params_arr = self._get_fp32_decay_params()
            if T == 1:
                kern = _get_gdp_mega_kernel()
                y_normed, new_cs, new_ss = kern(
                    inputs=[
                        mx.contiguous(proj_seq.reshape(B, -1)),
                        mx.contiguous(conv_state),
                        conv_w2d,
                        a_log_f32,
                        dt_bias_f32,
                        self.o_norm.weight,
                        mx.contiguous(ssm_state),
                        params_arr,
                    ],
                    template=[
                        ("InT", x.dtype),
                        ("H", H),
                        ("HAS_LB", self.decay_lower_bound is not None),
                    ],
                    grid=(H * 256, B, 1),
                    threadgroup=(256, 1, 1),
                    output_shapes=[
                        (B, self.output_dim),
                        (B, 3, self.conv_dim),
                        (B, H, Dv, Dk),
                    ],
                    output_dtypes=[x.dtype, x.dtype, mx.float32],
                )
                y_normed = y_normed.reshape(B, 1, self.output_dim)
            else:
                kern_mt = _get_gdp_mega_mt_kernel()
                y_normed, new_cs, new_ss = kern_mt(
                    inputs=[
                        mx.contiguous(proj_seq.reshape(B, T, -1)),
                        mx.contiguous(conv_state),
                        conv_w2d,
                        a_log_f32,
                        dt_bias_f32,
                        self.o_norm.weight,
                        mx.contiguous(ssm_state),
                        params_arr,
                    ],
                    template=[
                        ("InT", x.dtype),
                        ("H", H),
                        ("HAS_LB", self.decay_lower_bound is not None),
                    ],
                    grid=(H * 256, B, 1),
                    threadgroup=(256, 1, 1),
                    output_shapes=[
                        (B, T, self.output_dim),
                        (B, 3, self.conv_dim),
                        (B, H, Dv, Dk),
                    ],
                    output_dtypes=[x.dtype, x.dtype, mx.float32],
                )
            if cache is not None:
                cache[0] = new_cs
                cache[1] = new_ss
                cache.advance(T)
            return self.o_proj(y_normed)

        if mask is not None:
            mixed_qkv = mx.where(mask[..., None], mixed_qkv, 0)

        n_keep = self.conv_kernel_size - 1
        if cache is not None and cache[0] is not None:
            conv_state = cache[0]
        else:
            conv_state = mx.zeros((B, n_keep, self.conv_dim), dtype=x.dtype)

        conv_input = mx.concatenate([conv_state, mixed_qkv], axis=1)
        if cache is not None:
            if getattr(cache, "lengths", None) is not None:
                ends = mx.clip(cache.lengths, 0, T)
                positions = (ends[:, None] + mx.arange(n_keep))[..., None]
                cache[0] = mx.take_along_axis(conv_input, positions, axis=1)
            else:
                cache[0] = mx.contiguous(conv_input[:, -n_keep:, :])

        conv_out = nn.silu(self.conv1d(conv_input))
        q_raw, k_raw, v_raw = mx.split(
            conv_out, [self.q_dim, self.q_dim + self.k_dim], axis=-1
        )
        # Checkpoint projections are head-major: [H, R, D].
        q = q_raw.reshape(B, T, H, Dk)
        k = k_raw.reshape(B, T, H, R, Dk)
        v = v_raw.reshape(B, T, H, R, Dv)

        # Compute decay and beta strictly in FP32 (BF16 snaps beta > 0.998 to 1.0).
        log_decay = -mx.exp(self.A_log.astype(mx.float32)) * nn.softplus(
            decay_logits.astype(mx.float32) + self.dt_bias.astype(mx.float32)
        )
        if self.decay_lower_bound is not None:
            log_decay = mx.maximum(log_decay, self.decay_lower_bound)
        g_tok = mx.exp(log_decay)  # [B, T, H], float32
        beta_tok = mx.sigmoid(beta_logits.astype(mx.float32)).reshape(
            B, T, H, R
        )  # [B, T, H, R], float32

        state = (
            cache[1]
            if (cache is not None and cache[1] is not None)
            else mx.zeros((B, H, Dv, Dk), dtype=mx.float32)
        )

        # Short prefill / MTP verify windows (T <= 128) or masked batched prefill:
        # run 16-row smem-staged 8-lane register-resident Metal kernel directly
        # (zero 3x expansion, fused L2-norm, native mask handling).
        # For longer unmasked prefill (T > 128), 3x-expanded gated_delta_pipelined
        # wins by ~1.35x via 12-token software pipelining.
        if (
            Dk == 128
            and Dv == 64
            and R == 3
            and (T <= _GDP_SMEM16_MAX_STEPS or mask is not None)
            and mx.default_device() == mx.gpu
            and mx.metal.is_available()
            and q.dtype in (mx.bfloat16, mx.float16, mx.float32)
        ):
            mask_in = (
                mx.contiguous(mask.astype(mx.bool_))
                if mask is not None
                else mx.ones((1, 1), dtype=mx.bool_)
            )
            kern16 = _get_gdp_prefill16_kernel()
            out, state = kern16(
                inputs=[
                    mx.contiguous(q),
                    mx.contiguous(k),
                    mx.contiguous(v),
                    mx.contiguous(g_tok),
                    mx.contiguous(beta_tok),
                    mx.contiguous(state.astype(mx.float32)),
                    mask_in,
                ],
                template=[
                    ("T_IO", q.dtype),
                    ("DV", Dv),
                    ("DK", Dk),
                    ("H_STEPS", R),
                    ("K_PER_LANE", Dk // 8),
                    ("K_CHUNKS", Dk // 32),
                    ("HAS_MASK", mask is not None),
                ],
                grid=(128, Dv // 16, B * H),
                threadgroup=(128, 1, 1),
                output_shapes=[(B, T, H, Dv), (B, H, Dv, Dk)],
                output_dtypes=[q.dtype, mx.float32],
            )
        else:
            # L2-normalize q and k (eps=1e-6) and fold Dk**-0.5 scale into q.
            q, k = normalize_qk(q, k, inv_scale=Dk**-0.5, eps=1e-6)

            # Expand each token into R consecutive GDN steps:
            # - decay applies on step 0 only (steps 1..R-1 have factor 1.0 = exp(0))
            # - query readout occurs on step R-1 only (steps 0..R-2 have q = 0)
            if R > 1:
                q_zeros = mx.zeros((B, T, R - 1, H, Dk), dtype=q.dtype)
                q_exp = mx.concatenate([q_zeros, q[:, :, None, :, :]], axis=2).reshape(
                    B, T * R, H, Dk
                )
                k_exp = k.swapaxes(2, 3).reshape(B, T * R, H, Dk)
                v_exp = v.swapaxes(2, 3).reshape(B, T * R, H, Dv)
                g_ones = mx.ones((B, T, R - 1, H), dtype=mx.float32)
                g_exp = mx.concatenate([g_tok[:, :, None, :], g_ones], axis=2).reshape(
                    B, T * R, H
                )
                beta_exp = beta_tok.swapaxes(2, 3).reshape(B, T * R, H)
                mask_exp = mx.repeat(mask, R, axis=1) if mask is not None else None
            else:
                q_exp = q
                k_exp = k.reshape(B, T, H, Dk)
                v_exp = v.reshape(B, T, H, Dv)
                g_exp = g_tok
                beta_exp = beta_tok.reshape(B, T, H)
                mask_exp = mask

            y_exp, state = self._run_delta_steps(
                q_exp, k_exp, v_exp, g_exp, beta_exp, state, mask_exp
            )
            if R > 1:
                out = y_exp.reshape(B, T, R, H, Dv)[:, :, -1, :, :]
            else:
                out = y_exp

        if cache is not None:
            cache[1] = state
            cache.advance(T)

        out = self.o_norm(out.reshape(B, T, self.output_dim), gate)
        return self.o_proj(out)


class MistralLarge5Indexer(nn.Module):
    """DSA Lightning Indexer (NoPE, LayerNorm with bias, ReLU scoring, top-k selection)."""

    def __init__(self, args: ModelArgs) -> None:
        super().__init__()
        D = args.hidden_size
        self.n_heads = args.index_n_heads
        self.head_dim = args.index_head_dim
        self.topk = int(args.index_topk)
        self.weights_scale = (self.head_dim * self.n_heads) ** -0.5

        self.q_input_norm = nn.LayerNorm(D, eps=args.indexer_norm_eps)
        self.wq_b = nn.Linear(D, self.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(D, self.head_dim, bias=False)
        self.k_norm = nn.LayerNorm(self.head_dim, eps=args.indexer_norm_eps)
        self.weights_proj = nn.Linear(D, self.n_heads, bias=False)

    def compute_k(self, x: mx.array) -> mx.array:
        B, L, _ = x.shape
        ik = self.k_norm(self.wk(x))
        return ik.reshape(B, 1, L, self.head_dim)

    def select_topk(
        self,
        x_q: mx.array,
        ik_cached: mx.array,
        bool_mask: Optional[mx.array],
        *,
        q_offset: Optional[int] = None,
    ) -> mx.array:
        """Select top-`topk` key positions per query token.

        Args:
            x_q: `[B, L_q, D]` normed hidden states for the query tokens.
            ik_cached: `[B, 1, S, head_dim]` cached indexer keys.
            bool_mask: optional boolean mask broadcastable to `[B, 1, L_q, S]`
                (True = visible, False = masked out). Pass `None` with `q_offset`
                for pure causal masking (enables M5 NAX tensor-unit scoring!).
            q_offset: starting absolute key position for query row 0 (used when
                `bool_mask is None` for causal masking).
        Returns:
            `topk_indices`: `[B, 1, L_q, topk]` int32/uint32 indices along `S`.
        """
        B, L_q, _ = x_q.shape
        S = ik_cached.shape[2]
        iq_raw = self.wq_b(self.q_input_norm(x_q)).reshape(
            B, L_q, self.n_heads, self.head_dim
        )
        iw_raw = self.weights_proj(x_q).astype(mx.float32) * self.weights_scale

        use_native_topk = (
            _sparse_index_fast is not None
            and mx.default_device() == mx.gpu
            and mx.metal.is_available()
            and x_q.dtype in (mx.float16, mx.bfloat16)
            and self.topk in _DSA_NATIVE_TOPKS
            and S >= self.topk
            and _sparse_index_fast.has_symbol("dsa_topk_indices")
        )

        # Fast M5 NAX tensor-unit indexer scoring (B=1, pure causal, L_q >= 8, head_dim=128, bf16):
        # computes ReLU(q.k^T) * w summed across heads with causal mask folded into epilogue!
        if (
            B == 1
            and bool_mask is None
            and q_offset is not None
            and L_q >= _NAX_INDEXER_MIN_ROWS
            and self.head_dim == 128
            and iq_raw.dtype == mx.bfloat16
            and ik_cached.dtype == mx.bfloat16
            and mx.default_device() == mx.gpu
            and mx.metal.is_available()
            and _indexer_scores_nax is not None
            and _nax_indexer_available is not None
            and _nax_indexer_available()
        ):
            nax_scores = _indexer_scores_nax(
                mx.contiguous(iq_raw[0]),
                mx.contiguous(ik_cached[0, 0]),
                mx.contiguous(iw_raw[0].astype(mx.bfloat16)),
                int(q_offset),
                S,
                1,
            )
            if nax_scores is not None:
                scores_4d = nax_scores[None, None, :, :]
                if use_native_topk:
                    return _sparse_index_fast.dsa_topk_indices(scores_4d, self.topk)
                return mx.argpartition(
                    scores_4d.astype(mx.float32), kth=-self.topk, axis=-1
                )[..., -self.topk :]

        iq = iq_raw.transpose(0, 2, 1, 3)  # [B, H_idx, L_q, D_idx]
        iw = iw_raw.transpose(0, 2, 1)[..., None]  # [B, H_idx, L_q, 1]

        # ReLU(q . k^T) weighted by iw, summed across indexer heads in FP32.
        scores = _indexer_score_compiled(
            iq, ik_cached.swapaxes(-1, -2), iw
        )  # [B, 1, L_q, S]
        eff_mask = bool_mask
        if eff_mask is None and q_offset is not None and L_q > 1:
            q_pos = mx.arange(q_offset, q_offset + L_q, dtype=mx.int32)[None, None, :, None]
            k_pos = mx.arange(S, dtype=mx.int32)[None, None, None, :]
            eff_mask = k_pos <= q_pos

        if use_native_topk:
            scores_16 = scores.astype(x_q.dtype)
            if eff_mask is not None:
                scores_16 = mx.where(
                    eff_mask,
                    scores_16,
                    mx.array(mx.finfo(x_q.dtype).min, dtype=x_q.dtype),
                )
            return _sparse_index_fast.dsa_topk_indices(scores_16, self.topk)
        if eff_mask is not None:
            scores = mx.where(eff_mask, scores, mx.array(-float("inf"), mx.float32))
        return mx.argpartition(scores, kth=-self.topk, axis=-1)[..., -self.topk :]


class MistralSparseMQAAttention(nn.Module):
    """NoPE Multi-Query Attention with optional DSA Lightning Indexer top-k sparsity."""

    def __init__(
        self,
        args: ModelArgs,
        *,
        use_sparse: bool = True,
        has_indexer: bool = True,
    ) -> None:
        super().__init__()
        D = args.hidden_size
        self.num_heads = args.num_attention_heads
        self.num_kv_heads = args.num_key_value_heads
        self.head_dim = args.head_dim
        self.scale = self.head_dim**-0.5
        self.use_sparse = use_sparse and (args.index_topk is not None)
        self.topk = int(args.index_topk) if args.index_topk else 0

        self.wq = nn.Linear(D, self.num_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(D, self.num_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(D, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, D, bias=False)

        self.indexer: Optional[MistralLarge5Indexer] = (
            MistralLarge5Indexer(args) if (self.use_sparse and has_indexer) else None
        )

    @staticmethod
    def _to_bool_mask(
        mask: Any, L: int, S: int, cache: Optional[Any]
    ) -> Optional[mx.array]:
        if isinstance(mask, mx.array):
            if mask.dtype == mx.bool_:
                return mask
            return mask >= 0
        if L == 1:
            if cache is not None and getattr(cache, "left_padding", None) is not None:
                lp = cache.left_padding
                return mx.arange(S)[None, None, None, :] >= lp[:, None, None, None]
            return None
        # L > 1 and mask is "causal" or None
        left_padding = (
            cache.left_padding
            if (cache is not None and getattr(cache, "left_padding", None) is not None)
            else None
        )
        return create_causal_mask(L, offset=S - L, left_padding=left_padding)

    def _project_qkv_ik(
        self, x: mx.array
    ) -> Tuple[mx.array, mx.array, mx.array, Optional[mx.array]]:
        B, L, _ = x.shape
        q_dim = self.num_heads * self.head_dim
        kv_dim = self.num_kv_heads * self.head_dim

        if self.indexer is not None:
            fused4 = _fuse_plain_linears_zero_copy(
                self,
                "_fused_qkv_ik_plain",
                (self.wq, self.wk, self.wv, self.indexer.wk),
            )
            if fused4 is not None:
                proj = mx.matmul(x, fused4.T)
                q = proj[..., :q_dim]
                k = proj[..., q_dim : q_dim + kv_dim]
                v = proj[..., q_dim + kv_dim : q_dim + 2 * kv_dim]
                ik_raw = proj[..., q_dim + 2 * kv_dim :]
                ik = self.indexer.k_norm(ik_raw).reshape(B, 1, L, self.indexer.head_dim)
                return (
                    q.reshape(B, L, self.num_heads, self.head_dim).transpose(0, 2, 1, 3),
                    k.reshape(B, L, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3),
                    v.reshape(B, L, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3),
                    ik,
                )

            qpayload4 = _fuse_quant_linears_zero_copy(
                self,
                "_fused_qkv_ik_quant",
                (self.wq, self.wk, self.wv, self.indexer.wk),
            )
            if qpayload4 is not None:
                fw, fs, fb, gs, bits, mode = qpayload4
                proj = mx.quantized_matmul(
                    x, fw, scales=fs, biases=fb, transpose=True, group_size=gs, bits=bits, mode=mode
                )
                q = proj[..., :q_dim]
                k = proj[..., q_dim : q_dim + kv_dim]
                v = proj[..., q_dim + kv_dim : q_dim + 2 * kv_dim]
                ik_raw = proj[..., q_dim + 2 * kv_dim :]
                ik = self.indexer.k_norm(ik_raw).reshape(B, 1, L, self.indexer.head_dim)
                return (
                    q.reshape(B, L, self.num_heads, self.head_dim).transpose(0, 2, 1, 3),
                    k.reshape(B, L, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3),
                    v.reshape(B, L, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3),
                    ik,
                )

        fused3 = _fuse_plain_linears_zero_copy(
            self, "_fused_qkv_plain", (self.wq, self.wk, self.wv)
        )
        if fused3 is not None:
            proj = mx.matmul(x, fused3.T)
            q = proj[..., :q_dim]
            k = proj[..., q_dim : q_dim + kv_dim]
            v = proj[..., q_dim + kv_dim :]
        else:
            qpayload = _fuse_quant_linears_zero_copy(
                self, "_fused_qkv_quant", (self.wq, self.wk, self.wv)
            )
            if qpayload is not None:
                fw, fs, fb, gs, bits, mode = qpayload
                proj = mx.quantized_matmul(
                    x, fw, scales=fs, biases=fb, transpose=True, group_size=gs, bits=bits, mode=mode
                )
                q = proj[..., :q_dim]
                k = proj[..., q_dim : q_dim + kv_dim]
                v = proj[..., q_dim + kv_dim :]
            else:
                q = self.wq(x)
                k = self.wk(x)
                v = self.wv(x)

        ik = self.indexer.compute_k(x) if self.indexer is not None else None
        return (
            q.reshape(B, L, self.num_heads, self.head_dim).transpose(0, 2, 1, 3),
            k.reshape(B, L, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3),
            v.reshape(B, L, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3),
            ik,
        )

    def _sparse_mqa_prefill(
        self,
        q: mx.array,
        k: mx.array,
        v: mx.array,
        topk_idx: mx.array,
        offset: int,
        bool_mask: Optional[mx.array],
        *,
        force_gather: bool = False,
    ) -> mx.array:
        """Hybrid sparse MQA prefill (S > topk).

        - For S > topk * 16 (~32k+ context) on MQA (`num_kv_heads == 1`): uses
          O(L * topk) gather-based 16-row micro-chunked attention (bounded memory).
        - For S <= topk * 16 (2k..32k): uses Flash SDPA with chunked boolean mask,
          avoiding multi-GB K/V gather copies (~2.5x faster on M5 Max at 4k..16k).
        """
        B, _, L, _ = q.shape
        S = k.shape[2]
        topk = topk_idx.shape[-1]
        neg_inf = mx.array(-float("inf"), dtype=mx.float32)

        if self.num_kv_heads == 1 and (force_gather or S > topk * _DSA_GATHER_MIN_RATIO):
            k_flat = k[:, 0]  # [B, S, D]
            v_flat = v[:, 0]  # [B, S, D]
            b_idx = mx.arange(B, dtype=mx.int32)[:, None, None] if B > 1 else None
            outs: List[mx.array] = []
            for start in range(0, L, _DSA_SPARSE_MICRO_CHUNK):
                end = min(start + _DSA_SPARSE_MICRO_CHUNK, L)
                q_c = q[:, :, start:end, :].transpose(0, 2, 1, 3)  # [B, cL, H, D]
                idx_c = topk_idx[:, 0, start:end, :].astype(mx.int32)  # [B, cL, topk]
                q_pos = mx.arange(offset + start, offset + end, dtype=mx.int32)[
                    None, :, None
                ]
                val_c = idx_c <= q_pos
                if bool_mask is not None:
                    m_sel = mx.take_along_axis(
                        bool_mask[:, 0, start:end, :], idx_c, axis=-1
                    )
                    val_c = val_c & m_sel

                if b_idx is None:
                    k_sel = k_flat[0][idx_c]  # [1, cL, topk, D]
                    v_sel = v_flat[0][idx_c]
                else:
                    k_sel = k_flat[b_idx, idx_c]  # [B, cL, topk, D]
                    v_sel = v_flat[b_idx, idx_c]

                scores = (
                    mx.matmul(q_c, k_sel.swapaxes(-1, -2)).astype(mx.float32)
                    * self.scale
                )
                scores = mx.where(val_c[:, :, None, :], scores, neg_inf)
                probs = mx.softmax(scores, axis=-1).astype(v_sel.dtype)
                if bool_mask is not None:
                    has_any = mx.any(val_c, axis=-1, keepdims=True)
                    probs = mx.where(
                        has_any[:, :, None, :], probs, mx.array(0, dtype=probs.dtype)
                    )
                out_c = mx.matmul(probs, v_sel).transpose(0, 2, 1, 3)  # [B, H, cL, D]
                outs.append(out_c)
            return outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=2)

        # Flash SDPA over chunked sparse boolean mask (fastest for S <= topk * 16).
        chunks: List[mx.array] = []
        for start in range(0, L, _DSA_PREFILL_QUERY_CHUNK):
            end = min(start + _DSA_PREFILL_QUERY_CHUNK, L)
            cL = end - start
            c_idx = topk_idx[:, :, start:end, :]
            selected = mx.put_along_axis(
                mx.zeros((B, 1, cL, S), dtype=mx.bool_),
                c_idx,
                mx.array(True),
                axis=-1,
            )
            c_mask = bool_mask[..., start:end, :] if bool_mask is not None else None
            if c_mask is None:
                q_pos = mx.arange(offset + start, offset + end, dtype=mx.int32)[
                    None, None, :, None
                ]
                k_pos = mx.arange(S, dtype=mx.int32)[None, None, None, :]
                c_mask = k_pos <= q_pos
            chunks.append(
                mx.fast.scaled_dot_product_attention(
                    q[:, :, start:end, :],
                    k,
                    v,
                    scale=self.scale,
                    mask=selected & c_mask,
                )
            )
        return chunks[0] if len(chunks) == 1 else mx.concatenate(chunks, axis=2)

    def __call__(
        self,
        x: mx.array,
        mask: Any = None,
        cache: Optional[Any] = None,
        shared_topk_idx: Optional[mx.array] = None,
        return_topk: bool = False,
    ) -> Any:
        B, L, _ = x.shape

        q, k, v, ik = self._project_qkv_ik(x)

        if cache is not None:
            if isinstance(cache, (DSAKVCache, BatchDSAKVCache)):
                k, v, ik = cache.update_and_fetch(k, v, ik)
            else:
                k, v = cache.update_and_fetch(k, v)
            if ik is not None:
                # Ensure indexer_keys are always materialized even when S <= topk.
                k = mx.depends(k, ik)

        S = k.shape[2]
        computed_topk: Optional[mx.array] = shared_topk_idx

        can_sparse = (
            self.use_sparse
            and S > self.topk
            and (
                (self.indexer is not None and ik is not None)
                or (self.indexer is None and shared_topk_idx is not None)
            )
        )

        if not can_sparse:
            output = mx.fast.scaled_dot_product_attention(
                q, k, v, scale=self.scale, mask=mask
            )
            if self.indexer is not None:
                computed_topk = None
        else:
            has_left_pad = (
                cache is not None
                and getattr(cache, "left_padding", None) is not None
            )
            pure_causal = (
                not isinstance(mask, mx.array) and not has_left_pad
            )
            bool_mask = None if pure_causal else self._to_bool_mask(mask, L, S, cache)

            if L == 1:
                if self.indexer is not None:
                    assert ik is not None
                    topk_idx = mx.stop_gradient(
                        self.indexer.select_topk(x, ik, bool_mask)
                    )
                    computed_topk = topk_idx
                else:
                    assert shared_topk_idx is not None
                    topk_idx = shared_topk_idx
                idx = topk_idx[:, :, 0, :, None]  # [B, 1, topk, 1]
                k_sel = mx.take_along_axis(
                    k,
                    mx.broadcast_to(idx, (B, self.num_kv_heads, self.topk, self.head_dim)),
                    axis=2,
                )
                v_sel = mx.take_along_axis(
                    v,
                    mx.broadcast_to(idx, (B, self.num_kv_heads, self.topk, self.head_dim)),
                    axis=2,
                )
                sel_mask = (
                    mx.take_along_axis(bool_mask, topk_idx, axis=-1)
                    if bool_mask is not None
                    else None
                )
                output = mx.fast.scaled_dot_product_attention(
                    q, k_sel, v_sel, scale=self.scale, mask=sel_mask
                )
            else:
                offset = S - L
                if self.indexer is not None:
                    assert ik is not None
                    step = (
                        min(_nax_max_rows_per_call(S), 1024)
                        if _nax_max_rows_per_call is not None
                        else _DSA_PREFILL_QUERY_CHUNK
                    )
                    picks: List[mx.array] = []
                    for start in range(0, L, step):
                        end = min(start + step, L)
                        c_mask = (
                            bool_mask[..., start:end, :]
                            if bool_mask is not None
                            else None
                        )
                        picks.append(
                            mx.stop_gradient(
                                self.indexer.select_topk(
                                    x[:, start:end, :],
                                    ik,
                                    c_mask,
                                    q_offset=offset + start,
                                )
                            )
                        )
                        if end < L:
                            mx.eval(picks[-1])
                    topk_idx = (
                        picks[0]
                        if len(picks) == 1
                        else mx.concatenate(picks, axis=2)
                    )
                    computed_topk = topk_idx
                else:
                    assert shared_topk_idx is not None
                    topk_idx = shared_topk_idx

                output = self._sparse_mqa_prefill(
                    q, k, v, topk_idx, offset=offset, bool_mask=bool_mask
                )

        output = output.transpose(0, 2, 1, 3).reshape(B, L, -1)
        out = self.o_proj(output)
        if return_topk:
            return out, computed_topk
        return out


class MistralLarge5DecoderLayer(nn.Module):
    """One Mistral 5 decoder block: 3-stream wide residual + mixer (GDP or DSA) + optional FFN/MoE."""

    def __init__(self, args: ModelArgs, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.mixer_type = args.layer_types[layer_idx]
        self.ffn_type = args.ffn_layer_types[layer_idx]
        self.is_linear = self.mixer_type == "linear_attention"
        self.has_ffn = self.ffn_type != "none"
        self.is_moe = self.ffn_type == "moe"

        self.input_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.attention_wide_residual = WideResidualConnection(
            num_residuals=args.num_residual_streams,
            max_forget=args.wide_residual_max_forget,
        )

        if self.is_linear:
            self.self_attn: nn.Module = MistralGDPAttention(args)
        else:
            mode = args.index_topk_pattern[layer_idx]
            self.self_attn = MistralSparseMQAAttention(
                args,
                use_sparse=mode in ("F", "S"),
                has_indexer=(mode == "F"),
            )

        if self.has_ffn:
            self.post_attention_layernorm = nn.RMSNorm(
                args.hidden_size, eps=args.rms_norm_eps
            )
            self.ffn_wide_residual = WideResidualConnection(
                num_residuals=args.num_residual_streams,
                max_forget=args.wide_residual_max_forget,
            )
            if self.is_moe:
                self.mlp: Optional[nn.Module] = MistralLatentMoE(args)
            else:
                self.mlp = ClampedReLU2FeedForward(
                    hidden_size=args.hidden_size,
                    intermediate_size=args.intermediate_size,
                    clamp_scale=args.squared_relu_tanh_clamp_scale,
                )
        else:
            self.post_attention_layernorm = None
            self.ffn_wide_residual = None
            self.mlp = None

    def __call__(
        self,
        streams: mx.array,
        mask: Any = None,
        cache: Optional[Any] = None,
        shared_topk_idx: Optional[mx.array] = None,
        return_topk: bool = False,
    ) -> Any:
        # 1. Pre-mixer reads (shortcut MoE reads BEFORE the mixer writes!)
        if self.is_moe:
            mixer_in, shortcut_in = _wide_residual_read_pair_normed(
                streams,
                self.attention_wide_residual,
                self.input_layernorm,
                self.mlp.shortcut_wide_residual,
                self.mlp.shortcut_norm,
            )
        else:
            mixer_in = self.attention_wide_residual.read_normed(
                streams, self.input_layernorm
            )
            shortcut_in = None

        # 2. Mixer forward + wide-residual write (+ fused FFN read_normed when present)
        if self.is_linear:
            mixer_out = self.self_attn(mixer_in, mask=mask, cache=cache)
            next_topk = shared_topk_idx
        else:
            mixer_out, next_topk = self.self_attn(
                mixer_in,
                mask=mask,
                cache=cache,
                shared_topk_idx=shared_topk_idx,
                return_topk=True,
            )
        if self.has_ffn:
            streams, ffn_in = self.attention_wide_residual.write_and_read_normed(
                streams,
                mixer_out,
                self.ffn_wide_residual,
                self.post_attention_layernorm,
            )
            if self.is_moe:
                ffn_out = self.mlp(ffn_in, shortcut_in)
            else:
                ffn_out = self.mlp(ffn_in)
            streams = self.ffn_wide_residual.write(streams, ffn_out)
        else:
            streams = self.attention_wide_residual.write(streams, mixer_out)

        if return_topk:
            return streams, next_topk
        return streams


class MistralLarge5Model(nn.Module):
    """Mistral 5 / NemoChonk decoder trunk with 3-stream wide residual & hybrid blocks."""

    def __init__(self, args: ModelArgs) -> None:
        super().__init__()
        self.args = args
        self.vocab_size = args.vocab_size
        self.num_residual_streams = args.num_residual_streams

        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [
            MistralLarge5DecoderLayer(args, i) for i in range(args.num_hidden_layers)
        ]
        self.wide_residual_readout = WideResidualReadout(args.num_residual_streams)
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

        self.fa_idx = next(
            (i for i, layer in enumerate(self.layers) if not layer.is_linear), None
        )
        self.ssm_idx = next(
            (i for i, layer in enumerate(self.layers) if layer.is_linear), None
        )

    def __call__(
        self,
        inputs: mx.array,
        cache: Optional[List[Any]] = None,
        input_embeddings: Optional[mx.array] = None,
    ) -> mx.array:
        hidden = (
            input_embeddings
            if input_embeddings is not None
            else self.embed_tokens(inputs)
        )
        # Initialize wide residual streams: [B, T, S, D]
        streams = mx.repeat(hidden[..., None, :], self.num_residual_streams, axis=-2)

        if cache is None:
            cache = [None] * len(self.layers)

        fa_mask = (
            create_attention_mask(hidden, cache[self.fa_idx])
            if self.fa_idx is not None
            else None
        )
        ssm_mask = (
            create_ssm_mask(hidden, cache[self.ssm_idx])
            if self.ssm_idx is not None
            else None
        )

        shared_topk: Optional[mx.array] = None
        for layer, c in zip(self.layers, cache):
            mask = ssm_mask if layer.is_linear else fa_mask
            streams, shared_topk = layer(
                streams,
                mask=mask,
                cache=c,
                shared_topk_idx=shared_topk,
                return_topk=True,
            )

        return self.wide_residual_readout.read_normed(streams, self.norm)


def _map_ml5_sublayer_rest(rest: str) -> str:
    """Map a Mistral consolidated per-sublayer parameter suffix to MLX module paths."""
    conn_match = _CONNECTION_LOGIT_RE.match(rest)
    if conn_match is not None:
        branch, kind = conn_match.groups()
        if branch == "attention":
            return f"attention_wide_residual.{kind}_logit"
        if branch == "ffn":
            return f"ffn_wide_residual.{kind}_logit"
        return f"mlp.shortcut_wide_residual.{kind}_logit"

    if rest.startswith("attention_norm."):
        return "input_layernorm." + rest.removeprefix("attention_norm.")
    if rest.startswith("ffn_norm."):
        return "post_attention_layernorm." + rest.removeprefix("ffn_norm.")
    if rest.startswith("shortcut_moe_pre_norm."):
        return "mlp.shortcut_norm." + rest.removeprefix("shortcut_moe_pre_norm.")
    if rest == "attention.decay.A_log":
        return "self_attn.A_log"
    if rest == "attention.decay.dt_bias":
        return "self_attn.dt_bias"
    if rest.startswith("attention.wo."):
        return "self_attn.o_proj." + rest.removeprefix("attention.wo.")
    if rest.startswith("attention."):
        return "self_attn." + rest.removeprefix("attention.")
    if rest.startswith("ffn.ffn."):
        return "mlp." + rest.removeprefix("ffn.ffn.")
    if rest.startswith("feed_forward."):
        return "mlp." + rest.removeprefix("feed_forward.")
    if rest.startswith(
        (
            "gate.",
            "router_biases",
            "routed_expert_",
            "shared_experts.",
            "experts.",
        )
    ):
        return f"mlp.{rest}"
    return rest


class Model(nn.Module):
    """Top-level `mlx_lm` CausalLM for Mistral 5 / NemoChonk (`mistral_large5`)."""

    def __init__(self, args: ModelArgs) -> None:
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = MistralLarge5Model(args)
        if not args.tie_word_embeddings:
            self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)

    def project_logits(self, hidden: mx.array) -> mx.array:
        """Project final hidden states to vocab logits, using fused BF16->FP32 GEMV when enabled."""
        if self.args.tie_word_embeddings:
            if self.args.unemb_logits_in_fp32 and not isinstance(
                self.model.embed_tokens, nn.QuantizedEmbedding
            ):
                return bf16_fp32_linear(hidden, self.model.embed_tokens.weight)
            logits = self.model.embed_tokens.as_linear(hidden)
            return logits.astype(mx.float32) if self.args.unemb_logits_in_fp32 else logits

        if self.args.unemb_logits_in_fp32 and _is_plain_linear(self.lm_head):
            return bf16_fp32_linear(hidden, self.lm_head.weight)
        logits = self.lm_head(hidden)
        if self.args.unemb_logits_in_fp32:
            logits = logits.astype(mx.float32)
        return logits

    def __call__(
        self,
        inputs: Optional[mx.array] = None,
        cache: Optional[List[Any]] = None,
        input_embeddings: Optional[mx.array] = None,
        inputs_embeds: Optional[mx.array] = None,
        skip_logits: bool = False,
    ) -> mx.array:
        embeds = input_embeddings if input_embeddings is not None else inputs_embeds
        out = self.model(inputs, cache=cache, input_embeddings=embeds)
        if skip_logits:
            return out
        return self.project_logits(out)

    def make_cache(self) -> List[Any]:
        return [
            ArraysCache(size=2) if layer.is_linear else DSAKVCache()
            for layer in self.layers
        ]

    @property
    def layers(self) -> List[MistralLarge5DecoderLayer]:
        return self.model.layers

    def sanitize(self, weights: Dict[str, mx.array]) -> Dict[str, mx.array]:
        """Sanitize Mistral-native (or already-mapped MLX) checkpoint weights.

        Handles:
        - Dropping MTP, vision, `*.qscale_weight`, `*.qscale_act`, and fake-quant tensors.
        - Remapping 44 Megatron sublayer indices (`layers.{sub}.*`) to 40 decoder blocks
          (`model.layers.{block}.*`).
        - Merging `q_conv1d`, `k_conv1d`, `v_conv1d` into `[conv_dim, K_conv, 1]` `conv1d.weight`.
        - Stacking per-expert `experts.{0..E-1}.w{1,2}.{weight,weight_scale}` into 3D
          `SwitchLinear` / `MXFP4SwitchLinear` tensors, viewing OCP MXFP4 `uint8` weights
          as contiguous `uint32` with zero bit shuffling.
        """
        sublayer_blocks = blocks_of_sublayers(self.args.hybrid_layer_pattern)
        already_mapped = any(
            k.startswith("model.layers.") for k in weights
        ) and not any(k.startswith("layers.") for k in weights)

        mapped: Dict[str, mx.array] = {}
        expert_buckets: Dict[Tuple[int, str, str], Dict[int, mx.array]] = {}

        for raw_name, tensor in weights.items():
            if raw_name.startswith(_DROP_PREFIXES):
                continue
            if raw_name.endswith((".qscale_weight", ".qscale_act")):
                continue
            if ".image_tokens_fake_quantizer" in raw_name:
                continue

            if already_mapped:
                name = raw_name
            elif raw_name in (
                "tok_embeddings.weight",
                "mm_embeddings.tok_embeddings.weight",
            ):
                name = "model.embed_tokens.weight"
            elif raw_name == "norm.weight":
                name = "model.norm.weight"
            elif raw_name == "output.weight":
                if self.args.tie_word_embeddings:
                    continue
                name = "lm_head.weight"
            elif raw_name == "wide_residual_readout.read_logit":
                name = "model.wide_residual_readout.read_logit"
            else:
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
                    name = f"model.layers.{block_idx}.{rest}"
                else:
                    name = raw_name

            exp_m = _EXPERT_WEIGHT_RE.match(name)
            if exp_m is not None:
                block_idx = int(exp_m.group(1))
                exp_id = int(exp_m.group(2))
                proj = exp_m.group(3)
                kind = exp_m.group(4)
                expert_buckets.setdefault((block_idx, proj, kind), {})[exp_id] = tensor
                continue

            mapped[name] = tensor

        # Merge q_conv1d, k_conv1d, v_conv1d into a single depthwise conv1d.weight [C, K, 1]
        for b, layer in enumerate(self.layers):
            if not layer.is_linear:
                continue
            prefix = f"model.layers.{b}.self_attn"
            qk = f"{prefix}.q_conv1d.weight"
            kk = f"{prefix}.k_conv1d.weight"
            vk = f"{prefix}.v_conv1d.weight"
            ck = f"{prefix}.conv1d.weight"
            if qk in mapped and kk in mapped and vk in mapped:
                w_conv = mx.concatenate(
                    [mapped.pop(qk), mapped.pop(kk), mapped.pop(vk)], axis=0
                )
                if w_conv.ndim == 2:
                    w_conv = w_conv[..., None]
                mapped[ck] = w_conv
            elif ck in mapped and mapped[ck].ndim == 2:
                mapped[ck] = mapped[ck][..., None]

        # Stack per-expert weights & scales into 3D SwitchLinear / MXFP4SwitchLinear tensors
        num_experts = self.args.n_routed_experts
        for (block_idx, proj, kind), by_eid in expert_buckets.items():
            if len(by_eid) != num_experts:
                raise ValueError(
                    f"Layer {block_idx} experts.{proj}.{kind}: expected {num_experts} "
                    f"experts, found {len(by_eid)}"
                )
            stacked = mx.stack([by_eid[e] for e in range(num_experts)], axis=0)
            target_prefix = f"model.layers.{block_idx}.mlp.experts.{proj}"
            if kind == "weight":
                if stacked.dtype == mx.uint8:
                    # OCP MXFP4 uint8 [E, N, K//2] -> MLX mxfp4 uint32 [E, N, K//8]
                    stacked = mx.contiguous(stacked).view(mx.uint32)
                mapped[f"{target_prefix}.weight"] = stacked
            else:
                # weight_scale -> scales (uint8 E8M0 [E, N, K//32])
                mapped[f"{target_prefix}.scales"] = mx.contiguous(stacked)

        # Handle already-stacked uint8 MXFP4 weights if loaded from a pre-stacked checkpoint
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
