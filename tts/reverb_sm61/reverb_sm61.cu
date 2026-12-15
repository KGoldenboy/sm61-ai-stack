// reverb_sm61.cu — standalone sm_61 W8A8 Reverb-TTS engine.
// Single-TU W8A8 Pascal (sm_61) masked-diffusion generator for Reverb-TTS.
// Build via build.sh (CUDA 12.8 nvcc -arch=sm_61 --ptxas-options=-v).

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <vector>
#include <chrono>

// Precomputed NeoX RoPE inv_freq[i] = theta^(-2*i / 128) in FP64 -> FP32
__constant__ float c_rope_inv_freq[64];

// Butterfly warp reductions: every lane receives the exact result (no extra broadcast)
static __device__ __forceinline__ float warp_sum_all(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}
static __device__ __forceinline__ float warp_max_all(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

// ============================================================================
// Kernel 1: Sum 8 int8 codebook embeddings -> FP32 [B * F_max, 1024]
// ============================================================================
__global__ void embed_audio_sum8_1024_kernel(
    const int8_t* __restrict__ table,   // [8200, 1024]
    const float*  __restrict__ s_table, // [8200]
    const int32_t* __restrict__ ids,    // [B, 8, F_max] (with c*1025 offset applied)
    const int32_t* __restrict__ F_lens, // [B]
    float* __restrict__ out_x,          // [B * F_max, 1024]
    int B, int F_max)
{
    const int tok = blockIdx.x;
    if (tok >= B * F_max) return;
    const int b   = tok / F_max;
    const int f   = tok % F_max;
    const int tid = threadIdx.x; // 256 threads -> float4

    if (f >= F_lens[b]) {
        reinterpret_cast<float4*>(out_x + (size_t)tok * 1024)[tid] = make_float4(0.f, 0.f, 0.f, 0.f);
        return;
    }

    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        const int row = ids[((size_t)b * 8 + c) * F_max + f];
        const float sc = s_table[row];
        const char4 q = reinterpret_cast<const char4*>(table + (size_t)row * 1024)[tid];
        a0 = fmaf((float)q.x, sc, a0);
        a1 = fmaf((float)q.y, sc, a1);
        a2 = fmaf((float)q.z, sc, a2);
        a3 = fmaf((float)q.w, sc, a3);
    }
    reinterpret_cast<float4*>(out_x + (size_t)tok * 1024)[tid] = make_float4(a0, a1, a2, a3);
}

// ============================================================================
// Kernel 2: RMSNorm(1024) + Dynamic Per-Token INT8 Quantize (subnormal-safe)
// ============================================================================
__global__ void rmsnorm_quant_i8_1024_kernel(
    const float* __restrict__ x,
    const float* __restrict__ gamma,
    int8_t* __restrict__ out_i8,
    float*  __restrict__ out_sx,
    float eps, int N)
{
    const int tok = blockIdx.x;
    if (tok >= N) return;
    const int tid = threadIdx.x; // 256

    float4 v = reinterpret_cast<const float4*>(x + (size_t)tok * 1024)[tid];
    const float4 g = reinterpret_cast<const float4*>(gamma)[tid];

    float ss = warp_sum_all(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w);
    __shared__ float s_buf[8];
    if ((tid & 31) == 0) s_buf[tid >> 5] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_buf[w];
        s_buf[0] = rsqrtf(tot * (1.0f / 1024.0f) + eps);
    }
    __syncthreads();
    const float inv_rms = s_buf[0];

    v.x *= inv_rms * g.x; v.y *= inv_rms * g.y;
    v.z *= inv_rms * g.z; v.w *= inv_rms * g.w;

    float am = warp_max_all(fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    __shared__ float s_am[8];  // separate from s_buf: no race with the inv_rms readers
    if ((tid & 31) == 0) s_am[tid >> 5] = am;
    __syncthreads();
    if (tid == 0) {
        float m = 0.f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) m = fmaxf(m, s_am[w]);
        s_am[0] = (m > 1e-30f) ? (m / 127.0f) : 1.0f;
        s_am[1] = (m > 1e-30f) ? (127.0f / m) : 0.0f;
    }
    __syncthreads();
    const float sx = s_am[0], inv_sx = s_am[1];

    char4 q;
    q.x = (int8_t)__float2int_rn(fminf(127.f, fmaxf(-127.f, v.x * inv_sx)));
    q.y = (int8_t)__float2int_rn(fminf(127.f, fmaxf(-127.f, v.y * inv_sx)));
    q.z = (int8_t)__float2int_rn(fminf(127.f, fmaxf(-127.f, v.z * inv_sx)));
    q.w = (int8_t)__float2int_rn(fminf(127.f, fmaxf(-127.f, v.w * inv_sx)));
    reinterpret_cast<char4*>(out_i8 + (size_t)tok * 1024)[tid] = q;
    if (tid == 0) out_sx[tok] = sx;
}

// ============================================================================
// Kernel 3: Final RMSNorm(1024) -> FP32 [N, 1024] (feeds audio_heads)
// ============================================================================
__global__ void rmsnorm_f32_1024_kernel(
    const float* __restrict__ x,
    const float* __restrict__ gamma,
    float* __restrict__ out_f32,
    float eps, int N)
{
    const int tok = blockIdx.x;
    if (tok >= N) return;
    const int tid = threadIdx.x; // 256

    const float4 v = reinterpret_cast<const float4*>(x + (size_t)tok * 1024)[tid];
    const float4 g = reinterpret_cast<const float4*>(gamma)[tid];
    float ss = warp_sum_all(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w);
    __shared__ float s_buf[8];
    if ((tid & 31) == 0) s_buf[tid >> 5] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_buf[w];
        s_buf[0] = rsqrtf(tot * (1.0f / 1024.0f) + eps);
    }
    __syncthreads();
    const float inv_rms = s_buf[0];
    reinterpret_cast<float4*>(out_f32 + (size_t)tok * 1024)[tid] = make_float4(
        v.x * inv_rms * g.x, v.y * inv_rms * g.y, v.z * inv_rms * g.z, v.w * inv_rms * g.w);
}

// ============================================================================
// Kernel 4: Fused QKV INT32 Dequant + Q/K Head RMSNorm + NeoX RoPE + KV-Write
// ============================================================================
__global__ void qkv_dequant_qknorm_rope_kvwrite_kernel(
    const int32_t* __restrict__ qkv_i32,   // [B * L, 3072]
    const float*   __restrict__ s_w_qkv,   // [3072]
    const float*   __restrict__ s_x,       // [B * L]
    const float*   __restrict__ q_norm_w,  // [128]
    const float*   __restrict__ k_norm_w,  // [128]
    const int32_t* __restrict__ kv_off,    // [B]
    const int32_t* __restrict__ valid_len, // [B]
    float* __restrict__ Q_out,             // [B, 12, L, 128] or packed [B, 6, 2, L, 128] if packed_q
    float* __restrict__ K_cache,           // [max_B, 6, max_seq, 128]
    float* __restrict__ V_cache,           // [max_B, 6, max_seq, 128]
    float eps, int B, int L, int max_seq, int packed_q)
{
    const int tok  = blockIdx.x;
    const int h_id = blockIdx.y; // 0..11=Q, 12..17=K, 18..23=V
    const int tid  = threadIdx.x; // 0..63 -> NeoX pair (tid, tid+64)
    if (tok >= B * L) return;

    const int b = tok / L;
    const int l = tok % L;
    if (l >= valid_len[b]) {
        if (packed_q && h_id < 12) {  // zero Q rows for padding (never leave stale/NaN Q)
            float* dst = Q_out + (((size_t)b * 6 + (h_id >> 1)) * (2 * L) + (h_id & 1) * L + l) * 128;
            dst[tid] = 0.f; dst[tid + 64] = 0.f;
        }
        return;
    }

    const int pos = kv_off[b] + l;
    const float sx = s_x[tok];
    const int col0 = h_id * 128 + tid;
    const int col1 = col0 + 64;
    const int32_t* row = qkv_i32 + (size_t)tok * 3072;

    float x0 = (float)row[col0] * (s_w_qkv[col0] * sx);
    float x1 = (float)row[col1] * (s_w_qkv[col1] * sx);

    if (h_id >= 18) {
        const int kv_h = h_id - 18;
        float* dst = V_cache + (((size_t)b * 6 + kv_h) * max_seq + pos) * 128;
        dst[tid]      = x0;
        dst[tid + 64] = x1;
        return;
    }

    float ss = warp_sum_all(x0 * x0 + x1 * x1);
    __shared__ float s_w2[2];
    if ((tid & 31) == 0) s_w2[tid >> 5] = ss;
    __syncthreads();
    const float inv_rms = rsqrtf((s_w2[0] + s_w2[1]) * (1.0f / 128.0f) + eps);
    const float* nw = (h_id < 12) ? q_norm_w : k_norm_w;
    x0 *= inv_rms * nw[tid];
    x1 *= inv_rms * nw[tid + 64];

    const float angle = (float)pos * c_rope_inv_freq[tid];
    float s, c;
    __sincosf(angle, &s, &c);
    const float r0 = x0 * c - x1 * s;
    const float r1 = x1 * c + x0 * s;

    if (h_id < 12) {
        float* dst = packed_q
            ? Q_out + (((size_t)b * 6 + (h_id >> 1)) * (2 * L) + (h_id & 1) * L + l) * 128
            : Q_out + (((size_t)b * 12 + h_id) * L + l) * 128;
        dst[tid]      = r0;
        dst[tid + 64] = r1;
    } else {
        const int kv_h = h_id - 12;
        float* dst = K_cache + (((size_t)b * 6 + kv_h) * max_seq + pos) * 128;
        dst[tid]      = r0;
        dst[tid + 64] = r1;
    }
}

// ============================================================================
// Kernel 5: SMEM-Tiled GQA FlashAttention (FP32, 16 KiB SMEM, 0 Bank Conflicts)
// Grid:  (B * 6, (L + 3) / 4) -> 1 CTA serves 4 queries x 2 Q-heads sharing 1 KV-head!
// Block: 256 threads (8 warps: warps 0..3 = q_h 2*kv_h, warps 4..7 = q_h 2*kv_h + 1)
// ============================================================================
__global__ void __launch_bounds__(256, 3) flash_attn_gqa_f32_sm61_kernel(
    const float*   __restrict__ Q,          // [B, 12, L, 128]
    const float*   __restrict__ K_cache,    // [max_B, 6, max_seq, 128]
    const float*   __restrict__ V_cache,    // [max_B, 6, max_seq, 128]
    const int32_t* __restrict__ valid_len,  // [B]
    const int32_t* __restrict__ kv_len,     // [B]
    const int32_t* __restrict__ ref_beg,    // [B]
    const int32_t* __restrict__ ref_end,    // [B]
    float* __restrict__ O_out,              // [B * L, 1536]
    float polish_bias,
    int B, int L, int max_seq)
{
    __shared__ float4 s_K[16][32]; // 8 KiB, 16-byte aligned, 0 bank conflicts on LDS.128
    __shared__ float4 s_V[16][32]; // 8 KiB

    const int bkv  = blockIdx.x;
    const int b    = bkv / 6;
    const int kv_h = bkv % 6;

    const int tid      = threadIdx.x;
    const int warp_id  = tid >> 5;       // 0..7
    const int lane     = tid & 31;       // 0..31 -> 4 floats of D=128
    const int gqa_sub  = warp_id >> 2;   // 0 or 1
    const int q_local  = warp_id & 3;    // 0..3
    const int q_h      = kv_h * 2 + gqa_sub;
    const int l        = blockIdx.y * 4 + q_local;
    const int q_valid  = valid_len[b];
    const bool active_q = (l < L && l < q_valid);

    const int Klen      = kv_len[b];
    const int ref_start = ref_beg[b];
    const int ref_stop  = ref_end[b];
    const float scale   = 0.08838834764831845f; // 1 / sqrt(128)

    float4 qv = make_float4(0.f, 0.f, 0.f, 0.f);
    if (active_q) {
        qv = reinterpret_cast<const float4*>(Q + (((size_t)b * 12 + q_h) * L + l) * 128)[lane];
    }

    const float4* Kbase = reinterpret_cast<const float4*>(K_cache + ((size_t)b * 6 + kv_h) * max_seq * 128);
    const float4* Vbase = reinterpret_cast<const float4*>(V_cache + ((size_t)b * 6 + kv_h) * max_seq * 128);

    float m_i = -1e38f, l_i = 0.f;
    float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;

    const int load_r = warp_id; // 0..7 -> loads rows load_r and load_r+8 cooperatively
    for (int k0 = 0; k0 < Klen; k0 += 16) {
        const int ka = k0 + load_r;
        const int kb = ka + 8;
        s_K[load_r][lane]     = (ka < Klen) ? Kbase[(size_t)ka * 32 + lane] : make_float4(0.f, 0.f, 0.f, 0.f);
        s_V[load_r][lane]     = (ka < Klen) ? Vbase[(size_t)ka * 32 + lane] : make_float4(0.f, 0.f, 0.f, 0.f);
        s_K[load_r + 8][lane] = (kb < Klen) ? Kbase[(size_t)kb * 32 + lane] : make_float4(0.f, 0.f, 0.f, 0.f);
        s_V[load_r + 8][lane] = (kb < Klen) ? Vbase[(size_t)kb * 32 + lane] : make_float4(0.f, 0.f, 0.f, 0.f);
        __syncthreads();

        if (active_q) {
            float scores[16];
            float m_tile = -1e38f;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int k = k0 + j;
                if (k < Klen) {
                    const float4 kv = s_K[j][lane];
                    float dot = warp_sum_all(qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w) * scale;
                    if (polish_bias != 0.f && k >= ref_start && k < ref_stop) dot += polish_bias;
                    scores[j] = dot;
                    m_tile = fmaxf(m_tile, dot);
                } else {
                    scores[j] = -1e38f;
                }
            }
            const float m_new = fmaxf(m_i, m_tile);
            const float alpha = (m_i > -1e37f) ? __expf(m_i - m_new) : 0.0f;
            l_i *= alpha;
            o0 *= alpha; o1 *= alpha; o2 *= alpha; o3 *= alpha;

            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                if (k0 + j < Klen) {
                    const float p = __expf(scores[j] - m_new);
                    l_i += p;
                    const float4 vv = s_V[j][lane];
                    o0 = fmaf(p, vv.x, o0);
                    o1 = fmaf(p, vv.y, o1);
                    o2 = fmaf(p, vv.z, o2);
                    o3 = fmaf(p, vv.w, o3);
                }
            }
            m_i = m_new;
        }
        __syncthreads();
    }

    if (active_q) {
        const float inv_l = (l_i > 0.f) ? (1.f / l_i) : 0.f;
        reinterpret_cast<float4*>(O_out + (size_t)(b * L + l) * 1536 + q_h * 128)[lane] =
            make_float4(o0 * inv_l, o1 * inv_l, o2 * inv_l, o3 * inv_l);
    } else if (l < L) {
        reinterpret_cast<float4*>(O_out + (size_t)(b * L + l) * 1536 + q_h * 128)[lane] =
            make_float4(0.f, 0.f, 0.f, 0.f);
    }
}

// ============================================================================
// Kernel 6: Quantize O_out [N, 1536] -> O_i8 [N, 1536] + s_o [N]
// ============================================================================
__global__ void quant_i8_1536_kernel(
    const float* __restrict__ src, int8_t* __restrict__ dst_i8, float* __restrict__ out_s, int N)
{
    const int tok = blockIdx.x;
    if (tok >= N) return;
    const int tid = threadIdx.x; // 384 -> float4 (12 warps)

    const float4 v = reinterpret_cast<const float4*>(src + (size_t)tok * 1536)[tid];
    float am = warp_max_all(fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    __shared__ float s_am[12];  // no other use of shared in this kernel
    if ((tid & 31) == 0) s_am[tid >> 5] = am;
    __syncthreads();
    if (tid == 0) {
        float m = 0.f;
        #pragma unroll
        for (int w = 0; w < 12; ++w) m = fmaxf(m, s_am[w]);
        s_am[0] = (m > 1e-30f) ? (m / 127.0f) : 1.0f;
        s_am[1] = (m > 1e-30f) ? (127.0f / m) : 0.0f;
    }
    __syncthreads();
    const float s = s_am[0], inv_s = s_am[1];
    char4 q;
    q.x = (int8_t)__float2int_rn(fminf(127.f, fmaxf(-127.f, v.x * inv_s)));
    q.y = (int8_t)__float2int_rn(fminf(127.f, fmaxf(-127.f, v.y * inv_s)));
    q.z = (int8_t)__float2int_rn(fminf(127.f, fmaxf(-127.f, v.z * inv_s)));
    q.w = (int8_t)__float2int_rn(fminf(127.f, fmaxf(-127.f, v.w * inv_s)));
    reinterpret_cast<char4*>(dst_i8 + (size_t)tok * 1536)[tid] = q;
    if (tid == 0) out_s[tok] = s;
}

// SGEMM-path in-place softmax over d_S col-major [Kmax, 2L] per (b, kv_h):
// warp-per-column (column r=(g,l) contiguous over k), vals in registers, no SMEM.
template <int K_ITERS>
__global__ void softmax_gqa_inplace_kernel(
    float* __restrict__ S, const int32_t* __restrict__ kv_len,
    const int32_t* __restrict__ ref_beg, const int32_t* __restrict__ ref_end,
    float polish_bias, int B, int L, int Kmax)
{
    const int warp = threadIdx.x >> 5;               // 0..7
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.y * 8 + warp;             // packed column (g, l)
    if (r >= 2 * L) return;
    const int b = blockIdx.x / 6;
    const int kh = kv_len[b];
    const int rb = ref_beg[b], re = ref_end[b];
    float* col = S + ((size_t)blockIdx.x * (2 * L) + r) * Kmax;
    float vals[K_ITERS];
    #pragma unroll
    for (int j = 0; j < K_ITERS; ++j) {
        const int k = lane + j * 32;
        float v = -INFINITY;
        if (k < Kmax && k < kh) {
            v = col[k];
            if (polish_bias != 0.f && k >= rb && k < re) v += polish_bias;
        }
        vals[j] = v;
    }
    float m = -INFINITY;
    #pragma unroll
    for (int j = 0; j < K_ITERS; ++j) m = fmaxf(m, vals[j]);
    m = warp_max_all(m);
    float sum = 0.f;
    #pragma unroll
    for (int j = 0; j < K_ITERS; ++j) { vals[j] = (vals[j] == -INFINITY) ? 0.f : __expf(vals[j] - m); sum += vals[j]; }
    sum = warp_sum_all(sum);
    const float inv = (sum > 0.f) ? (1.f / sum) : 0.f;
    #pragma unroll
    for (int j = 0; j < K_ITERS; ++j) {
        const int k = lane + j * 32;
        if (k < Kmax) col[k] = vals[j] * inv;
    }
}

// Packed-layout variant of quant_i8_1536: src is [B, 6, 2, L, 128] (SGEMM2 output in d_Q).
__global__ void quant_i8_1536_packed_kernel(
    const float* __restrict__ src, int8_t* __restrict__ dst_i8, float* __restrict__ out_s, int B, int L, int N)
{
    const int tok = blockIdx.x;
    if (tok >= N) return;
    const int tid = threadIdx.x;                     // 384
    const int b = tok / L, l = tok % L;
    const int h = tid >> 5, lane = tid & 31;
    const size_t base = (((size_t)b * 6 + (h >> 1)) * (2 * L) + (h & 1) * L + l) * 128;
    const float4 v = reinterpret_cast<const float4*>(src + base)[lane];
    float am = warp_max_all(fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    __shared__ float s_am[12];
    if ((tid & 31) == 0) s_am[tid >> 5] = am;
    __syncthreads();
    if (tid == 0) {
        float m = 0.f;
        #pragma unroll
        for (int w = 0; w < 12; ++w) m = fmaxf(m, s_am[w]);
        s_am[0] = (m > 1e-30f) ? (m / 127.0f) : 1.0f;
        s_am[1] = (m > 1e-30f) ? (127.0f / m) : 0.0f;
    }
    __syncthreads();
    const float s = s_am[0], inv_s = s_am[1];
    char4 q;
    q.x = (int8_t)__float2int_rn(fminf(127.f, fmaxf(-127.f, v.x * inv_s)));
    q.y = (int8_t)__float2int_rn(fminf(127.f, fmaxf(-127.f, v.y * inv_s)));
    q.z = (int8_t)__float2int_rn(fminf(127.f, fmaxf(-127.f, v.z * inv_s)));
    q.w = (int8_t)__float2int_rn(fminf(127.f, fmaxf(-127.f, v.w * inv_s)));
    reinterpret_cast<char4*>(dst_i8 + (size_t)tok * 1536)[tid] = q;
    if (tid == 0) out_s[tok] = s;
}

// Debug-only (REVERB_SM61_POISON_TAIL=1): fill KV positions >= kv_len[b] with large finite
// sentinel 1e3 (NOT NaN: 0*1e3==0 catches mask leaks, 0*NaN would fail even correct code).
__global__ void poison_tail_kernel(float* __restrict__ KVc, const int32_t* __restrict__ kv_len, int B, int max_seq)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = B * 6 * max_seq;
    if (idx >= total) return;
    const int b = idx / (6 * max_seq);
    if ((idx % max_seq) < kv_len[b]) return;
    float* dst = KVc + (size_t)idx * 128;
    for (int c = 0; c < 128; ++c) dst[c] = 1e3f;
}

// ============================================================================
// Kernel 7: Fused Residual Add (W_o) + Post-Attn RMSNorm + Quantize I8 (1024)
// ============================================================================
__global__ void res_add_rmsnorm_quant_i8_1024_kernel(
    float* __restrict__ x,
    const int32_t* __restrict__ o_i32,
    const float*   __restrict__ s_w_o,
    const float*   __restrict__ s_o,
    const float*   __restrict__ gamma,
    int8_t* __restrict__ out_i8,
    float*  __restrict__ out_sx,
    float eps, int N)
{
    const int tok = blockIdx.x;
    if (tok >= N) return;
    const int tid = threadIdx.x; // 256

    const float so = s_o[tok];
    float4 xv = reinterpret_cast<const float4*>(x + (size_t)tok * 1024)[tid];
    const int4   ov = reinterpret_cast<const int4*>(o_i32 + (size_t)tok * 1024)[tid];
    const float4 sw = reinterpret_cast<const float4*>(s_w_o)[tid];
    const float4 g  = reinterpret_cast<const float4*>(gamma)[tid];

    xv.x = fmaf((float)ov.x, sw.x * so, xv.x);
    xv.y = fmaf((float)ov.y, sw.y * so, xv.y);
    xv.z = fmaf((float)ov.z, sw.z * so, xv.z);
    xv.w = fmaf((float)ov.w, sw.w * so, xv.w);
    reinterpret_cast<float4*>(x + (size_t)tok * 1024)[tid] = xv;

    float ss = warp_sum_all(xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w);
    __shared__ float s_buf[8];
    if ((tid & 31) == 0) s_buf[tid >> 5] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_buf[w];
        s_buf[0] = rsqrtf(tot * (1.0f / 1024.0f) + eps);
    }
    __syncthreads();
    const float inv_rms = s_buf[0];

    float4 v = make_float4(xv.x * inv_rms * g.x, xv.y * inv_rms * g.y,
                           xv.z * inv_rms * g.z, xv.w * inv_rms * g.w);
    float am = warp_max_all(fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    __shared__ float s_am[8];  // separate from s_buf: no race with the inv_rms readers
    if ((tid & 31) == 0) s_am[tid >> 5] = am;
    __syncthreads();
    if (tid == 0) {
        float m = 0.f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) m = fmaxf(m, s_am[w]);
        s_am[0] = (m > 1e-30f) ? (m / 127.0f) : 1.0f;
        s_am[1] = (m > 1e-30f) ? (127.0f / m) : 0.0f;
    }
    __syncthreads();
    const float sx = s_am[0], inv_sx = s_am[1];

    char4 q;
    q.x = (int8_t)__float2int_rn(fminf(127.f, fmaxf(-127.f, v.x * inv_sx)));
    q.y = (int8_t)__float2int_rn(fminf(127.f, fmaxf(-127.f, v.y * inv_sx)));
    q.z = (int8_t)__float2int_rn(fminf(127.f, fmaxf(-127.f, v.z * inv_sx)));
    q.w = (int8_t)__float2int_rn(fminf(127.f, fmaxf(-127.f, v.w * inv_sx)));
    reinterpret_cast<char4*>(out_i8 + (size_t)tok * 1024)[tid] = q;
    if (tid == 0) out_sx[tok] = sx;
}

// ============================================================================
// Kernel 8: Fused Gate+Up Dequant + SiLU(gate)*up + INT8 Quantize (2048)
// ============================================================================
__global__ void swiglu_quant_i8_2048_kernel(
    const int32_t* __restrict__ gu_i32,
    const float*   __restrict__ s_w_gu,
    const float*   __restrict__ s_x,
    int8_t* __restrict__ mid_i8,
    float*  __restrict__ s_mid,
    int N)
{
    const int tok = blockIdx.x;
    if (tok >= N) return;
    const int tid = threadIdx.x; // 256 -> 2 x float4 blocks (c0 = tid*4, c1 = 1024 + tid*4)
    const float sx = s_x[tok];
    const int32_t* row = gu_i32 + (size_t)tok * 4096;

    const int c0 = tid * 4;
    const int c1 = 1024 + c0;

    auto silu_mul4 = [&](int c, float& y0, float& y1, float& y2, float& y3) -> float {
        const int4   gv  = reinterpret_cast<const int4*>(row + c)[0];
        const int4   uv  = reinterpret_cast<const int4*>(row + c + 2048)[0];
        const float4 sg  = reinterpret_cast<const float4*>(s_w_gu + c)[0];
        const float4 su  = reinterpret_cast<const float4*>(s_w_gu + c + 2048)[0];
        const float g0 = (float)gv.x * (sg.x * sx), u0 = (float)uv.x * (su.x * sx);
        const float g1 = (float)gv.y * (sg.y * sx), u1 = (float)uv.y * (su.y * sx);
        const float g2 = (float)gv.z * (sg.z * sx), u2 = (float)uv.z * (su.z * sx);
        const float g3 = (float)gv.w * (sg.w * sx), u3 = (float)uv.w * (su.w * sx);
        y0 = (g0 / (1.0f + __expf(-g0))) * u0;
        y1 = (g1 / (1.0f + __expf(-g1))) * u1;
        y2 = (g2 / (1.0f + __expf(-g2))) * u2;
        y3 = (g3 / (1.0f + __expf(-g3))) * u3;
        return fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
    };

    float y0, y1, y2, y3, y4, y5, y6, y7;
    float am = fmaxf(silu_mul4(c0, y0, y1, y2, y3), silu_mul4(c1, y4, y5, y6, y7));
    am = warp_max_all(am);
    __shared__ float s_am[8];
    if ((tid & 31) == 0) s_am[tid >> 5] = am;
    __syncthreads();
    if (tid == 0) {
        float m = 0.f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) m = fmaxf(m, s_am[w]);
        s_am[0] = (m > 1e-30f) ? (m / 127.0f) : 1.0f;
        s_am[1] = (m > 1e-30f) ? (127.0f / m) : 0.0f;
    }
    __syncthreads();
    const float sm = s_am[0], inv_sm = s_am[1];

    auto pack_q4 = [&](float a, float b, float c, float d) -> char4 {
        char4 q;
        q.x = (int8_t)__float2int_rn(fminf(127.f, fmaxf(-127.f, a * inv_sm)));
        q.y = (int8_t)__float2int_rn(fminf(127.f, fmaxf(-127.f, b * inv_sm)));
        q.z = (int8_t)__float2int_rn(fminf(127.f, fmaxf(-127.f, c * inv_sm)));
        q.w = (int8_t)__float2int_rn(fminf(127.f, fmaxf(-127.f, d * inv_sm)));
        return q;
    };
    int8_t* dst = mid_i8 + (size_t)tok * 2048;
    reinterpret_cast<char4*>(dst + c0)[0] = pack_q4(y0, y1, y2, y3);
    reinterpret_cast<char4*>(dst + c1)[0] = pack_q4(y4, y5, y6, y7);
    if (tid == 0) s_mid[tok] = sm;
}

// ============================================================================
// Kernel 9: W_down Residual Add (x += dequant(down_i32))
// ============================================================================
__global__ void res_add_down_f32_1024_kernel(
    float* __restrict__ x,
    const int32_t* __restrict__ down_i32,
    const float*   __restrict__ s_w_down,
    const float*   __restrict__ s_mid,
    int N)
{
    const int tok = blockIdx.x;
    if (tok >= N) return;
    const int tid = threadIdx.x; // 256

    const float sm = s_mid[tok];
    float4 xv = reinterpret_cast<const float4*>(x + (size_t)tok * 1024)[tid];
    const int4   dv = reinterpret_cast<const int4*>(down_i32 + (size_t)tok * 1024)[tid];
    const float4 sw = reinterpret_cast<const float4*>(s_w_down)[tid];
    xv.x = fmaf((float)dv.x, sw.x * sm, xv.x);
    xv.y = fmaf((float)dv.y, sw.y * sm, xv.y);
    xv.z = fmaf((float)dv.z, sw.z * sm, xv.z);
    xv.w = fmaf((float)dv.w, sw.w * sm, xv.w);
    reinterpret_cast<float4*>(x + (size_t)tok * 1024)[tid] = xv;
}

// ============================================================================
// Kernel 10: GPU ID/Sampler Helpers (Zero Logits D2H, Zero Polish Host Bounce)
// ============================================================================
__global__ void init_masked_ids_kernel(int32_t* ids, int B, int F_max, int V, int mask_id) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = B * 8 * F_max;
    if (idx >= total) return;
    const int cb = (idx / F_max) % 8;
    ids[idx] = mask_id + cb * V;
}

__global__ void scatter_cb01_to_ids_kernel(
    const int32_t* __restrict__ cb01_tokens, // [B, 2, F_max]
    const int32_t* __restrict__ F_lens,
    int32_t* __restrict__ d_ids,             // [B, 8, F_max]
    int32_t* __restrict__ out_codes,         // optional (non-null on final main step)
    int B, int F_max, int V)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * 2 * F_max) return;
    const int b  = idx / (2 * F_max);
    const int rem = idx % (2 * F_max);
    const int cb = rem / F_max;
    const int f  = rem % F_max;
    const int32_t tok = cb01_tokens[idx];
    const size_t dst = ((size_t)b * 8 + cb) * F_max + f;
    d_ids[dst] = tok + cb * V;
    if (out_codes != nullptr && f < F_lens[b]) {
        out_codes[dst] = tok;
    }
}

__global__ void batch_main_stats_kernel(
    const float*   __restrict__ logits,   // [B * F_max, 2 * V]
    const int32_t* __restrict__ tokens,   // [B, 2, F_max]
    const int32_t* __restrict__ F_lens,   // [B]
    int32_t* __restrict__ out_pred,       // [B, 2, F_max]
    float*   __restrict__ out_conf,       // [B, 2, F_max]
    float*   __restrict__ out_held_lp,    // [B, 2, F_max]
    int B, int F_max, int V, int K, int mask_id)
{
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane    = threadIdx.x & 31;
    if (warp_id >= B * 2 * F_max) return;

    const int b   = warp_id / (2 * F_max);
    const int rem = warp_id % (2 * F_max);
    const int c   = rem / F_max;
    const int f   = rem % F_max;
    if (f >= F_lens[b]) return;

    const float* row = logits + (size_t)(b * F_max + f) * (2 * V) + (size_t)c * V;

    float lpeak = -1e38f, lbest_v = -1e38f;
    int   lbest_i = 0;
    for (int i = lane; i < V; i += 32) {
        float v = row[i];
        lpeak = fmaxf(lpeak, v);
        if (i < K && (v > lbest_v || (v == lbest_v && i < lbest_i))) { lbest_v = v; lbest_i = i; }
    }
    const float peak = warp_max_all(lpeak);

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, lbest_v, off);
        int   oi = __shfl_down_sync(0xffffffffu, lbest_i, off);
        if (ov > lbest_v || (ov == lbest_v && oi < lbest_i)) { lbest_v = ov; lbest_i = oi; }
    }

    float lsum = 0.0f;
    for (int i = lane; i < V; i += 32) lsum += __expf(row[i] - peak);
    const float tsum = warp_sum_all(lsum);

    if (lane == 0) {
        const float lse = peak + logf(tsum);
        out_pred[warp_id] = lbest_i;
        out_conf[warp_id] = lbest_v - lse;
        const int32_t held = tokens[warp_id];
        out_held_lp[warp_id] = (held != mask_id)
            ? (row[held < (K - 1) ? held : (K - 1)] - lse)
            : INFINITY;
    }
}

// Writes BOTH out_codes (cb 2..3) AND d_ids (cb 2..3 + offset) in VRAM -> ZERO Polish-2 host bounce!
__global__ void batch_polish1_kernel(
    const float*   __restrict__ logits,       // [B * F_max, 6 * V] (cb 2..7)
    const int32_t* __restrict__ F_lens,
    int32_t* __restrict__ out_codes,          // [B, 8, F_max]
    int32_t* __restrict__ d_ids,              // [B, 8, F_max]
    float*   __restrict__ first_lp_gpu,       // [B, 4, F_max, K]
    int B, int F_max, int V, int K)
{
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane    = threadIdx.x & 31;
    if (warp_id >= B * 6 * F_max) return;

    const int b   = warp_id / (6 * F_max);
    const int rem = warp_id % (6 * F_max);
    const int c   = rem / F_max; // 0..1 -> cb 2..3; 2..5 -> cb 4..7
    const int f   = rem % F_max;
    if (f >= F_lens[b]) return;

    const float* row = logits + (size_t)(b * F_max + f) * (6 * V) + (size_t)c * V;
    if (c < 2) {
        float bv = -1e38f; int bi = 0;
        for (int i = lane; i < K; i += 32) {
            float v = row[i];
            if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, bv, off);
            int   oi = __shfl_down_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
            const int cb = 2 + c;
            const size_t dst = ((size_t)b * 8 + cb) * F_max + f;
            out_codes[dst] = bi;
            d_ids[dst]     = bi + cb * V;
        }
    } else {
        float lpeak = -1e38f;
        for (int i = lane; i < V; i += 32) lpeak = fmaxf(lpeak, row[i]);
        const float peak = warp_max_all(lpeak);
        float lsum = 0.0f;
        for (int i = lane; i < V; i += 32) lsum += __expf(row[i] - peak);
        const float lse = peak + logf(warp_sum_all(lsum));
        float* dst = first_lp_gpu + (((size_t)b * 4 + (c - 2)) * F_max + f) * K;
        for (int i = lane; i < K; i += 32) dst[i] = row[i] - lse;
    }
}

__global__ void batch_polish2_guided_kernel(
    const float*   __restrict__ logits,       // [B * F_max, 4 * V] (cb 4..7)
    const float*   __restrict__ first_lp_gpu, // [B, 4, F_max, K]
    const int32_t* __restrict__ F_lens,
    int32_t* __restrict__ out_codes,          // [B, 8, F_max]
    float guidance, int B, int F_max, int V, int K)
{
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane    = threadIdx.x & 31;
    if (warp_id >= B * 4 * F_max) return;

    const int b   = warp_id / (4 * F_max);
    const int rem = warp_id % (4 * F_max);
    const int c   = rem / F_max;
    const int f   = rem % F_max;
    if (f >= F_lens[b]) return;

    const float* row     = logits + (size_t)(b * F_max + f) * (4 * V) + (size_t)c * V;
    const float* earlier = first_lp_gpu + (((size_t)b * 4 + c) * F_max + f) * K;

    float lpeak = -1e38f;
    for (int i = lane; i < V; i += 32) lpeak = fmaxf(lpeak, row[i]);
    const float peak = warp_max_all(lpeak);
    float lsum = 0.0f;
    for (int i = lane; i < V; i += 32) lsum += __expf(row[i] - peak);
    const float lse = peak + logf(warp_sum_all(lsum));

    float bv = -1e38f; int bi = 0;
    for (int i = lane; i < K; i += 32) {
        float sec = row[i] - lse;
        float g   = sec + guidance * (sec - earlier[i]);
        if (g > bv || (g == bv && i < bi)) { bv = g; bi = i; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, bv, off);
        int   oi = __shfl_down_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) out_codes[((size_t)b * 8 + (4 + c)) * F_max + f] = bi;
}

// ============================================================================
// Host Engine & C API
// ============================================================================
struct ReverbLayerPtrs {
    const float  *in_norm, *post_norm, *q_norm, *k_norm;
    const int8_t *w_qkv; const float *s_qkv;
    const int8_t *w_o;   const float *s_o;
    const int8_t *w_gu;  const float *s_gu;
    const int8_t *w_dn;  const float *s_dn;
};

struct ReverbSM61Stats {
    float prefix_ms, passes_ms, sampler_ms, total_ms;
    float gemm_ms, attn_ms, glue_ms, sampler_sync_ms;  // REVERB_SM61_PROFILE_LAYER=1 (0 otherwise)
};

struct ReverbSM61Ctx {
    cublasHandle_t cublas = nullptr;
    cudaStream_t   stream = nullptr;
    bool owns_stream = true;
    bool attn_sgemm = true;       // default SGEMM (Step-1 gates green); REVERB_SM61_ATTN=flash rolls back
    bool profile = false;         // REVERB_SM61_PROFILE_LAYER=1
    bool poison_tail = false;     // REVERB_SM61_POISON_TAIL=1 (debug)
    // per-projection tuned algos (M identifies the projection: 3072 qkv, 1024 o/down, 4096 gu)
    cublasGemmAlgo_t algo_qkv = CUBLAS_GEMM_DEFAULT;
    cublasGemmAlgo_t algo_o   = CUBLAS_GEMM_DEFAULT;
    cublasGemmAlgo_t algo_gu  = CUBLAS_GEMM_DEFAULT;
    cublasGemmAlgo_t algo_dn  = CUBLAS_GEMM_DEFAULT;

    float eps = 1e-6f;
    float rope_theta = 1000000.0f;
    int max_B = 4, max_seq = 768, max_F = 512;

    const int8_t* audio_emb_i8 = nullptr;
    const float*  audio_emb_s  = nullptr;
    const float*  audio_heads  = nullptr;
    const float*  final_norm   = nullptr;
    ReverbLayerPtrs layers[24]{};

    float   *d_x = nullptr, *d_Q = nullptr, *d_O = nullptr, *d_K = nullptr, *d_V = nullptr;
    float   *d_sx = nullptr, *d_so = nullptr, *d_smid = nullptr;
    float   *d_logits = nullptr, *d_first_lp = nullptr;
    float   *d_S = nullptr; size_t d_S_cap = 0;   // SGEMM attention workspace, grow-only
    int8_t  *d_xi8 = nullptr, *d_oi8 = nullptr, *d_midi8 = nullptr;
    int32_t *d_i32 = nullptr, *d_ids = nullptr, *d_tokens = nullptr;
    int32_t *d_kv_off = nullptr, *d_valid_len = nullptr, *d_kv_len = nullptr;
    int32_t *d_ref_beg = nullptr, *d_ref_end = nullptr;
    int32_t *d_pred = nullptr, *h_pred = nullptr, *h_tokens = nullptr;
    float   *d_conf = nullptr, *d_held_lp = nullptr, *h_conf = nullptr, *h_held_lp = nullptr;

    cudaEvent_t ev_t0 = nullptr, ev_t1 = nullptr, ev_t2 = nullptr;
    cudaEvent_t ev_pa = nullptr, ev_pb = nullptr;   // profiler segment events
    ReverbSM61Stats stats{};
};

static inline cublasGemmAlgo_t gemm_algo_for(ReverbSM61Ctx* c, int M, int K) {
    if (M == 3072) return c->algo_qkv;
    if (M == 4096) return c->algo_gu;
    return (K == 1536) ? c->algo_o : c->algo_dn;
}

static inline void gemm_w8a8(
    ReverbSM61Ctx* c, const int8_t* W, const int8_t* X, int32_t* Y, int M, int N, int K)
{
    const int32_t alpha = 1, beta = 0;
    cublasGemmEx(c->cublas, CUBLAS_OP_T, CUBLAS_OP_N, M, N, K, &alpha,
                 W, CUDA_R_8I, K, X, CUDA_R_8I, K, &beta,
                 Y, CUDA_R_32I, M, CUBLAS_COMPUTE_32I, gemm_algo_for(c, M, K));
}

static inline void gemm_f32_heads(
    ReverbSM61Ctx* c, const float* W_heads, const float* X_norm, float* logits, int M, int N, int K)
{
    const float alpha = 1.0f, beta = 0.0f;
    cublasSgemm(c->cublas, CUBLAS_OP_T, CUBLAS_OP_N, M, N, K, &alpha,
                W_heads, K, X_norm, K, &beta, logits, M);
}

static bool ensure_s_workspace(ReverbSM61Ctx* c, size_t need_floats) {
    if (need_floats <= c->d_S_cap) return true;
    if (need_floats * sizeof(float) > (size_t)256 * 1024 * 1024) return false;  // hard cap -> flash fallback
    cudaStreamSynchronize(c->stream);
    if (c->d_S) cudaFree(c->d_S);
    size_t cap = need_floats;
    if (c->d_S_cap && cap < c->d_S_cap * 2) cap = c->d_S_cap * 2;
    if (cudaMalloc(&c->d_S, cap * sizeof(float)) != cudaSuccess) { c->d_S = nullptr; c->d_S_cap = 0; return false; }
    c->d_S_cap = cap;
    return true;
}

static void run_layers(
    ReverbSM61Ctx* c, int first_layer, int num_layers, int B, int L, float polish_bias, int kmax_host)
{
    const int N = B * L;
    const size_t kv_layer_stride = (size_t)c->max_B * 6 * c->max_seq * 128;
    // KV per layer is one contiguous [max_B, 6, max_seq, 128] block: uniform batch stride.
    const long long kv_batch_stride = (long long)c->max_seq * 128;
    // profiler segment timing: bucket 0=gemm 1=attn 2=glue (sync per segment; profiling only)
    auto seg = [&](int bucket, auto&& fn) {
        if (!c->profile) { fn(); return; }
        cudaEventRecord(c->ev_pa, c->stream); fn(); cudaEventRecord(c->ev_pb, c->stream);
        cudaEventSynchronize(c->ev_pb);
        float ms = 0.f; cudaEventElapsedTime(&ms, c->ev_pa, c->ev_pb);
        if (bucket == 0) c->stats.gemm_ms += ms; else if (bucket == 1) c->stats.attn_ms += ms; else c->stats.glue_ms += ms;
    };
    const bool use_sgemm = c->attn_sgemm && kmax_host > 0 && kmax_host <= 1024 &&
        ensure_s_workspace(c, (size_t)B * 6 * kmax_host * 2 * L);
    if (c->attn_sgemm && !use_sgemm)
        std::printf("[reverb_sm61] SGEMM workspace/Kmax rejected (Kmax=%d) -> flash fallback\n", kmax_host);
    for (int i = first_layer; i < first_layer + num_layers; ++i) {
        const auto& lw = c->layers[i];
        float* Kc = c->d_K + (size_t)i * kv_layer_stride;
        float* Vc = c->d_V + (size_t)i * kv_layer_stride;

        seg(2, [&] { rmsnorm_quant_i8_1024_kernel<<<N, 256, 0, c->stream>>>(
            c->d_x, lw.in_norm, c->d_xi8, c->d_sx, c->eps, N); });
        seg(0, [&] { gemm_w8a8(c, lw.w_qkv, c->d_xi8, c->d_i32, 3072, N, 1024); });
        seg(2, [&] { qkv_dequant_qknorm_rope_kvwrite_kernel<<<dim3(N, 24), 64, 0, c->stream>>>(
            c->d_i32, lw.s_qkv, c->d_sx, lw.q_norm, lw.k_norm,
            c->d_kv_off, c->d_valid_len, c->d_Q, Kc, Vc, c->eps, B, L, c->max_seq, use_sgemm ? 1 : 0); });
        if (c->poison_tail) {
            const int tot = B * 6 * c->max_seq;
            poison_tail_kernel<<<(tot + 255) / 256, 256, 0, c->stream>>>(Kc, c->d_kv_len, B, c->max_seq);
            poison_tail_kernel<<<(tot + 255) / 256, 256, 0, c->stream>>>(Vc, c->d_kv_len, B, c->max_seq);
        }
        if (use_sgemm) {
            seg(1, [&] {
                const float alpha = 0.08838834764831845f, zero = 0.f;  // 1/sqrt(128)
                // S^T cm [Kmax, 2L] = K(cm lda=128, OP_T) x Qpacked(cm [128,2L], OP_N); row-major buffers read as cm transposes.
                cublasSgemmStridedBatched(c->cublas, CUBLAS_OP_T, CUBLAS_OP_N, kmax_host, 2 * L, 128, &alpha,
                    Kc, 128, kv_batch_stride, c->d_Q, 128, (long long)2 * L * 128,
                    &zero, c->d_S, kmax_host, (long long)kmax_host * 2 * L, B * 6);
                const dim3 sm_grid(B * 6, (2 * L + 7) / 8);
                if (kmax_host <= 256) {
                    softmax_gqa_inplace_kernel<8><<<sm_grid, 256, 0, c->stream>>>(
                        c->d_S, c->d_kv_len, c->d_ref_beg, c->d_ref_end, polish_bias, B, L, kmax_host);
                } else if (kmax_host <= 512) {
                    softmax_gqa_inplace_kernel<16><<<sm_grid, 256, 0, c->stream>>>(
                        c->d_S, c->d_kv_len, c->d_ref_beg, c->d_ref_end, polish_bias, B, L, kmax_host);
                } else {
                    softmax_gqa_inplace_kernel<32><<<sm_grid, 256, 0, c->stream>>>(
                        c->d_S, c->d_kv_len, c->d_ref_beg, c->d_ref_end, polish_bias, B, L, kmax_host);
                }
                const float one = 1.f;
                // O^T cm [128, 2L] = V(cm OP_N) x P(cm OP_N) -> packed row-major O written back into d_Q.
                cublasSgemmStridedBatched(c->cublas, CUBLAS_OP_N, CUBLAS_OP_N, 128, 2 * L, kmax_host, &one,
                    Vc, 128, kv_batch_stride, c->d_S, kmax_host, (long long)kmax_host * 2 * L,
                    &zero, c->d_Q, 128, (long long)2 * L * 128, B * 6);
            });
            seg(2, [&] { quant_i8_1536_packed_kernel<<<N, 384, 0, c->stream>>>(c->d_Q, c->d_oi8, c->d_so, B, L, N); });
        } else {
            seg(1, [&] { flash_attn_gqa_f32_sm61_kernel<<<dim3(B * 6, (L + 3) / 4), 256, 0, c->stream>>>(
                c->d_Q, Kc, Vc, c->d_valid_len, c->d_kv_len, c->d_ref_beg, c->d_ref_end,
                c->d_O, polish_bias, B, L, c->max_seq); });
            seg(2, [&] { quant_i8_1536_kernel<<<N, 384, 0, c->stream>>>(c->d_O, c->d_oi8, c->d_so, N); });
        }
        seg(0, [&] { gemm_w8a8(c, lw.w_o, c->d_oi8, c->d_i32, 1024, N, 1536); });

        seg(2, [&] { res_add_rmsnorm_quant_i8_1024_kernel<<<N, 256, 0, c->stream>>>(
            c->d_x, c->d_i32, lw.s_o, c->d_so, lw.post_norm, c->d_xi8, c->d_sx, c->eps, N); });
        seg(0, [&] { gemm_w8a8(c, lw.w_gu, c->d_xi8, c->d_i32, 4096, N, 1024); });

        seg(2, [&] { swiglu_quant_i8_2048_kernel<<<N, 256, 0, c->stream>>>(
            c->d_i32, lw.s_gu, c->d_sx, c->d_midi8, c->d_smid, N); });
        seg(0, [&] { gemm_w8a8(c, lw.w_dn, c->d_midi8, c->d_i32, 1024, N, 2048); });

        seg(2, [&] { res_add_down_f32_1024_kernel<<<N, 256, 0, c->stream>>>(
            c->d_x, c->d_i32, lw.s_dn, c->d_smid, N); });
    }
}

static std::vector<double> time_steps_f32(int steps, float t_shift) {
    const int n = steps + 1;
    std::vector<double> out(n);
    const float step = n > 1 ? 1.0f / (float)(n - 1) : 0.0f;
    const int halfway = n / 2;
    const float one_minus = (float)(1.0 - (double)t_shift);
    for (int i = 0; i < n; ++i) {
        volatile float prod = step * (float)(i < halfway ? i : n - i - 1);
        float t = i < halfway ? prod : 1.0f - prod;
        volatile float ps = one_minus * t;
        out[i] = (double)((t_shift * t) / (1.0f - ps));
    }
    return out;
}

static std::vector<int> ranks_vec(const std::vector<float>& s, bool desc) {
    std::vector<int> ord(s.size()), out(s.size());
    std::iota(ord.begin(), ord.end(), 0);
    std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) {
        return desc ? s[a] > s[b] : s[a] < s[b];
    });
    for (size_t i = 0; i < ord.size(); ++i) out[ord[i]] = (int)i;
    return out;
}

static cublasGemmAlgo_t tune_w8a8_shape(
    ReverbSM61Ctx* c, const int8_t* W, const int8_t* X, int32_t* Y, int M, int N, int K)
{
    const int32_t alpha = 1, beta = 0;
    cublasGemmAlgo_t best_algo = CUBLAS_GEMM_DEFAULT;
    float best_ms = 1e30f;
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    std::vector<cublasGemmAlgo_t> cands = {CUBLAS_GEMM_DEFAULT};
    for (int a = 0; a <= 23; ++a) cands.push_back((cublasGemmAlgo_t)(CUBLAS_GEMM_ALGO0 + a));
    for (auto algo : cands) {
        // validity first: unsupported algos are skipped without poisoning the stream
        cublasStatus_t st = cublasGemmEx(
            c->cublas, CUBLAS_OP_T, CUBLAS_OP_N, M, N, K, &alpha,
            W, CUDA_R_8I, K, X, CUDA_R_8I, K, &beta,
            Y, CUDA_R_32I, M, CUBLAS_COMPUTE_32I, algo);
        if (st != CUBLAS_STATUS_SUCCESS || cudaStreamSynchronize(c->stream) != cudaSuccess) {
            cudaGetLastError();
            continue;
        }
        cudaEventRecord(e0, c->stream);
        for (int it = 0; it < 10; ++it) {
            cublasGemmEx(c->cublas, CUBLAS_OP_T, CUBLAS_OP_N, M, N, K, &alpha,
                         W, CUDA_R_8I, K, X, CUDA_R_8I, K, &beta,
                         Y, CUDA_R_32I, M, CUBLAS_COMPUTE_32I, algo);
        }
        cudaEventRecord(e1, c->stream);
        cudaEventSynchronize(e1);
        float ms = 0.f;
        cudaEventElapsedTime(&ms, e0, e1);
        if (ms < best_ms) { best_ms = ms; best_algo = algo; }
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    const double tops = (2.0 * M * N * K * 10.0) / (best_ms * 1e9);
    std::printf("[tune M=%4d N=%4d K=%4d] best_algo=%2d  %.3f ms/call  (%.1f TOPS)\n",
                M, N, K, (int)best_algo, best_ms / 10.0f, tops);
    std::fflush(stdout);
    return best_algo;
}

extern "C" {

void reverb_sm61_autotune(void* ctx_ptr, int ref_N) {
    auto* c = (ReverbSM61Ctx*)ctx_ptr;
    const auto& l0 = c->layers[0];
    c->algo_qkv = tune_w8a8_shape(c, l0.w_qkv, c->d_xi8,   c->d_i32, 3072, ref_N, 1024);
    c->algo_o   = tune_w8a8_shape(c, l0.w_o,   c->d_oi8,   c->d_i32, 1024, ref_N, 1536);
    c->algo_gu  = tune_w8a8_shape(c, l0.w_gu,  c->d_xi8,   c->d_i32, 4096, ref_N, 1024);
    c->algo_dn  = tune_w8a8_shape(c, l0.w_dn,  c->d_midi8, c->d_i32, 1024, ref_N, 2048);
}

void* reverb_sm61_create(int max_B, int max_seq, int max_F) {
    auto* c = new ReverbSM61Ctx();
    c->max_B = max_B; c->max_seq = max_seq; c->max_F = max_F;
    cudaStreamCreate(&c->stream);
    c->owns_stream = true;
    cublasCreate(&c->cublas);
    // Split-K kernels accumulate via atomics, which makes FP32 results run-to-run
    // nondeterministic; int8 rounding then flips codes and diffusion diverges.
    cublasSetAtomicsMode(c->cublas, CUBLAS_ATOMICS_NOT_ALLOWED);
    cublasSetStream(c->cublas, c->stream);

    if (const char* e = std::getenv("REVERB_SM61_ATTN")) c->attn_sgemm = (std::string(e) != "flash");
    if (const char* e = std::getenv("REVERB_SM61_PROFILE_LAYER")) c->profile = (std::string(e) == "1");
    if (const char* e = std::getenv("REVERB_SM61_POISON_TAIL")) c->poison_tail = (std::string(e) == "1");

    const size_t N = (size_t)max_B * max_seq;
    cudaMalloc(&c->d_x,        N * 1024 * sizeof(float));
    cudaMalloc(&c->d_Q,        N * 1536 * sizeof(float));
    cudaMalloc(&c->d_O,        N * 1536 * sizeof(float));
    cudaMalloc(&c->d_K,        24ULL * max_B * 6 * max_seq * 128 * sizeof(float));
    cudaMalloc(&c->d_V,        24ULL * max_B * 6 * max_seq * 128 * sizeof(float));
    cudaMalloc(&c->d_sx,       N * sizeof(float));
    cudaMalloc(&c->d_so,       N * sizeof(float));
    cudaMalloc(&c->d_smid,     N * sizeof(float));
    cudaMalloc(&c->d_logits,   (size_t)max_B * max_F * 6 * 1025 * sizeof(float));
    cudaMalloc(&c->d_first_lp, (size_t)max_B * max_F * 4 * 1024 * sizeof(float));
    cudaMalloc(&c->d_xi8,      N * 1024);
    cudaMalloc(&c->d_oi8,      N * 1536);
    cudaMalloc(&c->d_midi8,    N * 2048);
    cudaMalloc(&c->d_i32,      N * 4096 * sizeof(int32_t));
    cudaMalloc(&c->d_ids,      (size_t)max_B * 8 * max_F * sizeof(int32_t));
    cudaMalloc(&c->d_tokens,   (size_t)max_B * 2 * max_F * sizeof(int32_t));
    cudaMalloc(&c->d_kv_off,   max_B * sizeof(int32_t));
    cudaMalloc(&c->d_valid_len,max_B * sizeof(int32_t));
    cudaMalloc(&c->d_kv_len,   max_B * sizeof(int32_t));
    cudaMalloc(&c->d_ref_beg,  max_B * sizeof(int32_t));
    cudaMalloc(&c->d_ref_end,  max_B * sizeof(int32_t));
    cudaMalloc(&c->d_pred,     (size_t)max_B * 2 * max_F * sizeof(int32_t));
    cudaMalloc(&c->d_conf,     (size_t)max_B * 2 * max_F * sizeof(float));
    cudaMalloc(&c->d_held_lp,  (size_t)max_B * 2 * max_F * sizeof(float));

    cudaHostAlloc(&c->h_tokens,  (size_t)max_B * 2 * max_F * sizeof(int32_t), cudaHostAllocDefault);
    cudaHostAlloc(&c->h_pred,    (size_t)max_B * 2 * max_F * sizeof(int32_t), cudaHostAllocDefault);
    cudaHostAlloc(&c->h_conf,    (size_t)max_B * 2 * max_F * sizeof(float),   cudaHostAllocDefault);
    cudaHostAlloc(&c->h_held_lp, (size_t)max_B * 2 * max_F * sizeof(float),   cudaHostAllocDefault);

    cudaEventCreate(&c->ev_t0);
    cudaEventCreate(&c->ev_t1);
    cudaEventCreate(&c->ev_t2);
    cudaEventCreate(&c->ev_pa);
    cudaEventCreate(&c->ev_pb);
    // Zero KV/Q once: SGEMM attention reads padded tails (masked to exact 0 in softmax);
    // stale values are then always finite, so 0*finite==0 can never produce NaN.
    const size_t kv_bytes = (size_t)24 * max_B * 6 * max_seq * 128 * sizeof(float);
    cudaMemsetAsync(c->d_K, 0, kv_bytes, c->stream);
    cudaMemsetAsync(c->d_V, 0, kv_bytes, c->stream);
    cudaMemsetAsync(c->d_Q, 0, N * 1536 * sizeof(float), c->stream);
    return c;
}

void reverb_sm61_destroy(void* ctx_ptr) {
    auto* c = (ReverbSM61Ctx*)ctx_ptr;
    if (!c) return;
    cudaStreamSynchronize(c->stream);
    if (c->d_S) cudaFree(c->d_S);
    cudaEventDestroy(c->ev_t0); cudaEventDestroy(c->ev_t1); cudaEventDestroy(c->ev_t2);
    cudaEventDestroy(c->ev_pa); cudaEventDestroy(c->ev_pb);
    cudaFree(c->d_x); cudaFree(c->d_Q); cudaFree(c->d_O); cudaFree(c->d_K); cudaFree(c->d_V);
    cudaFree(c->d_sx); cudaFree(c->d_so); cudaFree(c->d_smid);
    cudaFree(c->d_logits); cudaFree(c->d_first_lp);
    cudaFree(c->d_xi8); cudaFree(c->d_oi8); cudaFree(c->d_midi8); cudaFree(c->d_i32);
    cudaFree(c->d_ids); cudaFree(c->d_tokens);
    cudaFree(c->d_kv_off); cudaFree(c->d_valid_len); cudaFree(c->d_kv_len);
    cudaFree(c->d_ref_beg); cudaFree(c->d_ref_end);
    cudaFree(c->d_pred); cudaFree(c->d_conf); cudaFree(c->d_held_lp);
    cudaFreeHost(c->h_tokens); cudaFreeHost(c->h_pred);
    cudaFreeHost(c->h_conf); cudaFreeHost(c->h_held_lp);
    cublasDestroy(c->cublas);
    if (c->owns_stream) cudaStreamDestroy(c->stream);
    delete c;
}

void reverb_sm61_set_stream(void* ctx_ptr, void* cuda_stream_ptr) {
    auto* c = (ReverbSM61Ctx*)ctx_ptr;
    if (c->owns_stream && c->stream) cudaStreamDestroy(c->stream);
    c->stream = (cudaStream_t)cuda_stream_ptr;
    c->owns_stream = false;
    cublasSetStream(c->cublas, c->stream);
}

void reverb_sm61_set_config(void* ctx_ptr, float eps, float rope_theta) {
    auto* c = (ReverbSM61Ctx*)ctx_ptr;
    c->eps = eps;
    c->rope_theta = rope_theta;
    float h_inv[64];
    for (int i = 0; i < 64; ++i) {
        h_inv[i] = (float)std::pow((double)rope_theta, -2.0 * (double)i / 128.0);
    }
    cudaMemcpyToSymbol(c_rope_inv_freq, h_inv, sizeof(h_inv));
}

void reverb_sm61_set_globals(void* ctx_ptr, const int8_t* audio_emb_i8, const float* audio_emb_s,
                             const float* audio_heads, const float* final_norm) {
    auto* c = (ReverbSM61Ctx*)ctx_ptr;
    c->audio_emb_i8 = audio_emb_i8;
    c->audio_emb_s  = audio_emb_s;
    c->audio_heads  = audio_heads;
    c->final_norm   = final_norm;
}

void reverb_sm61_set_layer(
    void* ctx_ptr, int idx,
    const float* in_norm, const float* post_norm, const float* q_norm, const float* k_norm,
    const int8_t* w_qkv, const float* s_qkv, const int8_t* w_o, const float* s_o,
    const int8_t* w_gu,  const float* s_gu,  const int8_t* w_dn, const float* s_dn)
{
    ((ReverbSM61Ctx*)ctx_ptr)->layers[idx] = {
        in_norm, post_norm, q_norm, k_norm, w_qkv, s_qkv, w_o, s_o, w_gu, s_gu, w_dn, s_dn
    };
}

void reverb_sm61_last_stats(void* ctx_ptr, ReverbSM61Stats* out) {
    *out = ((ReverbSM61Ctx*)ctx_ptr)->stats;
}

// Test C1: Layer-0 parity (supports optional polish_bias over [ref_beg, ref_end))
int reverb_sm61_test_layer0(
    void* ctx_ptr, const float* x_in_gpu, float* x_out_gpu, int L,
    int ref_beg, int ref_end, float polish_bias)
{
    auto* c = (ReverbSM61Ctx*)ctx_ptr;
    if (L <= 0 || L > c->max_seq) return -1;
    const int32_t zero = 0, len = L, rb = ref_beg, re = ref_end;
    cudaMemcpyAsync(c->d_x, x_in_gpu, (size_t)L * 1024 * sizeof(float), cudaMemcpyDeviceToDevice, c->stream);
    cudaMemcpyAsync(c->d_kv_off,    &zero, 4, cudaMemcpyHostToDevice, c->stream);
    cudaMemcpyAsync(c->d_valid_len, &len,  4, cudaMemcpyHostToDevice, c->stream);
    cudaMemcpyAsync(c->d_kv_len,    &len,  4, cudaMemcpyHostToDevice, c->stream);
    cudaMemcpyAsync(c->d_ref_beg,   &rb,   4, cudaMemcpyHostToDevice, c->stream);
    cudaMemcpyAsync(c->d_ref_end,   &re,   4, cudaMemcpyHostToDevice, c->stream);
    run_layers(c, 0, 1, 1, L, polish_bias, L);
    cudaMemcpyAsync(x_out_gpu, c->d_x, (size_t)L * 1024 * sizeof(float), cudaMemcpyDeviceToDevice, c->stream);
    cudaStreamSynchronize(c->stream);
    return 0;
}

// Production batched generator:
// prefix_emb_gpu: [B, P_max, 1024] fp32 on GPU
// out_codes_gpu:  [B, 8, F_max] int32 on GPU (padded positions zeroed -> safe for Higgs decode)
// NOTE: leaves work queued on c->stream after Polish 2 (caller records a CUDA Event for Stream-1 overlap!)
int reverb_sm61_generate_batch(
    void* ctx_ptr, int B, int P_max, int F_max,
    const float* prefix_emb_gpu,
    const int32_t* h_P_lens, const int32_t* h_R_lens, const int32_t* h_F_lens,
    const uint32_t* h_seeds,
    int steps, float remask_ratio, float t_shift,
    float codebook_penalty, float pos_temp, float polish_bias, float polish_guidance,
    int32_t* out_codes_gpu, int sync_end)
{
    auto* c = (ReverbSM61Ctx*)ctx_ptr;
    if (B <= 0 || B > c->max_B || F_max <= 0 || F_max > c->max_F || P_max + F_max > c->max_seq) {
        return -1;
    }
    const int V = 1025, K = 1024, mask_id = 1024;
    const int NF = B * F_max;

    c->stats = {};
    cudaEventRecord(c->ev_t0, c->stream);

    // Zero output codes so padded frames f >= F_b stay 0 (valid Higgs VQ index)
    cudaMemsetAsync(out_codes_gpu, 0, (size_t)B * 8 * F_max * sizeof(int32_t), c->stream);

    // 1. Prefix pass (runs all 24 layers and populates K_cache/V_cache[0..P_b))
    std::vector<int32_t> zeros(B, 0);
    cudaMemcpyAsync(c->d_x, prefix_emb_gpu, (size_t)B * P_max * 1024 * sizeof(float),
                    cudaMemcpyDeviceToDevice, c->stream);
    cudaMemcpyAsync(c->d_kv_off,    zeros.data(), B * 4, cudaMemcpyHostToDevice, c->stream);
    cudaMemcpyAsync(c->d_valid_len, h_P_lens,     B * 4, cudaMemcpyHostToDevice, c->stream);
    cudaMemcpyAsync(c->d_kv_len,    h_P_lens,     B * 4, cudaMemcpyHostToDevice, c->stream);
    cudaMemcpyAsync(c->d_ref_beg,   zeros.data(), B * 4, cudaMemcpyHostToDevice, c->stream);
    cudaMemcpyAsync(c->d_ref_end,   zeros.data(), B * 4, cudaMemcpyHostToDevice, c->stream);
    int kmax_prefix = 0; for (int b = 0; b < B; ++b) kmax_prefix = std::max(kmax_prefix, (int)h_P_lens[b]);
    run_layers(c, 0, 24, B, P_max, 0.0f, kmax_prefix);
    cudaEventRecord(c->ev_t1, c->stream);

    // 2. Target metadata + initialize masked d_ids [B, 8, F_max] on GPU
    std::vector<int32_t> h_kv_len(B), h_rbeg(B);
    for (int b = 0; b < B; ++b) {
        h_kv_len[b] = h_P_lens[b] + h_F_lens[b];
        h_rbeg[b]   = h_P_lens[b] - h_R_lens[b];
    }
    cudaMemcpyAsync(c->d_kv_off,    h_P_lens,        B * 4, cudaMemcpyHostToDevice, c->stream);
    cudaMemcpyAsync(c->d_valid_len, h_F_lens,        B * 4, cudaMemcpyHostToDevice, c->stream);
    cudaMemcpyAsync(c->d_kv_len,    h_kv_len.data(), B * 4, cudaMemcpyHostToDevice, c->stream);
    cudaMemcpyAsync(c->d_ref_beg,   h_rbeg.data(),   B * 4, cudaMemcpyHostToDevice, c->stream);
    cudaMemcpyAsync(c->d_ref_end,   h_P_lens,        B * 4, cudaMemcpyHostToDevice, c->stream);

    init_masked_ids_kernel<<<(B * 8 * F_max + 255) / 256, 256, 0, c->stream>>>(
        c->d_ids, B, F_max, V, mask_id);
    std::fill(c->h_tokens, c->h_tokens + (size_t)B * 2 * F_max, mask_id);

    std::vector<std::mt19937> rngs;
    for (int b = 0; b < B; ++b) rngs.emplace_back(h_seeds[b]);
    const auto ts = time_steps_f32(steps, t_shift);
    const float inf = std::numeric_limits<float>::infinity();

    int kmax_target = 0; for (int b = 0; b < B; ++b) kmax_target = std::max(kmax_target, h_kv_len[b]);
    auto run_target_pass = [&](float p_bias) {
        embed_audio_sum8_1024_kernel<<<NF, 256, 0, c->stream>>>(
            c->audio_emb_i8, c->audio_emb_s, c->d_ids, c->d_valid_len, c->d_x, B, F_max);
        run_layers(c, 0, 24, B, F_max, p_bias, kmax_target);
        rmsnorm_f32_1024_kernel<<<NF, 256, 0, c->stream>>>(c->d_x, c->final_norm, c->d_O, c->eps, NF);
    };

    // 3. Main masked-diffusion steps (codebooks 0..1)
    for (int step = 0; step < steps; ++step) {
        run_target_pass(0.0f);
        gemm_f32_heads(c, c->audio_heads, c->d_O, c->d_logits, 2 * V, NF, 1024);

        const int warps = B * 2 * F_max;
        const size_t bytes = (size_t)warps * 4;
        cudaMemcpyAsync(c->d_tokens, c->h_tokens, bytes, cudaMemcpyHostToDevice, c->stream);
        batch_main_stats_kernel<<<(warps + 7) / 8, 256, 0, c->stream>>>(
            c->d_logits, c->d_tokens, c->d_valid_len, c->d_pred, c->d_conf, c->d_held_lp,
            B, F_max, V, K, mask_id);
        const auto t_sync0 = std::chrono::steady_clock::now();  // sampler host-sync cost (D2H + sync) per main step
        cudaMemcpyAsync(c->h_pred,    c->d_pred,    bytes, cudaMemcpyDeviceToHost, c->stream);
        cudaMemcpyAsync(c->h_conf,    c->d_conf,    bytes, cudaMemcpyDeviceToHost, c->stream);
        cudaMemcpyAsync(c->h_held_lp, c->d_held_lp, bytes, cudaMemcpyDeviceToHost, c->stream);
        {
            cudaStreamSynchronize(c->stream);
            c->stats.sampler_sync_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_sync0).count();
        }

        if (step == 0) {
            cudaEventElapsedTime(&c->stats.prefix_ms, c->ev_t0, c->ev_t1);
        }

        const bool last = (step == steps - 1);
        for (int b = 0; b < B; ++b) {
            const int F = h_F_lens[b];
            const int slots = 2 * F;
            auto& rng = rngs[b];
            auto uniform = [&]() {
                return (float)((double)(rng() & ((1u << 24) - 1)) * std::ldexp(1.0, -24));
            };
            int32_t* tok_b = c->h_tokens + (size_t)b * 2 * F_max;
            const int32_t* pred_b = c->h_pred    + (size_t)b * 2 * F_max;
            const float*   conf_b = c->h_conf    + (size_t)b * 2 * F_max;
            const float*   hlp_b  = c->h_held_lp + (size_t)b * 2 * F_max;

            int left = 0, revealed = 0;
            for (int cb = 0; cb < 2; ++cb)
                for (int f = 0; f < F; ++f)
                    if (tok_b[cb * F_max + f] == mask_id) ++left; else ++revealed;

            const int quota = (int)std::ceil(2.0 * (double)F * (ts[step + 1] - ts[step]));
            const int k = last ? left : std::min(left, quota);

            std::vector<float> score(slots), likely(slots, inf);
            for (int cb = 0; cb < 2; ++cb) {
                for (int f = 0; f < F; ++f) {
                    const int s = cb * F + f, idx = cb * F_max + f;
                    const float noise = uniform();
                    const float gumbel = -std::log(-std::log(noise + 1e-10f) + 1e-10f);
                    score[s] = (tok_b[idx] == mask_id)
                        ? (conf_b[idx] - codebook_penalty * (float)cb) / pos_temp + gumbel
                        : -inf;
                    if (tok_b[idx] != mask_id) likely[s] = hlp_b[idx];
                }
            }
            auto srank = ranks_vec(score, true);
            std::vector<int32_t> upd(slots);
            for (int cb = 0; cb < 2; ++cb) {
                for (int f = 0; f < F; ++f) {
                    const int s = cb * F + f, idx = cb * F_max + f;
                    upd[s] = (srank[s] < k && std::isfinite(score[s])) ? pred_b[idx] : tok_b[idx];
                }
            }
            if (remask_ratio > 0.0f && !last) {
                const int req = (int)std::nearbyint((double)remask_ratio * (double)k);
                const int cnt = std::min(req, revealed);
                auto drank = ranks_vec(likely, false);
                for (int cb = 0; cb < 2; ++cb)
                    for (int f = 0; f < F; ++f) {
                        const int s = cb * F + f, idx = cb * F_max + f;
                        if (tok_b[idx] != mask_id && drank[s] < cnt) upd[s] = mask_id;
                    }
            }
            for (int cb = 0; cb < 2; ++cb)
                for (int f = 0; f < F; ++f)
                    tok_b[cb * F_max + f] = upd[cb * F + f];
        }

        // Upload updated cb 0..1 (~4 KB) and scatter into d_ids (+ out_codes on final step)
        cudaMemcpyAsync(c->d_tokens, c->h_tokens, bytes, cudaMemcpyHostToDevice, c->stream);
        scatter_cb01_to_ids_kernel<<<(warps + 255) / 256, 256, 0, c->stream>>>(
            c->d_tokens, c->d_valid_len, c->d_ids, last ? out_codes_gpu : nullptr, B, F_max, V);
    }

    // 4. Polish 1 -> Polish 2 back-to-back ENTIRELY ON GPU (ZERO host sync/bounce!)
    run_target_pass(polish_bias);
    gemm_f32_heads(c, c->audio_heads + (size_t)2 * V * 1024, c->d_O, c->d_logits, 6 * V, NF, 1024);
    batch_polish1_kernel<<<(B * 6 * F_max + 7) / 8, 256, 0, c->stream>>>(
        c->d_logits, c->d_valid_len, out_codes_gpu, c->d_ids, c->d_first_lp, B, F_max, V, K);

    run_target_pass(polish_bias);
    gemm_f32_heads(c, c->audio_heads + (size_t)4 * V * 1024, c->d_O, c->d_logits, 4 * V, NF, 1024);
    batch_polish2_guided_kernel<<<(B * 4 * F_max + 7) / 8, 256, 0, c->stream>>>(
        c->d_logits, c->d_first_lp, c->d_valid_len, out_codes_gpu, polish_guidance, B, F_max, V, K);

    cudaEventRecord(c->ev_t2, c->stream);
    if (sync_end) {
        cudaStreamSynchronize(c->stream);
        cudaEventElapsedTime(&c->stats.total_ms,  c->ev_t0, c->ev_t2);
        cudaEventElapsedTime(&c->stats.passes_ms, c->ev_t1, c->ev_t2);
    }
    return 0;
}

// ============================================================================
// Kernel 11: Fused Higgs DAC Snake1d: x + inv_alpha * sin^2(alpha * x)
// ============================================================================
__global__ void snake1d_f32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ alpha,
    const float* __restrict__ inv_alpha,
    float* __restrict__ out,
    int C, int L, size_t total)
{
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int c = (int)((idx / (size_t)L) % (size_t)C);
    const float a  = alpha[c];
    const float ia = inv_alpha[c];
    const float v  = x[idx];
    const float s  = __sinf(a * v);
    out[idx] = fmaf(ia, s * s, v);
}

__global__ void snake1d_f32_vec4_kernel(
    const float4* __restrict__ x,
    const float*  __restrict__ alpha,
    const float*  __restrict__ inv_alpha,
    float4* __restrict__ out,
    int C, int L4, size_t total4)
{
    const size_t idx4 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx4 >= total4) return;
    const int c = (int)((idx4 / (size_t)L4) % (size_t)C);
    const float a  = alpha[c];
    const float ia = inv_alpha[c];
    const float4 v = x[idx4];
    const float s0 = __sinf(a * v.x);
    const float s1 = __sinf(a * v.y);
    const float s2 = __sinf(a * v.z);
    const float s3 = __sinf(a * v.w);
    out[idx4] = make_float4(
        fmaf(ia, s0 * s0, v.x),
        fmaf(ia, s1 * s1, v.y),
        fmaf(ia, s2 * s2, v.z),
        fmaf(ia, s3 * s3, v.w));
}

void reverb_sm61_snake1d_f32(
    const float* x, const float* alpha, const float* inv_alpha, float* out,
    int B, int C, int L, void* stream_ptr)
{
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    const size_t total = (size_t)B * (size_t)C * (size_t)L;
    if (total == 0) return;
    if ((L & 3) == 0 && (((uintptr_t)x | (uintptr_t)out) & 15) == 0) {
        const size_t total4 = total >> 2;
        const int grid = (int)((total4 + 255) / 256);
        snake1d_f32_vec4_kernel<<<grid, 256, 0, stream>>>(
            reinterpret_cast<const float4*>(x), alpha, inv_alpha,
            reinterpret_cast<float4*>(out), C, L >> 2, total4);
    } else {
        const int grid = (int)((total + 255) / 256);
        snake1d_f32_kernel<<<grid, 256, 0, stream>>>(x, alpha, inv_alpha, out, C, L, total);
    }
}

} // extern "C"
