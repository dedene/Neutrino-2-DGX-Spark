// All rows of all tokens of one matrix: COLS / 384 staged steps, partials summed in order.
template <int R, int NT, int COLS, bool NF5>
__device__ __forceinline__ void n2_rev_rows(const void* __restrict__ pay, const uint16_t* __restrict__ sc, int tile0,
                                           const float* __restrict__ x, size_t stride, int tok0, int nt, bool active,
                                           float4 (*s_x)[N2_XCH / 4], float* __restrict__ out, int width) {
    const int lane = threadIdx.x & 31;
    const float lut = NF5 ? c_NF5[lane] : c_NF4[lane & 15];
    #pragma unroll 1
    for (int k = 0; k < COLS / N2_XCH; ++k) {
        const int s=COLS/N2_XCH-1-k;
        __syncthreads();
        stage_x_chunk<NT>(s_x, x, stride, tok0, nt, s * N2_XCH);
        __syncthreads();
        if (!active) continue;
        float part[R][NT];
        #pragma unroll
        for (int r = 0; r < R; ++r)
            #pragma unroll
            for (int t = 0; t < NT; ++t) part[r][t] = 0.0f;
        #pragma unroll 1
        for (int g = 0; g < (NF5 ? 6 : 3); ++g) {
            if (NF5) nf5_group<R, NT, N2_XCH / 4>(static_cast<const uint8_t*>(pay), sc, tile0, s * 6 + g, lane, lut, s_x, g * 16, part);
            else     nf4_group<R, NT, N2_XCH / 4>(static_cast<const uint4*>(pay), sc, tile0, COLS / 128, s * 3 + g, lane, lut, s_x, g * 32, part);
        }
        // Running totals live in the output rows: keeping them in registers would halve the warps per SM.
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t >= nt) break;
            float* o = out + (size_t)(tok0 + t) * width + (tile0 << 5) + lane;
            #pragma unroll
            for (int r = 0; r < R; ++r) o[r << 5] = (k == 0) ? part[r][t] : o[r << 5] + part[r][t];
        }
    }
}

// Batched q (96 row tiles), o_gate (96) and rel (12) projections of n2_attn_qkv_uber.
// Grid: (ceil(204 / 4R), ceil(T / NT), 1), Block: (128, 1, 1), R row tiles per warp.
template <int R, int NT>
__device__ __forceinline__ void n2_rev_q(
    const uint4* __restrict__ q_pay,   const uint16_t* __restrict__ q_sc,
    const uint4* __restrict__ og_pay,  const uint16_t* __restrict__ og_sc,
    const uint4* __restrict__ rel_pay, const uint16_t* __restrict__ rel_sc,
    const float* __restrict__ x_rot, const uint16_t* __restrict__ q_eora_A, const float* __restrict__ q_eora_u,
    float* __restrict__ q_out, float* __restrict__ og_out, float* __restrict__ rel_out, int x_stride, int T
) {
    __shared__ float4 s_x[NT][N2_XCH / 4];
    const int tok0 = blockIdx.y * NT;
    const int nt = min(NT, T - tok0);
    const int gt = (blockIdx.x * 4 + (threadIdx.x >> 5)) * R;
    const uint4* p = q_pay; const uint16_t* s = q_sc; float* out = q_out;
    int tile = gt, width = 3072;
    if (gt >= 192)     { p = rel_pay; s = rel_sc; tile = gt - 192; out = rel_out; width = 384; }
    else if (gt >= 96) { p = og_pay; s = og_sc; tile = gt - 96; out = og_out; }
    n2_rev_rows<R, NT, 2304, false>(p, s, tile, x_rot, x_stride, tok0, nt, gt < 204, s_x, out, width);
    if (gt < 96 && q_eora_A && q_eora_u) eora_rows<R, NT>(out, width, q_eora_A, q_eora_u, tile, tok0, nt);
}

// Batched O projection (3072 -> 2304) with EoRA. Grid: (ceil(72 / 4R), ceil(T / NT), 1), Block: (128, 1, 1).
template <int R, int NT>
__device__ __forceinline__ void n2_rev_o(
    const uint4* __restrict__ o_pay, const uint16_t* __restrict__ o_sc, const float* __restrict__ o_rot,
    const uint16_t* __restrict__ o_eora_A, const float* __restrict__ o_eora_u, float* __restrict__ out, int T
) {
    __shared__ float4 s_x[NT][N2_XCH / 4];
    const int tok0 = blockIdx.y * NT;
    const int nt = min(NT, T - tok0);
    const int tile = (blockIdx.x * 4 + (threadIdx.x >> 5)) * R;
    n2_rev_rows<R, NT, 3072, false>(o_pay, o_sc, tile, o_rot, 3072, tok0, nt, tile < 72, s_x, out, 2304);
    if (tile < 72 && o_eora_A && o_eora_u) eora_rows<R, NT>(out, 2304, o_eora_A, o_eora_u, tile, tok0, nt);
}

extern "C" __global__ void __launch_bounds__(128,4) n2_reverse_q(
    const uint4* q, const uint16_t* qs, const uint4* g, const uint16_t* gs,
    const uint4* r, const uint16_t* rs, const float* x, const uint16_t* a, const float* u,
    float* qo, float* go, float* ro, int xs, int n) {
    n2_rev_q<2,16>(q,qs,g,gs,r,rs,x,a,u,qo,go,ro,xs,n);
}
extern "C" __global__ void __launch_bounds__(128,4) n2_reverse_o(
    const uint4* p, const uint16_t* s, const float* x,
    const uint16_t* a, const float* u, float* o, int n) {
    n2_rev_o<2,16>(p,s,x,a,u,o,n);
}
