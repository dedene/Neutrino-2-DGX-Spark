// GB10: a verifier round needs more than 34 blocks for 48 SMs. Spread
// the six 384-column partials over 3 or 6 warps. Keep each dot product and
// the order of the final six FP32 additions unchanged, even for one token.
template<int R, int W, int NT, bool NF5>
__device__ __forceinline__ void n2_split_qkv(N2_QKV_PARAMS) {
    static_assert(6 % W == 0 && 4 % R == 0, "invalid split");
    __shared__ float4 s_x[W][NT][32];
    __shared__ float s_red[R * NT * 6][32];
    const int gt = blockIdx.x * R;
    if (gt >= 204 && gt < 208) return;
    const int offset = blockIdx.y * NT;
    const QkvTile m = qkv_tile(gt, N2_QKV_ARGS);
    float sum[R][NT];
    if (NF5 && gt >= 208)
        dense_rows_split<R, NT, 2304, W, true>(m.pay, m.sc, m.tile, m.x + offset*x_stride, x_stride, s_x, s_red, sum, T-offset);
    else
        dense_rows_split<R, NT, 2304, W, false>(m.pay, m.sc, m.tile, m.x + offset*x_stride, x_stride, s_x, s_red, sum, T-offset);
    const int lane = threadIdx.x;
    if (lane >= 32) return;
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t + offset >= T) continue;
            float a = sum[r][t];
            if (gt < 96 && q_eora_A && q_eora_u)
                a = eora_add(a, q_eora_A, m.tile+r, lane, q_eora_u + (t+offset)*32);
            m.out[(t+offset)*m.width + ((m.tile+r)<<5) + lane] = a;
        }
    }
}

#define N2_SPLIT(R, W, NT, NF) \
extern "C" __global__ void n2_split_##R##W##_nf##NF##_t##NT(N2_QKV_PARAMS) { \
    n2_split_qkv<R, W, NT, NF==5>(N2_QKV_ARGS); \
}
#define N2_BOTH(R,W,NT) N2_SPLIT(R,W,NT,4) N2_SPLIT(R,W,NT,5)
#define N2_CASE(R,W) \
    N2_BOTH(R,W,1) N2_BOTH(R,W,2) N2_BOTH(R,W,3) N2_BOTH(R,W,4) \
    N2_BOTH(R,W,5) N2_BOTH(R,W,6) N2_BOTH(R,W,7) N2_BOTH(R,W,8)
N2_CASE(1,6)
N2_BOTH(2,6,8)
#undef N2_CASE
#undef N2_BOTH
#undef N2_SPLIT

// O projection for small decode batches. Eight warps cover the eight
// column partitions. Blocks in the second dimension own disjoint rows.
template<int NT>
__device__ __forceinline__ void n2_split_o(
    const uint4* pay, const uint16_t* sc, const float* x,
    const uint16_t* a, const float* u, float* out, int T
) {
    constexpr int W=8;
    const int offset = blockIdx.y*NT;
    __shared__ float4 s_x[W][NT][32];
    __shared__ float s_red[NT*8][32];
    float sum[1][NT];
    const int tile = blockIdx.x;
    dense_rows_split<1, NT, 3072, W, false>(pay, sc, tile, x + offset*3072, 3072,
                                            s_x, s_red, sum, T-offset);
    if (threadIdx.x >= 32) return;
    #pragma unroll
    for (int i = 0; i < NT; ++i) {
        const int t = i+offset;
        if (t >= T) continue;
        float v = sum[0][i];
        if (a && u) v = eora_add(v, a, tile, threadIdx.x, u+t*32);
        out[t*2304 + tile*32 + threadIdx.x] = v;
    }
}

#define N2_SPLIT_O(NT) \
extern "C" __global__ void n2_o_t##NT(const uint4* p, const uint16_t* s, const float* x, \
    const uint16_t* a, const float* u, float* out, int T) { n2_split_o<NT>(p,s,x,a,u,out,T); }
N2_SPLIT_O(1)
N2_SPLIT_O(2)
N2_SPLIT_O(3)
N2_SPLIT_O(4)
N2_SPLIT_O(5)
N2_SPLIT_O(6)
N2_SPLIT_O(7)
N2_SPLIT_O(8)
#undef N2_SPLIT_O
