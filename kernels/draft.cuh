// A CUDA graph receives a dense list of the conversations that still need
// a proposal. All the named buffers remain owned by those conversations.
// The three weight matrices in a group are shared and read once per tile.
struct N2DraftRow {
    float *emb, *fin, *x, *h, *qr, *kr, *vr, *q, *part, *ml, *oi, *oo, *g, *u, *dn;
    const int* args;
    struct History {
        const uint16_t *k, *v;
        float *own_k, *own_v;
    } L[3];
};
static_assert(sizeof(N2DraftRow)==28*8, "draft descriptor");

extern "C" __global__ void n2dp_compose(const N2DraftRow* rows, const float* bias, const float* gate, const float* norm) {
    const auto& d = rows[blockIdx.z];
    n2d_compose_body(d.emb, bias, gate, norm ? d.x : d.fin, norm, d.x);
}

extern "C" __global__ void n2dp_norm(const N2DraftRow* rows, int source, const float* w) {
    const auto& d = rows[blockIdx.z];
    n2d_add_norm_body(d.x, source == 0 ? nullptr : source == 1 ? d.dn : d.oo, w, d.h);
}

// Same order of the reduction over groups as n2d_gemv. Every warp
// accumulates a contiguous range in FP32, one accumulator per request.
template<int N>
__device__ __forceinline__ void n2dp_mul(const N2DraftRow* rows, int op, DraftMat a, DraftMat b,
                                         DraftMat c, int groups, int gpw) {
    __shared__ float4 in[8][N][32];
    __shared__ float red[2][N][256];
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, nw = blockDim.x >> 5;
    int tile = blockIdx.x * 2;
    int idx = 0;
    DraftMat m = a;
    if (tile >= a.tiles) {
        idx = 1; m = b; tile -= a.tiles;
        if (tile >= b.tiles) { idx = 2; m = c; tile -= b.tiles; }
    }
    const float4* src[N];
    #pragma unroll
    for (int j = 0; j < N; ++j) {
        const auto& d = rows[j];
        src[j] = reinterpret_cast<const float4*>(op == 1 ? d.oi : op == 3 ? d.g : d.h);
    }
    float part[2][N] = {};
    #pragma unroll 1
    for (int group = w * gpw; group < (w+1) * gpw; ++group) {
        #pragma unroll
        for (int j = 0; j < N; ++j)
            in[w][j][lane] = __ldg(src[j] + group * 32 + lane);
        __syncwarp();
        nf4_group<2, N, 32>(m.pay, m.sc, tile, groups, group, lane, c_NF4[lane & 15], in[w], 0, part);
        __syncwarp();
    }
    #pragma unroll
    for (int j = 0; j < N; ++j) {
        red[0][j][tid] = part[0][j];
        red[1][j][tid] = part[1][j];
    }
    __syncthreads();
    if (w < N) {
        const auto& d = rows[w];
        float* out = op == 0 ? (idx == 0 ? d.qr : idx == 1 ? d.kr : d.vr)
                   : op == 1 ? d.oo : op == 2 ? (idx == 0 ? d.g : d.u) : d.dn;
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            float sum = 0.0f;
            for (int i = 0; i < nw; ++i) sum += red[r][w][i * 32 + lane];
            out[(tile+r)*32 + lane] = sum;
        }
    }
}

#define N2DP_MATRIX(N) \
extern "C" __global__ void n2dp_mat_##N(const N2DraftRow* rows, int op, DraftMat a, DraftMat b, DraftMat c, int groups, int gpw) { \
    n2dp_mul<N>(rows, op, a, b, c, groups, gpw); \
}
N2DP_MATRIX(1)
N2DP_MATRIX(2)
N2DP_MATRIX(3)
N2DP_MATRIX(4)
#undef N2DP_MATRIX

extern "C" __global__ void n2dp_qkv(const N2DraftRow* rows, int layer, const float* qn, const float* kn) {
    const auto& d = rows[blockIdx.z];
    n2d_qkv_prep_body(d.qr, d.kr, d.vr, qn, kn, d.q, d.L[layer].own_k, d.L[layer].own_v, d.args);
}
extern "C" __global__ void n2dp_attn(const N2DraftRow* rows, int layer, int win) {
    const auto& d = rows[blockIdx.z];
    const auto& l = d.L[layer];
    n2d_attn_body(d.q, l.k, l.v, l.own_k, l.own_v, d.part, d.ml, win, win, d.args);
}
extern "C" __global__ void n2dp_merge(const N2DraftRow* rows, int splits) {
    const auto& d = rows[blockIdx.z];
    n2d_attn_merge_body(d.part, d.ml, d.oi, splits);
}
extern "C" __global__ void n2dp_act(const N2DraftRow* rows) {
    const auto& d = rows[blockIdx.z];
    n2d_swiglu_body(d.g, d.u);
}
extern "C" __global__ void n2dp_epilogue(const N2DraftRow* rows, const float* w, const float* sg, const float* Q,
                                          float* xn, float* xr) {
    const auto& d = rows[blockIdx.z];
    const int base = blockIdx.z * 2304;
    n2d_add_rmsnorm_r51_body(d.x, d.dn, w, sg, Q, xn + base, xr + base);
}
extern "C" __global__ void n2dp_best(const float* lg, float* tmp) {
    n2d_top1_body(lg + blockIdx.z * 32826, tmp + blockIdx.z * 192, 32826);
}
extern "C" __global__ void n2dp_reduce(const float* tmp, const uint32_t* perm, float* out) {
    n2d_top1_merge_body(tmp + blockIdx.z * 192, perm, 64, out + blockIdx.z * 2);
}
