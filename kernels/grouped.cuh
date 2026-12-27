// FP16 KV for Neutrino-2 on GB10. Included after upstream n2_kernels.cu.
// Match the decode kernel's four-element dot, binary reduction, 16 splits,
// 64-key online softmax, value FMA order, sink and relative position bias.
// No downcast of Q, probabilities or accumulators.
__device__ __forceinline__ float4 n2_unpack_half4(uint2 bits) {
    return make_float4(h2f(bits.x & 65535), h2f(bits.x >> 16),
                       h2f(bits.y & 65535), h2f(bits.y >> 16));
}

__device__ __forceinline__ float n2_part4(float4 k, float4 q) {
    return __fmaf_rn(k.x, q.x, __fmaf_rn(k.y, q.y, __fmaf_rn(k.z, q.z, k.w * q.w)));
}

// The cache is immutable until a chunk is committed. A staged row has a
// different stride origin from the circular cache, including on wrap-around.
template<typename V>
__device__ __forceinline__ const V* n2_kv_at(
    const V* cache, const V* stage, int t, int base, int window, int cap,
    int kh, int width
) {
    int r = t >= base ? t - base : (window ? (t & (cap - 1)) : t);
    return (t >= base ? stage : cache) + (size_t)(r * 8 + kh) * width;
}

template<int GROUP>
__device__ __forceinline__ void n2_group_fp16(
    const float4* __restrict__ queries,
    const uint2* __restrict__ kc, const uint16_t* __restrict__ vc,
    const uint2* __restrict__ ks, const uint16_t* __restrict__ vs,
    const float* __restrict__ rel, const float* __restrict__ proj,
    float* __restrict__ out, float* __restrict__ m, float* __restrict__ l,
    int base, int window, int cap, int count, const int* __restrict__ device_base,
    const N2Lane* __restrict__ lanes = nullptr, int pass = 0, int order = 0, int offset = 0
) {
    constexpr int H = GROUP * 3;
    constexpr int WIDTH = 80;  // 64 keys + at most 15 keys between split starts
    const int kh = order ? blockIdx.z : blockIdx.x, sp = blockIdx.y, tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5, d = lane & 7;
    // Query buffers are advanced per strip by the host. Staged K/V are
    // relative to the whole chunk, including earlier rows in this strip.
    const int row0 = (order ? blockIdx.x : blockIdx.z) * GROUP;
    int b = row0 + offset;
    if (device_base) base = *device_base;
    if (lanes) {
        // Only GROUP=1 is used for heterogeneous verification. Staged keys
        // before this request's first row belong to a different sequence.
        const auto& lane_info = lanes[row0];
        const auto& s = lane_info.state[pass];
        kc = (const uint2*)s.k_cache;
        vc = (const uint16_t*)s.v_cache;
        ks += (size_t)lane_info.offset * 8 * 32;
        vs += (size_t)lane_info.offset * 8 * 128;
        b -= lane_info.offset;
        base = lane_info.position;
        count = lane_info.count;
        cap = s.kv_cap;
    }
    const int n = min(GROUP, count - b);
    const int p0 = base + b, end = p0 + n;
    const int win0 = window ? max(0, p0 + 1 - window) : 0;
    const int split0 = window ? 64 : max(64, (p0 >> 4) + 1);
    const int split1 = window ? 64 : max(64, (end + 15) >> 4);
    const int start = win0 + sp * split0;
    const int shift1 = window ? max(0, end - window) - win0 : sp * (split1 - split0);
    const int stop = min(end, start + split1);
    const int first = row0 * 24 + kh * 3;
    // At small positions, most of the splits are empty. The downstream
    // reduction only reads a partial with nonzero denominator.
    if (start >= stop) {
        if (tid < n * 3) {
            const int h = first + tid / 3 * 24 + tid % 3;
            m[h * 16 + sp] = -1.e30f;
            l[h * 16 + sp] = 0.f;
        }
        return;
    }
    __shared__ float4 q[H][32];
    __shared__ float prob[H][WIDTH];
    __shared__ float scale[H];
    __shared__ float maxima[H], sums[H];
    float acc[H] = {};
    for (int h = warp; h < H; h += 4) {
        const int row = first + (h / 3) * 24 + h % 3;
        q[h][lane] = h < 3*n ? __ldg(queries + row * 32 + lane) : make_float4(0,0,0,0);
        if (!lane) { maxima[h] = -1.e30f; sums[h] = 0.f; }
    }
    __syncthreads();
    #pragma unroll 1
    for (int t = start; t < stop; t += 64) {
        const int keys = min(end - t, shift1 + min(64, start + split1 - t));
        // A group of eight lanes holds a complete key. The first two levels
        // of the decode reduction now happen in registers.
        for (int j = 0; j < keys; j += 16) {
            const int i = j + (tid >> 3);
            const uint2* key = n2_kv_at(kc, ks, t + min(i, keys - 1), base, window, cap, kh, 32);
            const float4 k0 = n2_unpack_half4(__ldg(key + d));
            const float4 k1 = n2_unpack_half4(__ldg(key + d + 8));
            const float4 k2 = n2_unpack_half4(__ldg(key + d + 16));
            const float4 k3 = n2_unpack_half4(__ldg(key + d + 24));
            #pragma unroll 3
            for (int h = 0; h < H; ++h) {
                const float a = n2_part4(k0, q[h][d]) + n2_part4(k2, q[h][d+16]);
                const float c = n2_part4(k1, q[h][d+8]) + n2_part4(k3, q[h][d+24]);
                float dot = a + c;
                #pragma unroll
                for (int offset = 4; offset; offset >>= 1)
                    dot += __shfl_down_sync(0xffffffffu, dot, offset, 8);
                if (!d && i < keys) prob[h][i] = dot * 0.08838834764831845f;
            }
        }
        __syncthreads();
        #pragma unroll 1
        for (int h = warp; h < H; h += 4) {
            const int pos = p0 + h / 3;
            const int split = window ? 64 : max(64, (pos >> 4) + 1);
            const int shift = window ? max(0, pos + 1 - window) - win0 : sp * (split - split0);
            const int valid = h < 3*n ? max(0, min(64, min(pos + 1 - shift, start + split) - t)) : 0;
            const int head = first + (h / 3) * 24 + h % 3;
            float ma = maxima[h], denom = sums[h];
            const float rescale = gqa_softmax(prob[h] + shift, lane, valid, ma, denom,
                                                rel, proj, head, pos - t - shift);
            if (lane < WIDTH - 64) prob[h][lane < shift ? lane : lane + 64] = 0.f;
            if (!lane) {
                maxima[h] = ma;
                sums[h] = denom;
                scale[h] = rescale;
            }
        }
        __syncthreads();
        #pragma unroll
        for (int h = 0; h < H; ++h) acc[h] *= scale[h];
        #pragma unroll 4
        for (int i = 0; i < keys; ++i) {
            const uint16_t* value = n2_kv_at(vc, vs, t+i, base, window, cap, kh, 128);
            float f = h2f(__ldg(value + tid));
            #pragma unroll
            for (int h = 0; h < H; ++h) acc[h] = __fmaf_rn(prob[h][i], f, acc[h]);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int h = 0; h < H; ++h) if (h < 3*n) {
        const int ix = (first + h / 3 * 24 + h % 3) * 16 + sp;
        out[ix * 128 + tid] = acc[h];
        if (!tid) { m[ix] = maxima[h]; l[ix] = sums[h]; }
    }
}

#define N2_FP16_GROUP(G) \
extern "C" __global__ void n2_fp16_g##G( \
    const float4* q, const uint2* kc, const uint16_t* vc, const uint2* ks, const uint16_t* vs, \
    const float* rel, const float* proj, float* out, float* m, float* l, \
    int base, int window, int cap, int count, const int* db, int order, int offset) { \
    n2_group_fp16<G>(q, kc, vc, ks, vs, rel, proj, out, m, l, base, window, cap, count, db, nullptr, 0, order, offset); \
}
N2_FP16_GROUP(2)
N2_FP16_GROUP(4)
N2_FP16_GROUP(8)
#undef N2_FP16_GROUP
