// Pair every four float4 vectors with one extra vector to keep different
// relative positions on different shared-memory banks. Only lanes near
// the causal edge read these projections. The caller commits and waits.
template<int R, int NT, bool PAD=false>
__device__ __forceinline__ void n2_stage_rel(float4* dest,const float* pr,int start) {
    if(start>=1024) return;
    #pragma unroll
    for(int i=threadIdx.x;i<4*R;i+=NT) {
        const int row=i>>2, col=i&3;
        const int d=min(1023,max(0,start+row));
        const auto* src=reinterpret_cast<const float4*>(pr)+d*4+col;
        if (PAD) {
            // cp.async fills the destination with zeros when src-size is zero.
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"::
                         "r"(smem_u32(dest+row*5+col)),"l"(src),"r"(d==start+row?16:0):"memory");
        } else {
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(smem_u32(dest+row*5+col)),"l"(src):"memory");
        }
    }
}

// Eight queries share each KV head. A warp keeps the same six query
// heads for softmax and V, so its outputs need only a warp barrier.
// Local attention visits a single 64-key tile in each of 16 splits.
// Global attention retains the original tree and online rescaling.
template<int KT, bool SLIDING>
__device__ __forceinline__ void n2_causal_fp16(
    const float4* __restrict__ queries,
    const uint2* __restrict__ kc, const uint16_t* __restrict__ vc,
    const uint2* __restrict__ ks, const uint16_t* __restrict__ vs,
    const float* __restrict__ rel, const float* __restrict__ proj,
    float* __restrict__ out, float* __restrict__ m, float* __restrict__ l,
    int base, int window, int cap, int count, const int* __restrict__ device_base,
    int order = 0, int offset = 0
) {
    constexpr int GROUP = 8, H = GROUP * 3;
    constexpr int WIDTH = 80;  // 64 keys + at most 15 keys between split starts
    const int kh = order ? blockIdx.z : blockIdx.x, sp = blockIdx.y, tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5, d = lane & 7;
    const int row0 = (order ? blockIdx.x : blockIdx.z) * GROUP;
    int b = row0 + offset;
    if (device_base) base = *device_base;
    const int n = min(GROUP, count - b);
    const int p0 = base + b, end = p0 + n;
    if (SLIDING) window=1024;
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
    __shared__ float4 bias[SLIDING ? 96*5 : 1];
    __shared__ float4 q[H][32];
    __shared__ __align__(16) float prob[H][WIDTH];
    __shared__ float scale[H];
    __shared__ float maxima[H], sums[H];
    constexpr int OWN = H/4;
    float4 acc[OWN] = {};
    for (int h = warp; h < H; h += 4) {
        const int row = first + (h / 3) * 24 + h % 3;
        q[h][lane] = h < 3*n ? __ldg(queries + row * 32 + lane) : make_float4(0,0,0,0);
        if (!lane) { maxima[h] = -1.e30f; sums[h] = 0.f; }
    }
    __syncthreads();
    #pragma unroll 1
    for (int t = start; t < stop; t += 64) {
        const int origin=p0-t-79;
        if (SLIDING) n2_stage_rel<96,128>(bias,proj,origin);
        if (SLIDING) asm volatile("cp.async.commit_group;":::"memory");
        const int keys = min(end - t, shift1 + min(64, start + split1 - t));
        // Split each dot over eight lanes. Reuse the query fragments for
        // KT keys, preserving the original binary reduction tree.
        for (int j = 0; j < keys; j += KT*16) {
            float4 k[KT][4];
            #pragma unroll
            for (int v = 0; v < KT; ++v) {
                int i = j + (tid >> 3) + 16*v;
                const uint2* key = n2_kv_at(kc, ks, t+min(i,keys-1), base, window, cap, kh, 32);
                #pragma unroll
                for (int a=0; a<4; ++a) k[v][a]=n2_unpack_half4(__ldg(key + d + a*8));
            }
            #pragma unroll 3
            for (int h = 0; h < H; ++h) {
                const float4 q0=q[h][d], q1=q[h][d+8], q2=q[h][d+16], q3=q[h][d+24];
                #pragma unroll
                for (int v=0; v<KT; ++v) {
                    const float a = n2_part4(k[v][0],q0) + n2_part4(k[v][2],q2);
                    const float c = n2_part4(k[v][1],q1) + n2_part4(k[v][3],q3);
                    float dot = a + c;
                    #pragma unroll
                    for (int off=4;off;off>>=1) dot += __shfl_down_sync(0xffffffffu,dot,off,8);
                    int i = j + (tid>>3) + 16*v;
                    if (!d && i < keys) prob[h][i] = dot * 0.08838834764831845f;
                }
            }
        }
        if (SLIDING) asm volatile("cp.async.wait_group 0;":::"memory");
        __syncthreads();
        #pragma unroll 1
        for (int i=0;i<OWN;++i) {
            const int h=warp*OWN+i;
            const int pos = p0 + h / 3;
            const int split = window ? 64 : max(64, (pos >> 4) + 1);
            const int shift = window ? max(0, pos + 1 - window) - win0 : sp * (split - split0);
            const int valid = h < 3*n ? max(0, min(64, min(pos + 1 - shift, start + split) - t)) : 0;
            const int head = first + (h / 3) * 24 + h % 3;
            float ma = SLIDING ? -1.e30f : maxima[h], denom = SLIDING ? 0.f : sums[h];
            const float rescale = gqa_softmax<SLIDING>(prob[h] + shift, lane, valid, ma, denom,
                                                rel,SLIDING ? reinterpret_cast<const float*>(bias) : proj,
                                                head,pos-t-shift,SLIDING ? origin : 0);
            if (lane < WIDTH - 64) prob[h][lane < shift ? lane : lane + 64] = 0.f;
            if (!lane) {
                maxima[h] = ma;
                sums[h] = denom;
                if (!SLIDING) scale[h] = rescale;
            }
        }
        __syncwarp();
        #pragma unroll
        for (int h=0;h<OWN;++h) {
            const float a = SLIDING ? 0.f : scale[warp*OWN+h];
            acc[h].x *= a; acc[h].y *= a; acc[h].z *= a; acc[h].w *= a;
        }
        // Each warp owns OWN query heads and four adjacent dimensions.
        #pragma unroll 1
        for (int i=0; i<keys; i+=4) {
            float4 value[4];
            #pragma unroll
            for (int j=0; j<4; ++j) {
                int k=min(i+j,keys-1);
                uint2 bits = __ldg(reinterpret_cast<const uint2*>(n2_kv_at(vc,vs,t+k,base,window,cap,kh,128))+lane);
                value[j]=n2_unpack_half4(bits);
            }
            #pragma unroll
            for (int h=0; h<OWN; ++h) {
                float4 prob4=reinterpret_cast<float4*>(prob[warp*OWN+h])[i/4];
                #pragma unroll
                for (int j=0;j<4;++j) {
                    const float f=j==0?prob4.x:j==1?prob4.y:j==2?prob4.z:prob4.w;
                    acc[h].x=__fmaf_rn(f,value[j].x,acc[h].x);
                    acc[h].y=__fmaf_rn(f,value[j].y,acc[h].y);
                    acc[h].z=__fmaf_rn(f,value[j].z,acc[h].z);
                    acc[h].w=__fmaf_rn(f,value[j].w,acc[h].w);
                }
            }
        }
        if (SLIDING) break;
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < OWN; ++i) {
        const int h = warp*OWN+i;
        if (h >= 3*n) continue;
        const int ix = (first+h/3*24+h%3)*16 + sp;
        reinterpret_cast<float4*>(out)[ix*32+lane] = acc[i];
        if (!lane) { m[ix] = maxima[h]; l[ix] = sums[h]; }
    }
}

#define N2_PRECISE(K, LOCAL, NAME) \
extern "C" __global__ void __launch_bounds__(128,2) n2_precise_##NAME( \
    const float4* q, const uint2* kc, const uint16_t* vc, const uint2* ks, const uint16_t* vs, \
    const float* rel, const float* proj, float* out, float* m, float* l, \
    int base, int window, int cap, int count, const int* db, int order, int offset) { \
    n2_causal_fp16<K,LOCAL>(q,kc,vc,ks,vs,rel,proj,out,m,l,base,window,cap,count,db,order,offset); \
}
N2_PRECISE(2,false,full)
N2_PRECISE(5,true,local)
#undef N2_PRECISE
