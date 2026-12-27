// An FP16 split spans at most 64 keys per tile. The relative position
// table has 16 FP32 coordinates for each distance in [0,1023]. Copy only
// the needed slice and pad it to five float4s, so consecutive distances
// map to different sets of shared-memory banks.
__device__ __forceinline__ void n2_rel_slice(float4 (*sm)[5], const float* proj, int lo, int hi) {
    const auto* dist = reinterpret_cast<const float4*>(proj);
    const int count = 4 * (min(1023, hi) + 1 - lo);
    for (int j = threadIdx.x; j < count; j += blockDim.x)
        sm[j/4][j%4] = __ldg(dist + lo*4 + j);
}

__device__ __forceinline__ void n2_rel_add(
    float* prob, int lane, int valid, const float* rel, int head, int dist,
    int lo, const float4 (*sm)[5]
) {
    if (valid < 1 || dist >= 1087) return;
    const auto* a = reinterpret_cast<const float4*>(rel) + head*4;
    float sum[2]={};
    #pragma unroll
    for (int g=0; g<4; ++g) {
        const float4 q = __ldg(a + g);
        #pragma unroll
        for (int j=0; j<2; ++j) {
            const int i = lane + 32*j;
            if (i < valid && (unsigned)(dist-i) < 1024) {
                const float4 p = sm[dist-i-lo][g];
                sum[j] = __fmaf_rn(q.x,p.x,sum[j]);
                sum[j] = __fmaf_rn(q.y,p.y,sum[j]);
                sum[j] = __fmaf_rn(q.z,p.z,sum[j]);
                sum[j] = __fmaf_rn(q.w,p.w,sum[j]);
            }
        }
    }
    #pragma unroll
    for (int j=0;j<2;++j) {
        const int i = lane + 32*j;
        if (i < valid && (unsigned)(dist-i)<1024) prob[i] += sum[j];
    }
}

// One query, three heads per KV head. Stream V to shared memory in parallel
// with the calculations on K. No read can cross a cache/temporary boundary.
// Split indices, order of the dot products and the value FMAs match decode.
template<int PREFETCH>
__device__ __forceinline__ void n2_attend_one(
    const float4* __restrict__ q, const uint2* __restrict__ kc, const uint16_t* __restrict__ vc,
    const uint2* __restrict__ ks, const uint16_t* __restrict__ vs,
    const float* __restrict__ rel, const float* __restrict__ proj,
    float* __restrict__ out, float* __restrict__ m, float* __restrict__ l,
    int pos, int base, int window, int cap
) {
    const int kh=blockIdx.x, sp=blockIdx.y, tid=threadIdx.x, head=blockIdx.z*24+kh*3;
    const int lane=tid&31, warp=tid>>5;
    const int first = window ? max(0, pos+1-window) : 0;
    const int split = max(64, (pos-first+16)>>4);
    const int begin = first+sp*split, end=min(pos+1,begin+split);
    if (begin>=end) {
        if (tid<3) { int i=(head+tid)*16+sp; m[i]=-1.e30f; l[i]=0; }
        return;
    }
    float4 qr[3];
    #pragma unroll
    for (int h=0;h<3;++h) qr[h]=__ldg(q+(head+h)*32+lane);
    __shared__ float4 rp[64][5];
    __shared__ float p[3][64], scale[3];
    __shared__ uint4 vals[64][16];
    float acc[3]={}, ma=-1.e30f, den=0.f;
    #pragma unroll 1
    for (int t=begin;t<end;t+=64) {
        const int n=min(64,end-t);
        for (int j=tid/16;j<n;j+=8) {
            auto* src=n2_kv_at(vc,vs,t+j,base,window,cap,kh,128)+(tid&15)*8;
            uint32_t dst=smem_u32(&vals[j][tid&15]);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
        const int lo=max(0,pos-t-n+1);
        n2_rel_slice(rp,proj,lo,pos-t);
        #pragma unroll 1
        for (int k0=warp;k0<n;k0+=4*PREFETCH) {
            uint2 bits[PREFETCH];
            #pragma unroll
            for (int u=0;u<PREFETCH;++u) {
                int i=k0+4*u;
                if (i<n) bits[u]=__ldg(n2_kv_at(kc,ks,t+i,base,window,cap,kh,32)+lane);
            }
            #pragma unroll
            for (int u=0;u<PREFETCH;++u) {
                int i=k0+4*u;
                if (i>=n) break;
                const float4 k=n2_unpack_half4(bits[u]);
                #pragma unroll
                for (int h=0;h<3;++h) {
                    const float dot=warp_sum(n2_part4(k,qr[h]));
                    if (!lane) p[h][i]=dot*0.08838834764831845f;
                }
            }
        }
        __syncthreads();
        if (warp<3) {
            n2_rel_add(p[warp],lane,n,rel,head+warp,pos-t,lo,rp);
            const float s=gqa_softmax(p[warp],lane,n,ma,den,rel,proj,head+warp,1087);
            if (!lane) scale[warp]=s;
        }
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        #pragma unroll
        for (int h=0;h<3;++h) acc[h]*=scale[h];
        const auto* v=reinterpret_cast<const uint16_t*>(vals);
        #pragma unroll 8
        for (int i=0;i<n;++i) {
            float f=h2f(v[i*128+tid]);
            #pragma unroll
            for (int h=0;h<3;++h) acc[h]=__fmaf_rn(p[h][i],f,acc[h]);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int h=0;h<3;++h) out[((head+h)*16+sp)*128+tid]=acc[h];
    if (warp<3 && !lane) {
        int i=(head+warp)*16+sp;
        m[i]=ma;
        l[i]=den;
    }
}

extern "C" __global__ void __launch_bounds__(128,4) n2_direct_fp16(
    const float4* q, const uint2* kc, const uint16_t* vc, const void*, const void*,
    const float* rel, const float* proj, float* out, float* m, float* l,
    const int* device_pos, int window, int cap, int
) {
    const int pos=*device_pos;
    n2_attend_one<4>(q,kc,vc,nullptr,nullptr,rel,proj,out,m,l,pos,pos+1,window,cap);
}

extern "C" __global__ void __launch_bounds__(128,4) n2_stage_fp16(
    const float4* q, const uint2* kc, const uint16_t* vc, const uint2* ks, const uint16_t* vs,
    const float* rel, const float* proj, float* out, float* m, float* l,
    int base, int window, int cap, int, const int* db
) {
    if (db) base=*db;
    n2_attend_one<4>(q,kc,vc,ks,vs,rel,proj,out,m,l,base+blockIdx.z,base,window,cap);
}

extern "C" __global__ void __launch_bounds__(128,4) n2_lanes_fp16(
    const float4* q, const uint2* ks, const uint16_t* vs,
    const float* rel, const float* proj, float* out, float* m, float* l,
    int window, const N2Lane* lanes, int pass
) {
    const auto& info=lanes[blockIdx.z];
    const auto& s=info.state[pass];
    const int base=info.position, offset=info.offset;
    n2_attend_one<4>(q,(const uint2*)s.k_cache,(const uint16_t*)s.v_cache,
                     ks+offset*256,vs+offset*1024,rel,proj,out,m,l,
                     base+blockIdx.z-offset,base,window,s.kv_cap);
}
