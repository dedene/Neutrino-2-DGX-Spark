// Prefill only. One block owns the output of one token, so rotation
// across heads does not require waiting for 24 independent blocks.
template<int SPLITS,bool FORMAT=false>
__device__ __forceinline__ void n2_merge_heads(
    const float4* __restrict__ partial, const float* __restrict__ maxima,
    const float* __restrict__ sums, const float* __restrict__ sink,
    const float4* __restrict__ gate, const float4* __restrict__ signs, const float* __restrict__ basis,
    float4* __restrict__ unrot, float* __restrict__ rot) {
    constexpr unsigned ALL=0xffffffffu;
    const int tid=threadIdx.x, w=tid>>5, lane=tid&31, tok=blockIdx.x;
    __shared__ float4 mid[24][32];
    #pragma unroll 1
    for(int q=w; q<24; q+=4) {
        const int h=24*tok+q;
        const float k=__ldg(sink+h);
        const float l=lane<SPLITS ? __ldg(sums+SPLITS*h+lane) : 0.f;
        const float m=lane<SPLITS ? __ldg(maxima+SPLITS*h+lane) : -1.e30f;
        float u=l>0.f ? fmaxf(m,k) : k;
        #pragma unroll
        for (int j=SPLITS/2; j>0; j>>=1)
            u=fmaxf(u,__shfl_xor_sync(ALL,u,j));
        const float scale=l>0.f ? expf(m-u) : 0.f;
        float den=expf(k-u);
        float4 v={};
        #pragma unroll
        for(int s=0; s<SPLITS; ++s) {
            const float ls=__shfl_sync(ALL,l,s), f=__shfl_sync(ALL,scale,s);
            if (ls>0) den=__fmaf_rn(ls,f,den);
            if (f>0) {
                const auto a=__ldg(partial+(h*SPLITS+s)*32+lane);
                v.x=__fmaf_rn(a.x,f,v.x); v.y=__fmaf_rn(a.y,f,v.y);
                v.z=__fmaf_rn(a.z,f,v.z); v.w=__fmaf_rn(a.w,f,v.w);
            }
        }
        // Only the first SPLITS lanes share the max.
        const float inv=1.f/__shfl_sync(ALL,den,0);
        const auto g=__ldg(gate+h*32+lane);
        v.x=(v.x*inv)/(1.f+expf(-g.x)); v.y=(v.y*inv)/(1.f+expf(-g.y));
        v.z=(v.z*inv)/(1.f+expf(-g.z)); v.w=(v.w*inv)/(1.f+expf(-g.w));
        if (unrot) unrot[h*32+lane]=v;
        const auto sign=__ldg(signs+q*32+lane);
        float a=v.x*sign.x, b=v.y*sign.y, c=v.z*sign.z, d=v.w*sign.w;
        float x=a+b,y=a-b,z=c+d,t=c-d;
        constexpr float norm=0.08838834764831845f;
        mid[q][lane]=make_float4(warp_fwht32(x+z,lane)*norm,warp_fwht32(y+t,lane)*norm,
                                 warp_fwht32(x-z,lane)*norm,warp_fwht32(y-t,lane)*norm);
    }
    __syncthreads();
    const int d=tid;
    float v[3][8];
    #pragma unroll
    for (int i=0;i<3;++i) {
        float a[8];
        #pragma unroll
        for (int k=0;k<8;++k)
            a[k]=reinterpret_cast<const float*>(mid[8*i+k])[d];
        #pragma unroll
        for(int stride=1;stride<8;stride*=2) {
            #pragma unroll
            for(int j=0;j<8;++j) if (!(j&stride)) {
                const float f=a[j], g=a[j+stride];
                a[j]=f+g; a[j+stride]=f-g;
            }
        }
        #pragma unroll
        for (int j=0;j<8;++j)
            v[i][j]=a[j]*0.3535533905932738f;
    }
    if(FORMAT) __syncthreads();
    #pragma unroll
    for (int i=0;i<3;++i) {
        const float q0=basis[i*3],q1=basis[i*3+1],q2=basis[i*3+2];
        #pragma unroll
        for(int j=0;j<8;++j) {
            const float a=__fmaf_rn(q0,v[0][j],__fmaf_rn(q1,v[1][j],q2*v[2][j]));
            if (FORMAT) reinterpret_cast<float*>(mid[8*i+j])[d]=a;
            else rot[(tok*24+i*8+j)*128+d]=a;
        }
    }
    if (FORMAT) {
        // Reuse the shared tile for the high and residual FP16 fragments
        // of the output projection, in n2_split_x order.
        __syncthreads();
        const int c=32*((lane/8)*2+(lane&1))+(tok&7)*4+((lane>>1)&3);
        #pragma unroll 1
        for (int q=w;q<24;q+=4) {
            float4 a=mid[q][lane];
            const uint2 hi=n2_half4(a),lo=n2_low4(a,hi);
            const int ix=((tok/8)*24+q)*256+c;
            reinterpret_cast<uint4*>(rot)[ix]=make_uint4(hi.x,hi.y,lo.x,lo.y);
        }
    }
}

extern "C" __global__ void __launch_bounds__(128,4) n2_merge_tc(
    const float4* out,const float* m,const float* l,const float* s,const float4* g,const float4* x,
    const float* q,float*,float4* unrot,float* rot,uint32_t*) {
    n2_merge_heads<2,true>(out,m,l,s,g,x,q,unrot,rot);
}

#define N2_MERGE(S) \
extern "C" __global__ void __launch_bounds__(128,4) n2_merge_##S( \
    const float4* out,const float* m,const float* l,const float* s,const float4* g,const float4* x, \
    const float* q,float*,float4* unrot,float* rot,uint32_t*) { \
    n2_merge_heads<S>(out,m,l,s,g,x,q,unrot,rot); \
}
N2_MERGE(2)
N2_MERGE(16)
#undef N2_MERGE
