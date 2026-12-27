// Batch the skinny projections without changing a lane's eight-column
// iteration or the reduction order. A warp reuses each activation for R
// rows and each half-precision weight for NT prompts.
template<int R,int NT>
__device__ __forceinline__ void n2_multi8(float (&a)[R][NT],const uint16_t* w,
        int width,const float* x,int pitch,int nt,int col,int step,int length) {
    #pragma unroll 1
    for (int c=col;c<length;c+=step) {
        uint4 weight[R];
        #pragma unroll
        for (int r=0;r<R;++r)
            weight[r]=__ldg(reinterpret_cast<const uint4*>(w+r*width+c));
        #pragma unroll
        for (int t=0;t<NT;++t) {
            const float4* p=reinterpret_cast<const float4*>(x+min(t,nt-1)*pitch+c);
            float4 a0=__ldg(p),a1=__ldg(p+1);
            const float b[8]={a0.x,a0.y,a0.z,a0.w,a1.x,a1.y,a1.z,a1.w};
            #pragma unroll
            for (int r=0;r<R;++r) {
                uint4 v=weight[r];
                uint32_t f[4]={v.x,v.y,v.z,v.w};
                #pragma unroll
                for (int j=0;j<8;++j)
                    a[r][t]=__fmaf_rn(h2f(f[j>>1]>>(16*(j&1))),b[j],a[r][t]);
            }
        }
    }
}

template<int R,int NT>
__device__ __forceinline__ void n2_router_rows(
        const float* x,const uint16_t* weight,const float* bias,float* scores,float* biased,int T) {
    const int row=(blockIdx.x*4+threadIdx.x/32)*R, lane=threadIdx.x&31;
    const int base=blockIdx.y*NT, nt=min(NT,T-base);
    float a[R][NT]={};
    n2_multi8<R,NT>(a,weight+row*2304,2304,x+base*2304,2304,nt,lane*8,256,2304);
    #pragma unroll
    for (int r=0;r<R;++r) {
        const float b=bias[row+r];
        #pragma unroll
        for (int t=0;t<NT;++t) {
            float sum=warp_sum(a[r][t]);
            if (t<nt && !lane) {
                const int idx=(base+t)*128+row+r;
                float sc=1.f/(1.f+expf(-sum));
                scores[idx]=sc;
                biased[idx]=sc+b;
            }
        }
    }
}

template<int R,int NT>
__device__ __forceinline__ void n2_eora_rows(
        const uint16_t* w,const float* x,float* u,int width,int stride,int T) {
    const int row=blockIdx.x*R, tid=threadIdx.x;
    const int base=blockIdx.y*NT, nt=min(NT,T-base);
    float a[R][NT]={};
    n2_multi8<R,NT>(a,w+row*width,width,x+base*stride,stride,nt,tid*8,1024,width);
    __shared__ float sum[R*NT][4];
    #pragma unroll
    for (int r=0;r<R;++r) {
        #pragma unroll
        for (int t=0;t<NT;++t) {
            float s=warp_sum(a[r][t]);
            if (!(tid&31)) sum[t*R+r][tid>>5]=s;
        }
    }
    __syncthreads();
    if (tid<nt*R)
        u[(base+tid/R)*32+row+tid%R]=sum[tid][0]+sum[tid][1]+sum[tid][2]+sum[tid][3];
}

#define N2_SKINNY(R,NT) \
extern "C" __global__ void __launch_bounds__(128,3) n2_router_##R##_##NT( \
    const float* x,const uint16_t* w,const float* bias,float* s,float* b,int t) { \
    n2_router_rows<R,NT>(x,w,bias,s,b,t); \
} \
extern "C" __global__ void __launch_bounds__(128,3) n2_eora_##R##_##NT( \
    const uint16_t* w,const float* x,float* u,int d,int stride,int t) { \
    n2_eora_rows<R,NT>(w,x,u,d,stride,t); \
}
N2_SKINNY(4,8)
N2_SKINNY(8,4)
#undef N2_SKINNY

template<int NT,int R>
__device__ __forceinline__ void n2_gate_down(
    const float* x,const float* msg,const uint16_t* w0,const uint16_t* w1,
    const uint16_t* w2,float* out,int three,int first,float eps,int T) {
    const int g=blockIdx.y, base=blockIdx.z*NT, nt=min(NT,T-base);
    const int tid=threadIdx.x, warp=tid>>5, lane=tid&31;
    const int row=(blockIdx.x*8+warp)*R, stride=three?6912:2304;
    const uint16_t* w=(g==0?w0:g==1?w1:w2)+row*4608;
    const float* xp=x+base*stride+(three?g*2304:0);
    const float* mp=msg+(base*4+first+g)*2304;
    __shared__ float2 norms[NT][8];
    float sum[NT]={},sum_m[NT]={};
    #pragma unroll 1
    for (int c=tid;c<2304;c+=256) {
        #pragma unroll
        for (int t=0;t<NT;++t) {
            float a=__ldg(xp+min(t,nt-1)*stride+c);
            float b=__ldg(mp+min(t,nt-1)*9216+c);
            sum[t]=__fmaf_rn(a,a,sum[t]); sum_m[t]=__fmaf_rn(b,b,sum_m[t]);
        }
    }
    #pragma unroll
    for (int t=0;t<NT;++t) {
        float a=warp_sum(sum[t]), b=warp_sum(sum_m[t]);
        if (!lane) norms[t][warp]=make_float2(a,b);
    }
    __syncthreads();
    if (tid<NT) {
        float2 n=norms[tid][0];
        #pragma unroll
        for (int i=1;i<8;++i) {
            n.x+=norms[tid][i].x; n.y+=norms[tid][i].y;
        }
        norms[tid][0]=make_float2(rsqrtf(__fmaf_rn(n.x,1.f/2304,eps)),
                                  rsqrtf(__fmaf_rn(n.y,1.f/2304,eps)));
    }
    __syncthreads();
    float a[R][NT]={};
    __shared__ float2 tile[NT][32][9];
    #pragma unroll 1
    for (int c=0;c<2304;c+=256) {
        __syncthreads();
        #pragma unroll
        for (int t=0;t<NT;++t) {
            const float2 n=norms[t][0];
            float u=__ldg(xp+min(t,nt-1)*stride+c+tid)*n.x;
            float v=__ldg(mp+min(t,nt-1)*9216+c+tid)*n.y;
            tile[t][tid>>3][tid&7]=make_float2(u,v);
        }
        __syncthreads();
        #pragma unroll
        for (int z=0;z<2;++z) {
            uint4 weight[R];
            #pragma unroll
            for (int r=0;r<R;++r)
                weight[r]=__ldg(reinterpret_cast<const uint4*>(w+r*4608+z*2304+c+lane*8));
            #pragma unroll
            for (int j=0;j<8;++j) {
                #pragma unroll
                for (int r=0;r<R;++r) {
                    const uint4 v=weight[r];
                    const uint32_t f[4]={v.x,v.y,v.z,v.w};
                    float wj=h2f(f[j>>1]>>(16*(j&1)));
                    #pragma unroll
                    for (int t=0;t<NT;++t) {
                        float2 b=tile[t][lane][j];
                        a[r][t]=__fmaf_rn(wj,z?b.y:b.x,a[r][t]);
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int r=0;r<R;++r) {
        #pragma unroll
        for (int t=0;t<NT;++t) {
            float v=warp_sum(a[r][t]);
            if (t<nt && !lane) out[((base+t)*gridDim.y+g)*64+row+r]=v;
        }
    }
}

#define N2_GATE(R,NT) \
extern "C" __global__ void __launch_bounds__(256,2) n2_msg_##R##_##NT( \
    const float* x,const float* m,const uint16_t* w0,const uint16_t* w1, \
    const uint16_t* w2,float* g,int three,int first,float eps,int T) { \
    n2_gate_down<NT,R>(x,m,w0,w1,w2,g,three,first,eps,T); \
}
N2_GATE(8,4)
#undef N2_GATE
