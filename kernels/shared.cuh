// Exact FP32 K and V with each decoded weight shared across M tokens.
template<bool NF5>
__device__ __forceinline__ void n2_dense_shared(
  const void* kp, const uint16_t* ks, const void* vp, const uint16_t* vs,
  const float* xr, float* ko, float* vo, int sl, int stride, int n) {
    constexpr int R=128, M=64, T=8, B=256;
    // Each 384-wide split has six groups of 64 or three of 128.
    // Decode one 32-column segment, then share it across 64 inputs.
    constexpr int G=NF5?6:3, C=12/G;
    const int tid=threadIdx.x, lane=tid&31;
    const int m0=blockIdx.y*M;
    const int b=blockIdx.x % (1024/R);
    const bool kv=(blockIdx.x>=1024/R);
    const uint16_t* scales=kv?vs:ks;
    const uint4* pay=reinterpret_cast<const uint4*>(kv?vp:kp);
    const float* x=xr+(sl?0:(kv?4608:2304));
    const float tab=NF5?c_NF5[lane]:c_NF4[lane&15];
    __shared__ __align__(16) float sx[32][M],sw[32][R];
    constexpr int TM=M/T;
    const int t0=(tid/8)%TM*4, row=tid/(8*TM)*32+(tid%8)*4;
    const int wr=tid%R;
    float4* out=(float4*)((kv?vo:ko)+b*R+row);
    #pragma unroll 1
    for(int s=0;s<6;s++) {
        float4 part[T]={};
        #pragma unroll 1
        for(int gr=0;gr<G;gr++) {
            const int g=s*G+gr;
            const size_t group=((b*R+wr)/32)*(6*G)+g;
            float4 tmp[T]={};
            #pragma unroll 1
            for(int seg=0;seg<C;seg++){
                constexpr int REP=16;
                uint32_t high=0;
                const uint4* lo=pay+group*(NF5?80:128)+seg*32+lane;
                uint2 v=__ldg(reinterpret_cast<const uint2*>(lo)+tid/R);
                if constexpr(NF5){
                    auto z=__ldg(reinterpret_cast<const uint2*>(pay+group*80+64)+lane);
                    high=(seg?z.y:z.x)>>(tid/R*REP);
                }
                float4 tx[M*8/B];
                #pragma unroll
                for(int l=0;l<M*8/B;l++){
                    int t=m0+tid/8+l*(B/8);
                    tx[l]=__ldg(reinterpret_cast<const float4*>(x+(size_t)min(t,n-1)*stride+s*384+(gr*C+seg)*32)+tid%8);
                }
                __syncthreads();
                #pragma unroll
                for(int l=0;l<M*8/B;l++){
                    int m=tid/8+l*(B/8), k=tid%8*4, col=m^(tid%8*4);
                    sx[k][col]=tx[l].x; sx[k+1][col]=tx[l].y;
                    sx[k+2][col]=tx[l].z; sx[k+3][col]=tx[l].w;
                }
                #pragma unroll
                for(int j=0;j<REP;j++){
                    const uint32_t q=j<8?v.x:v.y;
                    uint32_t key=q>>((j%8)*4);
                    if constexpr(NF5)key=bfi32<4,1>(high>>j,key);
                    sw[(tid/R)*REP+j][wr]=__shfl_sync(0xffffffffu,tab,int(key&31));
                }
                __syncthreads();
                #pragma unroll 32
                for(int k=0;k<32;k++){
                    float4 w=*reinterpret_cast<const float4*>(sw[k]+row);
                    #pragma unroll
                    for(int t=0;t<T;t+=4){
                        int mt=(t0+(t?M/2:0))^((k>>2)*4);
                        float4 a=*reinterpret_cast<const float4*>(sx[k]+mt);
                        #pragma unroll
                        for(int j=0;j<4;j++) {
                            float u=j==0?a.x:j==1?a.y:j==2?a.z:a.w;
                            float4 f=tmp[t+j];
                            tmp[t+j]=make_float4(__fmaf_rn(w.x,u,f.x),__fmaf_rn(w.y,u,f.y),
                                                 __fmaf_rn(w.z,u,f.z),__fmaf_rn(w.w,u,f.w));
                        }
                    }
                }
            }
            auto sf=reinterpret_cast<const uint2*>(scales+((b*R+row)/32*(6*G)+g)*32+row%32);
            const uint2 a=__ldg(sf);
            float4 scale=make_float4(h2f(a.x),h2f(a.x>>16),h2f(a.y),h2f(a.y>>16));
            #pragma unroll
            for(int t=0;t<T;t++){
                float4 f=part[t],w=tmp[t];
                part[t]=make_float4(__fmaf_rn(w.x,scale.x,f.x),__fmaf_rn(w.y,scale.y,f.y),
                                    __fmaf_rn(w.z,scale.z,f.z),__fmaf_rn(w.w,scale.w,f.w));
            }
        }
        #pragma unroll
        for(int t=0;t<T;t++){
            int m=m0+t0+(t<4?t:M/2+t-4);
            float4 v=part[t];
            if(s>0 && m<n){
                float4 l=out[m*256];
                v=make_float4(l.x+v.x,l.y+v.y,l.z+v.z,l.w+v.w);
            }
            if (m<n) out[m*256]=v;
        }
    }
}

extern "C" __global__ void __launch_bounds__(256,2) n2_shared_kv_nf4(
    const void* kp, const uint16_t* ks, const void* vp, const uint16_t* vs,
    const float* xr, float* ko, float* vo, int sl, int stride, int n) {
    n2_dense_shared<false>(kp,ks,vp,vs,xr,ko,vo,sl,stride,n);
}

extern "C" __global__ void __launch_bounds__(256,2) n2_shared_kv_nf5(
    const void* kp, const uint16_t* ks, const void* vp, const uint16_t* vs,
    const float* xr, float* ko, float* vo, int sl, int stride, int n) {
    n2_dense_shared<true>(kp,ks,vp,vs,xr,ko,vo,sl,stride,n);
}
