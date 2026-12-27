// Sum in router order. A halo of three tokens supplies the short
// convolution. Only the last three rows of a strip must survive for
// the following strip (or the final state commit).
template<int N, int B, int NT, bool STRIP>
__device__ __forceinline__ void n2_conv_tile(const float* dn, const float* wt,
    const float* w,const float* hist,const float* base,float* dst,float* tail,int count,int t0,int strip) {
    constexpr int W=NT/B;
    const int chan=blockIdx.x*B+(threadIdx.x%B), width=STRIP?256:2304;
    const int row=strip+chan, loc=threadIdx.x/B;
    const int c=threadIdx.x%B, first=blockIdx.y*N;
    __shared__ float halo[N+3][B];
    #pragma unroll
    for(int u=0;u<N;u+=W) {
        const int t=first+loc+u;
        if(t<count) {
            float sum=0.f;
            #pragma unroll
            for(int k=0;k<8;++k)
                sum=__fmaf_rn(wt[(t+t0)*8+k],dn[(t*8+k)*width+chan],sum);
            halo[loc+u+3][c]=sum;
            if(t>=count-3) tail[(t+t0)*2304+row]=sum;
        }
    }
    for(int ix=loc;ix<3;ix+=W) {
        const int t=first+ix-3;
        float sum=0.f;
        if(t<0) sum=STRIP && t0 ? tail[(t+t0)*2304+row] : hist[row*3+ix];
        else {
            #pragma unroll
            for(int k=0;k<8;++k)
                sum=__fmaf_rn(wt[(t+t0)*8+k],dn[(t*8+k)*width+chan],sum);
        }
        halo[ix][c]=sum;
    }
    __syncthreads();
    #pragma unroll
    for(int i=0;i<N;i+=W) {
        const int t=first+loc+i;
        if(t<count) {
            const int j=loc+i;
            const float z=short_conv(halo[j+3][c],halo[j+2][c],halo[j+1][c],halo[j][c],w+row*4);
            dst[(t+t0)*2304+row]=__fmaf_rn(z,N2_SCONV,base[(t+t0)*2304+row]);
        }
    }
}

extern "C" __global__ void __launch_bounds__(256,2) n2_sum_conv(
    const float* dn, const float* wt, const float* w,const float* hist,
    const float* base,float* dst,float* tail,int count) {
    n2_conv_tile<32,64,256,false>(dn,wt,w,hist,base,dst,tail,count,0,0);
}

extern "C" __global__ void __launch_bounds__(256,2) n2_conv_strip(
    const float* dn, const float* wt, const float* w,const float* hist,
    const float* base,float* dst,float* tail,int count,int t0,int strip) {
    n2_conv_tile<16,32,256,true>(dn,wt,w,hist,base,dst,tail,count,t0,strip);
}
