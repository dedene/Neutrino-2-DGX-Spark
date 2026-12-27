// Group query heads and tokens for the sink projection. The original
// 128 lanes retain their 4-float multiplications and 4-warp reductions.
extern "C" __global__ void __launch_bounds__(128,3) n2_sink_group(
    const float* xn,const float* sw,float* sink,int stride,int T) {
    constexpr int NT=4, NH=4, width=128;
    const int first=blockIdx.y*NT, head=blockIdx.x*NH;
    const int tid=threadIdx.x, lane=tid&31, wid=tid>>5;
    const int stop=min(NT,T-first);
    float acc[NT][NH]={};
    __shared__ float partial[4][NT*NH];
    #pragma unroll 1
    for(int col=tid*4;col<2304;col+=4*width) {
        float4 x[NT];
        #pragma unroll
        for(int t=0;t<NT;++t)
            x[t]=__ldg(reinterpret_cast<const float4*>(xn+(first+min(t,stop-1))*stride+col));
        #pragma unroll
        for(int h=0;h<NH;++h) {
            const float4 w=__ldg(reinterpret_cast<const float4*>(sw+(head+h)*2304+col));
            #pragma unroll
            for(int t=0;t<NT;++t) {
                float a=acc[t][h];
                a=__fmaf_rn(x[t].x,w.x,a);
                a=__fmaf_rn(x[t].y,w.y,a);
                a=__fmaf_rn(x[t].z,w.z,a);
                acc[t][h]=__fmaf_rn(x[t].w,w.w,a);
            }
        }
    }
    #pragma unroll
    for(int t=0;t<NT;++t) {
        #pragma unroll
        for(int h=0;h<NH;++h) {
            float s=warp_sum(acc[t][h]);
            if(!lane) partial[wid][t*NH+h]=s;
        }
    }
    __syncthreads();
    if(tid<stop*NH)
        sink[(first+tid/NH)*24+head+tid%NH]=partial[0][tid]+partial[1][tid]+partial[2][tid]+partial[3][tid];
}
