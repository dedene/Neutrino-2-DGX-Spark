// Keep the gate blend in registers until its norm and rotation are done.
// Each CTA completes one stream, avoiding a token-by-stream arrival counter.
template<int NT, bool QUANT>
__device__ __forceinline__ void n2_gate_norm(
    const float* x_in,const float* msg_in,const float* g_in,
    const uint16_t* fw0,const uint16_t* fw1,const uint16_t* fw2,
    const uint16_t* gw0,const uint16_t* gw1,const uint16_t* gw2,
    const float* nw0,const float* nw1,const float* nw2,
    const float* signs,const float* Q9,float* x_norm_out,void* x_rot_out,
    int x_is_3stream,int msg_base_idx,int n_tok,int is_sliding,float eps) {
    const int st=blockIdx.x,g=st, tok0=blockIdx.y*NT, nt=min(NT,n_tok-tok0);
    const int tid=threadIdx.x, wid=tid>>5, lane=tid&31;
    const int out_stride=gridDim.x*2304;
    __shared__ float s_g[NT][64],s_red[8],s_Q[81];
    __shared__ __align__(16) float s_buf[9][256];
    if (tid<81) s_Q[tid]=Q9[tid];
    for (int i=tid;i<NT*64;i+=256)
        s_g[i/64][i%64]=g_in[((tok0+min(i/64,nt-1))*gridDim.x+g)*64+i%64];
    __syncthreads();
    float values[NT][9], sums[NT]={};
    #pragma unroll
    for (int h=0;h<9;++h) {
        const int row=h*256+tid;
        const size_t w0 = (size_t)(row >> 5) * 256 + (row & 31);
        const uint4* fwp = reinterpret_cast<const uint4*>((g == 0) ? fw0 : ((g == 1) ? fw1 : fw2)) + w0;
        const uint4* gwp = reinterpret_cast<const uint4*>((g == 0) ? gw0 : ((g == 1) ? gw1 : gw2)) + w0;
        float df[NT], dg[NT];
        #pragma unroll
        for (int t = 0; t < NT; ++t) df[t] = dg[t] = 0.0f;
        #pragma unroll 1
        for (int gr = 0; gr < 8; ++gr) {
            const uint4 f = __ldg(fwp + gr * 32), w = __ldg(gwp + gr * 32);
            const float f8[8] = { h2f(f.x & 0xFFFFu), h2f(f.x >> 16), h2f(f.y & 0xFFFFu), h2f(f.y >> 16),
                                  h2f(f.z & 0xFFFFu), h2f(f.z >> 16), h2f(f.w & 0xFFFFu), h2f(f.w >> 16) };
            const float g8[8] = { h2f(w.x & 0xFFFFu), h2f(w.x >> 16), h2f(w.y & 0xFFFFu), h2f(w.y >> 16),
                                  h2f(w.z & 0xFFFFu), h2f(w.z >> 16), h2f(w.w & 0xFFFFu), h2f(w.w >> 16) };
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    df[t] = __fmaf_rn(f8[k], s_g[t][gr * 8 + k], df[t]);
                    dg[t] = __fmaf_rn(g8[k], s_g[t][gr * 8 + k], dg[t]);
                }
            }
        }
        #pragma unroll
        for (int t=0;t<NT;++t) {
            const int tok=tok0+min(t,nt-1);
            const float* xp=x_in+tok*(x_is_3stream?6912:2304)+(x_is_3stream?g*2304:0);
            const float* mp=msg_in+(tok*4+msg_base_idx+g)*2304;
            const float v=__fmaf_rn(1.f-tanhf(df[t]),xp[row],__fmul_rn(tanhf(dg[t]),mp[row]));
            values[t][h]=v;
            sums[t]=__fmaf_rn(v,v,sums[t]);
        }
    }
    const float* nw=st==0?nw0:st==1?nw1:nw2;
    #pragma unroll
    for (int t=0;t<NT;++t) {
        if (t>=nt) break;
        __syncthreads();
        const int tok=tok0+t;
        const float sum_sq=sums[t];
        float wsum = warp_sum(sum_sq);
        if (lane == 0) s_red[wid] = wsum;
        __syncthreads();
        const float tot = s_red[0]+s_red[1]+s_red[2]+s_red[3]+s_red[4]+s_red[5]+s_red[6]+s_red[7];
        const float inv_rms = rsqrtf(__fmaf_rn(tot, 1.0f / 2304.0f, eps));

        float s_vals[9];
        float* xn_dst = x_norm_out ? (x_norm_out + (size_t)tok * out_stride + (size_t)st * 2304) : nullptr;
        #pragma unroll
        for (int b = 0; b < 9; ++b) {
            int idx = (b << 8) + tid;
            float yn = values[t][b] * inv_rms * __ldg(nw + idx);
            if (!is_sliding||st==0) xn_dst[idx] = yn;
            s_vals[b] = yn * __ldg(signs + idx);
        }

        // For each output block blk = 0..8: u = sum_b Q9[blk, b] * s_vals[b], then FWHT-256 * (1/16): sizes 2..32 inside the warp for all
        // blocks, one barrier, then sizes 64..256.
        #pragma unroll
        for (int blk = 0; blk < 9; ++blk) {
            float u = 0.0f;
            #pragma unroll
            for (int b = 0; b < 9; ++b) u = __fmaf_rn(s_Q[blk * 9 + b], s_vals[b], u);
            s_buf[blk][tid] = warp_fwht32(u, lane);
        }
        __syncthreads();
        // Warp w finishes block w (8 values in, 8 values out per thread), all warps together block 8.
        float* xr = QUANT ? &s_buf[0][0] : static_cast<float*>(x_rot_out) + (size_t)tok * out_stride + (size_t)st * 2304;
        const float last = fwht_across_warps<8>(s_buf[8], wid, lane) * 0.0625f;
        float v[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = s_buf[wid][i * 32 + lane];
        #pragma unroll
        for (int h = 1; h < 8; h <<= 1)
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                if (!(i & h)) { const float a = v[i], o = v[i + h]; v[i] = a + o; v[i + h] = a - o; }
        #pragma unroll
        for (int i = 0; i < 8; ++i) xr[(wid << 8) + i * 32 + lane] = v[i] * 0.0625f;
        if (QUANT) __syncthreads();
        xr[(8 << 8) + tid] = last;
        if (QUANT) {
            __syncthreads();
            if (wid < 4) {
                int4* dst = static_cast<int4*>(x_rot_out) + ((size_t)tok * 4 + wid) * N2_XQ;
                const int4 e = quantize_576(reinterpret_cast<const float4*>(xr) + wid * 144, dst, lane);
                if (lane == 0) dst[36] = e;
            }
        }
    }
}

#define N2_GN(NT,Q,NAME) \
extern "C" __global__ void __launch_bounds__(256,2) n2_gate_norm_##NAME##_##NT( \
    const float* x,const float* m,const float* g, \
    const uint16_t* f0,const uint16_t* f1,const uint16_t* f2, \
    const uint16_t* w0,const uint16_t* w1,const uint16_t* w2, \
    const float* nw0,const float* nw1,const float* nw2, \
    const float* sg,const float* q9,float* xn,void* xr,int three,int first,int n,int slide,float eps) { \
    n2_gate_norm<NT,Q>(x,m,g,f0,f1,f2,w0,w1,w2,nw0,nw1,nw2,sg,q9,xn,xr,three,first,n,slide,eps); \
}
N2_GN(4,false,a)
N2_GN(4,true,f)
#undef N2_GN
