// Opt-in Tensor Core prefill for NF4 projections. Every nibble still indexes
// the original codebook. Do not fold the per-group scale into FP16 values.
// The second term records the FP16 residual of the input, amplified
// by 2^11 so that even small values usually avoid conversion underflow.
__device__ __forceinline__ uint32_t n2_halves(float a, float b) {
    uint32_t bits;
    asm("cvt.rn.f16x2.f32 %0,%1,%2;" : "=r"(bits) : "f"(b), "f"(a));
    return bits;
}

__device__ __forceinline__ void n2_hmma(float4& dst, uint32_t a, uint32_t b,
                                           uint32_t c, uint32_t d, uint2 x) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(dst.x), "+f"(dst.y), "+f"(dst.z), "+f"(dst.w)
        : "r"(a),"r"(b),"r"(c),"r"(d),"r"(x.x),"r"(x.y));
}

__device__ __forceinline__ uint2 n2_half4(float4 x) {
    return make_uint2(n2_halves(x.x,x.y),n2_halves(x.z,x.w));
}

__device__ __forceinline__ uint2 n2_low4(float4 x, uint2 hi) {
    float4 a=n2_unpack_half4(hi);
    return make_uint2(n2_halves((x.x-a.x)*2048.f,(x.y-a.y)*2048.f),
                      n2_halves((x.z-a.z)*2048.f,(x.w-a.w)*2048.f));
}

// Each row group supplies one HMMA B operand in the order used by a warp.
extern "C" __global__ void n2_split_x(const float* src, uint4* out, int stride, int n) {
    int col=threadIdx.x&31, local=threadIdx.x>>5;
    const int row=min(n-1,int(blockIdx.y)*8+local);
    const auto* in=reinterpret_cast<const float4*>(src+size_t(row)*stride+blockIdx.x*128);
    float4 a=__ldg(in+col);
    uint2 hi=n2_half4(a),lo=n2_low4(a,hi);
    const int i=(blockIdx.y*gridDim.x+blockIdx.x)*256;
    const int slot=32*((col/8)*2+(col&1))+local*4+((col>>1)&3);
    out[i+slot]=make_uint4(hi.x,hi.y,lo.x,lo.y);
}

// Reindex a nibble once when packing. Bits 0..2 select the magnitude,
// bit 3 selects the positive half of the symmetric NF4 codebook.
// The reordered codes need no side buffer or extra storage.
__device__ __forceinline__ uint32_t n2_nf4_indices(uint32_t x) {
    return x ^ (((~x >> 3) & 0x11111111u) * 7u);
}

extern "C" __global__ void n2_permute_codes(const uint4* in,uint4* out) {
    const int lane=threadIdx.x&31;
    const int group=blockIdx.x*128+(threadIdx.x&~31);
    const auto p=n2_quad(__ldg(in+group+(lane>>2)+8*(lane&3)),lane);
    out[group+lane]=make_uint4(n2_nf4_indices(p.x),n2_nf4_indices(p.y),
                               n2_nf4_indices(p.z),n2_nf4_indices(p.w));
}

__device__ __forceinline__ uint32_t n2_pick_bytes(uint32_t a,uint32_t b,uint32_t sel) {
    uint32_t v;
    asm("prmt.b32 %0,%1,%2,%3;" : "=r"(v) : "r"(a),"r"(b),"r"(sel));
    return v;
}

__device__ __forceinline__ uint2 n2_nf4_pairs(uint32_t codes) {
    // PRMT with a selector >= 8 sign-extends the chosen byte. With
    // 0x80 in every position this yields 0xff for positive codes and
    // 0x80 otherwise. Flip only the half sign bit in the negative table.
    // tools/build.sh checks the exact byte order against all centroids.
    const uint32_t sel=codes & 0x7777u;
    const uint32_t lo=n2_pick_bytes(0x8a41351cu,0x77237906u,sel);
    const uint32_t sign=n2_pick_bytes(0x80808080u,0x80808080u,codes);
    const uint32_t hi=n2_pick_bytes(0xbbb9b6b0u,0xc1c0bebdu,sel)^((sign<<1)&0x80808080u);
    return make_uint2(n2_pick_bytes(lo,hi,0x5140),n2_pick_bytes(lo,hi,0x7362));
}

template<int NT, int COLS>
__device__ __forceinline__ void n2_nf4_mma(const uint4* pay, const uint16_t* sc,
    const float* x, float* out, int width, int tok0, int nt, int tile, bool active, float* stage
) {
    constexpr int groups=COLS/128;
    const int tid=threadIdx.x, lane=tid&31, g=lane>>2, t=lane&3;
    float4 sum[NT/8][2]={};
    #pragma unroll 1
    for (int step=0; step<groups; step+=3) {
        float4 part[NT/8][2]={};
        #pragma unroll 1
        for (int j=0; j<3; ++j) {
            const int h=step+j;
            if (!active) continue;
            const size_t base=tile*groups+h;
            const float scale0=h2f(__ldg(sc+base*32+g+8*t));
            float4 acc[NT/8][2]={}, corr[NT/8][2]={};
            #pragma unroll
            for (int ch=0; ch<4; ++ch) {
                uint4 p=__ldg(pay+(base<<7)+ch*32+lane);
                #pragma unroll
                for (int m=0;m<2;++m) {
                    const uint2 ax=n2_nf4_pairs(p.x>>(16*m));
                    const uint2 ay=n2_nf4_pairs(p.y>>(16*m));
                    const uint2 az=n2_nf4_pairs(p.z>>(16*m));
                    const uint2 aw=n2_nf4_pairs(p.w>>(16*m));
                    const uint32_t a0=ax.x, a1=ay.x, a2=ax.y, a3=ay.y;
                    const uint32_t a4=az.x, a5=aw.x, a6=az.y, a7=aw.y;
                    #pragma unroll
                    for (int b=0;b<NT/8;++b) {
                        const int ix=(min((nt-1)/8,b)+tok0/8)*groups+h;
                        const uint4 x4=__ldg(reinterpret_cast<const uint4*>(x)+ix*256+(ch*2+m)*32+lane);
                        const uint2 hi=make_uint2(x4.x,x4.y), lo=make_uint2(x4.z,x4.w);
                        n2_hmma(acc[b][0],a0,a1,a2,a3,hi);
                        n2_hmma(acc[b][1],a4,a5,a6,a7,hi);
                        n2_hmma(corr[b][0],a0,a1,a2,a3,lo);
                        n2_hmma(corr[b][1],a4,a5,a6,a7,lo);
                    }
                }
            }
            #pragma unroll
            for (int m=0;m<2;++m) {
                const float s0=__shfl_sync(0xffffffffu,scale0,2*m,4);
                const float s1=__shfl_sync(0xffffffffu,scale0,2*m+1,4);
                #pragma unroll
                for (int b=0;b<NT/8;++b) {
                    float4 a=acc[b][m], l=corr[b][m];
                    float4& p=part[b][m];
                    a.x+=l.x*(1.f/2048); a.y+=l.y*(1.f/2048);
                    a.z+=l.z*(1.f/2048); a.w+=l.w*(1.f/2048);
                    p.x=__fmaf_rn(a.x,s0,p.x); p.y=__fmaf_rn(a.y,s0,p.y);
                    p.z=__fmaf_rn(a.z,s1,p.z); p.w=__fmaf_rn(a.w,s1,p.w);
                }
            }
        }
        if (!active) continue;
        #pragma unroll
        for (int b=0;b<NT/8;++b) {
            #pragma unroll
            for (int m=0;m<2;++m) {
                const float4 a=part[b][m];
                float4& v=sum[b][m];
                const int col=8*b+2*t;
                const int pitch=stage?128:width;
                float* dst=stage ? stage+col*128+(tile&3)*32+16*m+g
                                 : out+(size_t)(tok0+col)*width+tile*32+16*m+g;
                v.x+=a.x; v.y+=a.y; v.z+=a.z; v.w+=a.w;
                if (step+3==groups) {
                    if (col<nt) { dst[0]=v.x; dst[8]=v.z; }
                    if (col+1<nt) { dst[pitch]=v.y; dst[pitch+8]=v.w; }
                }
            }
        }
    }
    __syncwarp();
}

// Input in [16 x 128]. Each warp owns 32 rows in the same order used
// by the projection. Every correction follows the original 32 FP32 FMAs.
template<bool Q>
__device__ __forceinline__ void n2_epilogue(float* matrix, int tok0,
    const uint16_t* a, const float* u, float* dst, const float* mult,
    int pb, int local, float clip, float eps) {
    constexpr int BT=16, width=Q?3072:2304;
    int i=threadIdx.x, w=i>>5, lane=i&31, head=blockIdx.x;
    const int row=head*128+i;
    const float s=Q ? __ldg(mult+row) : 1.0f;
    __shared__ float part[4][16];
    #pragma unroll 1
    for(int tok=0;tok<16;tok+=BT) {
        float v[BT];
        #pragma unroll
        for(int t=0;t<BT;t++)
            v[t]=matrix[(tok+t)*128+i];
        if(a && u) {
            const uint2* ap=reinterpret_cast<const uint2*>(a) + (row>>5)*256 + lane;
            #pragma unroll 2
            for(int c=0;c<8;++c) {
                uint2 a4=__ldg(ap+c*32);
                float wx=h2f(a4.x&65535), wy=h2f(a4.x>>16), wz=h2f(a4.y&65535), ww=h2f(a4.y>>16);
                #pragma unroll
                for(int t=0;t<BT;t++) {
                    const float4 v4=__ldg(reinterpret_cast<const float4*>(u)+size_t(tok0+tok+t)*8+c);
                    float sum=v[t];
                    sum=__fmaf_rn(wx,v4.x,sum);
                    sum=__fmaf_rn(wy,v4.y,sum);
                    sum=__fmaf_rn(wz,v4.z,sum);
                    v[t]=__fmaf_rn(ww,v4.w,sum);
                }
            }
        }
        #pragma unroll
        for(int t=0;t<BT;t++) {
            if(Q) {
                float val=v[t]*s;
                float norm=warp_sum(val*val);
                if(lane==0) part[w][tok+t]=norm;
                matrix[(tok+t)*128+i]=val;
            } else dst[(tok0+tok+t)*width+row]=v[t];
        }
    }
    if (Q) {
        __syncthreads();
        #pragma unroll 4
        for(int t=0;t<16;t++) {
            float log_scale=1.0f;
            if(!local) {
                float ratio=(float)(pb+tok0+t+1)*(1.0f/8192.0f);
                if(ratio>1.0f) log_scale=__fmaf_rn(0.1f,logf(ratio),1.0f);
            }
            float qnorm=sqrtf(part[0][t]+part[1][t]+part[2][t]+part[3][t]);
            float qf=fminf(1.0f,clip/(qnorm+eps))*log_scale;
            dst[(tok0+t)*width+row]=matrix[t*128+i]*qf;
        }
    }
}

// Batched q (96 row tiles), o_gate (96) and rel (12) projections of n2_attn_qkv_uber.
// Grid: (51, ceil(T / NT), 1), Block: (128, 1, 1), one row tile per warp.
extern "C" __global__ void __launch_bounds__(128,3) n2_tc_q(
    const uint4* __restrict__ q_pay,   const uint16_t* __restrict__ q_sc,
    const uint4* __restrict__ og_pay,  const uint16_t* __restrict__ og_sc,
    const uint4* __restrict__ rel_pay, const uint16_t* __restrict__ rel_sc,
    const float* __restrict__ x_rot, const uint16_t* __restrict__ q_eora_A, const float* __restrict__ q_eora_u,
    float* __restrict__ q_out, float* __restrict__ og_out, float* __restrict__ rel_out, int /*stride*/, int T,
    const float* qmult, int base, int local, float clip, float eps
) {
    constexpr int NT=16;
    const int tok0 = blockIdx.y * NT;
    const int nt = min(NT, T - tok0);
    const int gt = (blockIdx.x * 4 + (threadIdx.x >> 5));
    const uint4* p = q_pay; const uint16_t* s = q_sc; float* out = q_out;
    int tile = gt, width = 3072;
    if (gt >= 192)     { p = rel_pay; s = rel_sc; tile = gt - 192; out = rel_out; width = 384; }
    else if (gt >= 96) { p = og_pay; s = og_sc; tile = gt - 96; out = og_out; }
    // Each CTA owns the full set of 128 rows of one query head.
    __shared__ float buf[NT*128];
    const bool fused=gt<96 && qmult;
    n2_nf4_mma<NT,2304>(p,s,x_rot,out,width,tok0,nt,tile,gt<204,fused?buf:nullptr);
    if (fused) {
        __syncthreads();
        n2_epilogue<true>(buf,tok0,q_eora_A,q_eora_u,q_out,qmult,base,local,clip,eps);
    } else if (gt<96 && q_eora_A && q_eora_u) {
        eora_rows<1, NT>(out, width, q_eora_A, q_eora_u, tile, tok0, nt);
    }
}

// Batched O projection (3072 -> 2304) with EoRA. Grid: (18, ceil(T / NT), 1), Block: (128, 1, 1).
extern "C" __global__ void __launch_bounds__(128,3) n2_tc_o(
    const uint4* __restrict__ o_pay, const uint16_t* __restrict__ o_sc, const float* __restrict__ o_rot,
    const uint16_t* __restrict__ o_eora_A, const float* __restrict__ o_eora_u, float* __restrict__ out, int T
) {
    constexpr int NT=16;
    const int tok0 = blockIdx.y * NT;
    const int nt = min(NT, T - tok0);
    const int tile = (blockIdx.x * 4 + (threadIdx.x >> 5));
    __shared__ float buf[NT*128];
    n2_nf4_mma<NT,3072>(o_pay,o_sc,o_rot,out,2304,tok0,nt,tile,tile<72,nt==NT?buf:nullptr);
    if (nt==NT) {
        __syncthreads();
        n2_epilogue<false>(buf,tok0,o_eora_A,o_eora_u,out,nullptr,0,0,0,0);
    } else if (tile<72 && o_eora_A && o_eora_u) {
        eora_rows<1, NT>(out, 2304, o_eora_A, o_eora_u, tile, tok0, nt);
    }
}
