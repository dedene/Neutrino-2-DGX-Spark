// Neutrino-2's expert projections already use bytes with a separate
// correction for the +128 weight offset. Apply the same integer products
// to eight columns at once. Each 576-element sum fits in a signed int32.
// No floating-point tensor-core instruction or new quantization is used.
struct N2Mma4 {
    int a, b, c, d;
    __device__ __forceinline__ void add(uint32_t w0, uint32_t w1, uint32_t w2,
                                         uint32_t w3, uint32_t x0, uint32_t x1) {
        asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+r"(a), "+r"(b), "+r"(c), "+r"(d)
            : "r"(w0), "r"(w1), "r"(w2), "r"(w3), "r"(x0), "r"(x1));
    }
};

// A quad owns rows {g, g+8, g+16, g+24}. Each lane starts with four
// consecutive words of its own row and ends with one word of each row.
__device__ __forceinline__ uint4 n2_quad(uint4 w, int lane) {
    const bool odd = lane & 1, high = lane & 2;
    const unsigned mask = 0xffffffffu;
    const uint32_t p = __shfl_xor_sync(mask, odd ? w.x : w.y, 1);
    const uint32_t q = __shfl_xor_sync(mask, odd ? w.z : w.w, 1);
    const uint32_t a = odd ? p : w.x, b = odd ? w.y : p;
    const uint32_t c = odd ? q : w.z, d = odd ? w.w : q;
    const uint32_t r = __shfl_xor_sync(mask, high ? a : c, 2);
    const uint32_t s = __shfl_xor_sync(mask, high ? b : d, 2);
    return make_uint4(high ? r : a, high ? s : b, high ? c : r, high ? d : s);
}

// Transpose the 16-bit trellis states before decoding them into 32-bit words.
// This gives the same quad layout with two warp shuffles instead of four.
// trellis_decode uses only the low 16 bits of its input (mulw16).
__device__ __forceinline__ uint4 n2_words(const uint32_t* h, uint32_t lut, int lane) {
    const bool odd = lane & 1, high = lane & 2;
    const unsigned mask = 0xffffffffu;
    uint32_t x = prmt32(h[0], h[1], 0x5410), y = prmt32(h[2], h[3], 0x5410);
    uint32_t peer = __shfl_xor_sync(mask, high ? x : y, 2);
    uint32_t u = high ? peer : x, v = high ? y : peer;
    uint32_t stay = prmt32(u, v, odd ? 0x7632 : 0x5410);
    uint32_t flip = __shfl_xor_sync(mask, prmt32(u, v, odd ? 0x5410 : 0x7632), 1);
    uint32_t lo = odd ? flip : stay, hi = odd ? stay : flip;
    return make_uint4(trellis_decode(lo, lut), trellis_decode(hi, lut),
                      trellis_decode(lo >> 16, lut), trellis_decode(hi >> 16, lut));
}

template<int RATE, int NT>
__device__ __forceinline__ void n2_mma_block(
    const uint8_t* weights, const int4 (*x)[N2_XQ], int count,
    uint32_t lut, int lane, N2Mma4 (&acc)[NT/8][2]
) {
    const int g = lane >> 2, t = lane & 3;
    TrellisReader<RATE> reader(weights, g + 8*t);
    #pragma unroll 1
    for (int k = 0; k < 9; ++k) {
        uint32_t h[16];
        reader.next(k, h);
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            uint4 lo = n2_words(h + 8*i, lut, lane);
            uint4 hi = n2_words(h + 8*i + 4, lut, lane);
            #pragma unroll
            for (int b = 0; b < NT/8; ++b) {
                if (b*8 >= count) break;
                // 37 int4 per row spreads the eight quads across all 32 banks.
                const uint32_t* p = (const uint32_t*)x[b*8+g] + k*16 + i*8 + t;
                const uint32_t x0 = p[0], x1 = p[4];
                acc[b][0].add(lo.x,lo.y,hi.x,hi.y,x0,x1);
                acc[b][1].add(lo.z,lo.w,hi.z,hi.w,x0,x1);
            }
        }
    }
}

template<int NT, int SUB, bool FUSE=false, bool STRIP=false>
__device__ __forceinline__ void n2_experts(
    const uint8_t* __restrict__ payload, const uint16_t* __restrict__ alpha, const uint4* __restrict__ meta,
    const int* __restrict__ nseg, const int4* __restrict__ seg, const int* __restrict__ rows,
    const int4* __restrict__ x, const uint32_t* __restrict__ codebook, float* __restrict__ out, int start=0
) {
    static_assert(NT%8 == 0 && (SUB==2 || SUB==4), "expert layout");
    if (blockIdx.y >= (unsigned)*nseg) return;
    const int4 s = seg[blockIdx.y];
    const int expert = s.x, count = s.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int tile = FUSE ? blockIdx.x*4+(warp&3)+(warp>>2)*36 : blockIdx.x*8+warp+(STRIP?start/32:0);
    const int row = tile*32 + (lane>>2), pair = (lane&3)*2;
    const uint4 m = __ldg(meta + expert);
    const int rate = SUB==4 ? m.x : m.y;
    const int stride = 576*rate;
    const auto* pay = payload + (size_t)(SUB==4 ? m.z : m.w) + tile*SUB*stride;
    __shared__ uint32_t table[N2_TRELLIS_LUT];
    __shared__ int4 input[NT][N2_XQ];
    __shared__ float scale[NT];
    __shared__ int bias[NT], entry[NT];
    stage_trellis_lut<256>(table, codebook);
    const uint32_t lut = smem_u32(table);
    if (tid < NT) entry[tid] = tid < count ? rows[s.z+tid] : 0;
    float sum[NT/8][4][2] = {};
    #pragma unroll 1
    for (int j = 0; j < SUB; ++j) {
        __syncthreads();
        #pragma unroll 1
        for (int i = warp; i < NT; i += 8) {
            // In tiles of 32 or 40 columns, fill padding from row zero to unroll the
            // inner MMA loop. No padded column reaches a global store.
            if (NT<32 && i >= ((count+7)&~7)) break;
            // Padded columns read one valid entry. Their outputs are discarded.
            const size_t idx = SUB==4 ? entry[i]>>3 : entry[i];
            int4 extra = load_xq(x + (idx*SUB+j)*N2_XQ, input[i], lane);
            if (!lane) { scale[i] = __int_as_float(extra.x); bias[i] = extra.y; }
        }
        __syncthreads();
        N2Mma4 acc[NT/8][2] = {};
        const auto* w = pay + j*stride;
        switch (rate) {
            case 4: n2_mma_block<4,NT>(w,input,NT>=32?NT:count,lut,lane,acc); break;
            case 5: n2_mma_block<5,NT>(w,input,NT>=32?NT:count,lut,lane,acc); break;
            case 6: n2_mma_block<6,NT>(w,input,NT>=32?NT:count,lut,lane,acc); break;
            case 7: n2_mma_block<7,NT>(w,input,NT>=32?NT:count,lut,lane,acc); break;
            default: n2_mma_block<8,NT>(w,input,NT>=32?NT:count,lut,lane,acc);
        }
        #pragma unroll
        for (int b = 0; b < NT/8; ++b) {
            if (NT<32 && b*8 >= count) break;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const N2Mma4& v = acc[b][r/2];
                #pragma unroll
                for (int t = 0; t < 2; ++t) {
                    const int col = 8*b + pair + t;
                    const int dot = r%2 ? (t ? v.d : v.c) : (t ? v.b : v.a);
                    float part = __fmul_rn(float(dot - bias[col]), scale[col]);
                    sum[b][r][t] = j ? __fadd_rn(sum[b][r][t], part) : part;
                }
            }
        }
    }
    // When the two four-warp halves own matching gate/up tiles, use
    // the dead input allocation to exchange their completed results.
    if (FUSE) __syncthreads();
    float* staging=reinterpret_cast<float*>(input);
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int rr = row + r*8;
        const float coef = __fmul_rn(h2f(__ldg(alpha + expert*2304 + rr)), 1.0f/36.0f);
        #pragma unroll
        for (int b = 0; b < NT/8; ++b) {
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                const int col = 8*b + pair + t;
                if (col < count) {
                    const float value=__fmul_rn(sum[b][r][t], coef);
                    if (FUSE) {
                        if (warp>=4) staging[col*128+(rr&127)]=value;
                        else sum[b][r][t]=value;
                    } else if (STRIP) out[(size_t)entry[col]*256+rr-start]=value;
                    else out[(size_t)entry[col]*2304+rr]=value;
                }
            }
        }
    }
    if (FUSE) {
        __syncthreads();
        if (warp<4) {
            #pragma unroll
            for (int r=0; r<4; ++r) {
                const int rr=row+8*r;
                #pragma unroll
                for (int b=0;b<NT/8;++b) {
                    #pragma unroll
                    for (int t=0;t<2;++t) {
                        const int col=8*b+pair+t;
                        if (col>=count) continue;
                        const float g=sum[b][r][t], u=staging[col*128+(rr&127)];
                        const float act=(100.0f*tanhf(g*0.25f)*tanhf(u*0.04f))/(1.0f+expf(-g));
                        out[(size_t)entry[col]*1152+rr]=act;
                    }
                }
            }
        }
    }
}

// Use a single 256-channel output strip at a time for long prompts.
extern "C" __global__ void __launch_bounds__(256,2) n2_dn_strip(
    const uint8_t* p, const uint16_t* a, const uint4* m, const int* n, const int4* s,
    const int* rows, const int4* x, const uint32_t* lut, float* out,int start) {
    n2_experts<32,2,false,true>(p,a,m,n,s,rows,x,lut,out,start);
}

#define N2_IMMA(NT,SUB) \
extern "C" __global__ void __launch_bounds__(256,2) n2_experts_##NT##_##SUB( \
    const uint8_t* p, const uint16_t* a, const uint4* m, const int* n, const int4* s, \
    const int* rows, const int4* x, const uint32_t* lut, float* out) { \
    n2_experts<NT,SUB>(p,a,m,n,s,rows,x,lut,out); \
}
N2_IMMA(16,4)
N2_IMMA(16,2)
N2_IMMA(32,4)
N2_IMMA(32,2)
#undef N2_IMMA
#define N2_IMMA_BIG(NT,SUB,FUSE,MIN,NAME) \
extern "C" __global__ void __launch_bounds__(256,MIN) n2_experts_##NT##_##NAME( \
    const uint8_t* p, const uint16_t* a, const uint4* m, const int* n, const int4* s, \
    const int* rows, const int4* x, const uint32_t* lut, float* out) { \
    n2_experts<NT,SUB,FUSE>(p,a,m,n,s,rows,x,lut,out); \
}
N2_IMMA_BIG(32,4,true,2,f)
N2_IMMA_BIG(40,4,true,2,f)
#undef N2_IMMA_BIG

extern "C" __global__ void n2_swiglu_packed(
    const float* __restrict__ gu_in,    // [n_tok, 8, 1152]
    const float* __restrict__ dn_signs, // [1152]
    const float* __restrict__ dn_Q9,    // [9, 9]
    int4* __restrict__ dn_rot_out       // [n_tok, 8, 2, N2_XQ], quantized
) {
    const int slot = blockIdx.x;
    const int tok  = blockIdx.y;
    const int tid  = threadIdx.x; // 0..127
    const int wid = tid >> 5, lane = tid & 31;

    const float* gp = gu_in + ((size_t)tok * 8 + slot) * 1152;

    __shared__ float s_Q[81];
    __shared__ __align__(16) float s_buf[9][128];
    if (tid < 81) s_Q[tid] = dn_Q9[tid];
    __syncthreads();

    float s_vals[9];
    #pragma unroll
    for (int b = 0; b < 9; ++b) {
        int idx = (b << 7) + tid;
        s_vals[b] = gp[idx] * __ldg(dn_signs + idx);
    }

    #pragma unroll
    for (int blk = 0; blk < 9; ++blk) {
        float u = 0.0f;
        #pragma unroll
        for (int b = 0; b < 9; ++b) u = __fmaf_rn(s_Q[blk * 9 + b], s_vals[b], u);
        s_buf[blk][tid] = warp_fwht32(u, lane);
    }
    __syncthreads();
    #pragma unroll
    for (int blk = 0; blk < 9; ++blk) s_vals[blk] = fwht_across_warps<4>(s_buf[blk], wid, lane) * 0.08838834764831845f;     // 1 / sqrt(128)
    __syncthreads();
    #pragma unroll
    for (int blk = 0; blk < 9; ++blk) s_buf[blk][tid] = s_vals[blk];
    __syncthreads();
    if (wid < 2) {
        int4* dst = dn_rot_out + (((size_t)tok * 8 + slot) * 2 + wid) * N2_XQ;
        const int4 e = quantize_576(reinterpret_cast<const float4*>(&s_buf[0][0]) + wid * 144, dst, lane);
        if (lane == 0) dst[36] = e;
    }
}
