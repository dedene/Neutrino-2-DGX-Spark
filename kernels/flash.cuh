// Optional attention path for both the 1,024-key sliding window and the
// full history. A warp works on sixteen aligned query rows of one head.
// Three query heads share one K/V tile across 16 local or 32 global rows.
// Keep all keys in range, position bias and sink. Using two partitions and
// MMA changes FP rounding.
struct N2HalfTile { uint32_t a,b,c,d; };
__device__ __forceinline__ void n2_fragment(N2HalfTile& a,N2HalfTile& b,
                                              float4 first,float4 second) {
    const uint2 p=n2_half4(first), q=n2_half4(second);
    a={p.x,p.y,q.x,q.y};
    const uint2 u=n2_low4(first,p), v=n2_low4(second,q);
    b={u.x,u.y,v.x,v.y};
}

__device__ __forceinline__ void n2_plus(float4& a,float4 b,float s) {
    a.x=__fmaf_rn(b.x,s,a.x); a.y=__fmaf_rn(b.y,s,a.y);
    a.z=__fmaf_rn(b.z,s,a.z); a.w=__fmaf_rn(b.w,s,a.w);
}

// The two halves of a 64-wide row are stored in columns k=0..3 / k=4..7.
// Lanes 4g..4g+3 own consecutive pairs of keys. Preserve the decoder tree.
__device__ __forceinline__ float n2_denom(float2 a,float2 b,float2 c,float2 d) {
    float x=(a.x+c.x)+(b.x+d.x), y=(a.y+c.y)+(b.y+d.y);
    x+=__shfl_xor_sync(0xffffffffu,x,2);
    y+=__shfl_xor_sync(0xffffffffu,y,2);
    x+=__shfl_xor_sync(0xffffffffu,x,1);
    y+=__shfl_xor_sync(0xffffffffu,y,1);
    return x+y;
}

template<int R,bool LOCAL>
__device__ __forceinline__ float n2_prob(float4 (&s)[8],const float* rel,
    int head,int pos,int t0,int upper,int t,int origin,const float4* buf,float& ma,float& denom) {
    const int count=min(pos+1,upper)-t0;
    const int lower=LOCAL?max(0,pos+1-1024-t0):0;
    float2 a[8];
    float u=ma;
    #pragma unroll
    for (int k=0;k<8;++k) {
        a[k]=R ? make_float2(s[k].z,s[k].w) : make_float2(s[k].x,s[k].y);
        a[k].x*=0.08838834764831845f;
        a[k].y*=0.08838834764831845f;
    }
    // In a local window most tiles are wholly in range. For global
    // attention stage the clipped tail as zero, so a whole tile can
    // skip the bias together as soon as its youngest distance is 1024.
    if (LOCAL ? (pos-t0>=63 && pos-t0<1024) : origin<1024) {
        auto* rs=reinterpret_cast<const float4*>(rel)+head*4;
        #pragma unroll
        for (int k=0;k<8;++k) {
            const int d=pos-t0-8*k-2*t;
            a[k].x+=rel_dot16<true>(rs,buf,d-origin);
            a[k].y+=rel_dot16<true>(rs,buf,d-1-origin);
        }
    } else if (LOCAL && pos-t0<1087) {
        #pragma unroll
        for (int k=0;k<8;++k) {
            const int d=pos-t0-8*k-2*t;
            auto* rs=reinterpret_cast<const float4*>(rel)+head*4;
            if ((unsigned)d<1024) a[k].x+=rel_dot16<true>(rs,buf,d-origin);
            if ((unsigned)(d-1)<1024) a[k].y+=rel_dot16<true>(rs,buf,d-1-origin);
        }
    }
    #pragma unroll
    for (int k=0;k<8;++k) {
        if (8*k+2*t>=count || 8*k+2*t<lower) a[k].x=-1.e30f;
        if (8*k+2*t+1>=count || 8*k+2*t+1<lower) a[k].y=-1.e30f;
        u=fmaxf(u,fmaxf(a[k].x,a[k].y));
    }
    u=fmaxf(u,__shfl_xor_sync(0xffffffffu,u,2));
    u=fmaxf(u,__shfl_xor_sync(0xffffffffu,u,1));
    float f=denom>0 ? expf(ma-u) : 0.f;
    #pragma unroll
    for (int k=0;k<8;++k) {
        // A masked global score is already -1e30. Its exponential vanishes
        // unless every entry is masked, in which case return a zero row.
        if constexpr (!LOCAL) {
            a[k].x=(u>-1.e30f)?expf(a[k].x-u):0.f;
            a[k].y=(u>-1.e30f)?expf(a[k].y-u):0.f;
        } else {
            a[k].x=(8*k+2*t<count && 8*k+2*t>=lower)?expf(a[k].x-u):0.f;
            a[k].y=(8*k+2*t+1<count && 8*k+2*t+1>=lower)?expf(a[k].y-u):0.f;
        }
        if (R) { s[k].z=a[k].x; s[k].w=a[k].y; }
        else { s[k].x=a[k].x; s[k].y=a[k].y; }
    }
    ma=u;
    denom=__fmaf_rn(denom,f,n2_denom(a[0],a[1],a[2],a[3])+n2_denom(a[4],a[5],a[6],a[7]));
    return f;
}

template<bool LOCAL>
__device__ __forceinline__ void n2_send_kv(uint4 (*shared)[16],const uint2* cache,const uint2* staged,
                                         int kh,int start,int stop,int base,int cap) {
    #pragma unroll
    for(int i=threadIdx.x;i<1024;i+=(LOCAL?96:192)) {
        const int row=i>>4, col=i&15;
        const int pos=LOCAL ? min(stop-1,start+row) : (start+row<stop ? start+row : start);
        const uint2* in=n2_kv_at(cache,staged,pos,base,LOCAL?1024:0,cap,kh,32)+2*col;
        const uint32_t sk=smem_u32(&shared[row][col^(row&7)]);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(sk),"l"(in):"memory");
    }
    asm volatile("cp.async.commit_group;":::"memory");
}

template<bool LOCAL>
__device__ __forceinline__ void n2_flash_prefill(
    const float* __restrict__ queries,
    const uint2* __restrict__ kc,const uint16_t* __restrict__ vc,
    const uint2* __restrict__ ks,const uint16_t* __restrict__ vs,
    const float* __restrict__ rel,const float* __restrict__ proj,
    float* __restrict__ out,float* __restrict__ m,float* __restrict__ l,
    int base,int total,int cap) {
    const int tid=threadIdx.x, w=(tid>>5)%3, lane=tid&31, g=lane>>2, t=lane&3;
    const int kh=blockIdx.z, sp=blockIdx.y;
    // Three warps per group of 16 queries. Two groups share each global
    // K/V tile. The two 64-aligned partitions have the same midpoint
    // for both groups because a 32-row tile never crosses a 128 boundary.
    constexpr int rows=LOCAL?16:32;
    const int tile=(base&~(rows-1))+blockIdx.x*rows, end=min(base+total,tile+rows);
    const int p0=tile+16*(tid/96);
    const int begin=LOCAL ? max(0,p0-1023) : 0;
    const int parts=gridDim.y;
    const int split=64*((end-begin+64*parts-1)/(64*parts));
    const int first=begin+sp*split, last=min(end,first+split);
    const int r0=p0+g-base;
    int h0=24*min(max(r0,0),total-1)+3*kh+w;
    int h1=24*min(max(r0+8,0),total-1)+3*kh+w;
    N2HalfTile q[8], dq[8];
    if (first<last) {
        #pragma unroll
        for (int j=0;j<8;++j) {
            const float2* a=reinterpret_cast<const float2*>(queries+h0*128+16*j)+t;
            const float2* b=reinterpret_cast<const float2*>(queries+h1*128+16*j)+t;
            const float2 u=__ldg(a),v=__ldg(b),x=__ldg(a+4),y=__ldg(b+4);
            n2_fragment(q[j],dq[j],make_float4(u.x,u.y,v.x,v.y),make_float4(x.x,x.y,y.x,y.y));
        }
    }
    // Swizzle each aligned 16-byte vector by the low row bits. Alternate
    // the copies so that QK overlaps V, and PV overlaps the next K.
    __shared__ uint4 ksm[64][16], vsm[64][16];
    __shared__ float4 bias[(rows+64)*5];
    if (first<last)
        n2_send_kv<LOCAL>(ksm,kc,ks,kh,first,last,base,cap);
    float4 acc[16]={};
    float m0=-1.e30f, m1=-1.e30f, l0=0, l1=0;
    #pragma unroll 1
    for (int start=first;start<last;start+=64) {
        const int stop=min(last,start+64);
        asm volatile("cp.async.wait_group 0;":::"memory");
        __syncthreads();
        const int origin=tile-start-63;
        n2_stage_rel<rows+64,LOCAL?96:192,!LOCAL>(bias,proj,origin);
        n2_send_kv<LOCAL>(vsm,reinterpret_cast<const uint2*>(vc),reinterpret_cast<const uint2*>(vs),kh,start,stop,base,cap);
        float4 scores[8];
        #pragma unroll
        for (int b=0;b<8;++b) {
            float4 hi={}, lo={};
            #pragma unroll
            for (int j=0;j<8;++j) {
                uint2 x;
                x.x=reinterpret_cast<uint32_t*>(&ksm[8*b+g][(2*j)^g])[t];
                x.y=reinterpret_cast<uint32_t*>(&ksm[8*b+g][(2*j+1)^g])[t];
                n2_hmma(hi,q[j].a,q[j].b,q[j].c,q[j].d,x);
                n2_hmma(lo,dq[j].a,dq[j].b,dq[j].c,dq[j].d,x);
            }
            n2_plus(hi,lo,1.f/2048);
            scores[b]=hi;
        }
        asm volatile("cp.async.wait_group 0;":::"memory");
        __syncthreads();
        if (start+64<last)
            n2_send_kv<LOCAL>(ksm,kc,ks,kh,start+64,last,base,cap);
        const float f0=n2_prob<0,LOCAL>(scores,rel,h0,p0+g,start,stop,t,origin,bias,m0,l0);
        const float f1=n2_prob<1,LOCAL>(scores,rel,h1,p0+g+8,start,stop,t,origin,bias,m1,l1);
        N2HalfTile ph[4],pl[4];
        #pragma unroll
        for (int j=0;j<4;++j)
            n2_fragment(ph[j],pl[j],scores[2*j],scores[2*j+1]);
        #pragma unroll
        for (int b=0;b<16;++b) {
            float4 hi={},lo={};
            #pragma unroll
            for (int j=0;j<4;++j) {
                uint2 v;
                const uint32_t addr=smem_u32(&vsm[16*j+(lane&15)][b^(lane&7)]);
                asm volatile("ldmatrix.sync.aligned.x2.trans.m8n8.shared.b16 {%0,%1}, [%2];"
                             : "=r"(v.x),"=r"(v.y):"r"(addr));
                n2_hmma(hi,ph[j].a,ph[j].b,ph[j].c,ph[j].d,v);
                n2_hmma(lo,pl[j].a,pl[j].b,pl[j].c,pl[j].d,v);
            }
            n2_plus(hi,lo,1.f/2048);
            float4& a=acc[b];
            a.x=__fmaf_rn(a.x,f0,hi.x); a.y=__fmaf_rn(a.y,f0,hi.y);
            a.z=__fmaf_rn(a.z,f1,hi.z); a.w=__fmaf_rn(a.w,f1,hi.w);
        }
    }
    #pragma unroll
    for (int z=0;z<2;++z) {
        const int h=z?h1:h0;
        if ((unsigned)(r0+z*8)>=(unsigned)total) continue;
        // The prefill reduction consumes both splits without any padding.
        const int idx=h*2+sp;
        if (!t) { m[idx]=z?m1:m0; l[idx]=z?l1:l0; }
        #pragma unroll
        for (int b=0;b<16;++b) {
            float4 a=acc[b];
            reinterpret_cast<float2*>(out)[idx*64+b*4+t]=z?make_float2(a.z,a.w):make_float2(a.x,a.y);
        }
    }
}

#define N2_FLASH(LOCAL,NAME,THREADS) \
extern "C" __global__ void __launch_bounds__(THREADS,2) n2_flash_##NAME( \
    const float* q, const uint2* kc, const uint16_t* vc, const uint2* ks,const uint16_t* vs, \
    const float* rel, const float* proj,float* out,float* m,float* l,int base,int n,int cap) { \
    n2_flash_prefill<LOCAL>(q,kc,vc,ks,vs,rel,proj,out,m,l,base,n,cap); \
}
N2_FLASH(false,full,192)
N2_FLASH(true,local,96)
#undef N2_FLASH
