// Full attention only. Align groups of 16 queries to absolute positions
// so all 48 query heads share each slice of 64 keys and values.
// Each block overlaps the next FP16 read with FP32 arithmetic.
// Layout of arena in bytes must match Neutrino2Engine::full16_bytes.
__device__ __forceinline__ void full16_fetch(uint4* stage,
    const uint2* storage,const uint2* rows,int kh,int index,int base,int stop,int cap) {
    #pragma unroll
    for(int j=threadIdx.x; j<1024; j+=256) {
        const int row=min(stop-1,index+(j>>4));
        auto in=n2_kv_at(storage,rows,row,base,0,cap,kh,32)+2*(j&15);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(smem_u32(stage+j)),"l"(in):"memory");
    }
    asm volatile("cp.async.commit_group;":::"memory");
}

__device__ __forceinline__ void full16_unpack(const uint4* src,float4* kv) {
    asm volatile("cp.async.wait_group 0;":::"memory");
    __syncthreads();
    #pragma unroll
    for (int i=threadIdx.x; i<2048;i+=256) {
        kv[(i>>5)*33+(i&31)]=n2_unpack_half4(reinterpret_cast<const uint2*>(src)[i]);
    }
    __syncthreads();
}

template<int A>
__device__ __forceinline__ void n2_dot_64(
    const float4* __restrict__ q,const float4* __restrict__ kv,
    float2 (&scores)[A]) {
    // CUDA-core register tile. A heads x B keys per lane.
    constexpr int B=2, WIDTH=64/B;
    const int h0=threadIdx.x/WIDTH, key=threadIdx.x%WIDTH;
    float even[A][B],odd[A][B],prev[A][B];
    #pragma unroll 4
    for (int j=0;j<4;++j) {
        int base=(j>>1)+(j&1)*2;
        float prior[A][B];
        #pragma unroll
        for (int pp=0;pp<2;++pp) {
            float tmp[A][B];
            #pragma unroll
            for(int step=0;step<2;++step) {
                int d=base+pp*4+step*8;
                float4 qa[A],qb[A],ka[B],kb[B];
                #pragma unroll
                for (int h=0;h<A;++h) {
                    const float4* x=q+(h0*A+h)*33+d;
                    qa[h]=*x; qb[h]=x[16];
                }
                #pragma unroll
                for (int k=0;k<B;++k) {
                    const float4* x=kv+(key+WIDTH*k)*33+d;
                    ka[k]=*x; kb[k]=x[16];
                }
                #pragma unroll
                for(int h=0;h<A;++h) {
                    #pragma unroll
                    for(int k=0;k<B;++k) {
                        float a=__fadd_rn(n2_part4(ka[k],qa[h]),n2_part4(kb[k],qb[h]));
                        tmp[h][k]=step ? __fadd_rn(tmp[h][k],a) : a;
                    }
                }
            }
            #pragma unroll
            for (int h=0;h<A;++h) {
                #pragma unroll
                for(int k=0;k<B;++k)
                    prior[h][k]=pp?__fadd_rn(prior[h][k],tmp[h][k]):tmp[h][k];
            }
        }
        #pragma unroll
        for(int h=0;h<A;++h) {
            #pragma unroll
            for(int k=0;k<B;++k) {
                const float f=prior[h][k];
                if (!(j&1)) prev[h][k]=f;
                else if (j==1) even[h][k]=__fadd_rn(prev[h][k],f);
                else odd[h][k]=__fadd_rn(prev[h][k],f);
            }
        }
    }
    #pragma unroll
    for(int h=0;h<A;++h) scores[h]=make_float2(__fadd_rn(even[h][0],odd[h][0])*0.08838834764831845f,
                                                    __fadd_rn(even[h][1],odd[h][1])*0.08838834764831845f);
}

extern "C" __global__ void __launch_bounds__(256,1) n2_precise_full16(
    const float4* queries,const uint2* kc,const uint16_t* vc,const uint2* ks,const uint16_t* vs,
    const float* rel,const float* proj,float* out,float* m,float* l,int base,int cap,int count) {
    constexpr int H=48, ROWS=6;
    const int tid=threadIdx.x,kh=blockIdx.z,lane=tid&31,w=tid>>5,sp=blockIdx.y;
    const int p0=(base&~15)+blockIdx.x*16, end=min(base+count,p0+16);
    const int size=max(64,(p0>>4)+1), first=sp*size, stop=min(end,first+size);
    extern __shared__ float4 arena[];
    float4* q=arena;
    float4* kv=q+H*33;
    float* prob=reinterpret_cast<float*>(kv+64*33);
    uint4* ring=reinterpret_cast<uint4*>(prob+H*64);
    if(first<stop) full16_fetch(ring,kc,ks,kh,first,base,stop,cap);
    #pragma unroll
    for (int i=0;i<ROWS;++i) {
        int h=w*ROWS+i;
        int r=p0+(h/3)-base;
        q[h*33+lane]=((unsigned)r<(unsigned)count) ? queries[(r*24+kh*3+h%3)*32+lane] : make_float4(0,0,0,0);
    }
    float4 acc[ROWS]={};
    float hi[ROWS],denom[ROWS]={};
    #pragma unroll
    for(int i=0;i<ROWS;++i) hi[i]=-1.e30f;
    #pragma unroll 1
    for(int t=first; t<stop; t+=64) {
        full16_unpack(ring,kv);
        full16_fetch(ring,reinterpret_cast<const uint2*>(vc),reinterpret_cast<const uint2*>(vs),kh,t,base,stop,cap);
        float2 scores[ROWS];
        n2_dot_64(q,kv,scores);
        // The entire block sees these 64 keys, all beyond the 1,024
        // learned distances. Compile out mask and bias for this case.
        if (t+1087<=p0 && t+64<=stop) {
            #pragma unroll
            for(int i=0;i<ROWS;++i) {
                float a=gqa_softmax<false,true>(prob+(w*ROWS+i)*64,lane,64,hi[i],denom[i],rel,proj,0,1087,0,scores[i]);
                acc[i].x*=a; acc[i].y*=a; acc[i].z*=a; acc[i].w*=a;
            }
        } else {
            #pragma unroll
            for(int i=0;i<ROWS;++i) {
                const int h=w*ROWS+i, pos=p0+h/3;
                const int r=pos-base;
                const int valid=((unsigned)r<(unsigned)count) ? max(0,min(64,min(stop,pos+1)-t)):0;
                const int global=max(0,r)*24+kh*3+h%3;
                float a=gqa_softmax<false,true>(prob+h*64,lane,valid,hi[i],denom[i],rel,proj,global,pos-t,0,scores[i]);
                acc[i].x*=a; acc[i].y*=a; acc[i].z*=a; acc[i].w*=a;
            }
        }
        // Unlike K, V is read across contiguous lanes. Remove the row padding.
        asm volatile("cp.async.wait_group 0;":::"memory");
        __syncthreads();
        #pragma unroll
        for(int j=threadIdx.x;j<2048;j+=256) kv[j]=n2_unpack_half4(reinterpret_cast<const uint2*>(ring)[j]);
        __syncthreads();
        if(t+64<stop) full16_fetch(ring,kc,ks,kh,t+64,base,stop,cap);
        #pragma unroll 8
        for(int z=0;z<16;++z) {
            float4 val[4];
            #pragma unroll
            for(int v=0;v<4;++v) val[v]=kv[(z*4+v)*32+lane];
            #pragma unroll
            for(int i=0;i<ROWS;++i) {
                const float4 p=reinterpret_cast<float4*>(prob)[(w*ROWS+i)*16+z];
                #pragma unroll
                for(int v=0;v<4;++v) {
                    float f=v==0?p.x:v==1?p.y:v==2?p.z:p.w;
                    acc[i].x=__fmaf_rn(f,val[v].x,acc[i].x);
                    acc[i].y=__fmaf_rn(f,val[v].y,acc[i].y);
                    acc[i].z=__fmaf_rn(f,val[v].z,acc[i].z);
                    acc[i].w=__fmaf_rn(f,val[v].w,acc[i].w);
                }
            }
        }
    }
    #pragma unroll
    for(int i=0;i<ROWS;++i) {
        const int h=w*ROWS+i;
        int r=p0+h/3-base;
        if((unsigned)r>=(unsigned)count) continue;
        int ix=(r*24+kh*3+h%3)*16+sp;
        if (!lane) {m[ix]=hi[i]; l[ix]=denom[i];}
        reinterpret_cast<float4*>(out)[ix*32+lane]=acc[i];
    }
}

// Sixteen sliding queries share a tile of up to 79 keys. Each warp
// handles the three heads of one query and consumes only its own slice
// of 64 values. The shared memory size must match window16_bytes.
extern "C" __global__ void __launch_bounds__(512,1) n2_precise_window16(
    const float4* queries,const uint2* kc,const uint16_t* vc,const uint2* ks,const uint16_t* vs,
    const float* rel,const float* proj,float* out,float* m,float* l,int base,int cap,int count,int off) {
    constexpr int G=16, A=3, H=G*A, NT=32*G, R=80;
    const int tid=threadIdx.x,kh=blockIdx.z,lane=tid&31,w=tid>>5,sp=blockIdx.y;
    const int b=blockIdx.x*G, p0=base+off+b, n=min(G,count-off-b), end=p0+n;
    const int begin=max(0,p0-1023),start=begin+sp*64,origin=p0-start-63;
    const int keys=min(end-start,64+max(0,end-1024)-begin);
    if(start>=end) {
        if(tid<n*3){
            int h=((b+tid/3)*24+kh*3+tid%3)*16+sp;
            m[h]=-1.e30f; l[h]=0.f;
        }
        return;
    }
    extern __shared__ float4 arena[];
    float4* q=arena;
    float4* kv=q+H*33;
    float4* bias=kv+R*33;
    uint4* ring=reinterpret_cast<uint4*>(bias+80*5);
    float* prob=reinterpret_cast<float*>(q);
    {
        #pragma unroll
        for (int j=tid;j<R*16;j+=NT) {
            const auto* src=n2_kv_at(kc,ks,start+min(keys-1,j>>4),base,1024,cap,kh,32)+2*(j&15);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(smem_u32(ring+j)),"l"(src):"memory");
        }
        asm volatile("cp.async.commit_group;":::"memory");
    }
    #pragma unroll
    for(int h=w;h<H;h+=NT/32) {
        int idx=(b+h/3)*24+kh*3+h%3;
        q[h*33+lane]=h<n*3 ? queries[idx*32+lane] : make_float4(0,0,0,0);
    }
    asm volatile("cp.async.wait_group 0;":::"memory");
    __syncthreads();
    #pragma unroll
    for(int j=tid;j<R*32;j+=NT) {
        const auto* src=reinterpret_cast<const uint2*>(ring)+j;
        kv[(j>>5)*33+lane]=n2_unpack_half4(*src);
    }
    __syncthreads();
    n2_stage_rel<80,NT>(bias,proj,origin);
    #pragma unroll
    for (int j=tid;j<R*16;j+=NT) {
        const auto* src=n2_kv_at(vc,vs,start+min(keys-1,j>>4),base,1024,cap,kh,128)+8*(j&15);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(smem_u32(ring+j)),"l"(src):"memory");
    }
    asm volatile("cp.async.commit_group;":::"memory");
    const int shift=max(0,p0+w-1023)-begin;
    float2 scores[A];
    n2_dot_64(q,kv+shift*33,scores);
    asm volatile("cp.async.wait_group 0;":::"memory");
    __syncthreads();
    #pragma unroll
    for(int j=0;j<A;++j) {
        const int h=w*A+j, idx=(b+h/3)*24+kh*3+h%3;
        if(h>=n*3)continue;
        float hi=-1.e30f,denom=0.f;
        int dist=p0+w-start-shift;
        gqa_softmax<true,true>(prob+h*64,lane,max(0,min(64,dist+1)),hi,denom,rel,
                               reinterpret_cast<const float*>(bias),idx,dist,origin,scores[j]);
        if(!lane){m[16*idx+sp]=hi; l[16*idx+sp]=denom;}
    }
    __syncwarp();
    if (w>=n) return;
    float4 acc[A]={};
    #pragma unroll 2
    for(int z=0;z<16;++z) {
        float4 val[4];
        #pragma unroll
        for(int v=0;v<4;++v) {
            int k=(4*z+shift+v)*32+lane;
            val[v]=n2_unpack_half4(reinterpret_cast<const uint2*>(ring)[k]);
        }
        #pragma unroll
        for(int j=0;j<A;++j) {
            float4 p=reinterpret_cast<float4*>(prob)[(w*A+j)*16+z];
            #pragma unroll
            for(int v=0;v<4;++v) {
                const float f=v==0?p.x:v==1?p.y:v==2?p.z:p.w;
                float4 a=val[v];
                acc[j].x=__fmaf_rn(f,a.x,acc[j].x);
                acc[j].y=__fmaf_rn(f,a.y,acc[j].y);
                acc[j].z=__fmaf_rn(f,a.z,acc[j].z);
                acc[j].w=__fmaf_rn(f,a.w,acc[j].w);
            }
        }
    }
    #pragma unroll
    for (int j=0;j<A;++j) {
        int h=w*A+j;
        if(h>=n*3)continue;
        int idx=((b+h/3)*24+kh*3+h%3)*16+sp;
        reinterpret_cast<float4*>(out)[idx*32+lane]=acc[j];
    }
}
