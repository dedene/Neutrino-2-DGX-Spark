// Isolate instruction throughput on the actual device. All arithmetic
// tests have one nonzero lane-checked answer per thread and per chain.
// These are calibration ceilings, not language-model throughputs.
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <vector>

static void check(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

constexpr int threads = 128;
constexpr int chains = 8;
constexpr int repeats = 9;
constexpr int inner = 8;

enum Type { FP32, I8, F16, TF32 };

template<Type type>
__global__ void bench(uint32_t a, uint32_t b, int steps, float* dst) {
    // FP32 inputs vary by lane. Otherwise ptxas can keep every operand
    // in the uniform register file, which measures a different pipeline.
    if constexpr (type == FP32) {
        a ^= (threadIdx.x & 1u) << 31;
        b ^= (threadIdx.x & 2u) << 30;
    }
    float x[chains][4] = {};
    int s[chains][4] = {};
    #pragma unroll 1
    for (int step=0; step<steps; step+=inner) {
        #pragma unroll
        for (int it=0; it<inner; ++it) {
            #pragma unroll
            for (int i=0; i<chains; ++i) {
                if constexpr (type == FP32) {
                    #pragma unroll
                    for (int j=0; j<4; ++j)
                        asm volatile("fma.rn.f32 %0,%1,%2,%0;" : "+f"(x[i][j]) : "f"(__uint_as_float(a)), "f"(__uint_as_float(b)));
                } else if constexpr (type == I8) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
                        "{%0,%1,%2,%3},{%4,%4,%4,%4},{%5,%5},{%0,%1,%2,%3};"
                        : "+r"(s[i][0]),"+r"(s[i][1]),"+r"(s[i][2]),"+r"(s[i][3]) : "r"(a),"r"(b));
                } else if constexpr (type == F16) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0,%1,%2,%3},{%4,%4,%4,%4},{%5,%5},{%0,%1,%2,%3};"
                        : "+f"(x[i][0]),"+f"(x[i][1]),"+f"(x[i][2]),"+f"(x[i][3]) : "r"(a),"r"(b));
                } else {
                    asm volatile(
                        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
                        "{%0,%1,%2,%3},{%4,%4,%4,%4},{%5,%5},{%0,%1,%2,%3};"
                        : "+f"(x[i][0]),"+f"(x[i][1]),"+f"(x[i][2]),"+f"(x[i][3]) : "r"(a),"r"(b));
                }
            }
        }
    }
    float total=0;
    for (int i=0; i<chains; ++i) for (int j=0; j<4; ++j)
        total += type==I8 ? (float)s[i][j] : x[i][j];
    dst[blockIdx.x*blockDim.x+threadIdx.x]=total;
}

__global__ void stream_copy(const uint4* src, uint4* dst, size_t count) {
    size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x;
    for (;i<count;i+=(size_t)blockDim.x*gridDim.x)
        dst[i]=src[i];
}

// Count bytes requested by loads, not actual DRAM transactions.
// .cg bypasses L1. The two working sets distinguish reuse in L2 from a
// full scan of an array much larger than L2. Both read identical patterns.
__host__ __device__ static uint4 sample_words(unsigned i) {
    return make_uint4(i*0x85ebca6bu+41u, (i^(i>>9))*0x5bd1e995u,
                      i*0x9e3779b9u+31u, (i+i/7u)*0xc2b2ae35u);
}

__global__ void fill_read(uint4* src, unsigned count) {
    for (unsigned i=blockDim.x*blockIdx.x+threadIdx.x; i<count; i+=gridDim.x*blockDim.x)
        src[i]=sample_words(i);
}

__global__ void read_vectors(const uint4* src, unsigned* checks, int groups, int rounds) {
    const unsigned i=blockDim.x*blockIdx.x+threadIdx.x;
    const unsigned stride=gridDim.x*blockDim.x;
    unsigned sum[8]={};
    for (int r=0; r<rounds; ++r) {
        for (int b=0;b<groups;++b) {
            uint4 v[8];
            #pragma unroll
            for (int k=0;k<8;++k) {
                auto p=src+i+stride*(8*b+k);
                auto& w=v[k];
                asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3},[%4];"
                             : "=r"(w.x),"=r"(w.y),"=r"(w.z),"=r"(w.w) : "l"(p) : "memory");
            }
            #pragma unroll
            for (int k=0;k<8;++k) sum[k]+=(v[k].x^v[k].y)+(v[k].z^v[k].w);
        }
    }
    unsigned total=0;
    for (int k=0;k<8;++k) total+=sum[k];
    checks[i]=total;
}

template<class Launch>
static void measure(const char* label, double operations, int launches, Launch fn) {
    cudaEvent_t a,b;
    check(cudaEventCreate(&a));
    check(cudaEventCreate(&b));
    std::vector<double> rates;
    for (int trial=-2; trial<repeats; ++trial) {
        check(cudaEventRecord(a));
        for (int i=0; i<launches; ++i) fn();
        check(cudaGetLastError());
        check(cudaEventRecord(b));
        check(cudaEventSynchronize(b));
        float ms;
        check(cudaEventElapsedTime(&ms,a,b));
        if (trial>=0) rates.push_back(operations*launches*1000./ms);
    }
    std::sort(rates.begin(),rates.end());
    printf("[limits] %s min=%.2f median=%.2f max=%.2f\n",label,rates.front(),rates[repeats/2],rates.back());
    check(cudaEventDestroy(a)); check(cudaEventDestroy(b));
}

static void read_rate(const char* label,uint4* src,uint4* dst,size_t capacity,
                      int blocks,int groups,int rounds) {
    const unsigned stride=blocks*threads;
    const size_t count=size_t(stride)*groups*8;
    if (count*sizeof(uint4)>capacity) throw std::runtime_error("read calibration exceeds buffer");
    auto* out=reinterpret_cast<unsigned*>(dst);
    fill_read<<<blocks,threads>>>(src,count);
    check(cudaGetLastError());
    printf("[limits] %s working_set=%zu bytes rounds=%d\n",label,count*sizeof(uint4),rounds);
    measure(label,count*sizeof(uint4)*rounds*1.e-9,6,[&]{
        read_vectors<<<blocks,threads>>>(src,out,groups,rounds);
    });
    std::vector<unsigned> host(stride);
    check(cudaMemcpy(host.data(),out,stride*sizeof(unsigned),cudaMemcpyDeviceToHost));
    for (unsigned i=0;i<stride;++i) {
        unsigned sum=0;
        for (size_t j=i;j<count;j+=stride) {
            const auto v=sample_words(j);
            sum+=(v.x^v.y)+(v.z^v.w);
        }
        if (host[i]!=sum*rounds) throw std::runtime_error("read checksum mismatch");
    }
}

template<Type type>
static void math_rate(const char* label,int blocks,int steps,float* device) {
    const int k=type==I8 ? 32 : type==F16 ? 16 : type==TF32 ? 8 : 1;
    const uint32_t one=type==I8 ? 0x01010101u : type==F16 ? 0x3c003c00u : 0x3f800000u;
    const size_t count=blocks*threads;
    const double ops=double(count)*chains*4*steps*k*2;
    measure(label,ops*1e-12,6,[&]{ bench<type><<<blocks,threads>>>(one,one,steps,device); });
    std::vector<float> out(count);
    check(cudaMemcpy(out.data(),device,count*sizeof(float),cudaMemcpyDeviceToHost));
    for (size_t i=0; i<count; ++i) {
        const int sign = type==FP32 && ((i&3)==1 || (i&3)==2) ? -1 : 1;
        if (out[i]!=float(sign*k*steps*chains*4))
            throw std::runtime_error("accumulator mismatch");
    }
}

int main() {
    try {
        cudaDeviceProp p;
        check(cudaGetDeviceProperties(&p,0));
        printf("[limits] device=%s sm=%d%d sms=%d L2=%d shared_per_sm=%zu shared_optin=%zu\n",
               p.name,p.major,p.minor,p.multiProcessorCount,p.l2CacheSize,p.sharedMemPerMultiprocessor,p.sharedMemPerBlockOptin);
        const int blocks=p.multiProcessorCount*16;
        float* tmp;
        check(cudaMalloc(&tmp,blocks*threads*sizeof(float)));
        constexpr size_t bytes=512ULL<<20;
        uint4 *src,*dst;
        check(cudaMalloc(&src,bytes)); check(cudaMalloc(&dst,bytes));
        check(cudaMemset(src,0x33,bytes)); check(cudaMemset(dst,0,bytes));
        measure("copy-GB/s",2.*bytes/1e9,4,[&]{ stream_copy<<<blocks,threads>>>(src,dst,bytes/16); });
        uint4 check_end;
        check(cudaMemcpy(&check_end,dst+bytes/16-1,sizeof(uint4),cudaMemcpyDeviceToHost));
        if (check_end.w!=0x33333333u) throw std::runtime_error("copy mismatch");
        // 12 MiB and 384 MiB respectively on a GB10.
        read_rate("resident-GB/s",src,dst,bytes,blocks,1,33);
        read_rate("stream-GB/s",src,dst,bytes,blocks,32,1);
        check(cudaFree(src)); check(cudaFree(dst));
        math_rate<FP32>("FP32-TFLOP/s",blocks,16384,tmp);
        math_rate<F16>("FP16-FP32-TFLOP/s",blocks,4096,tmp);
        math_rate<TF32>("TF32-FP32-TFLOP/s",blocks,4096,tmp);
        math_rate<I8>("INT8-INT32-TOP/s",blocks,4096,tmp);
        check(cudaFree(tmp));
        puts("[limits] verified");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[limits] " << e.what() << "\n";
        return 1;
    }
}
