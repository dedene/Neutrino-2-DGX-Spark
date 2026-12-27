// Isolate grouped-query attention. No model or prompts needed. Compare
// all active FP32 partials, denominators and maxima on identical FP16 K/V.
// Supply groups 2, 4, 8 or 16 after the base position, window and row count.
// Group 16 needs the flipped grid. Positive groups use that grid.
// Exercise the same sliding strips as
// the server against an unflipped, unsliced reference.
#include "n2_engine.h"
#include <bit>
#include <cmath>
#include <iostream>

using Row = std::vector<float>;

struct Split {
    Row out, max, sum;
    explicit Split(int n): out(n*24*16*128), max(n*24*16), sum(n*24*16) {}
    static bool equal(float x, float y) {
        return std::isfinite(x) && std::bit_cast<uint32_t>(x) == std::bit_cast<uint32_t>(y);
    }
    size_t errors(const Split& ref) const {
        size_t bad = 0;
        for (size_t i=0; i<sum.size(); ++i) {
            bad += !equal(sum[i],ref.sum[i]);
            if (ref.sum[i] == 0.f) continue;
            bad += !equal(max[i],ref.max[i]);
            for (int j=0; j<128; ++j) bad += !equal(out[i*128+j],ref.out[i*128+j]);
        }
        return bad;
    }
};

int main(int argc, char** argv) {
    try {
        if (argc < 5) throw std::invalid_argument("base window rows kernel...");
        int base=std::stoi(argv[1]), win=std::stoi(argv[2]), n=std::stoi(argv[3]);
        if (base<0 || base>131072 || (win!=0 && win!=1024) || n<1 || n>2048)
            throw std::invalid_argument("invalid test dimensions");
        int cap=win ? win : base+n;
        Neutrino2Engine engine;
        auto& gpu=engine.gpu;
        auto& cu=gpu.cu;
        gpu.init();
        gpu.load_module(g_n2_cubin,g_n2_cubin_len,nullptr,0);
        std::mt19937 rng(1735);
        auto floats = [&](int count) {
            auto ptr=gpu.alloc(count*4, "fp32");
            Row x(count);
            for (auto& f:x) f=(int(rng()%2049)-1024)*.0009765625f;
            cu.check(cu.cuMemcpyHtoD_v2(ptr,x.data(),x.size()*4),"input");
            return ptr;
        };
        auto halves = [&](int count) {
            std::vector<uint16_t> data(1024*count);
            for (auto& i:data) i=(rng()&0x8000)|(0x2c00+(rng()&0xfff));
            auto ptr=gpu.alloc(data.size()*2,"fp16");
            cu.check(cu.cuMemcpyHtoD_v2(ptr,data.data(),data.size()*2),"history");
            return ptr;
        };
        auto q=floats(n*3072), rel=floats(n*384), proj=floats(1024*16);
        auto kc=halves(cap), vc=halves(cap), ks=halves(n), vs=halves(n);
        auto out=gpu.alloc(n*24*16*128*4,"out");
        auto m=gpu.alloc(n*24*16*4,"max"), l=gpu.alloc(n*24*16*4,"sum");
        CUdeviceptr db=0;
        int flip=1;
        CUevent a{},b{};
        cu.check(cu.cuEventCreate(&a,CU_EVENT_DEFAULT),"event A");
        cu.check(cu.cuEventCreate(&b,CU_EVENT_DEFAULT),"event B");
        const int reps=7;
        Split ref(n), current(n);
        bool match=true;
        for (int t=3;t<argc;++t) {
            int id=t==3 ? 4 : std::stoi(argv[t]);
            flip=(t!=3 && id>0);
            id=std::abs(id);
            if (!id) throw std::invalid_argument("invalid kernel");
            if (id==16 && !flip) throw std::invalid_argument("group 16 needs the flipped grid");
            const auto fn=id==16 ? (win ? engine.window16_fn() : engine.full16_fn()) : engine.group_fn(id,win!=0);
            const int strip = t!=3 && win ? (id==16 ? engine.window16_step : 64) : n;
            auto run = [&]{
                if (id==16 && !win) {
                    void* args[]={&q,&kc,&vc,&ks,&vs,&rel,&proj,&out,&m,&l,&base,&cap,&n};
                    cu.check(cu.cuLaunchKernel(fn,((base&15)+n+15)/16,16,8,256,1,1,
                                               engine.full16_bytes,gpu.stream,args,nullptr),"gqa16");
                    return;
                }
                for (int off=0; off<n; off+=strip) {
                    int end=std::min(n,off+strip);
                    int blocks=(end-off+id-1)/id;
                    auto query=q+size_t(off)*3072*4;
                    auto bias=rel+size_t(off)*384*4;
                    const size_t bytes=size_t(off)*24*16*4;
                    auto o=out+bytes*128, hi=m+bytes, den=l+bytes;
                    if (id==16) {
                        void* args[]={&query,&kc,&vc,&ks,&vs,&bias,&proj,&o,&hi,&den,
                                      &base,&cap,&end,&off};
                        cu.check(cu.cuLaunchKernel(fn,blocks,16,8,512,1,1,engine.window16_bytes,
                                                   gpu.stream,args,nullptr),"window16");
                        continue;
                    }
                    void* args[]={&query,&kc,&vc,&ks,&vs,&bias,&proj,&o,&hi,&den,
                                  &base,&win,&cap,&end,&db,&flip,&off};
                    cu.check(cu.cuLaunchKernel(fn,flip?blocks:8,16,flip?8:blocks,128,1,1,0,
                                                gpu.stream,args,nullptr),"gqa");
                }
            };
            cu.check(cu.cuMemsetD32Async(out,0xffffffffu,current.out.size(),gpu.stream),"clear output");
            cu.check(cu.cuMemsetD32Async(m,0xffffffffu,current.max.size(),gpu.stream),"clear maxima");
            cu.check(cu.cuMemsetD32Async(l,0xffffffffu,current.sum.size(),gpu.stream),"clear sums");
            run();
            cu.check(cu.cuEventRecord(a,gpu.stream),"begin");
            for (int i=0;i<reps;++i) run();
            cu.check(cu.cuEventRecord(b,gpu.stream),"end");
            cu.check(cu.cuEventSynchronize(b),"wait");
            float elapsed=0;
            cu.check(cu.cuEventElapsedTime(&elapsed,a,b),"time");
            auto copy = [&](Row& values,CUdeviceptr ptr){
                cu.check(cu.cuMemcpyDtoH_v2(values.data(),ptr,values.size()*4),"result");
            };
            auto& dst=t==3 ? ref : current;
            copy(dst.out,out); copy(dst.max,m); copy(dst.sum,l);
            const size_t bad=dst.errors(ref);
            printf("[gqa] base=%d window=%d n=%d kernel=%d us=%.3f mismatches=%zu\n",
                   base, win, n, flip?id:-id, elapsed*1000/(n*reps), bad);
            fflush(stdout);
            match &= bad==0;
        }
        cu.cuEventDestroy_v2(a);
        cu.cuEventDestroy_v2(b);
        return match ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "[gqa] " << e.what() << "\n";
        return 2;
    }
}
