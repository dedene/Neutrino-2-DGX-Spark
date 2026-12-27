// Compare the optional tensor attention kernel with a trusted earlier
// build on the same GB10. No checkpoint, prompts or service required.
#include <fstream>
#include <iterator>
#include "n2_engine.h"
#include <bit>
#include <cmath>
#include <iostream>

using Row = std::vector<float>;

struct Split {
    Row out, max, sum;
    explicit Split(int n): out(n*24*2*128), max(n*24*2), sum(n*24*2) {}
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
        if (argc != 5) throw std::invalid_argument("base window rows reference.cubin");
        int base=std::stoi(argv[1]), win=std::stoi(argv[2]), n=std::stoi(argv[3]);
        if (base<0 || base>131072 || (win!=0 && win!=1024) || n<1 || n>4096 || base+n>131072)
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
        auto out=gpu.alloc(n*24*2*128*4,"out");
        auto m=gpu.alloc(n*24*2*4,"max"), l=gpu.alloc(n*24*2*4,"sum");
        // Load both modules in the same context. Copy all active split
        // outputs back before the next launch so no buffer can hide a hole.
        std::ifstream input(argv[4],std::ios::binary);
        std::vector<char> image(std::istreambuf_iterator<char>{input}, {});
        if (image.size()<64 || std::string(image.data(),4)!="\x7f" "ELF")
            throw std::runtime_error("expected a compiled reference module");
        CUmodule old{};
        cu.check(cu.cuModuleLoadData(&old,image.data()),"load reference");
        const char* kernel=win ? "n2_flash_local" : "n2_flash_full";
        CUfunction control{};
        cu.check(cu.cuModuleGetFunction(&control,old,kernel),"reference kernel");
        auto candidate=gpu.get_fn(kernel);
        Split ref(n), current(n);
        auto evaluate = [&](CUfunction fn, Split& dst) {
            const int rows=win?16:32;
            cu.check(cu.cuMemsetD32Async(out,0xffffffffu,current.out.size(),gpu.stream),"clear output");
            cu.check(cu.cuMemsetD32Async(m,0xffffffffu,current.max.size(),gpu.stream),"clear maxima");
            cu.check(cu.cuMemsetD32Async(l,0xffffffffu,current.sum.size(),gpu.stream),"clear sums");
            void* args[]={&q,&kc,&vc,&ks,&vs,&rel,&proj,&out,&m,&l,&base,&n,&cap};
            cu.check(cu.cuLaunchKernel(fn,((base&(rows-1))+n+rows-1)/rows,2,8,rows*6,1,1,0,
                                        gpu.stream,args,nullptr),"flash");

            gpu.wait(gpu.stream,"attention test");
            auto copy = [&](Row& values,CUdeviceptr ptr){
                cu.check(cu.cuMemcpyDtoH_v2(values.data(),ptr,values.size()*4),"result");
            };
            copy(dst.out,out); copy(dst.max,m); copy(dst.sum,l);
        };
        evaluate(control,ref);
        evaluate(candidate,current);
        cu.check(cu.cuModuleUnload(old),"unload reference");
        const size_t bad=current.errors(ref);
        printf("[flash] base=%d window=%d n=%d mismatches=%zu\n",base,win,n,bad);
        return bad?1:0;
    } catch (const std::exception& e) {
        std::cerr << "[flash] " << e.what() << "\n";
        return 2;
    }
}
