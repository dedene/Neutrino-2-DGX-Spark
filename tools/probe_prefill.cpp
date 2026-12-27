// Linux-only helper for compare_prefill.py. The inputs are synthetic.
// Only the two arrays go to the anonymous file inherited from the parent.
#include "prefill_sample.h"
#include "bpe_tokenizer.h"
#include <iterator>
#include <sys/stat.h>
#include <unistd.h>

int main(int argc, char** argv) {
    try {
        if (argc != 6 && argc != 7) return 1;
        const int n=std::stoi(argv[2]), chunk=std::stoi(argv[3]);
        const int mode=std::stoi(argv[4]), fd=std::stoi(argv[5]);
        struct stat st{};
        if (n<64 || n>131040 || chunk<32 || chunk>4096 || chunk>n ||
            mode<0 || mode>3 || fd<3 || fstat(fd,&st) || !S_ISREG(st.st_mode) ||
            st.st_size || st.st_nlink)
            return 2;
        std::vector<uint32_t> ids(n+32);
        if (argc == 7) {
            Neutrino2Tokenizer tok;
            tok.load(argv[6], true);
            // The caller supplies only the deterministic workload from context.py.
            std::string input(std::istreambuf_iterator<char>{std::cin}, {});
            auto encoded=tok.encode(input);
            if (encoded.size() < ids.size()) return 8;
            std::copy_n(encoded.begin(),ids.size(),ids.begin());
        } else {
            std::mt19937 rng(4811);
            for (auto& i:ids) i=100+rng()%60000;
        }

        Neutrino2Engine engine;
        engine.prefill_chunk=chunk;
        engine.init(argv[1],std::max(n+32,4096),KV_FP16,0,0,false);
        if (!engine.tc_x || engine.chunk_cap!=chunk) return 3;
        engine.tensor_min=0;
        engine.select_tensor(mode&1,mode&2);
        engine.d_test_routes=engine.gpu.alloc(size_t(chunk)*engine.NUM_PASSES*32,"route comparison");
        engine.warm_up();
        Sample result(engine,ids,n);

        FILE* file=fdopen(fd,"wb");
        if (!file) return 4;
        for (auto& route:result.routes) route &= 127;
        if (fwrite(result.routes.data(),4,result.routes.size(),file)!=result.routes.size()) return 5;
        for (const auto& row:result.logits) {
            for (float v:row) if (!std::isfinite(v)) return 6;
            if (fwrite(row.data(),4,row.size(),file)!=row.size()) return 7;
        }
        return fclose(file)!=0;
    } catch (const std::exception&) {
        return 8;
    }
}
