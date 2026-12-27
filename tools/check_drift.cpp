// Compare prefill arithmetic on the same tokens, then teacher-force the
// same continuation. Only aggregate statistics leave the program.
#include "prefill_sample.h"

static double partition(const Row& a, double maximum) {
    double z=0;
    for (double v:a) {
        if (!std::isfinite(v)) throw std::runtime_error("nonfinite score");
        z+=std::exp(v-maximum);
    }
    return maximum+std::log(z);
}

static void compare(const Sample& ref, const Sample& test,int n,int mode) {
    size_t lost=0, changed=0, reordered=0, top=0, different=0;
    double max_diff=0, sumsq=0, kl_total=0, worst=0, tv_total=0;
    if (ref.routes.size()!=test.routes.size() || ref.logits.size()!=test.logits.size())
        throw std::runtime_error("incomplete sample");
    for (size_t i=0; i<ref.routes.size(); i+=8) {
        uint32_t a[8],b[8];
        for (int j=0;j<8;++j) { a[j]=ref.routes[i+j]&127; b[j]=test.routes[i+j]&127; }
        reordered+=!std::equal(a,a+8,b);
        std::sort(a,a+8); std::sort(b,b+8);
        if (std::adjacent_find(a,a+8)!=a+8||std::adjacent_find(b,b+8)!=b+8)
            throw std::runtime_error("duplicate route");
        changed+=!std::equal(a,a+8,b);
        for (auto v:a) lost+=!std::binary_search(b,b+8,v);
    }
    for (size_t i=0;i<ref.logits.size();++i) {
        const auto& a=ref.logits[i]; const auto& b=test.logits[i];
        auto ma=std::max_element(a.begin(),a.end()), mb=std::max_element(b.begin(),b.end());
        top+=(ma-a.begin())==(mb-b.begin());
        const double az=partition(a,*ma), bz=partition(b,*mb);
        double kl=0, tv=0;
        for (size_t k=0;k<a.size();++k) {
            const double x=a[k]-az, y=b[k]-bz;
            double d=double(a[k])-b[k];
            different+=std::bit_cast<uint32_t>(a[k])!=std::bit_cast<uint32_t>(b[k]);
            max_diff=std::max(max_diff,std::abs(d)); sumsq+=d*d;
            kl+=std::exp(x)*(x-y); tv+=std::abs(std::exp(x)-std::exp(y));
        }
        worst=std::max(worst,kl); kl_total+=kl; tv_total+=tv*.5;
    }
    const size_t rows=ref.logits.size(), count=rows*ref.logits.front().size();
    printf("[drift] n=%d mode=%d sets=%zu/%zu ordered=%zu lost=%zu/%zu different=%zu/%zu "
           "max=%.7g rms=%.7g KL=%.7g maxKL=%.7g TV=%.7g top1=%zu/%zu\n", n, mode,
           changed,ref.routes.size()/8,reordered,lost,ref.routes.size(),different,count,
           max_diff,std::sqrt(sumsq/count),kl_total/rows,worst,tv_total/rows,top,rows);
    fflush(stdout);
}

int main(int argc,char** argv) {
    try {
        if (argc<5) throw std::invalid_argument("weights count chunk mode ...");
        const int n=std::stoi(argv[2]), chunk=std::stoi(argv[3]);
        if (n<64||n>131040||chunk<32||chunk>4096||chunk>n)
            throw std::invalid_argument("bad size");
        std::mt19937 rng(4811);
        std::vector<uint32_t> ids(n+32);
        for (auto& i:ids) i=100+rng()%60000;
        Neutrino2Engine e;
        e.prefill_chunk=chunk;
        e.init(argv[1],std::max(n+32,4096),KV_FP16,0,0,false);
        if (!e.tc_x) throw std::invalid_argument("set N2_PREFILL=tensor");
        e.tensor_min=0;
        e.select_tensor(false,false);
        e.d_test_routes=e.gpu.alloc(size_t(e.chunk_cap)*e.NUM_PASSES*32,"route comparison");
        e.warm_up();
        Sample ref(e,ids,n);
        for (int j=4;j<argc;++j) {
            int mode=std::stoi(argv[j]);
            if (mode==99) e.reverse_control();
            else if (mode>=0 && mode<=3) e.select_tensor(mode&1,mode&2);
            else throw std::invalid_argument("modes: 0 reference, 1 NF4, 2 attention, 3 both, 99 reverse");
            Sample test(e,ids,n);
            compare(ref,test,n,mode);
        }
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "[drift] " << ex.what() << "\n";
        return 1;
    }
}
