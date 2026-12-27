// Isolate prefill on a deterministic synthetic prompt. Staging, CUDA event
// timing and fallback kernels perturb timings. Compare with kit speed before
// drawing conclusions from these device-only measurements.
#include "n2_engine.h"
#include "kernel_timer.h"
#include <array>
#include <optional>
#include <chrono>
#include <iostream>
#include <stdexcept>

using Engine = Neutrino2Engine;
using Clock = std::chrono::steady_clock;
using Profile = Engine::StageProfile;

static void report(const Profile& stats, int n, int end, double wall) {
    double sum = 0;
    for (double ms : stats.ms) sum += ms;
    printf("[prefill] end=%d n=%d wall_us=%.2f measured_us=%.2f", end, n, wall/n, sum*1000/n);
    for (int i=0; i<Profile::N; ++i)
        if (stats.launches[i]) printf(" %s=%.2f", Profile::NAMES[i], 1000*stats.ms[i]/n);
    printf("\n");
    fflush(stdout);
}

int main(int argc, char** argv) {
    try {
        if (argc != 5) throw std::invalid_argument("weights count chunk profile(0|1|2|3)");
        const int n = std::stoi(argv[2]), chunk = std::stoi(argv[3]);
        const int mode = std::stoi(argv[4]);
        if (mode < 0 || mode > 3) throw std::invalid_argument("profile must be 0, 1, 2 or 3");
        const bool profile = mode == 1;
        if (n<64 || n>131072 || chunk<32 || chunk>4096 || chunk>n)
            throw std::invalid_argument("invalid length or chunk");
        std::mt19937 rng(4811);
        std::vector<uint32_t> ids(n);
        for (auto& i : ids) i = 100+rng()%60000;

        Engine e;
        e.prefill_chunk = chunk;
        e.init(argv[1], std::max(n,4096), KV_FP16, 0, 0, false);
        if (e.chunk_cap < chunk) throw std::runtime_error("engine chunk cap below request");
        e.warm_up();
        e.reset_cache();
        auto& cu = e.gpu.cu;
        e.forward_chunk(ids.data(),chunk,true);
        e.reset_cache();
        e.gpu.wait(e.gpu.stream, "warm-up");
        Profile total{}, step{};
        if (profile) {
            cu.check(cu.cuEventCreate(&step.ev_a, CU_EVENT_DEFAULT),"event A");
            cu.check(cu.cuEventCreate(&step.ev_b, CU_EVENT_DEFAULT),"event B");
            e.prof = &step;
        }
        std::optional<KernelTimer> kernels;
        if (mode == 2) kernels.emplace(cu, e.gpu.stream);
        CUresult (*start_trace)() = nullptr, (*end_trace)() = nullptr;
        if (mode == 3) {
            cu.load_sym(start_trace, "cuProfilerStart");
            cu.load_sym(end_trace, "cuProfilerStop");
            cu.check(start_trace(), "begin CUDA trace");
        }
        double elapsed = 0;
        for (int offset=0; offset<n; offset+=chunk) {
            int width = std::min(n-offset,chunk);
            std::fill_n(step.ms,Profile::N,0.);
            std::fill_n(step.launches,Profile::N,0);
            const auto t = Clock::now();
            e.forward_chunk(ids.data()+offset,width,offset+width==n,nullptr,n);
            if (profile || kernels || offset+width==n) e.gpu.wait(e.gpu.stream, "prefill");
            const double wall = std::chrono::duration<double,std::micro>(Clock::now()-t).count();
            if (kernels) kernels->collect();
            if (profile) report(step,width,offset+width,wall);
            for (int i=0; i<Profile::N; ++i) {
                total.ms[i] += step.ms[i];
                total.launches[i] += step.launches[i];
            }
            elapsed += wall;
        }
        if (mode == 3) cu.check(end_trace(), "end CUDA trace");
        if (profile) {
            e.prof = nullptr;
            cu.cuEventDestroy_v2(step.ev_a);
            cu.cuEventDestroy_v2(step.ev_b);
        }
        if (e.pos != n || e.kv_tokens != ids) throw std::runtime_error("prefill history mismatch");
        if (kernels) kernels->report(n,elapsed);
        else report(total,n,n,elapsed);
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "[prefill] " << ex.what() << "\n";
        return 1;
    }
}
