// Compare speculative-width steps to direct one-token decoding with identical
// synthetic, teacher-forced tokens. Emit only times and aggregate differences.
// Unlike speed.py, this includes no network or draft cost or rejection model.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
#include "n2_engine.h"

using Engine = Neutrino2Engine;
using Tick = std::chrono::steady_clock;

struct Inputs {
    std::vector<uint32_t> prefix;
    std::vector<uint32_t> seq;
    Inputs(size_t n, size_t m) : prefix(n), seq(m) {
        std::mt19937 rng(1109);
        for (auto& i : prefix) i = 101 + rng() % 60000;
        for (auto& i : seq) i = 101 + rng() % 60000;
    }
};

static void reset(Engine& engine, const Inputs& in) {
    engine.reset_cache();
    engine.prefill(in.prefix);
}

// At most 8 rows have a real speculative head. Wider probes use the
// regular chunk path with a single final head and are reported separately.
static void step(Engine& engine, const uint32_t* tokens, int n, float* reply = nullptr) {
    if (n == 1) {
        engine.forward_1tok(*tokens, true, reply);
    } else if (n <= Engine::SMALL_T) {
        engine.spec_pick = [&](int row) -> uint32_t {
            auto id = engine.read_head(row+1 == n ? reply : nullptr);
            return row+1 == n ? id : tokens[row+1];
        };
        engine.forward_chunk(tokens, n, false);
        engine.spec_pick = nullptr;
        engine.spec_buf.row = -1;
        if (engine.spec_accepted != n) throw std::runtime_error("incomplete step");
    } else {
        engine.forward_chunk(tokens, n, true, reply);
    }
}

static void profile(Engine& e, const Inputs& in, int n, int steps) {
    reset(e, in);
    for (int i = 0; i < 2; ++i) step(e, in.seq.data()+i*n, n);
    e.gpu.wait(e.gpu.stream, "warmup");
    auto start = Tick::now();
    for (int i = 2; i < steps+2; ++i) step(e, in.seq.data()+i*n, n);
    e.gpu.wait(e.gpu.stream, "timed");
    const double ms = std::chrono::duration<double, std::milli>(Tick::now() - start).count() / steps;
    Engine::StageProfile sp;
    auto& cu = e.gpu.cu;
    cu.check(cu.cuEventCreate(&sp.ev_a, CU_EVENT_DEFAULT), "event A");
    cu.check(cu.cuEventCreate(&sp.ev_b, CU_EVENT_DEFAULT), "event B");
    e.prof = &sp;
    constexpr int trace = 3;
    for (int i = 0; i < trace; ++i) step(e, in.seq.data() + (steps+2+i)*n, n);
    e.prof = nullptr;
    cu.cuEventDestroy_v2(sp.ev_a);
    cu.cuEventDestroy_v2(sp.ev_b);
    printf("[step] rows=%2d heads=%d wall=%6.2f ms qkv=%.3f attn=%.3f o=%.3f moe=%.3f head=%.3f\n",
           n, n <= Engine::SMALL_T ? n : 1, ms, sp.ms[4]/trace, sp.ms[6]/trace, sp.ms[7]/trace,
           (sp.ms[9]+sp.ms[11])/trace, sp.ms[12]/trace);
    fflush(stdout);
}

int main(int argc, char** argv) {
    try {
        if (argc < 2 || argc > 4) throw std::invalid_argument("weights [prefix=128] [steps=12]");
        const int prefix = argc >= 3 ? std::stoi(argv[2]) : 128;
        const int steps = argc >= 4 ? std::stoi(argv[3]) : 12;
        if (steps < 2 || steps > 128 || prefix < 1 || prefix > 120000)
            throw std::invalid_argument("prefix or steps outside range");
        Inputs in(prefix, 32 * (steps+5));
        Engine e;
        e.prefill_chunk = 512;
        e.init(argv[1], std::max(4096, prefix + (int)in.seq.size()), KV_FP16, 16384, 0, false);
        e.reserve_verifier();
        e.warm_up();
        constexpr int widths[] = {1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32};
        std::vector<std::vector<float>> ref(33, std::vector<float>(Engine::VOCAB));
        std::vector<float> logits(Engine::VOCAB);
        reset(e, in);
        for (int j = 0; j < 32; ++j) step(e, &in.seq[j], 1, ref[j+1].data());
        for (const int n : widths) {
            reset(e, in);
            step(e, in.seq.data(), n, logits.data());
            if (logits != ref[n]) {
                printf("[step] FAIL n=%d logits differ\n", n);
                return 1;
            }
        }
        printf("[step] PASS %d widths, prefix=%d\n", (int)std::size(widths), prefix);
        for (const int n : widths) profile(e, in, n, steps);
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "profile error: %s\n", e.what());
        return 1;
    }
}
