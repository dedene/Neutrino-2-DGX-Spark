#pragma once

// Optional, single-stream instrumentation for measure_prefill only. Keep the
// existing driver entry point and bracket each launch with two CUDA events.
// No arguments, device contents or model output are retained.
#include <cstdio>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
#include "cuda_drv.h"

class KernelTimer {
    struct Sample {
        CUfunction kernel{};
        CUevent begin{}, end{};
    };
    struct Total {
        unsigned launches{};
        double ms{};
    };
    CudaDriver& cu;
    CUstream stream;
    decltype(CudaDriver::cuLaunchKernel) original;
    CUresult (*get_name)(const char**, CUfunction) = nullptr;
    std::vector<Sample> samples;
    std::map<std::string, Total> totals;
    size_t used = 0;
    inline static KernelTimer* instance = nullptr;

    static CUresult timed_launch(CUfunction kernel, unsigned gx, unsigned gy, unsigned gz,
            unsigned bx, unsigned by, unsigned bz, unsigned shared, CUstream st,
            void** args, void** extra) {
        auto& self = *instance;
        if (st != self.stream || self.used >= self.samples.size())
            throw std::runtime_error("unexpected stream or too many launches per chunk");
        auto& ev = self.samples[self.used++];
        ev.kernel = kernel;
        self.cu.check(self.cu.cuEventRecord(ev.begin, st), "start kernel timer");
        auto rc = self.original(kernel, gx, gy, gz, bx, by, bz, shared, st, args, extra);
        self.cu.check(self.cu.cuEventRecord(ev.end, st), "stop kernel timer");
        return rc;
    }

    void release() {
        for (auto& sample : samples) {
            if (sample.begin) cu.cuEventDestroy_v2(sample.begin);
            if (sample.end) cu.cuEventDestroy_v2(sample.end);
        }
    }

public:
    KernelTimer(CudaDriver& driver, CUstream st)
        : cu(driver), stream(st), original(cu.cuLaunchKernel), samples(12288) {
        if (instance) throw std::logic_error("only one kernel timer per probe");
        cu.load_sym(get_name, "cuFuncGetName");
        try {
            for (auto& sample : samples) {
                cu.check(cu.cuEventCreate(&sample.begin, CU_EVENT_DEFAULT), "kernel timer begin");
                cu.check(cu.cuEventCreate(&sample.end, CU_EVENT_DEFAULT), "kernel timer end");
            }
        } catch (...) {
            release();
            throw;
        }
        instance = this;
        cu.cuLaunchKernel = timed_launch;
    }
    KernelTimer(const KernelTimer&) = delete;
    KernelTimer& operator=(const KernelTimer&) = delete;
    ~KernelTimer() {
        cu.cuLaunchKernel = original;
        instance = nullptr;
        release();
    }

    // The caller has already synchronized the stream once for the whole chunk.
    void collect() {
        if (!used) throw std::runtime_error("no launches recorded");
        for (size_t i = 0; i < used; ++i) {
            const auto& sample = samples[i];
            const char* name = nullptr;
            cu.check(get_name(&name, sample.kernel), "kernel name");
            float ms = 0;
            cu.check(cu.cuEventElapsedTime(&ms, sample.begin, sample.end), "kernel time");
            auto& total = totals[name];
            ++total.launches;
            total.ms += ms;
        }
        used = 0;
    }
    void report(int tokens, double wall_us) const {
        double sum = 0;
        for (const auto& [name, t] : totals) {
            const auto us = t.ms * 1000 / tokens;
            printf("[kernel] name=%s launches=%u us=%.5f\n", name.c_str(), t.launches, us);
            sum += us;
        }
        printf("[kernels] n=%d measured_us=%.3f wall_us=%.3f\n", tokens, sum, wall_us / tokens);
    }
};
