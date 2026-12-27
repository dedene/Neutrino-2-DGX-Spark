#pragma once
// Teacher-force an identical sequence in every build and keep per-pass
// expert IDs, the final prompt logits and 32 positions of a fixed suffix.
#define N2_TEST_ROUTES
#include "n2_engine.h"
#include <algorithm>
#include <iostream>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <stdexcept>
#include <vector>

using Row=std::vector<float>;
struct Sample {
    std::vector<uint32_t> routes;
    std::vector<Row> logits;

    Sample(Neutrino2Engine& e, const std::vector<uint32_t>& ids, int n) {
        e.reset_cache();
        auto& cu=e.gpu.cu;
        logits.emplace_back(e.VOCAB);
        for (int i=0; i<n; i+=e.chunk_cap) {
            const int count=std::min(e.chunk_cap,n-i);
            const bool last=i+count==n;
            e.forward_chunk(ids.data()+i,count,last,last ? logits[0].data():nullptr,n);
            const size_t start=routes.size(), added=size_t(e.NUM_PASSES)*count*8;
            routes.resize(start+added);
            e.gpu.wait(e.gpu.stream,"route read");
            cu.check(cu.cuMemcpyDtoH_v2(routes.data()+start,e.d_test_routes,added*4),"routes");
        }
        for (size_t i=n; i<ids.size(); ++i) {
            logits.emplace_back(e.VOCAB);
            e.forward_1tok(ids[i],true,logits.back().data());
        }
        if (e.kv_tokens!=ids) throw std::runtime_error("history mismatch");
    }
};
