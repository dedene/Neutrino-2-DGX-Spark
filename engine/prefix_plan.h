#pragma once

#include <cstddef>

// A tensor prompt is split at the end of the system messages, then into
// fixed chunks, then just before its final token. Chunk width determines
// which kernels run, so a matching token prefix alone isn't a cache key.
struct N2PrefixPlan {
    bool mixed = false;
    std::size_t system = 0, last = 0, step = 1;

    bool allows(const N2PrefixPlan& next, std::size_t pos) const {
        if (!mixed && !next.mixed) return true;  // upstream exact arithmetic
        if (mixed != next.mixed || system != next.system || step != next.step ||
            pos > last || pos > next.last) return false;
        // A partial final chunk can only be reused at the same end position.
        return pos == system || (pos > system && (pos - system) % step == 0) ||
               (pos == last && last == next.last);
    }

    // Keep a useful chat continuation without introducing any new splits.
    std::size_t boundary(std::size_t from) const {
        const auto pos = last - (last - system) % step;
        return pos > from && pos > system && pos < last ? pos : 0;
    }
};
