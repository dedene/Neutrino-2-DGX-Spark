#include "prefix_plan.h"
#include <cassert>
#include <initializer_list>

int main() {
    const N2PrefixPlan small{false, 29, 52, 4096};
    const N2PrefixPlan exact{false, 30, 20099, 4096};
    const N2PrefixPlan big{true, 29, 8362, 4096};
    const N2PrefixPlan more{true, 29, 8366, 4096};
    assert(small.allows(exact, 52));
    assert(!small.allows(big, 29));
    assert(!big.allows(small, 29));
    assert(big.allows(more, 29));
    assert(big.allows(more, 29 + 4096));
    assert(big.allows(more, 29 + 8192));
    assert(!big.allows(more, 29 + 8191));
    assert(!big.allows(more, big.last));   // partial final chunk, different length
    assert(big.allows(big, big.last));
    assert(!big.allows(more, 8365));       // generated reply, not prompt
    assert(!big.allows({true, 30, 8362, 4096}, 29));
    assert(!big.allows({true, 29, 8362, 2048}, 29));
    assert(big.boundary(0) == 29 + 8192);
    assert(big.boundary(29 + 8192) == 0);

    // The chosen continuation checkpoint never splits a natural chunk.
    for (std::size_t start : {0u, 29u, 5501u}) {
        for (std::size_t n = 0; n < 16384; ++n) {
            const N2PrefixPlan plan{true, start, start + n, 4096};
            const auto fork = plan.boundary(start);
            assert((fork == 0) == (n <= 4096 || n % 4096 == 0));
            if (fork) {
                assert((fork - start) % 4096 == 0);
                assert(fork < plan.last && plan.last - fork < 4096);
                assert(plan.allows({true, start, plan.last + 1, 4096}, fork));
                assert(!plan.allows({true, start, fork - 1, 4096}, fork));
            }
        }
    }
}
