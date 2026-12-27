// Compare every bit of a full vocabulary at selected positions on a single
// synthetic token stream. Reference always ingests <=256 rows, FP16 split-K,
// DP4A and one-token decode. Draft commits include deliberate rejections.
#include "n2_engine.h"
#include <bit>
#include <limits>
#include <stdexcept>
#include <iostream>

using Engine = Neutrino2Engine;
using Row = std::vector<float>;
static size_t checked = 0, rejected = 0;

static void equal(const Row& a, const Row& b, int pos, int width) {
    size_t bad = 0;
    for (size_t j=0; j<a.size(); ++j) {
        if (!std::isfinite(a[j]) || !std::isfinite(b[j]) ||
            std::bit_cast<uint32_t>(a[j]) != std::bit_cast<uint32_t>(b[j])) ++bad;
    }
    if (bad) {
        std::cerr << "[logits] FAIL pos=" << pos << " width=" << width
                  << " differences=" << bad << "/" << a.size() << "\n";
        throw std::runtime_error("logit mismatch");
    }
    ++checked;
}

static void feed(Engine& e, const std::vector<uint32_t>& ids, int end, Row& final) {
    while (e.pos < end) {
        int n = std::min(e.prefill_chunk, end-e.pos);
        bool last = e.pos+n == end;
        e.forward_chunk(ids.data()+e.pos, n, last, last ? final.data() : nullptr);
    }
}

static void check_step(Engine& ref, Engine& candidate, const std::vector<uint32_t>& ids, int n, int accept) {
    const int start = ref.pos;
    const auto* tok = ids.data()+start;
    Row row(Engine::VOCAB);
    std::vector<Row> gold(accept, row);
    for (int i=0; i<accept; ++i) ref.forward_1tok(tok[i], true, gold[i].data());
    if (!n) {
        candidate.forward_1tok(tok[0], true, row.data());
        equal(gold.front(), row, start+1, 0);
    } else {
        candidate.spec_pick = [&](int i) -> uint32_t {
            if (i>=accept) throw std::runtime_error("accepted a rejected proposal");
            candidate.read_head(row.data());
            equal(gold[i], row, start+i+1, n);
            // Teacher force accept-1 matches, then a different token (if any).
            if (i+1<accept) return tok[i+1];
            if (i+1<n) { ++rejected; return tok[i+1]^1u; }
            return 0;
        };
        candidate.forward_chunk(tok, n, false);
        candidate.spec_pick = nullptr;
        candidate.spec_buf.row = -1;
        if (candidate.spec_accepted != accept) throw std::runtime_error("wrong prefix length");
    }
    if (ref.pos != candidate.pos || ref.kv_tokens != candidate.kv_tokens)
        throw std::runtime_error("commit mismatch");
}

int main(int argc, char** argv) {
    try {
        if (argc < 2 || argc > 4) throw std::invalid_argument("weights [length=8359] [chunk=1024]");
        const int length = argc > 2 ? std::stoi(argv[2]) : 8359;
        const int chunk = argc > 3 ? std::stoi(argv[3]) : 1024;
        if (length<256 || length>131072 || chunk<8 || chunk>4096)
            throw std::invalid_argument("unsupported length or chunk");
        std::mt19937 rng(49871);
        std::vector<uint32_t> ids(length);
        for (auto& i:ids) i = 101+rng()%60000;

        Engine ref, candidate;
        ref.prefill_chunk = 256;
        ref.init(argv[1], length, KV_FP16, 20000, 0, false);
        ref.select_group(0);
        ref.mma=0;
        ref.fuse_act=false;
        ref.fast_one=0;
        ref.select_dense(8);
        ref.select_tensor(false,false);
        ref.blend=0;
        ref.gate_rows={}; ref.router_rows={}; ref.eora_rows={};
        ref.compact=false;
        ref.fn_moe_gu_small=ref.gpu.get_fn("n2_moe_gu_small");
        ref.fn_moe_dn_small=ref.gpu.get_fn("n2_moe_dn_small");
        ref.warm_up();
        candidate.prefill_chunk = chunk;
        candidate.init(argv[1], length, KV_FP16, 0, 0, true, &ref);
        candidate.reserve_verifier();
        candidate.warm_up();

        Row a(Engine::VOCAB), b(Engine::VOCAB);
        auto advance = [&](int end) {
            if (ref.pos>=end) return;
            feed(ref, ids, end, a);
            feed(candidate, ids, end, b);
            equal(a,b,end,chunk);
        };
        for (int mark : {1, 59, 120, 381, 1008, 1079, 2034, 4079, 8175, 14465, 28873, 65528, 131024}) {
            if (mark+47>length) break;
            advance(mark);
            check_step(ref,candidate,ids,0,1);
            for (int w: {1,2,3,4,5,6,7,8}) check_step(ref,candidate,ids,w,w);
            check_step(ref,candidate,ids,8,1);
            check_step(ref,candidate,ids,7,3);
            check_step(ref,candidate,ids,6,5);
            check_step(ref,candidate,ids,0,1);
        }
        advance(length);
        std::cout << "[logits] PASS length=" << length << " chunk=" << chunk
                  << " rows=" << checked << " vocab=" << Engine::VOCAB
                  << " identical=" << checked * Engine::VOCAB
                  << " partial_commits=" << rejected << "\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[logits] " << e.what() << "\n";
        return 1;
    }
}
