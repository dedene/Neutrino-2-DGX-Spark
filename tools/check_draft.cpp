// Validate every compact logit and the decision of each proposal against
// the single-slot implementation. All histories and input IDs are synthetic.
#include "packed_draft.h"
#include <bit>
#include <cstring>
#include <iostream>

using Engine = Neutrino2Engine;
using Floats = std::vector<float>;
static size_t checks = 0;

struct Job {
    Engine* slot;
    int n = 1, max_k = 7;
    uint32_t tokens[8]{};
    uint32_t stop = ~0u;
    float min_conf = 0.f;
    DraftHead::Out gold[7];
    Floats reference[7];

    void inspect(int k, DraftHead::Out o, CUdeviceptr logits) {
        Floats values(DraftHead::DRAFT_VOCAB);
        auto& cu = slot->gpu.cu;
        cu.check(cu.cuMemcpyDtoH_v2(values.data(), logits, values.size()*4), "check packed draft");
        int diff = 0;
        for (size_t j=0; j<values.size(); ++j)
            diff += std::isnan(values[j]) ||
                    std::bit_cast<uint32_t>(reference[k][j]) != std::bit_cast<uint32_t>(values[j]);
        if (diff || std::memcmp(&o,&gold[k],sizeof(o))) {
            std::cerr << "[draft-test] position=" << slot->pos << " step=" << k
                      << " different=" << diff << "/" << values.size() << "\n";
            throw std::runtime_error("draft differs");
        }
        ++checks;
    }
    void reference_steps() {
        auto& e = *slot;
        auto& d = e.draft;
        uint32_t id = tokens[0];
        auto head = [&](CUdeviceptr xn, CUdeviceptr xr, CUdeviceptr lg) {
            e.lm_head(xn, xr, 1, {lg}, 0, true, true);
        };
        for (int k = 0; k < 7; ++k) {
            e.W.embed.lookup_normed(id, d.h_emb, 1e-6f);
            gold[k] = d.step(k, e.pos - 1, e.W.head_sg, e.W.head_Q, e.W.head_inv_perm, head);
            reference[k].resize(DraftHead::DRAFT_VOCAB);
            auto& cu = e.gpu.cu;
            cu.check(cu.cuMemcpyDtoH_v2(reference[k].data(), d.logits, reference[k].size()*4), "check draft");
            id = gold[k].id;
        }
    }
    void validate() {
        float conf = 1.f;
        int target = 1;
        for (int k = 0; k < max_k; ++k) {
            conf *= gold[k].p;
            if (conf < min_conf || (uint32_t)gold[k].id == stop) break;
            if (tokens[target++] != (uint32_t)gold[k].id) throw std::runtime_error("proposal mismatch");
        }
        if (target != n) throw std::runtime_error("wrong width");
    }
};

int main(int argc, char** argv) {
    try {
        if (argc != 3 && argc != 4) throw std::invalid_argument("target draft [long]");
        std::mt19937 rng(741);
        std::array<Engine,4> slots;
        Engine common;
        PackedDraft draft;
        std::array<Job,4> jobs{};
        int positions[4] = {35,257,1031,argc==4 ? 8201 : 547};
        for (int i=0; i<4; ++i) {
            auto& e = slots[i];
            e.prefill_chunk = 4096;
            e.init(argv[1], 9216, KV_FP16, 0, 0, true, i ? &slots[0] : nullptr);
            e.load_drafter(argv[2],i ? &slots[0].draft : nullptr);
            e.warm_up();
            std::vector<uint32_t> ids(positions[i]);
            for (auto& id : ids) id = 100+rng()%30000;
            jobs[i].slot = &e;
            e.prefill_chunk = 512;
            jobs[i].tokens[0] = e.prefill(ids);
            jobs[i].reference_steps();
            e.reset_cache();
            e.prefill_chunk = i<2 ? 2048 : 4096;
            if (e.prefill(ids)!=jobs[i].tokens[0])
                throw std::runtime_error("different first token after wide prefill");
        }
        common.prefill_chunk = common.spec_width = Engine::PACKED_MAX;
        common.init("", 256, KV_FP16, 0, 0, true, &slots[0]);
        draft.init(common, slots[0].draft);
        for (int trial=0; trial<10; ++trial) {
            std::array<Job*,4> order{};
            for (int j=0; j<4; ++j) {
                auto& job = jobs[(j+trial)%4];
                job.n = 1;
                job.max_k = trial == 4 ? 7-2*j : 7;
                job.stop = trial == 5 ? (uint32_t)job.gold[2*j].id : ~0u;
                job.min_conf = trial == 6 ? .50f : 0.0f;
                order[j] = &job;
            }
            int width = trial < 4 ? trial+1 : 4;
            draft.propose(order,width);
            for (int j=0; j<width; ++j) order[j]->validate();
        }
        std::cout << "[draft-test] exact rows=" << checks << " logits=" << checks*DraftHead::DRAFT_VOCAB
                  << " incl. probabilities, stop tokens, changing widths and participants\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[draft-test] " << e.what() << "\n";
        return 1;
    }
}
