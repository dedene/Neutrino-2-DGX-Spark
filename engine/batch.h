#pragma once
#include "n2_engine.h"
#include "packed_draft.h"
#include <array>
#include <atomic>
#include <condition_variable>
#include <mutex>

// Pack verification tokens across requests. No polling thread: one waiting
// client runs the common forward pass while peers wait on a condition variable.
// All histories and the choice of which tokens to commit remain per-request.
class BatchVerifier {
    using Engine = Neutrino2Engine;
    struct Request {
        Engine* slot;
        uint32_t* tokens;
        int& n;
        int max_k;
        float min_conf;
        uint32_t stop;
        bool done = false;
        std::exception_ptr error;
    };

    Engine common;
    PackedDraft drafter;
    bool pack_draft = false;
    std::atomic<uint64_t> draft_us{0};
    Engine::Lane* pinned = nullptr;
    std::mutex mutex;
    std::condition_variable changed;
    std::array<Request*,4> queue{};
    size_t waiting = 0;
    bool running = false;
    int delay_us = 0;
    std::atomic<int> decoding{0};
    std::atomic<uint64_t> batches{0}, sequences{0}, rows{0};
    std::array<std::atomic<uint64_t>,5> sizes{};
    std::atomic<uint64_t> waits{0}, wait_us{0}, joins_us{0}, verify_us{0}, timeout_count{0};
    using Clock = std::chrono::steady_clock;
    static uint64_t micros(Clock::time_point start) {
        return std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-start).count();
    }

    void verify(const std::array<Request*,4>& entries, size_t count) {
        auto& gpu = common.gpu;
        auto& cu = gpu.cu;
        gpu.make_current();
        if (pack_draft) {
            const auto start = Clock::now();
            drafter.propose(entries, count);
            draft_us += micros(start);
        }
        std::array<uint32_t,Engine::PACKED_MAX> tokens{};
        int n = 0;
        for (size_t j = 0; j < count; ++j) {
            const Request& req = *entries[j];
            auto& e = *req.slot;
            auto& pending = e.spec_buf;
            if (req.n < 1 || req.n > Engine::SMALL_T || n + req.n > common.chunk_cap)
                throw std::logic_error("invalid verification width");
            const Engine::Lane lane{pending.descs, pending.head.logits, pending.head.id,
                                    pending.head.val, e.C.taps, n, e.pos, e.chunk_cap, req.n};
            for (int i = 0; i < req.n; ++i) {
                pinned[n] = lane;
                tokens[n++] = req.tokens[i];
            }
        }
        cu.check(cu.cuMemcpyHtoDAsync_v2(common.d_lanes, pinned, n * sizeof(*pinned), gpu.stream), "pack lanes");
        common.forward_chunk(tokens.data(), n, true);
        cu.check(cu.cuStreamSynchronize(gpu.stream), "packed verifier");
        ++batches;
        sequences += count;
        rows += n;
    }

    bool submit(Engine& slot, uint32_t* tokens, int& n, int max_k, float min_conf, uint32_t stop) {
        if (decoding.load() < 2) return false;
        // The last speculative commit, context shift or prefill may still be
        // in flight. Finish only this slot's stream before sharing its reads.
        auto joined=Clock::now();
        slot.gpu.cu.check(slot.gpu.cu.cuStreamSynchronize(slot.gpu.stream), "join verifier");
        joins_us += micros(joined);
        auto entered=Clock::now();
        Request request{&slot, tokens, n, n == 1 ? max_k : 0, min_conf, stop, false, {}};
        std::unique_lock lock(mutex);
        if (waiting >= queue.size()) throw std::logic_error("too many pending requests");
        queue[waiting++] = &request;
        changed.notify_all();
        changed.wait(lock, [&]{ return request.done || (!running && queue[0] == &request); });
        if (request.done) {
            if (request.error) std::rethrow_exception(request.error);
            return true;
        }

        // Do not wait for a slot reading a long prompt, or for a slow client.
        bool full = changed.wait_for(lock, std::chrono::microseconds(delay_us), [&]{
            return waiting >= (size_t)decoding.load() || waiting == queue.size();
        });
        auto jobs = queue;
        const size_t count = waiting;
        ++sizes[count]; ++waits; wait_us += micros(entered);
        if (!full) ++timeout_count;
        waiting = 0;
        queue.fill(nullptr);
        if (count == 1) return false;
        running = true;
        lock.unlock();
        std::exception_ptr error;
        auto launched=Clock::now();
        try {
            verify(jobs, count);
        } catch (...) {
            error = std::current_exception();
            // The clients must not reuse buffers before preceding writes drain.
            common.gpu.cu.cuStreamSynchronize(common.gpu.stream);
        }
        verify_us += micros(launched);
        lock.lock();
        for (size_t i = 0; i < count; ++i) {
            jobs[i]->error = error;
            jobs[i]->done = true;
        }
        running = false;
        changed.notify_all();
        if (error) std::rethrow_exception(error);
        return true;
    }

public:
    BatchVerifier(Engine& owner, int micros) : delay_us(micros) {
        if (owner.kv_mode != KV_FP16 || micros < 0 || micros > 50000)
            throw std::runtime_error("batching requires FP16 KV and wait time in 0..50000 us");
        common.use_cuda_graphs = owner.use_cuda_graphs;
        common.prefill_chunk = common.spec_width = Engine::PACKED_MAX;
        common.init("", 256, KV_FP16, 0, 0, true, &owner);
        if (common.chunk_cap != Engine::PACKED_MAX) throw std::runtime_error("verifier scratch too small");
        common.reserve_verifier();
        common.collect_taps = owner.draft_on;
        auto& gpu = common.gpu;
        if (owner.draft_on)
            common.C.taps = gpu.alloc((size_t)4 * common.chunk_cap * Engine::HIDDEN * sizeof(float), "batch taps");
        common.fn_lane_attn = gpu.get_fn(common.fast_one ? "n2_lanes_fp16" : "n2_batch_attention");
        common.fn_lane_export = gpu.get_fn("n2_batch_export");
        size_t bytes = Engine::PACKED_MAX * sizeof(Engine::Lane);
        common.d_lanes = gpu.alloc(bytes, "lanes");
        void* host = nullptr;
        gpu.alloc_mapped_host(bytes, &host, "pinned lanes");
        pinned = static_cast<Engine::Lane*>(host);
        const char* mode = std::getenv("N2_PACK_DRAFT");
        pack_draft = owner.draft_on && mode && std::string(mode) == "1";
        if (pack_draft) drafter.init(common, owner.draft);
        gpu.sealed = true;
    }

    void attach(Engine& slot) {
        slot.can_batch = [this]{ return decoding.load() > 1; };
        slot.pack_draft = pack_draft;
        slot.pack = [this, &slot](uint32_t* t, int& n, int max_k, float min_conf, uint32_t stop){
            return submit(slot, t, n, max_k, min_conf, stop);
        };
    }
    class Session {
        BatchVerifier* batch;
    public:
        explicit Session(BatchVerifier* ptr) : batch(ptr) { if (batch) ++batch->decoding; }
        Session(const Session&) = delete;
        ~Session() { if (batch) { --batch->decoding; batch->changed.notify_all(); } }
    };
    uint64_t bytes() const { return common.gpu.vram_allocated; }
    std::string stats() const {
        return ",\"packed_draft_us\":" + std::to_string(draft_us.load()) +
               ",\"batches\":" + std::to_string(batches.load()) +
               ",\"sequences\":" + std::to_string(sequences.load()) +
               ",\"rows\":" + std::to_string(rows.load()) +
               ",\"size_counts\":[" + std::to_string(sizes[1].load()) + "," +
                   std::to_string(sizes[2].load()) + "," + std::to_string(sizes[3].load()) + "," +
                   std::to_string(sizes[4].load()) + "]" +
               ",\"waits\":" + std::to_string(waits.load()) +
               ",\"wait_us\":" + std::to_string(wait_us.load()) +
               ",\"timeouts\":" + std::to_string(timeout_count.load()) +
               ",\"joins_us\":" + std::to_string(joins_us.load()) +
               ",\"verify_us\":" + std::to_string(verify_us.load());
    }
};
