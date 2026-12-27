#pragma once
#include "n2_engine.h"
#include <array>

// One fixed graph per number of active rows and recurrent/initial step.
// Only the list of slots changes. Context rings and draft history are never
// compacted or reset by another conversation's confidence or EOS decision.
class PackedDraft {
    using Engine = Neutrino2Engine;
    using Mat = DraftHead::Mat;
    struct Row {
        CUdeviceptr emb, fin, x, h, qr, kr, vr, q, part, ml, oi, oo, g, u, dn, args;
        struct History { CUdeviceptr k, v, own_k, own_v; } L[3];
    };
    static_assert(sizeof(Row) == 28 * 8);
    Engine* common = nullptr;
    DraftHead* weights = nullptr;
    CUdeviceptr rows{}, xn{}, xr{}, logits{}, temp{}, out{};
    Row* pinned = nullptr;
    DraftHead::Out* result = nullptr;
    CUgraphExec graphs[2][4]{};
    CUfunction compose{}, norm{}, mul[4]{}, qkv{}, attn{}, merge{}, act{}, epilogue{}, best{}, reduce{};

    void launch(CUfunction fn, int x, int y, int z, int block, void** args) {
        auto& gpu = common->gpu;
        gpu.cu.check(gpu.cu.cuLaunchKernel(fn,x,y,z,block,1,1,0,gpu.stream,args,nullptr), "packed draft kernel");
    }
    void matrix(int count, int op, Mat a, Mat b, Mat c, int groups, int warps) {
        int gpw = groups / warps;
        void* args[] = {&rows, &op, &a, &b, &c, &groups, &gpw};
        launch(mul[count-1], (a.tiles + b.tiles + c.tiles) / 2, 1, 1, warps*32, args);
    }
    void emit(int count, bool recurrent) {
        auto& w = *weights;
        auto& target = common->W;
        CUdeviceptr gate = recurrent ? w.gate_rec : w.gate_tgt;
        CUdeviceptr rec = recurrent ? w.rec_norm : 0;
        void* compose_args[] = {&rows, &w.step_bias, &gate, &rec};
        launch(compose, 1, 1, count, 256, compose_args);
        for (int i = 0; i < 3; ++i) {
            auto& l = w.L[i];
            int win = l.cap, splits = win / 1024, source = i ? 1 : 0;
            void* pre[] = {&rows, &source, &l.in_norm};
            launch(norm, 1, 1, count, 256, pre);
            matrix(count, 0, l.q, l.k, l.v, 18, 6);
            void* prep[] = {&rows, &i, &l.q_norm, &l.k_norm};
            launch(qkv, 40, 1, count, 128, prep);
            void* attention[] = {&rows, &i, &win};
            launch(attn, 8, splits, count, 128, attention);
            void* combine[] = {&rows, &splits};
            launch(merge, 24, 1, count, 128, combine);
            matrix(count, 1, l.o, {}, {}, 24, 8);
            source = 2;
            void* post[] = {&rows, &source, &l.post_norm};
            launch(norm, 1, 1, count, 256, post);
            matrix(count, 2, l.gate, l.up, {}, 18, 6);
            void* activation[] = {&rows};
            launch(act, 36, 1, count, 256, activation);
            matrix(count, 3, l.down, {}, {}, 72, 8);
        }
        void* head[] = {&rows, &w.norm_w, &target.head_sg, &target.head_Q, &xn, &xr};
        launch(epilogue, 1, 1, count, 256, head);
        common->lm_head(xn, xr, count, {logits}, 0, true, true);
        void* partial[] = {&logits, &temp};
        launch(best, 64, 1, count, 256, partial);
        void* final_args[] = {&temp, &target.head_inv_perm, &out};
        launch(reduce, 1, 1, count, 32, final_args);
    }

    void step(int count, bool recurrent) {
        auto& gpu = common->gpu;
        auto& cu = gpu.cu;
        auto& graph = graphs[recurrent][count-1];
        cu.check(cu.cuMemcpyHtoDAsync_v2(rows, pinned, count * sizeof(Row), gpu.stream), "draft rows");
        if (!graph && common->use_cuda_graphs && cu.has_graphs) {
            cu.check(cu.cuStreamSynchronize(gpu.stream), "packed draft precapture");
            if (cu.cuStreamBeginCapture_v2(gpu.stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) == CUDA_SUCCESS) {
                CUgraph g = nullptr;
                try { emit(count, recurrent); }
                catch (...) {
                    cu.cuStreamEndCapture(gpu.stream, &g);
                    if (g) cu.cuGraphDestroy(g);
                    throw;
                }
                if (cu.cuStreamEndCapture(gpu.stream, &g) == CUDA_SUCCESS && g) {
                    if (cu.cuGraphInstantiateWithFlags) cu.cuGraphInstantiateWithFlags(&graph, g, 0);
                    else cu.cuGraphInstantiate_v2(&graph, g, nullptr, nullptr, 0);
                    cu.cuGraphDestroy(g);
                }
            }
        }
        if (graph) cu.check(cu.cuGraphLaunch(graph, gpu.stream), "packed draft graph");
        else emit(count, recurrent);
        gpu.wait(gpu.stream, "packed draft step");
    }

public:
    ~PackedDraft() {
        for (auto& pair : graphs) for (auto g : pair)
            if (g) common->gpu.cu.cuGraphExecDestroy(g);
    }

    void init(Engine& verifier, DraftHead& owner) {
        common = &verifier;
        weights = &owner;
        auto& gpu = common->gpu;
        void* host = nullptr;
        rows = gpu.alloc(4 * sizeof(Row), "packed draft descriptors");
        gpu.alloc_mapped_host(4 * sizeof(Row), &host, "draft descriptors");
        pinned = static_cast<Row*>(host);
        out = gpu.alloc_mapped_host(4 * sizeof(*result), &host, "draft decisions");
        result = static_cast<DraftHead::Out*>(host);
        // The LM head rounds three rows up to a four-row kernel.
        xn = gpu.alloc(4 * DraftHead::H * 4, "packed draft xn");
        xr = gpu.alloc(4 * DraftHead::H * 4, "packed draft xr");
        gpu.cu.check(gpu.cu.cuMemsetD32Async(xn, 0, 4 * DraftHead::H, gpu.stream), "draft xn padding");
        gpu.cu.check(gpu.cu.cuMemsetD32Async(xr, 0, 4 * DraftHead::H, gpu.stream), "draft xr padding");
        logits = gpu.alloc(4 * DraftHead::DRAFT_VOCAB * 4, "packed draft logits");
        temp = gpu.alloc(4 * 192 * 4, "packed draft partials");
        compose = gpu.get_fn("n2dp_compose");
        norm = gpu.get_fn("n2dp_norm");
        for (int i = 0; i < 4; ++i)
            mul[i] = gpu.get_fn(("n2dp_mat_" + std::to_string(i + 1)).c_str());
        qkv = gpu.get_fn("n2dp_qkv");
        attn = gpu.get_fn("n2dp_attn");
        merge = gpu.get_fn("n2dp_merge");
        act = gpu.get_fn("n2dp_act");
        epilogue = gpu.get_fn("n2dp_epilogue");
        best = gpu.get_fn("n2dp_best");
        reduce = gpu.get_fn("n2dp_reduce");
    }

    template<class Request>
    void propose(const std::array<Request*,4>& jobs, size_t count) {
        std::array<float,4> conf{1,1,1,1};
        for (int k = 0; k < DraftHead::MAX_STEPS; ++k) {
            int active = 0;
            size_t index[4];
            for (size_t j = 0; j < count; ++j) {
                auto& job = *jobs[j];
                auto& e = *job.slot;
                if (job.n != k + 1 || k >= job.max_k || e.pos == 0) continue;
                auto& d = e.draft;
                e.W.embed.lookup_normed(job.tokens[k], d.h_emb, 1e-6f);
                d.h_args[0] = k;
                d.h_args[1] = e.pos - 1;
                d.h_args[2] = e.pos + k;
                Row& r = pinned[active];
                r = {d.emb, d.fin, d.x, d.h, d.q_raw, d.k_raw, d.v_raw, d.q, d.part, d.part_ml,
                     d.o_in, d.o_out, d.g, d.u, d.dn, d.d_args, {}};
                for (int i = 0; i < 3; ++i) {
                    auto& l = d.L[i];
                    r.L[i] = {l.k_ring, l.v_ring, l.own_k, l.own_v};
                }
                index[active++] = j;
            }
            if (!active) break;
            step(active, k > 0);
            for (int i = 0; i < active; ++i) {
                const auto j = index[i];
                auto& job = *jobs[j];
                ++job.slot->spec_stats.drafted;
                const auto o = result[i];
                if constexpr (requires { job.inspect(k, o, logits); })
                    job.inspect(k, o, logits + (uint64_t)i * DraftHead::DRAFT_VOCAB * sizeof(float));
                conf[j] *= o.p;
                if (conf[j] < job.min_conf || (uint32_t)o.id == job.stop) continue;
                job.tokens[job.n++] = (uint32_t)o.id;
            }
        }
    }
};
