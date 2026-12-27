// Compare target tokens *before detokenization*. Only synthetic/benchmark
// prompts on stdin. All IDs, including the comparison baseline, stay in RAM.
#include "n2_engine.h"
#include "bpe_tokenizer.h"
#include "batch.h"
#include "thinking_guard.h"
#include <future>
#include <iostream>
#include <memory>

using Engine = Neutrino2Engine;
using Tokenizer = Neutrino2Tokenizer;
using Guard = ThinkingGuard<Tokenizer>;
using Tokens = std::vector<uint32_t>;
using Pool = std::array<Engine, 4>;
constexpr int prefix = 4096, probe = prefix + 64;

static void check(bool valid) {
    if (!valid) throw std::runtime_error("probe invariant");
}

struct Trace {
    Tokens ids;
    int forced = 0;
    int branch = 0;
};

static std::vector<Tokens> inputs(const std::string& path) {
    Tokenizer tok;
    tok.load(path + "/tokenizer.json", false);
    std::vector<Tokens> cases;
    std::string line;
    while (std::getline(std::cin, line)) {
        auto body = json::parse(line);
        const auto* messages = body.get("messages");
        check(messages && messages->is_array() && messages->arr.size() == 1);
        size_t end = 0;
        chat::Options opts;
        check(chat::effort_level(opts) == 0.45);
        const auto prompt = chat::render(*messages, nullptr, opts, &end);
        auto ids = tok.encode(prompt.substr(0, end));
        for (auto t : tok.encode(prompt.substr(end))) ids.push_back(t);
        check(int(ids.size()) == body.get_number("tokens", -1));
        cases.push_back(std::move(ids));
    }
    check(!cases.empty() && cases.size() % 4 == 0 && cases.size() <= 64);
    return cases;
}

static Trace generate(Engine& e, BatchVerifier& batch, const Tokens& prompt, Guard::Mode mode) {
    e.gpu.make_current();
    std::mt19937 rng(1234);
    Guard guard(mode, 32768);
    TokenDecoder dec(e, 0, 0.95f, 64, rng, Tokenizer::EOS_ID);
    dec.max_draft = 7;
    dec.min_conf = 0.30f;
    guard.attach(dec);
    auto cur = dec.start(prompt, false, nullptr);
    BatchVerifier::Session session(&batch);
    Trace trace;
    for (int n = 1; n <= probe; ++n) {
        trace.ids.push_back(cur);
        if (cur == Tokenizer::EOS_ID || n == probe) break;
        cur = dec.next(cur, probe - n);
    }
    // Both paths cache the prompt and all selected tokens except the last.
    check(!dec.pending() && e.kv_tokens.size() == prompt.size() + trace.ids.size() - 1);
    check(size_t(e.pos) == e.kv_tokens.size());
    check(std::equal(prompt.begin(), prompt.end(), e.kv_tokens.begin()));
    check(std::equal(trace.ids.begin(), trace.ids.end() - 1, e.kv_tokens.begin() + prompt.size()));
    trace.forced = guard.forced();
    if (trace.forced) {
        check(trace.forced == 3 && guard.thinking() == Guard::limit);
        auto first = std::find(trace.ids.begin(), trace.ids.end(), Tokenizer::CONTENT_THINK_ID);
        check(first != trace.ids.end());
        auto where = std::search(first, trace.ids.end(), Guard::close.begin(), Guard::close.end());
        check(where != trace.ids.end() && where-first > prefix);
        trace.branch = int(where - trace.ids.begin());
    }
    return trace;
}

static std::vector<Trace> run(Pool& slots, BatchVerifier& batch, const std::vector<Tokens>& prompts,
                              int width, Guard::Mode mode) {
    std::vector<Trace> out;
    for (size_t i = 0; i < prompts.size(); i += width) {
        std::vector<std::future<Trace>> group;
        for (int j = 0; j < width; ++j) {
            group.emplace_back(std::async(std::launch::async, generate, std::ref(slots[j]),
                                          std::ref(batch), std::cref(prompts[i+j]), mode));
        }
        for (auto& f : group) out.push_back(f.get());
    }
    return out;
}

static void compare(const char* label, const std::vector<Trace>& ref, const std::vector<Trace>& trial,
                    bool before_transition = false) {
    check(ref.size() == trial.size());
    int same = 0, prefix_same = 0, earliest = 0, forced = 0, checked = 0;
    for (size_t i = 0; i < trial.size(); ++i) {
        const auto& a = ref[i].ids;
        const auto& b = trial[i].ids;
        size_t n = before_transition && trial[i].forced ? trial[i].branch : std::max(a.size(), b.size());
        size_t j = 0;
        while (j < n && j < std::min(a.size(), b.size()) && a[j] == b[j]) ++j;
        if (j < n && (!earliest || int(j)+1 < earliest)) earliest = int(j)+1;
        same += j == n;
        prefix_same += j >= std::min<size_t>(prefix, n);
        forced += trial[i].forced != 0;
        checked += int(n);
    }
    std::cout << "probe " << label << " n=" << trial.size() << " ids=" << checked
              << " same=" << same << " prefix_same=" << prefix_same << " first_diff=" << earliest
              << " forced=" << forced << std::endl;
}

int main(int argc, char** argv) try {
    check(argc == 4 && std::getenv("N2_PREFILL") && std::string(std::getenv("N2_PREFILL")) == "tensor");
    const auto prompts = inputs(argv[1]);
    std::vector<Trace> plain, bounded;
    // Keep the shared weight owner alive through both pools. No matching
    // output relies on comparing strings or re-encoding a saved reply.
    auto base = std::make_unique<Pool>();
    for (bool draft : {false, true}) {
        auto extra = draft ? std::make_unique<Pool>() : nullptr;
        auto& slots = draft ? *extra : *base;
        for (size_t j = 0; j < slots.size(); ++j) {
            auto& e = slots[j];
            e.prefill_chunk = 4096;
            if (draft) e.extra_reserve = Engine::draft_reserve(e.prefill_chunk);
            e.init(argv[2], 131072, KV_FP16, 0, 0, true, (j || draft) ? &base->front() : nullptr);
            if (draft) e.load_drafter(argv[3], j ? &slots.front().draft : nullptr);
            else e.reserve_verifier();
            e.warm_up();
        }
        BatchVerifier batch(slots.front(), 4500);
        for (auto& e : slots) batch.attach(e);
        auto serial = run(slots, batch, prompts, 1, Guard::Mode::Off);
        auto four = run(slots, batch, prompts, 4, Guard::Mode::Off);
        compare(draft ? "draft_serial_vs_four" : "plain_serial_vs_four", serial, four);
        if (draft) compare("plain_vs_draft_four", plain, four);
        else plain = four;
        auto recovered = run(slots, batch, prompts, draft ? 4 : 1, Guard::Mode::Budget);
        compare(draft ? "draft_before_guard" : "plain_before_guard", draft ? four : serial, recovered, true);
        if (draft) compare("plain_one_vs_draft_four_guard", bounded, recovered);
        else bounded = recovered;
        auto stats = json::parse("{" + batch.stats().substr(1) + "}");
        int batches = int(stats.get_number("batches", 0));
        check(batches > 0);
        std::cout << "probe " << (draft ? "draft" : "plain") << " batches=" << batches << std::endl;
    }
    return 0;
} catch (...) {
    std::cerr << "Reasoning probe failed\n";
    return 1;
}
