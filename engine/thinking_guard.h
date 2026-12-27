#pragma once
#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>

// This object belongs to a single reply. Observe target choices, never draft
// guesses or chunks handed to the HTTP client. Those can lag by a whole block.
template<class T>
class ThinkingGuard {
public:
    enum class Mode { Off, Budget, Cycle };
    static constexpr int limit = 4096, window = 1024, step = 128, max_period = 256;
    static constexpr std::array<uint32_t, 3> close = {
        T::END_MSG_ID, T::MESSAGE_MODEL_ID, T::CONTENT_TEXT_ID
    };

    ThinkingGuard(Mode mode, int max_tokens) : policy(mode), room(max_tokens) {}

    bool active() const { return policy != Mode::Off; }
    int thinking() const { return count; }
    int forced() const { return sent; }
    int period() const { return cycle; }
    const char* cause() const {
        return !fired ? "none" : cycle ? "cycle" : "budget";
    }
    std::string usage() const {
        return std::string("{\"trigger\":\"") + cause() + "\",\"thinking_tokens\":" +
            std::to_string(count) + ",\"forced_tokens\":" + std::to_string(sent) +
            ",\"period\":" + std::to_string(cycle) + "}";
    }

    // Only attach to unstructured replies. After a forced closure the
    // model may generate any text but cannot start another thinking span.
    template<class Decoder>
    void attach(Decoder& dec) {
        if (!active()) return;
        if (dec.allowed || dec.chosen || dec.force_token)
            throw std::logic_error("incompatible generation rules");
        dec.force_token = [this](uint32_t& t) { return force(t); };
        dec.chosen = [this, &dec](uint32_t t) {
            chosen(t);
            if (sent == int(close.size()) && !dec.allowed)
                dec.allowed = [](uint32_t id) { return id != T::CONTENT_THINK_ID; };
        };
    }

    // Looking ahead must not mutate the policy. Only chosen() advances it,
    // also when reconstructing a previously interrupted reply from the cache.
    bool force(uint32_t& token) const {
        if (!fired || sent == int(close.size())) return false;
        token = close[sent];
        return true;
    }

    void chosen(uint32_t token) {
        if (!active()) return;
        --room;
        uint32_t expected;
        if (force(expected)) {
            if (token != expected) throw std::runtime_error("inconsistent recovery checkpoint");
            ++sent;
            return;
        }
        if (done) return;
        if (!inside && token == T::CONTENT_THINK_ID) {
            inside = true;
            run = 0;
            return;
        }
        if (token == T::END_MSG_ID || token == T::MESSAGE_MODEL_ID) {
            inside = false;
            return;
        }
        // A text header, tool, end of sampling, or a token outside an
        // internal span retires the guard permanently for this request.
        if (!inside || token == T::CONTENT_TEXT_ID || token == T::CONTENT_TOOL_JSON_ID || token == T::EOS_ID) {
            done = true;
            return;
        }
        ++count;
        if (policy == Mode::Cycle) {
            ring[run++ % window] = token;
            if (count < limit && run >= window && run % step == 0) cycle = exact_period();
        }
        if (count < limit && !cycle) return;
        done = true;
        // Never start half a transition. Keep at least one choice for the
        // model itself, and do not change the overall generation allowance.
        fired = room >= int(close.size()) + 1;
        if (!fired) cycle = 0;
    }

private:
    Mode policy;
    int room, count = 0, run = 0, sent = 0, cycle = 0;
    bool inside = false, done = false, fired = false;
    std::array<uint32_t, window> ring{};

    int exact_period() const {
        // Prefix function on the last 1,024 *token IDs*. A rotation or
        // partial final repetition is allowed. No detokenization or hashing.
        auto at = [&](int i) { return ring[(run + i) % window]; };
        std::array<int, window> prefix{};
        for (int i = 1; i < window; ++i) {
            int k = prefix[i-1];
            while (k && at(i) != at(k)) k = prefix[k-1];
            prefix[i] = k + (at(i) == at(k));
        }
        int p = window - prefix.back();
        return p <= max_period ? p : 0;
    }
};
