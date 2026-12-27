// Deliberately fake marker IDs. No model or CUDA installation is needed.
#include "thinking_guard.h"
#include <cassert>
#include <functional>
#include <vector>

struct Mark {
    static constexpr uint32_t EOS_ID = 200006;
    static constexpr uint32_t END_MSG_ID = 200010;
    static constexpr uint32_t MESSAGE_MODEL_ID = 200001;
    static constexpr uint32_t CONTENT_TEXT_ID = 200004;
    static constexpr uint32_t CONTENT_THINK_ID = 200008;
    static constexpr uint32_t CONTENT_TOOL_JSON_ID = 200049;
};
using G = ThinkingGuard<Mark>;
using Mode = G::Mode;

static G start(Mode mode, int total = 32768) {
    G g(mode, total);
    g.chosen(Mark::MESSAGE_MODEL_ID);
    g.chosen(Mark::CONTENT_THINK_ID);
    return g;
}

static void idle(const G& g) {
    uint32_t sample = 17;
    assert(!g.force(sample) && sample == 17);
}

static void transition(G& g) {
    for (auto id : {Mark::END_MSG_ID, Mark::MESSAGE_MODEL_ID, Mark::CONTENT_TEXT_ID}) {
        uint32_t t, peek;
        assert(g.force(t) && t == id && g.force(peek) && peek == id);
        g.chosen(t);
    }
    assert(g.forced() == 3);
    idle(g);
    // Repeated visible output and late headers must not trigger a second time.
    g.chosen(Mark::CONTENT_THINK_ID);
    for (int i = 0; i < 8192; ++i) g.chosen(19);
    idle(g);
}

static void limits() {
    for (Mode mode : {Mode::Off, Mode::Budget, Mode::Cycle}) {
        for (int room : {0, 1, 2, 3, 4, 1024}) {
            G g = start(mode, 2 + G::limit + room);
            for (int i = 0; i < G::limit; ++i) {
                idle(g);
                g.chosen(i);
            }
            if (room >= 4 && mode != Mode::Off) {
                assert(g.thinking() == G::limit && g.period() == 0);
                assert(std::string(g.cause()) == "budget");
                transition(g);
            } else {
                idle(g);
                assert(g.forced() == 0 && std::string(g.cause()) == "none");
            }
        }
    }
}

static void cycles() {
    for (int p : {1, 3, 7, 63, 128, 173, 255, 256, 257, 1023}) {
        for (int offset : {0, 1, 129, 3009}) {
            G g = start(Mode::Cycle);
            for (int i = 0; i < offset; ++i) g.chosen(3000 + i);
            int check = ((offset + 1024 + 127) / 128) * 128;
            for (int i = offset; i < check; ++i) {
                idle(g);
                g.chosen(i % p);
            }
            assert(g.period() == (p <= 256 && check < G::limit ? p : 0));
            if (p <= 256 && check < G::limit) {
                assert(std::string(g.cause()) == "cycle");
                transition(g);
            } else if (check < 4096) idle(g);
        }
    }
    auto g = start(Mode::Cycle);
    for (int i = 0; i < 1024; ++i) g.chosen(i == 1019 ? 77 : i % 3);
    idle(g);
    // Text from a different thinking span is not eligible for the window.
    g.chosen(Mark::END_MSG_ID);
    g.chosen(Mark::MESSAGE_MODEL_ID);
    g.chosen(Mark::CONTENT_THINK_ID);
    for (int i = 0; i < 1023; ++i) g.chosen(1);
    idle(g);
    g.chosen(1);
    assert(g.period() == 1 && g.thinking() == 2048);
}

static void replay() {
    std::vector<uint32_t> history{Mark::MESSAGE_MODEL_ID, Mark::CONTENT_THINK_ID};
    history.resize(4098, 765);
    history.insert(history.end(), G::close.begin(), G::close.end());
    for (int split = 4098; split <= 4101; ++split) {
        G g(Mode::Budget, 32768);
        for (int i = 0; i < split; ++i) g.chosen(history[i]);
        for (int i = split; i <= 4100; ++i) {
            uint32_t t;
            assert(g.force(t) && t == history[i]);
            g.chosen(t);
        }
        idle(g);
        assert(g.thinking() == 4096 && g.forced() == 3);
    }
    G g = start(Mode::Cycle);
    for (int i = 0; i < 1024; ++i) g.chosen(7);
    try {
        g.chosen(7);
        assert(false);
    } catch (const std::runtime_error&) {}
}

static void callbacks() {
    struct {
        std::function<bool(uint32_t)> allowed;
        std::function<bool(uint32_t&)> force_token;
        std::function<void(uint32_t)> chosen;
    } dec;
    G off(Mode::Off, 32768);
    off.attach(dec);
    assert(!dec.chosen && !dec.force_token && !dec.allowed);
    G g(Mode::Cycle, 32768);
    g.attach(dec);
    dec.chosen(Mark::MESSAGE_MODEL_ID);
    dec.chosen(Mark::CONTENT_THINK_ID);
    for (int i = 0; i < 1024; ++i) dec.chosen(Mark::CONTENT_THINK_ID);
    for (auto expected : G::close) {
        uint32_t t;
        assert(!dec.allowed && dec.force_token(t) && t == expected);
        dec.chosen(t);
    }
    assert(dec.allowed(1234) && dec.allowed(Mark::EOS_ID) && !dec.allowed(Mark::CONTENT_THINK_ID));
    try {
        g.attach(dec);
        assert(false);
    } catch (const std::logic_error&) {}
}

int main() {
    callbacks();
    limits();
    cycles();
    replay();
    for (auto marker : {Mark::CONTENT_TEXT_ID, Mark::CONTENT_TOOL_JSON_ID, Mark::EOS_ID}) {
        G g = start(Mode::Cycle);
        g.chosen(123);
        g.chosen(marker);
        for (int i = 0; i < 8192; ++i) g.chosen(44);
        assert(g.thinking() == 1 && g.forced() == 0);
        idle(g);
    }
    G g(Mode::Cycle, 32768);
    for (int i = 0; i < 4096; ++i) g.chosen(3);
    assert(g.thinking() == 0);
    idle(g);
}
