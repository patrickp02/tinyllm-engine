// Compile with a C++20 compiler and -I native (or -I src in the standalone engine).
#include "sampling.h"
#include <array>
#include <cassert>

int main() {
    Generation g;
    g.seed = 7;
    Sampler s(5, g);
    const std::array<int, 4> reply{3, 1, 2, 1};
    const std::array<float, 5> original{7, 4, -2, 3, 0};
    auto scores = original;
    s.penalize(scores.data(), reply);
    assert(scores == original);

    g.repeat_last_n = 3;
    g.repeat_penalty = 2;
    g.presence_penalty = 0.5f;
    g.frequency_penalty = 0.25f;
    s.penalize(scores.data(), reply);
    // Token 1 occurs twice. Scale once, subtract frequency twice. Token 3 aged out.
    assert(scores[0] == 7 && scores[1] == 1 && scores[2] == -4.75f && scores[3] == 3);
    scores = original;
    s.penalize(scores.data(), std::array{2});
    assert(scores[1] == 4 && scores[2] == -4.75f);
    g.repeat_last_n = 0;
    scores = original;
    s.penalize(scores.data(), reply);
    assert(scores == original);
    g.repeat_last_n = -1;
    s.penalize(scores.data(), reply);
    assert(scores[3] == 0.75f);

    // Exercise the nucleus boundary, top-k truncation, greedy mode and reseeding.
    const float logits[]{0, 1, 2, 3, 4};
    g.top_k = 0;
    g.top_p = 0.5f;
    g.temperature = 1;
    for (int i = 0; i < 50; ++i) assert(s.draw(logits, 4) == 4);
    g.top_k = 2;
    g.top_p = 1;
    std::array<int, 64> seq;
    s.reseed();
    for (auto& v : seq) {
        v = s.draw(logits, 4);
        assert(v == 3 || v == 4);
    }
    assert(std::find(seq.begin(), seq.end(), 3) != seq.end());
    s.reseed();
    for (int v : seq) assert(s.draw(logits, 4) == v);
    g.temperature = 0;
    assert(s.draw(logits, 4) == 4);
    for (auto cmd : {"/temp nan", "/top-p 0", "/top-p 1.01", "/seed -1", "/seed 4294967296",
                     "/repeat-penalty 0.5", "/repeat-last-n -2", "/top-k 3xyz", "/tokens 1024",
                     "/presence-penalty -1", "/frequency-penalty inf", "/tokens 30 extra"}) {
        try {
            change_generation(g, s, cmd, 1024);
            assert(false);
        } catch (const std::invalid_argument&) {}
    }
    assert(g.temperature == 0 && g.top_p == 1 && g.top_k == 2 && g.seed == 7u &&
           g.tokens == 160 && g.repeat_penalty == 2 && g.repeat_last_n == -1);
    std::cout << "Sampler checks passed.\n";
}
