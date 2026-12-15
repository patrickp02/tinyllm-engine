// Run on Arm with the same floating-point settings as the release build.
#include "../../src/engine.h"
#include <iostream>
#include <random>

template<Shape S>
void verify() {
    constexpr int stride = S.dim + 2*S.kv;
    std::vector<CacheValue> history(2*S.kv*S.context);
    std::vector<float> queries(4*stride), actual(4*S.dim), expected(4*S.dim);
    std::mt19937 rng(312);
    std::uniform_real_distribution<float> value(-1.f, 1.f);
    for (auto& x : history) x = value(rng);
    for (auto& x : queries) x = value(rng);
    for (int start : {0, 47, 48, 63, 64, S.context/2, S.context-4}) {
        for (int i = 0; i < 4; ++i)
            attention<S.dim, S.kv, S.context>(queries.data()+i*stride, history.data(),
                                             start+i, expected.data()+i*S.dim);
        attention_four<S.dim, S.kv, S.context>(queries.data(), history.data(), start, actual.data());
        if (std::memcmp(expected.data(), actual.data(), expected.size()*sizeof(float)))
            throw std::runtime_error("Tiled attention differs at position " + std::to_string(start));
        // An outlier at the last position must not influence the first three.
        auto& last = history[(start+3)*2*S.kv];
        auto saved = last;
        last = 10000;
        attention_four<S.dim, S.kv, S.context>(queries.data(), history.data(), start, actual.data());
        last = saved;
        if (std::memcmp(expected.data(), actual.data(), 3*S.dim*sizeof(float)))
            throw std::runtime_error("Causal mask failed");
    }
}

int main() {
    verify<tiny>();
    verify<smol>();
    std::cout << "Cache bytes per element " << sizeof(CacheValue)
              << ", both shapes match sequential attention and preserve causality.\n";
}
