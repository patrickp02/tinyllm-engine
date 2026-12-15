// Compare free generation and next decisions on identical reference prefixes.
#include "../../src/engine.h"
#include <array>
#include <fstream>
#include <iostream>
#include <sstream>

int main(int argc, char** argv) {
    if (argc != 2) return 1;
    File file("tinyllm.bin");
    Reader reader{file};
    auto model = std::make_unique<Model>(reader);
    auto engine = std::make_unique<Engine>(*model, 4);
    if (model->vocab != 49152) return 2;
    constexpr int batch = 4, steps = 32;
    auto state = engine->sessions(batch);
    Session* sessions[batch];
    Tokens prompts[batch];
    int ref[batch][steps], ids[batch], output[batch][steps], forced[batch][steps];
    std::ifstream input(argv[1]);
    if (!input) return 3;
    for (int block = 0; block < 14; ++block) {
        for (int n = 0; n < batch; ++n) {
            int size;
            if (!(input >> size) || size < 1 || size > model->context-steps) return 4;
            prompts[n].resize(size);
            sessions[n] = &state[n];
            for (int& id : prompts[n])
                if (!(input >> id) || id < 0 || id >= model->vocab) return 5;
            for (int& id : ref[n])
                if (!(input >> id) || id < 0 || id >= model->vocab) return 6;
        }
        for (bool teacher : {false, true}) {
            engine->prefill_batch<batch>(sessions, prompts, false);
            for (int t = 0; t < steps; ++t) {
                if (t) engine->step<batch>(sessions, ids);
                for (int n = 0; n < batch; ++n) {
                    auto logits = engine->logits + model->vocab*n;
                    logits[1] = -INFINITY;
                    std::fill(logits+3, logits+17, -INFINITY);
                    int best = std::max_element(logits, logits+model->vocab) - logits;
                    (teacher ? forced : output)[n][t] = best;
                    ids[n] = teacher ? ref[n][t] : best;
                }
            }
        }
        for (int n = 0; n < batch; ++n) {
            for (int id : output[n]) std::cout << id << ' ';
            for (int id : forced[n]) std::cout << id << ' ';
            std::cout << '\n';
        }
    }
    std::string extra;
    return input >> extra ? 7 : 0;
}
