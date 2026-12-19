#pragma once
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <optional>
#include <random>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

struct Generation {
    int tokens = 160, top_k = 40, repeat_last_n = 64;
    float temperature = 0.7f, top_p = 0.9f, repeat_penalty = 1.f;
    float presence_penalty = 0.f, frequency_penalty = 0.f;
    std::optional<uint32_t> seed;
};

// Use the same parser at startup and between turns. Reject partial values
// such as "12x", non-finite floats and overflowing integers.
template<typename T>
inline T integer_value(const std::string& name, const std::string& text) {
    T n;
    const char* end = text.data() + text.size();
    auto result = std::from_chars(text.data(), end, n);
    if (result.ec != std::errc{} || result.ptr != end)
        throw std::invalid_argument("Invalid integer for " + name);
    return n;
}

inline float decimal_value(const std::string& name, const std::string& text) {
    size_t used = 0;
    float n;
    try {
        n = std::stof(text, &used);
    } catch (const std::exception&) {
        throw std::invalid_argument("Invalid number for " + name);
    }
    if (used != text.size() || !std::isfinite(n))
        throw std::invalid_argument("Invalid number for " + name);
    return n;
}

inline void set_generation(Generation& g, const std::string& name, const std::string& value) {
    if (name == "temperature" || name == "temp") {
        g.temperature = decimal_value(name, value);
        if (g.temperature < 0) throw std::invalid_argument("Temperature must be nonnegative");
    } else if (name == "top-k") {
        g.top_k = integer_value<int>(name, value);
        if (g.top_k < 0) throw std::invalid_argument("Top-k must be nonnegative");
    } else if (name == "top-p") {
        g.top_p = decimal_value(name, value);
        if (g.top_p <= 0 || g.top_p > 1) throw std::invalid_argument("Top-p must be in (0, 1]");
    } else if (name == "repeat-penalty" || name == "repetition-penalty") {
        g.repeat_penalty = decimal_value(name, value);
        if (g.repeat_penalty < 1) throw std::invalid_argument("Repeat penalty must be at least 1");
    } else if (name == "repeat-last-n") {
        g.repeat_last_n = integer_value<int>(name, value);
        if (g.repeat_last_n < -1) throw std::invalid_argument("Repeat window must be -1, 0 or positive");
    } else if (name == "presence-penalty" || name == "frequency-penalty") {
        float n = decimal_value(name, value);
        if (n < 0) throw std::invalid_argument("Presence and frequency penalties must be nonnegative");
        (name == "presence-penalty" ? g.presence_penalty : g.frequency_penalty) = n;
    } else if (name == "tokens" || name == "max-new-tokens") {
        g.tokens = integer_value<int>(name, value);
        if (g.tokens < 1) throw std::invalid_argument("Reply limit must be positive");
    } else if (name == "seed") {
        if (value == "random") g.seed.reset();
        else g.seed = integer_value<uint32_t>(name, value);
    } else {
        throw std::invalid_argument("Unknown generation setting " + name);
    }
}

inline void show_settings(const Generation& g) {
    std::ostringstream text;
    text << "temp=" << g.temperature << " top-k=" << g.top_k << " top-p=" << g.top_p
         << " repeat-penalty=" << g.repeat_penalty << " repeat-last-n=" << g.repeat_last_n
         << " presence-penalty=" << g.presence_penalty << " frequency-penalty=" << g.frequency_penalty
         << " tokens=" << g.tokens << " seed=" << (g.seed ? std::to_string(*g.seed) : "random");
    std::cout << text.str() << '\n';
}

inline void show_generation_help() {
    std::cout << R"(Use --name VALUE at launch or /name VALUE between replies.
  --temp, --temperature    0 for greedy decoding, default 0.7
  --top-k                  Keep K candidates, 0 disables, default 40
  --top-p                  Keep probability mass in (0, 1], default 0.9
  --repeat-penalty         Scale repeated token scores, 1 disables (default)
  --repeat-last-n          Last N reply tokens, default 64, -1 all, 0 disables penalties
  --presence-penalty       Subtract once per distinct token, default 0
  --frequency-penalty      Subtract per occurrence, default 0
  --tokens, --max-new-tokens   Reply limit, default 160
  --seed                   Unsigned 32-bit number or random (default)
Penalties apply to the current reply before greedy selection or sampling.
/settings shows current values. /reset clears history and restarts a fixed seed.
/help shows this list. /quit exits. Use // to send a literal leading slash.
)";
}

class Sampler {
    const Generation& g;
    std::mt19937 rng;
    const int vocab;
    std::vector<int> counts, touched, ids;
    std::vector<double> weights;

public:
    Sampler(int size, const Generation& settings) : g(settings), vocab(size) { reseed(); }

    void reseed() { rng.seed(g.seed ? *g.seed : std::random_device{}()); }

    // Only generated text enters the window. The scratch counts are cleared
    // after every use, so a sampler can also serve independent batch lanes.
    void penalize(float* logits, std::span<const int> reply) {
        if (reply.empty() || !g.repeat_last_n ||
            (g.repeat_penalty == 1 && !g.presence_penalty && !g.frequency_penalty)) return;
        if (g.repeat_last_n > 0 && reply.size() > size_t(g.repeat_last_n))
            reply = reply.last(g.repeat_last_n);
        if (counts.empty()) counts.resize(vocab);
        touched.clear();
        for (int id : reply)
            if (counts[id]++ == 0) touched.push_back(id);
        for (int id : touched) {
            float& score = logits[id];
            score = score < 0 ? score * g.repeat_penalty : score / g.repeat_penalty;
            score -= g.presence_penalty + g.frequency_penalty * counts[id];
            counts[id] = 0;
        }
    }

    int draw(const float* logits, int best) {
        if (g.temperature == 0 || g.top_k == 1) return best;
        const int k = g.top_k ? std::min(g.top_k, vocab) : vocab;
        ids.resize(vocab);
        weights.resize(k);
        std::iota(ids.begin(), ids.end(), 0);
        std::partial_sort(ids.begin(), ids.begin()+k, ids.end(),
                          [&](int a, int b) { return logits[a] > logits[b]; });
        double sum = 0;
        for (int i = 0; i < k; ++i) {
            sum += std::exp((logits[ids[i]] - logits[best]) / g.temperature);
            weights[i] = sum;
        }
        // Keep the first token crossing the nucleus threshold. Sample its
        // truncated distribution directly from the cumulative weights.
        const auto last = std::lower_bound(weights.begin(), weights.end(), g.top_p * sum);
        const double target = std::generate_canonical<double, 53>(rng) * *last;
        const auto picked = std::upper_bound(weights.begin(), last, target);
        return ids[picked - weights.begin()];
    }
};

// Editing a copy keeps a bad command from changing the conversation's settings.
inline void change_generation(Generation& settings, Sampler& sampler,
                              const std::string& command, int context) {
    std::istringstream args(command.substr(1));
    std::string name, value, extra;
    args >> name;
    if (name == "settings") { show_settings(settings); return; }
    if (name == "help") { show_generation_help(); return; }
    if (!(args >> value) || (args >> extra))
        throw std::invalid_argument("Expected /name VALUE. Type /help for commands.");
    Generation candidate = settings;
    set_generation(candidate, name, value);
    if (candidate.tokens >= context) throw std::invalid_argument("Reply limit exceeds context");
    settings = candidate;
    if (name == "seed") sampler.reseed();
    show_settings(settings);
}
