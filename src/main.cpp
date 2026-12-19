#include "engine.h"
#include "sampling.h"
#include <chrono>
#include <iostream>
#include <iomanip>
#include <numeric>
#include <random>
#include "bench_metrics.h"

using Clock = std::chrono::steady_clock;
const std::string system_text = "You are a helpful assistant. Give short, clear answers.";
const std::array<std::string, 8> prompts = {
    "How are you today?", "What color is a ripe banana?",
    "Give me three ways to keep a houseplant healthy.", "Explain why the sky is blue in simple words.",
    "Write a short story about a dog named Milo.", "How do I make scrambled eggs?",
    "What is the difference between a river and a lake?", "Count from one to ten."
};

struct Options : Generation {
    int threads = 1, batch = 1, repeats = 3;
    bool help = false;
    bool share = true, bench_inputs = false;
    bool bench = false, check = false, encode = false, one_shot = false;
    std::string prompt, system = system_text, path = "tinyllm.bin";
    std::vector<std::string> requests;
};

Options parse(int argc, char** argv) {
    Options opt;
    bool explicit_length = false;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto value = [&]() -> std::string {
            if (++i == argc) throw std::runtime_error("Missing value for " + arg);
            return argv[i];
        };
        if (arg == "--help" || arg == "-h") opt.help = true;
        else if (arg == "--bench") opt.bench = true;
        else if (arg == "--bench-inputs") opt.bench_inputs = true;
        else if (arg == "--no-share-prefix") opt.share = false;
        else if (arg == "--check") opt.check = true;
        else if (arg == "--encode") { opt.encode = true; opt.prompt = value(); }
        else if (arg == "--prompt") {
            opt.one_shot = true;
            opt.prompt = value();
            opt.requests.push_back(opt.prompt);
        }
        else if (arg == "--system") opt.system = value();
        else if (arg == "--model") opt.path = value();
        else if (arg == "--threads") opt.threads = integer_value<int>(arg, value());
        else if (arg == "--batch") opt.batch = integer_value<int>(arg, value());
        else if (arg == "--repeats") opt.repeats = integer_value<int>(arg, value());
        else if (arg.starts_with("--")) {
            set_generation(opt, arg.substr(2), value());
            if (arg == "--tokens" || arg == "--max-new-tokens") explicit_length = true;
        } else throw std::runtime_error("Unknown option " + arg);
    }
    if (opt.requests.size() > 1 && opt.requests.size() != 2 && opt.requests.size() != 4)
        throw std::runtime_error("Supply 1, 2 or 4 prompts");
    if (opt.bench && !explicit_length) opt.tokens = 32;
    if (opt.repeats < 1 || opt.threads < 1 || opt.threads > 4 ||
        (opt.batch != 1 && opt.batch != 2 && opt.batch != 4))
        throw std::runtime_error("Expected 1-4 threads, batch 1, 2 or 4 and positive repeats");
    return opt;
}

int greedy(float* logits, const Tokenizer& tok) {
    int vocab = tok.vocab;
    tok.mask(logits);
#if PI_SDOT
    // Skip blocks that cannot beat the current best. Resolve ties in
    // vocabulary order, exactly like std::max_element.
    int best = 0;
    for (int i = 0; i < vocab; i += 32) {
        auto a = vld1q_f32(logits+i), b = vld1q_f32(logits+i+4);
        for (int j = 8; j < 32; j += 8) {
            a = vmaxq_f32(a, vld1q_f32(logits+i+j));
            b = vmaxq_f32(b, vld1q_f32(logits+i+j+4));
        }
        if (vmaxvq_f32(vmaxq_f32(a,b)) > logits[best])
            for (int j = i; j < i+32; ++j)
                if (logits[j] > logits[best]) best = j;
    }
    return best;
#else
    return static_cast<int>(std::max_element(logits, logits+vocab) - logits);
#endif
}

int sample(float* logits, const Tokenizer& tok, Sampler& sampler, std::span<const int> reply) {
    sampler.penalize(logits, reply);
    return sampler.draw(logits, greedy(logits, tok));
}

void chat(Engine& engine, Options opt) {
    const auto& tok = engine.model.tokenizer;
    const size_t context = engine.model.context;
    const Tokens prefix = tok.initial(opt.system);
    std::vector<Tokens> history;
    Session session(engine.model);
    Session* ptr = &session;
    Sampler sampler(tok.vocab, opt);
    std::string message = opt.prompt;
    if (!opt.one_shot) std::cout << "Type /help for chat controls or /settings to see current values.\n";
    while (true) {
        if (!opt.one_shot) {
            std::cout << "You: " << std::flush;
            if (!std::getline(std::cin, message) || message == "/quit") return;
            if (message == "/reset") {
                history.clear();
                session.length = 0;
                if (opt.seed) sampler.reseed();
                std::cout << "History cleared.\n";
                continue;
            }
            if (message.empty()) continue;
            if (message.starts_with("//")) message.erase(0, 1);
            else if (message.front() == '/') {
                try {
                    change_generation(opt, sampler, message, engine.model.context);
                } catch (const std::invalid_argument& e) {
                    std::cout << e.what() << '\n';
                }
                continue;
            }
        }
        if (tok.format == Format::Completion) session.length = 0;
        Tokens turn = tok.question(message);
        const size_t reply_start = turn.size();
        if (prefix.size() + turn.size() + opt.tokens > context) {
            if (opt.one_shot) throw std::runtime_error("Prompt exceeds context");
            std::cerr << "Shorten the message or reduce the reply limit.\n";
            continue;
        }
        size_t length = prefix.size() + turn.size() + opt.tokens;
        for (auto& old : history) length += old.size();
        while (length > context) {
            length -= history.front().size();
            history.erase(history.begin());
            session.length = 0;
        }
        Tokens ids = prefix;
        for (auto& old : history) ids.insert(ids.end(), old.begin(), old.end());
        ids.insert(ids.end(), turn.begin(), turn.end());
        // The existing cache is the exact prefix of these token IDs. The final
        // sampled token and the turn terminator may still need to be processed.
        engine.prefill_batch<1>(&ptr, &ids, false, session.length);
        int token = 0;
        std::cout << (tok.format == Format::Completion ? "Completion: " : "Assistant: ") << std::flush;
        for (int i = 0; i < opt.tokens; ++i) {
            if (i) engine.step<1>(&ptr, &token);
            token = sample(engine.logits, tok, sampler, std::span<const int>(turn).subspan(reply_start));
            if (tok.stop(token)) break;
            turn.push_back(token);
            std::cout << tok.pieces[token] << std::flush;
        }
        std::cout << '\n';
        if (tok.format != Format::Completion) {
            if (tok.format == Format::Qwen) {
                // Only the newest answer gets the empty thinking block. The
                // cached keys up to that insertion still describe the history.
                session.length = int(ids.size() - tok.no_think.size());
                turn.erase(turn.begin()+reply_start-tok.no_think.size(), turn.begin()+reply_start);
            }
            tok.finish(turn);
            history.push_back(std::move(turn));
        }
        if (opt.one_shot) return;
    }
}

template<int N>
void answer_batch(Engine& engine, const Options& opt) {
    const auto& tok = engine.model.tokenizer;
    const size_t context = engine.model.context;
    auto sessions = engine.sessions(N);
    Session* pointers[N];
    int ids[N];
    bool done[N] = {};
    std::array<Tokens, N> replies;
    std::array<Tokens, N> inputs;
    Sampler sampler(tok.vocab, opt);
    for (int n = 0; n < N; ++n) {
        auto& input = inputs[n];
        input = tok.initial(opt.system);
        auto turn = tok.question(opt.requests[n]);
        input.insert(input.end(), turn.begin(), turn.end());
        if (input.size() + opt.tokens > context) throw std::runtime_error("Prompt exceeds context");
        pointers[n] = &sessions[n];
    }
    engine.prefill_batch<N>(pointers, inputs.data(), opt.share);
    int remaining = N;
    for (int t = 0; t < opt.tokens && remaining; ++t) {
        if (t) engine.step<N>(pointers, ids);
        for (int n = 0; n < N; ++n) {
            if (done[n]) continue;
            ids[n] = sample(engine.logits+n*tok.vocab, tok, sampler, replies[n]);
            if (tok.stop(ids[n])) {
                done[n] = true;
                --remaining;
            } else {
                replies[n].push_back(ids[n]);
            }
        }
    }
    for (int n = 0; n < N; ++n) {
        std::cout << opt.requests[n] << "\n  ";
        for (int id : replies[n]) std::cout << tok.pieces[id];
        std::cout << '\n';
    }
}

double median(std::vector<double> times) {
    std::sort(times.begin(), times.end());
    return (times[times.size()/2] + times[(times.size()-1)/2]) * 0.5;
}

std::array<Tokens, 8> benchmark_inputs(const Tokenizer& tok) {
    std::array<Tokens, 8> inputs;
    for (size_t i = 0; i < prompts.size(); ++i) {
        inputs[i] = tok.initial(system_text);
        auto turn = tok.question(prompts[i]);
        inputs[i].insert(inputs[i].end(), turn.begin(), turn.end());
    }
    return inputs;
}

template<int N>
void benchmark(Engine& engine, const Options& opt) {
    const auto& tok = engine.model.tokenizer;
    auto inputs = benchmark_inputs(tok);
    for (const auto& prompt : inputs)
        if (prompt.size() + opt.tokens > size_t(engine.model.context)) throw std::runtime_error("Benchmark exceeds context");
    std::array<Tokens, 8> replies;
    auto sessions = engine.sessions(N);
    Session* pointers[N];
    for (int i = 0; i < N; ++i) pointers[i] = &sessions[i];
    int ids[N] = {};
    engine.step<N>(pointers, ids);
    BenchMetrics usage;
    std::vector<double> rounds, first, decode;
    for (int trial = 0; trial < opt.repeats; ++trial) {
        double elapsed = 0, decoding = 0;
        for (int i = 0; i < 8; i += N) {
            usage.begin_batch();
            auto start = Clock::now();
            engine.prefill_batch<N>(pointers, inputs.data()+i, opt.share);
            auto first_token = start;
            for (int t = 0; t < opt.tokens; ++t) {
                if (t) engine.step<N>(pointers, ids);
                for (int n = 0; n < N; ++n) {
                    ids[n] = greedy(engine.logits+n*tok.vocab, tok);
                    if (trial == 0) replies[i+n].push_back(ids[n]);
                    else if (ids[n] != replies[i+n][t]) throw std::runtime_error("Inconsistent greedy tokens");
                }
                if (!t) first_token = Clock::now();
            }
            auto finish = Clock::now();
            usage.end_batch();
            first.push_back(std::chrono::duration<double, std::milli>(first_token-start).count());
            decoding += std::chrono::duration<double>(finish-first_token).count();
            elapsed += std::chrono::duration<double>(finish-start).count();
        }
        rounds.push_back(elapsed);
        decode.push_back(decoding);
        std::cout << "Round " << trial+1 << "  " << elapsed << " s\n" << std::flush;
    }
    for (int i = 0; i < 8; ++i) {
        std::cout << prompts[i] << "\n  ";
        for (int id : replies[i]) {
            if (tok.stop(id)) break;
            std::cout << tok.pieces[id];
        }
        std::cout << "\n";
    }
    const double rate = 8.0*opt.tokens/median(rounds);
    std::cout << "batch=" << N << " threads=" << opt.threads
              << " aggregate_tok_s=" << rate << " per_stream_tok_s=" << rate/N
              << " median_first_token_ms=" << median(first);
    if (opt.tokens > 1) std::cout << " decode_only_tok_s=" << 8.0*(opt.tokens-1)/median(decode);
    usage.report(std::cout, 8.0*opt.tokens*opt.repeats, std::accumulate(rounds.begin(), rounds.end(), 0.0));
    std::cout << '\n';
}

// Exercise partial tiles, a full prompt block, a cross-block tail, and
// independent streams with both matching and divergent prefixes.
void check_prefill(Engine& engine, const Tokens& seed) {
    const int vocab = engine.model.vocab;
    std::array<Tokens, 4> prompts;
    const int lengths[] = {prompt_block+1, prompt_block-1, prompt_block, prompt_block+17};
    for (int n = 0; n < 4; ++n) {
        for (int i = 0; i < lengths[n]; ++i)
            prompts[n].push_back(seed[(i + (i < 7 ? 0 : n)) % seed.size()]);
    }

    auto sessions = engine.sessions(4);
    Session* ptrs[4];
    std::vector<float> expected(4*vocab);
    for (int n = 0; n < 4; ++n) {
        ptrs[n] = &sessions[n];
        for (int token : prompts[n]) engine.step<1>(ptrs+n, &token);
        std::copy_n(engine.logits, vocab, expected.data()+n*vocab);
    }
    auto verify = [&](int count) {
        for (int n = 0; n < count; ++n)
            if (size_t(sessions[n].length) != prompts[n].size() ||
                std::memcmp(engine.logits+n*vocab, expected.data()+n*vocab, vocab*sizeof(float)))
                throw std::runtime_error("Blocked prefill and sequential logits differ");
    };
    for (bool share : {false, true}) {
        engine.prefill_batch<4>(ptrs, prompts.data(), share);
        verify(4);
    }
    engine.prefill_batch<2>(ptrs, prompts.data(), true);
    verify(2);
    Tokens prefix(prompts[0].begin(), prompts[0].begin()+7);
    engine.prefill_batch<1>(ptrs, &prefix, false);
    engine.prefill_batch<1>(ptrs, prompts.data(), false, sessions[0].length);
    verify(1);
}

void check(Engine& engine) {
    const auto& tok = engine.model.tokenizer;
    const int vocab = tok.vocab;
    File reference("reference.bin");
    Reader reader{reference};
    unsigned count = reader.number();
    if (count < 4 || count > unsigned(engine.model.context)) throw std::runtime_error("Invalid reference");
    auto ids = reader.take<int>(count);
    Tokens prompt = tok.initial("");
    auto turn = tok.question(tok.format == Format::Tiny ? "Hello!" : "Hello! Count to 123.");
    prompt.insert(prompt.end(), turn.begin(), turn.end());
    if (prompt.size() != count || !std::equal(prompt.begin(), prompt.end(), ids))
        throw std::runtime_error("Tokenizer mismatch");
    Session session(engine.model);
    Session* ptr = &session;
    double minimum = 1;
    std::vector<float> sequential;
    for (unsigned i = 0; i < count; ++i) {
        engine.step<1>(&ptr, ids+i);
        sequential.insert(sequential.end(), engine.logits, engine.logits+vocab);
        const auto* expected = reader.take<float>(vocab);
        double dot = 0, a = 0, b = 0;
        for (int j = 0; j < vocab; ++j) {
            dot += expected[j] * engine.logits[j];
            a += expected[j] * expected[j];
            b += engine.logits[j] * engine.logits[j];
        }
        double cosine = dot / std::sqrt(a*b);
        if (!(cosine > 0.98)) throw std::runtime_error("Reference logits failed, cosine " + std::to_string(cosine));
        minimum = std::min(minimum, cosine);
    }
    auto sessions = engine.sessions(4);
    Session* batch[4];
    std::array<Tokens, 4> prefixes;
    for (int n = 0; n < 4; ++n) {
        batch[n] = &sessions[n];
        prefixes[n].assign(ids, ids+count-n);
    }
    engine.prefill_batch<4>(batch, prefixes.data(), true);
    for (int n = 0; n < 4; ++n)
        if (std::memcmp(engine.logits+n*vocab, sequential.data()+(count-n-1)*vocab, vocab*sizeof(float)))
            throw std::runtime_error("Batched and sequential logits differ");
    check_prefill(engine, prompt);
    std::cout << std::setprecision(8) << "Reference minimum logit cosine " << minimum
              << ", batched, blocked and resumed prefill match sequential logits exactly.\n";
}

int main(int argc, char** argv) {
    try {
        auto opt = parse(argc, argv);
        if (opt.help) {
            std::cout << "tinyllm [--model FILE] [--threads 1..4] [--system TEXT] [--prompt TEXT]\n"
                         "Omit --prompt for interactive chat. Supply 1, 2 or 4 prompts for one-shot mode.\n"
                         "Use --no-share-prefix for independent batched prefill.\n"
                         "Diagnostics: --check, --encode TEXT, --bench-inputs, --bench [--batch 1|2|4] [--repeats N]\n"
                         "The benchmark uses fixed greedy decoding with sampling and penalties disabled.\n\n";
            show_generation_help();
            return 0;
        }
        File file(opt.path.c_str());
        Reader reader{file};
        auto model = std::make_unique<Model>(reader);
        if (opt.tokens >= model->context) throw std::runtime_error("Reply exceeds context");
        auto engine = std::make_unique<Engine>(*model, opt.threads);
        std::cout << std::fixed << std::setprecision(2);
        if (opt.encode) {
            for (int id : model->tokenizer.encode(opt.prompt, true)) std::cout << id << ' ';
            std::cout << '\n';
        } else if (opt.bench_inputs) {
            for (const auto& prompt : benchmark_inputs(model->tokenizer)) {
                for (int id : prompt) std::cout << id << ' ';
                std::cout << '\n';
            }
        } else if (opt.check) check(*engine);
        else if (opt.bench) {
            if (opt.batch == 4) benchmark<4>(*engine, opt);
            else if (opt.batch == 2) benchmark<2>(*engine, opt);
            else benchmark<1>(*engine, opt);
        } else if (opt.requests.size() == 2) answer_batch<2>(*engine, opt);
        else if (opt.requests.size() == 4) answer_batch<4>(*engine, opt);
        else chat(*engine, opt);
    } catch (const std::exception& e) {
        std::cerr << "TinyLLM: " << e.what() << '\n';
        return 1;
    }
}
