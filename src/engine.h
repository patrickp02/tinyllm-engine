#pragma once
#include "tokenizer.h"
#include "workers.h"
#include <cmath>
#include <memory>
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
#include <arm_neon.h>
#define PI_SDOT 1
#else
#define PI_SDOT 0
#endif

constexpr int prompt_block = 48;
struct Shape {
    int dim, width, layers, kv, vocab, context;
    int query = dim, head = 64;
    bool qk_norm = false;
    constexpr float epsilon() const { return qk_norm ? 1e-6f : 1e-5f; }
};
constexpr Shape tiny{640, 1792, 20, 128, 16384, 1024};
constexpr Shape smol{576, 1536, 30, 192, 49152, 2048};
constexpr Shape smol360{960, 2560, 32, 320, 49152, 2048};
constexpr Shape qwen{1024, 3072, 28, 1024, 151936, 2048, 2048, 128, true};
constexpr int max_width = qwen.width;

struct Matrix {
    const int8_t* weights;
    const float* scales;
    Matrix(Reader& reader, int rows, int cols)
        : weights(reader.take<int8_t>(rows * cols)), scales(reader.take<float>(rows)) {}
};

struct Block {
    const float *attn_norm, *q_norm, *k_norm;
    Matrix qkv, proj;
    const float* ffn_norm;
    Matrix gate_up, down;
    Block(Reader& r, Shape s) : attn_norm(r.take<float>(s.dim)),
        q_norm(s.qk_norm ? r.take<float>(s.head) : nullptr),
        k_norm(s.qk_norm ? r.take<float>(s.head) : nullptr),
        qkv(r, s.query + 2*s.kv, s.dim), proj(r, s.dim, s.query), ffn_norm(r.take<float>(s.dim)),
        gate_up(r, 2*s.width, s.dim), down(r, s.dim, s.width) {}
};

struct Model : Shape {
    const bool rotate_inputs;
    const float *embedding, *cosine, *sine;
    std::vector<Block> blocks;
    const float* norm;
    Matrix output;
    Tokenizer tokenizer;

    struct Header { Shape shape; Format format; bool shared, rotate; };
    static Header header(Reader& r) {
        const auto* h = r.take<uint8_t>(64);
        if (!std::memcmp(h, "TINYPI01", 8)) return {tiny, Format::Tiny, false, false};
        if (h[8] <= 1 && h[9] <= 1 && h[10] <= 1) {
            const auto format = h[8] ? Format::ChatML : Format::Completion;
            if (!std::memcmp(h, "SMOLPI01", 8)) return {smol, format, bool(h[9]), bool(h[10])};
            if (!std::memcmp(h, "SMOLPI02", 8)) return {smol360, format, bool(h[9]), bool(h[10])};
            if (!std::memcmp(h, "QWENPI01", 8) && h[8])
                return {qwen, Format::Qwen, bool(h[9]), bool(h[10])};
        }
        throw std::runtime_error("Wrong model format");
    }
    static std::vector<Block> read_blocks(Reader& r, Shape s) {
        std::vector<Block> blocks;
        for (int i = 0; i < s.layers; ++i) blocks.emplace_back(r, s);
        return blocks;
    }
    explicit Model(Reader& r) : Model(r, header(r)) {}
    Model(Reader& r, Header h) : Shape(h.shape), rotate_inputs(h.rotate),
        embedding(h.shared ? nullptr : r.take<float>(vocab * dim)),
        cosine(r.take<float>(context * (head/2))), sine(r.take<float>(context * (head/2))), blocks(read_blocks(r, h.shape)),
        norm(r.take<float>(dim)), output(r, vocab, dim), tokenizer(r, vocab, h.format) {
        if (r.offset != r.file.size) throw std::runtime_error("Unexpected export length");
    }

    void lookup(int id, float* dst) const {
        if (embedding) {
            std::copy_n(embedding + id*dim, dim, dst);
            return;
        }
        // One 16-byte lane per 64-byte output tile belongs to this token.
        const auto* row = output.weights + (id / 4)*4*dim + (id % 4)*16;
        float scale = output.scales[id];
        for (int i = 0; i < dim; i += 16, row += 64)
            for (int j = 0; j < 16; ++j) dst[i+j] = row[j] * scale;
    }
};

inline void normalize(const float* x, const float* weights, float* out, int dim, float eps) {
    float sum = 0;
#if PI_SDOT
    float32x4_t acc = vdupq_n_f32(0);
    for (int i = 0; i < dim; i += 4) {
        auto v = vld1q_f32(x+i);
        acc = vfmaq_f32(acc, v, v);
    }
    sum = vaddvq_f32(acc);
#else
    for (int i = 0; i < dim; ++i) sum += x[i]*x[i];
#endif
    float scale = 1.f / std::sqrt(sum / dim + eps);
    for (int i = 0; i < dim; ++i) out[i] = x[i] * scale * weights[i];
}

inline float quantize(const float* x, int8_t* q, int cols) {
    float peak = 0;
#if PI_SDOT
    auto maximum = vdupq_n_f32(0);
    for (int c = 0; c < cols; c += 4)
        maximum = vmaxq_f32(maximum, vabsq_f32(vld1q_f32(x+c)));
    peak = vmaxvq_f32(maximum);
#else
    for (int c = 0; c < cols; ++c) peak = std::max(peak, std::abs(x[c]));
#endif
    float scale = peak ? peak / 127.f : 1.f;
#if PI_SDOT
    auto divisor = vdupq_n_f32(scale);
    for (int i = 0; i < cols; i += 8) {
        auto a = vcvtnq_s32_f32(vdivq_f32(vld1q_f32(x+i), divisor));
        auto b = vcvtnq_s32_f32(vdivq_f32(vld1q_f32(x+i+4), divisor));
        vst1_s8(q+i, vqmovn_s16(vcombine_s16(vmovn_s32(a), vmovn_s32(b))));
    }
#else
    for (int i = 0; i < cols; ++i) q[i] = static_cast<int8_t>(std::nearbyint(x[i] / scale));
#endif
    return scale;
}

// Each cache line holds four rows of 16 weights. Load it once for all active tokens.
template<int N>
inline void dot_tile(const Matrix& m, int row, int cols, const int8_t (*q)[max_width],
                     const float* scales, float* out, int rows) {
    const int8_t* w = m.weights + row * cols;
#if PI_SDOT
    int32x4_t sums[N][4] = {};
    for (int c = 0; c < cols; c += 16, w += 64) {
        int8x16_t a[N];
        for (int n = 0; n < N; ++n) a[n] = vld1q_s8(q[n]+c);
        for (int j = 0; j < 4; ++j) {
            auto v = vld1q_s8(w + j*16);
            for (int n = 0; n < N; ++n) sums[n][j] = vdotq_s32(sums[n][j], v, a[n]);
        }
    }
    for (int n = 0; n < N; ++n) {
        auto lo = vpaddq_s32(sums[n][0], sums[n][1]);
        auto hi = vpaddq_s32(sums[n][2], sums[n][3]);
        auto dots = vcvtq_f32_s32(vpaddq_s32(lo, hi));
        vst1q_f32(out + n*rows + row, vmulq_f32(vmulq_n_f32(dots, scales[n]), vld1q_f32(m.scales+row)));
    }
#else
    int sums[N][4] = {};
    for (int c = 0; c < cols; c += 16, w += 64)
        for (int n = 0; n < N; ++n)
            for (int j = 0; j < 4; ++j)
                for (int k = 0; k < 16; ++k)
                    sums[n][j] += int(w[j*16+k]) * q[n][c+k];
    for (int n = 0; n < N; ++n)
        for (int j = 0; j < 4; ++j)
            out[n*rows+row+j] = (sums[n][j] * scales[n]) * m.scales[row+j];
#endif
}

// A 64-point Walsh-Hadamard transform is its own inverse after scaling
// by 1/8. Rotating both sides preserves each dot product before quantization.
template<int stride>
inline void butterfly(float* x) {
    for (int i = 0; i < 64; i += 2*stride)
        for (int j = i; j < i+stride; ++j) {
            float a = x[j], b = x[j+stride];
            x[j] = a + b;
            x[j+stride] = a - b;
        }
}

inline void hadamard(float* x, int size) {
    for (int i = 0; i < size; i += 64) {
        butterfly<1>(x+i);
        butterfly<2>(x+i);
        butterfly<4>(x+i);
        butterfly<8>(x+i);
        butterfly<16>(x+i);
        butterfly<32>(x+i);
        for (int j = i; j < i+64; ++j) x[j] *= 0.125f;
    }
}

// N is fixed during decoding. N == 0 handles a variable-size prompt block.
// Each worker uses a weight tile for every group of four tokens while the
// tile is still hot, including a two- or one-token tail without padding.
template<int N>
void project(const Matrix& m, int rows, int cols, float* input, float* output, Workers& team,
             bool transform = false, int count = N) {
    constexpr int capacity = N ? N : prompt_block;
    alignas(64) int8_t q[capacity][max_width];
    float scales[capacity];
    auto prepare = [&](int n) {
        if (transform) hadamard(input+n*cols, cols);
        scales[n] = quantize(input+n*cols, q[n], cols);
    };
    if constexpr (N == 1 || N == 2) {
        for (int i = 0; i < N; ++i) prepare(i);
    } else {
        team.each(count, prepare);
    }
    auto stripe = [&](int begin, int end) {
        for (int tile = begin; tile < end; ++tile) {
            if constexpr (N) {
                dot_tile<N>(m, tile*4, cols, q, scales, output, rows);
            } else {
                int i = 0;
                for (; i+4 <= count; i += 4)
                    dot_tile<4>(m, tile*4, cols, q+i, scales+i, output+i*rows, rows);
                if (i+2 <= count) {
                    dot_tile<2>(m, tile*4, cols, q+i, scales+i, output+i*rows, rows);
                    i += 2;
                }
                if (i < count)
                    dot_tile<1>(m, tile*4, cols, q+i, scales+i, output+i*rows, rows);
            }
        }
    };
    // Give each worker multiples of a full output cache line.
    if constexpr (N) team.distribute(rows/4, 12, stripe);
    else team.run(rows/4, stripe);
}

template<int head>
inline void rotate(float* x, int size, const float* cosine, const float* sine) {
    constexpr int half = head/2;
    for (int base = 0; base < size; base += head) {
        float* p = x+base;
#if PI_SDOT
        for (int i = 0; i < half; i += 4) {
            auto a = vld1q_f32(p+i), b = vld1q_f32(p+i+half);
            auto cs = vld1q_f32(cosine+i), sn = vld1q_f32(sine+i);
            vst1q_f32(p+i, vsubq_f32(vmulq_f32(a,cs), vmulq_f32(b,sn)));
            vst1q_f32(p+i+half, vaddq_f32(vmulq_f32(b,cs), vmulq_f32(a,sn)));
        }
#else
        for (int i = 0; i < half; ++i) {
            float a = p[i], b = p[i+half];
            p[i] = a*cosine[i] - b*sine[i];
            p[i+half] = b*cosine[i] + a*sine[i];
        }
#endif
    }
}

// The optional half cache only rounds stored keys and values. Attention
// accumulates in float in both builds. Model files are interchangeable.
#if defined(TINYLLM_FP16_KV)
#if !PI_SDOT
#error TINYLLM_FP16_KV requires the AArch64 dot-product build
#endif
using CacheValue = float16_t;
inline float32x4_t load_cache(const CacheValue* p) { return vcvt_f32_f16(vld1_f16(p)); }
#else
using CacheValue = float;
#if PI_SDOT
inline float32x4_t load_cache(const CacheValue* p) { return vld1q_f32(p); }
#endif
#endif

struct Session {
    std::unique_ptr<CacheValue[]> cache;
    explicit Session(const Shape& shape) {
        cache.reset(new CacheValue[2 * shape.kv * shape.layers * shape.context]);
    }
    int length = 0;
};

template<Shape S>
inline void store_kv(float* qkv, CacheValue* history, int pos, const Model& model, const Block& block) {
    constexpr int head = S.head, dim = S.query, kv = S.kv;
    const auto* cs = model.cosine + pos*(head/2);
    const auto* sn = model.sine + pos*(head/2);
    if constexpr (S.qk_norm) {
        for (int i = 0; i < dim + kv; i += head)
            normalize(qkv+i, i < dim ? block.q_norm : block.k_norm, qkv+i, head, S.epsilon());
    }
    rotate<head>(qkv, dim, cs, sn);
    rotate<head>(qkv + dim, kv, cs, sn);
    auto* dst = history + pos*2*kv;
#if defined(TINYLLM_FP16_KV)
    for (int i = 0; i < 2*kv; i += 4)
        vst1_f16(dst+i, vcvt_f16_f32(vld1q_f32(qkv+dim+i)));
#else
    std::copy_n(qkv+dim, 2*kv, dst);
#endif
}

template<int dim, int kv, int context, int head = 64>
inline void attention(const float* qkv, const CacheValue* history, int pos, float* out,
                      int begin = 0, int end = dim/head) {
    float scores[context];
    for (int h = begin; h < end; ++h) {
        const float* q = qkv + h*head;
        const int group = (h / (dim/kv)) * head;
        float peak = -INFINITY;
        for (int t = 0; t <= pos; ++t) {
            const CacheValue* k = history + t*2*kv + group;
            float sum = 0;
#if PI_SDOT
            auto acc = vdupq_n_f32(0);
            for (int j = 0; j < head; j += 4)
                acc = vfmaq_f32(acc, load_cache(k+j), vld1q_f32(q+j));
            sum = vaddvq_f32(acc);
#else
            for (int j = 0; j < head; ++j) sum += q[j]*k[j];
#endif
            scores[t] = sum * (1.f / std::sqrt(float(head)));
            peak = std::max(peak, scores[t]);
        }
        float total = 0;
        for (int t = 0; t <= pos; ++t) {
            scores[t] = std::exp(scores[t] - peak);
            total += scores[t];
        }
        float* dst = out + h*head;
        std::fill_n(dst, head, 0.f);
        for (int t = 0; t <= pos; ++t) {
            const CacheValue* v = history + t*2*kv + kv + group;
            float a = scores[t] / total;
#if defined(TINYLLM_FP16_KV)
            for (int j = 0; j < head; j += 4)
                vst1q_f32(dst+j, vaddq_f32(vld1q_f32(dst+j), vmulq_n_f32(load_cache(v+j), a)));
#else
            for (int j = 0; j < head; ++j) dst[j] += a * v[j];
#endif
        }
    }
}

#if PI_SDOT && !defined(TINYLLM_NO_TILE)
// Four adjacent queries in the same session share one traversal of each
// head's history. Preserve the scalar kernel's accumulation order.
template<int dim, int kv, int context, int head = 64>
inline void attention_four(const float* qkv, const CacheValue* history, int pos, float* out) {
    constexpr int stride = dim+2*kv;
    alignas(64) float scores[4][context];
    for (int h = 0; h < dim/head; ++h) {
        const int group = h / (dim/kv) * head;
        const float* q = qkv + h*head;
        float peaks[4] = {-INFINITY,-INFINITY,-INFINITY,-INFINITY};
        for (int t = 0; t <= pos+3; ++t) {
            const auto* k = history + t*2*kv + group;
            float32x4_t acc[4] = {};
            for (int j = 0; j < head; j += 4) {
                auto key = load_cache(k+j);
                for (int i = 0; i < 4; ++i)
                    acc[i] = vfmaq_f32(acc[i], key, vld1q_f32(q+i*stride+j));
            }
            for (int i = 0; i < 4; ++i) {
                float score = vaddvq_f32(acc[i]) * (1.f / std::sqrt(float(head)));
                scores[i][t] = score;
                if (t <= pos+i) peaks[i] = std::max(peaks[i], score);
            }
        }
        float total[4] = {};
        for (int i = 0; i < 4; ++i) {
            for (int t = 0; t <= pos+i; ++t) {
                scores[i][t] = std::exp(scores[i][t] - peaks[i]);
                total[i] += scores[i][t];
            }
            // Mask future keys out of both the denominator and weighted sum.
            for (int t = pos+i+1; t <= pos+3; ++t) scores[i][t] = 0.f;
            std::fill_n(out+i*dim+h*head, head, 0.f);
        }
        for (int t = 0; t <= pos+3; ++t) {
            const auto* v = history + t*2*kv + kv + group;
            float32x4_t a = vdivq_f32(float32x4_t{scores[0][t], scores[1][t], scores[2][t], scores[3][t]},
                                      vld1q_f32(total));
            float* dst = out+h*head;
            for (int j = 0; j < head; j += 4) {
                auto val = load_cache(v+j);
                for (int i = 0; i < 4; ++i) {
                    auto* d = dst+i*dim+j;
                    vst1q_f32(d, vaddq_f32(vld1q_f32(d), vmulq_n_f32(val, a[i])));
                }
            }
        }
    }
}
#endif

// Decode up to four independent streams, or prefill a block of positions
// from one or more streams without computing unused vocabulary logits.
struct Engine {
    const Model& model;
    Workers team;
    Engine(const Model& m, int threads) : model(m), team(threads) {}
    static constexpr int max_dim = qwen.dim, max_query = qwen.query, max_vocab = qwen.vocab;
    static constexpr int max_qkv = qwen.query + 2*qwen.kv;
    alignas(64) float x[prompt_block*max_dim], temp[prompt_block*max_query], y[prompt_block*max_dim];
    alignas(64) float qkv[prompt_block*max_qkv], gates[prompt_block*2*max_width], hidden[prompt_block*max_width];
    alignas(64) float last[4*max_dim];
    alignas(64) float logits[4*max_vocab];

    template<int N>
    void step(Session** sessions, const int* ids) {
        static_assert(N == 1 || N == 2 || N == 4);
        dispatch<N>(sessions, ids, N);
    }

private:
    template<int N>
    void dispatch(Session** sessions, const int* ids, int count) {
        if (model.tokenizer.format == Format::Tiny) forward<N, tiny>(sessions, ids, count);
        else if (model.qk_norm) forward<N, qwen>(sessions, ids, count);
        else if (model.dim == smol360.dim) forward<N, smol360>(sessions, ids, count);
        else forward<N, smol>(sessions, ids, count);
    }

    template<int N, Shape S>
    void forward(Session** sessions, const int* ids, int count) {
        constexpr int dim = S.dim, width = S.width, kv = S.kv, context = S.context;
        constexpr int query = S.query, head = S.head, stride = query+2*kv;
        static_assert(dim <= max_dim && query <= max_query && stride <= max_qkv && width <= max_width);
        static_assert(S.vocab <= max_vocab && S.vocab%32 == 0 && width%64 == 0 && dim%64 == 0);
        static_assert(query%64 == 0 && query%kv == 0 && kv%head == 0 && head%8 == 0);
        int positions[prompt_block];
        for (int n = 0; n < count; ++n) {
            if (sessions[n]->length >= context || ids[n] < 0 || ids[n] >= S.vocab)
                throw std::runtime_error("Invalid token or context overflow");
            positions[n] = sessions[n]->length++;
            model.lookup(ids[n], x+n*dim);
        }
        for (int l = 0; l < S.layers; ++l) {
            const auto& b = model.blocks[l];
            auto history = [&](int n) { return sessions[n]->cache.get()+l*context*2*kv; };
            for (int i = 0; i < count*dim; i += dim) normalize(x+i, b.attn_norm, temp+i, dim, S.epsilon());
            project<N>(b.qkv, stride, dim, temp, qkv, team, model.rotate_inputs, count);
            // Populate every key/value first. Queries can then run in parallel
            // because each one reads only through its own causal position.
            for (int n = 0; n < count; ++n)
                store_kv<S>(qkv+n*stride, history(n), positions[n], model, b);
#if PI_SDOT && !defined(TINYLLM_NO_TILE)
            if (!N && count >= 4 && positions[0] >= 48) {
                team.each((count+3)/4, [&](int block) {
                    int n = block*4;
                    if (n+3 < count && sessions[n] == sessions[n+3] && positions[n+3] == positions[n]+3) {
                        attention_four<query, kv, context, head>(qkv+n*stride, history(n), positions[n], temp+n*query);
                    } else {
                        for (int i = n; i < std::min(count,n+4); ++i)
                            attention<query, kv, context, head>(qkv+i*stride, history(i), positions[i], temp+i*query);
                    }
                });
            } else
#endif
#if !defined(TINYLLM_NO_HEADS)
            // A single decode position otherwise leaves the other cores idle.
            if (count < 4 && positions[0] >= 64) {
                constexpr int heads = query/head;
                team.run(count*heads, [&](int begin, int end) {
                    while (begin < end) {
                        int n = begin / heads;
                        int next = std::min(end, (n+1)*heads);
                        attention<query, kv, context, head>(qkv+n*stride, history(n), positions[n],
                                                    temp+n*query, begin-n*heads, next-n*heads);
                        begin = next;
                    }
                });
            } else
#endif
            {
                team.each(count, [&](int n) {
                    attention<query, kv, context, head>(qkv+n*stride, history(n), positions[n], temp+n*query);
                });
            }
            project<N>(b.proj, dim, query, temp, y, team, model.rotate_inputs, count);
            for (int i = 0; i < count*dim; ++i) x[i] += y[i];
            for (int i = 0; i < count*dim; i += dim) normalize(x+i, b.ffn_norm, temp+i, dim, S.epsilon());
            project<N>(b.gate_up, 2*width, dim, temp, gates, team, model.rotate_inputs, count);
            // Even a single decoding stream has enough SwiGLU work for
            // all cores. Split at 64-channel boundaries within each token.
            team.each(count*(width/64), [&](int block) {
                int n = block / (width/64);
                const float* gate = gates + n*width + block*64;
                for (int j = 0; j < 64; ++j)
                    hidden[block*64+j] = gate[j] / (1.f + std::exp(-gate[j])) * gate[j+width];
            });
            project<N>(b.down, dim, width, hidden, y, team, model.rotate_inputs, count);
            for (int i = 0; i < count*dim; ++i) x[i] += y[i];
        }
        if constexpr (N) emit<N>(x);
    }

    template<int N>
    void emit(const float* states) {
        for (int i = 0; i < N*model.dim; i += model.dim) {
            normalize(states+i, model.norm, temp+i, model.dim, model.epsilon());
        }
        project<N>(model.output, model.vocab, model.dim, temp, logits, team);
    }

public:
    std::vector<Session> sessions(int count) const {
        std::vector<Session> result;
        for (int i = 0; i < count; ++i) result.emplace_back(model);
        return result;
    }

    // Include each prompt's last token in the block. Keep just its final
    // hidden state for the vocabulary projection rather than running the
    // entire network again for the first decision.
    template<int N>
    void prefill_batch(Session** batch, const Tokens* inputs, bool share, int cached = 0) {
        static_assert(N == 1 || N == 2 || N == 4);
        if (cached < 0 || cached > batch[0]->length || (N > 1 && cached))
            throw std::runtime_error("Invalid cached prefix");
        Session* pending[prompt_block];
        int tokens[prompt_block], final_index[prompt_block], count = 0;
        auto flush = [&] {
            if (!count) return;
            dispatch<0>(pending, tokens, count);
            for (int i = 0; i < count; ++i)
                if (final_index[i] >= 0)
                    std::copy_n(x+i*model.dim, model.dim, last+final_index[i]*model.dim);
            count = 0;
        };
        for (int n = 0; n < N; ++n) {
            auto& session = *batch[n];
            session.length = cached;
            if (inputs[n].size() <= size_t(cached) || inputs[n].size() > size_t(model.context))
                throw std::runtime_error("Invalid prefill length");
            if (share && n) {
                // Leave at least the last token to generate its hidden state.
                int limit = std::min(inputs[0].size(), inputs[n].size()-1);
                while (session.length < limit && inputs[0][session.length] == inputs[n][session.length])
                    ++session.length;
                for (int l = 0; l < model.layers && session.length; ++l) {
                    int offset = l * model.context * 2 * model.kv;
                    std::copy_n(batch[0]->cache.get()+offset, session.length * 2 * model.kv,
                                session.cache.get()+offset);
                }
            }
            // Pack disjoint suffixes together, retaining per-session positions.
            for (size_t i = session.length; i < inputs[n].size(); ++i) {
                pending[count] = &session;
                final_index[count] = i+1 == inputs[n].size() ? n : -1;
                tokens[count++] = inputs[n][i];
                if (count == prompt_block) flush();
            }
            if (share && !n && N > 1) flush();
        }
        flush();
        emit<N>(last);
    }
};
