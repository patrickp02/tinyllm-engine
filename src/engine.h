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

constexpr int head = 64;
struct Shape {
    int dim, width, layers, kv, vocab, context;
};
constexpr Shape tiny{640, 1792, 20, 128, 16384, 1024};
constexpr Shape smol{576, 1536, 30, 192, 49152, 2048};
constexpr int max_width = std::max(tiny.width, smol.width);

struct Matrix {
    const int8_t* weights;
    const float* scales;
    Matrix(Reader& reader, int rows, int cols)
        : weights(reader.take<int8_t>(rows * cols)), scales(reader.take<float>(rows)) {}
};

struct Block {
    const float* attn_norm;
    Matrix qkv, proj;
    const float* ffn_norm;
    Matrix gate_up, down;
    Block(Reader& r, int dim, int kv, int width) : attn_norm(r.take<float>(dim)), qkv(r, dim + 2*kv, dim),
        proj(r, dim, dim), ffn_norm(r.take<float>(dim)), gate_up(r, 2*width, dim), down(r, dim, width) {}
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
        if (!std::memcmp(h, "SMOLPI01", 8) && h[8] <= 1 && h[9] <= 1 && h[10] <= 1)
            return {smol, h[8] ? Format::ChatML : Format::Completion, bool(h[9]), bool(h[10])};
        throw std::runtime_error("Wrong model format");
    }
    static std::vector<Block> read_blocks(Reader& r, Shape s) {
        std::vector<Block> blocks;
        for (int i = 0; i < s.layers; ++i) blocks.emplace_back(r, s.dim, s.kv, s.width);
        return blocks;
    }
    explicit Model(Reader& r) : Model(r, header(r)) {}
    Model(Reader& r, Header h) : Shape(h.shape), rotate_inputs(h.rotate),
        embedding(h.shared ? nullptr : r.take<float>(vocab * dim)),
        cosine(r.take<float>(context * 32)), sine(r.take<float>(context * 32)), blocks(read_blocks(r, h.shape)),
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

template<int dim>
inline void normalize(const float* x, const float* weights, float* out) {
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
    float scale = 1.f / std::sqrt(sum / dim + 1e-5f);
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
inline void dot_tile(const Matrix& m, int row, int cols, const int8_t (&q)[N][max_width],
                     const float (&scales)[N], float* out, int rows) {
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

template<int N>
void project(const Matrix& m, int rows, int cols, float* input, float* output, Workers& team,
             bool transform = false) {
    if (transform) hadamard(input, N*cols);
    alignas(64) int8_t q[N][max_width];
    float scales[N];
    for (int n = 0; n < N; ++n) scales[n] = quantize(input+n*cols, q[n], cols);
    team.run(rows / 4, [&](int begin, int end) {
        for (int tile = begin; tile < end; ++tile)
            dot_tile<N>(m, tile*4, cols, q, scales, output, rows);
    });
}

inline void rotate(float* x, int size, const float* cosine, const float* sine) {
    for (int base = 0; base < size; base += head) {
        float* p = x+base;
#if PI_SDOT
        for (int i = 0; i < 32; i += 4) {
            auto a = vld1q_f32(p+i), b = vld1q_f32(p+i+32);
            auto cs = vld1q_f32(cosine+i), sn = vld1q_f32(sine+i);
            vst1q_f32(p+i, vsubq_f32(vmulq_f32(a,cs), vmulq_f32(b,sn)));
            vst1q_f32(p+i+32, vaddq_f32(vmulq_f32(b,cs), vmulq_f32(a,sn)));
        }
#else
        for (int i = 0; i < 32; ++i) {
            float a = p[i], b = p[i+32];
            p[i] = a*cosine[i] - b*sine[i];
            p[i+32] = b*cosine[i] + a*sine[i];
        }
#endif
    }
}

struct Session {
    std::unique_ptr<float[]> cache;
    explicit Session(const Shape& shape) {
        cache.reset(new float[2 * shape.kv * shape.layers * shape.context]);
    }
    int length = 0;
};

template<int dim, int kv, int context>
inline void attention(float* qkv, float* history, int pos, float* out, const Model& model) {
    const auto* cs = model.cosine + pos*32;
    const auto* sn = model.sine + pos*32;
    rotate(qkv, dim, cs, sn);
    rotate(qkv + dim, kv, cs, sn);
    std::copy_n(qkv + dim, kv, history + pos*2*kv);
    std::copy_n(qkv + dim + kv, kv, history + pos*2*kv + kv);
    float scores[context];
    for (int h = 0; h < dim/head; ++h) {
        const float* q = qkv + h*head;
        const int group = (h / (dim/kv)) * head;
        float peak = -INFINITY;
        for (int t = 0; t <= pos; ++t) {
            const float* k = history + t*2*kv + group;
            float sum = 0;
#if PI_SDOT
            auto acc = vdupq_n_f32(0);
            for (int j = 0; j < head; j += 4)
                acc = vfmaq_f32(acc, vld1q_f32(k+j), vld1q_f32(q+j));
            sum = vaddvq_f32(acc);
#else
            for (int j = 0; j < head; ++j) sum += q[j]*k[j];
#endif
            scores[t] = sum * 0.125f;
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
            const float* v = history + t*2*kv + kv + group;
            float a = scores[t] / total;
            for (int j = 0; j < head; ++j) dst[j] += a * v[j];
        }
    }
}

// A batch can represent independent sessions or successive prompt positions.
// Attention visits the latter in causal order before advancing the next layer.
struct Engine {
    const Model& model;
    Workers team;
    Engine(const Model& m, int threads) : model(m), team(threads) {}
    static constexpr int max_dim = std::max(tiny.dim, smol.dim);
    static constexpr int max_qkv = std::max(tiny.dim + 2*tiny.kv, smol.dim + 2*smol.kv);
    alignas(64) float x[4*max_dim], temp[4*max_dim], y[4*max_dim], qkv[4*max_qkv];
    alignas(64) float gates[4*2*max_width], hidden[4*max_width], logits[4*std::max(tiny.vocab, smol.vocab)];

    template<int N>
    void step(Session** sessions, const int* ids, bool need_logits) {
        if (model.tokenizer.format == Format::Tiny) forward<N, tiny>(sessions, ids, need_logits);
        else forward<N, smol>(sessions, ids, need_logits);
    }

    // Specialize the inner loops for both shapes, including the GQA group size.
    template<int N, Shape S>
    void forward(Session** sessions, const int* ids, bool need_logits) {
        constexpr int dim = S.dim, width = S.width, kv = S.kv, context = S.context, vocab = S.vocab;
        int positions[N];
        for (int n = 0; n < N; ++n) {
            if (sessions[n]->length >= context || ids[n] < 0 || ids[n] >= vocab)
                throw std::runtime_error("Invalid token or context overflow");
            positions[n] = sessions[n]->length++;
            model.lookup(ids[n], x+n*dim);
        }
        for (int l = 0; l < S.layers; ++l) {
            const auto& b = model.blocks[l];
            for (int i = 0; i < N*dim; i += dim) normalize<dim>(x+i, b.attn_norm, temp+i);
            project<N>(b.qkv, dim+2*kv, dim, temp, qkv, team, model.rotate_inputs);
            for (int n = 0; n < N; ++n)
                attention<dim, kv, context>(qkv+n*(dim+2*kv), sessions[n]->cache.get()+l*context*2*kv, positions[n], temp+n*dim, model);
            project<N>(b.proj, dim, dim, temp, y, team, model.rotate_inputs);
            for (int i = 0; i < N*dim; ++i) x[i] += y[i];
            for (int i = 0; i < N*dim; i += dim) normalize<dim>(x+i, b.ffn_norm, temp+i);
            project<N>(b.gate_up, 2*width, dim, temp, gates, team, model.rotate_inputs);
            for (int n = 0; n < N; ++n) {
                const float* gate = gates + n*2*width;
                for (int j = 0; j < width; ++j)
                    hidden[n*width+j] = gate[j] / (1.f + std::exp(-gate[j])) * gate[j+width];
            }
            project<N>(b.down, dim, width, hidden, y, team, model.rotate_inputs);
            for (int i = 0; i < N*dim; ++i) x[i] += y[i];
        }
        if (need_logits) {
            for (int i = 0; i < N*dim; i += dim) normalize<dim>(x+i, model.norm, temp+i);
            project<N>(model.output, vocab, dim, temp, logits, team);
        }
    }

    std::vector<Session> sessions(int count) const {
        std::vector<Session> result;
        for (int i = 0; i < count; ++i) result.emplace_back(model);
        return result;
    }

    // Copy only complete, identical prompt positions. The last token of each
    // prompt still runs through the batched output projection.
    void prefill_batch(std::vector<Session>& batch, const Tokens* inputs, int* ids, bool share) {
        for (size_t n = 0; n < batch.size(); ++n) {
            auto& session = batch[n];
            session.length = 0;
            if (share && n) {
                int limit = std::min(inputs[0].size(), inputs[n].size()) - 1;
                while (session.length < limit && inputs[0][session.length] == inputs[n][session.length])
                    ++session.length;
                for (int l = 0; l < model.layers && session.length; ++l) {
                    int offset = l * model.context * 2 * model.kv;
                    std::copy_n(batch[0].cache.get()+offset, session.length * 2 * model.kv,
                                session.cache.get()+offset);
                }
            }
            prefill(session, inputs[n], session.length);
            ids[n] = inputs[n].back();
        }
    }

    void prefill(Session& session, const Tokens& prompt, size_t begin = 0) {
        Session* repeat[4] = {&session, &session, &session, &session};
        while (begin + 4 < prompt.size()) {
            step<4>(repeat, prompt.data()+begin, false);
            begin += 4;
        }
        if (begin + 2 < prompt.size()) {
            step<2>(repeat, prompt.data()+begin, false);
            begin += 2;
        }
        while (begin + 1 < prompt.size()) {
            step<1>(repeat, prompt.data()+begin, false);
            ++begin;
        }
    }
};
