#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>
#ifdef __linux__
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

using Tokens = std::vector<int>;
enum class Format { Tiny, ChatML, Completion, Qwen };

struct File {
    const char* data;
    size_t size;
#ifdef __linux__
    explicit File(const char* path) {
        int fd = open(path, O_RDONLY);
        if (fd < 0) throw std::runtime_error(std::string("Cannot open ") + path);
        struct stat st{};
        if (fstat(fd, &st) || st.st_size <= 0) {
            close(fd);
            throw std::runtime_error("Invalid model file");
        }
        size = st.st_size;
        data = static_cast<const char*>(mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0));
        close(fd);
        if (data == MAP_FAILED) throw std::runtime_error("Cannot map model");
    }
    ~File() { munmap(const_cast<char*>(data), size); }
#else
    std::vector<char> bytes;
    explicit File(const char* path) {
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        if (!in) throw std::runtime_error(std::string("Cannot open ") + path);
        size = static_cast<size_t>(in.tellg());
        bytes.resize(size);
        data = bytes.data();
        in.seekg(0);
        if (!in.read(bytes.data(), size)) throw std::runtime_error("Model read failed");
    }
#endif
    File(const File&) = delete;
    File& operator=(const File&) = delete;
};

struct Reader {
    const File& file;
    size_t offset = 0;
    template<class T> const T* take(size_t count) {
        if (count > (file.size - offset) / sizeof(T)) throw std::runtime_error("Truncated export");
        auto ptr = reinterpret_cast<const T*>(file.data + offset);
        offset += count * sizeof(T);
        return ptr;
    }
    uint32_t number() {
        uint32_t n;
        std::memcpy(&n, take<char>(4), 4);
        return n;
    }
};

class Tokenizer {
    struct Merge { unsigned rank; int id; };
    // Qwen's vocabulary exceeds 65536. A 32-bit packed key aliases pairs.
    std::unordered_map<uint64_t, Merge> merges;
    std::unordered_map<unsigned, unsigned> classes;
    std::unordered_map<unsigned, std::vector<unsigned>> decompositions;
    std::unordered_map<uint64_t, unsigned> compositions;

    static uint64_t key(unsigned a, unsigned b) { return (uint64_t(a) << 32) | b; }

    void load_nfc(Reader& reader) {
        for (unsigned i = reader.number(); i; --i) {
            unsigned cp = reader.number();
            classes.emplace(cp, reader.number());
        }
        for (unsigned i = reader.number(); i; --i) {
            unsigned cp = reader.number();
            auto& sequence = decompositions[cp];
            unsigned len = reader.number();
            if (!len || len > 4) throw std::runtime_error("Bad canonical decomposition");
            for (unsigned j = 0; j < len; ++j) sequence.push_back(reader.number());
        }
        for (unsigned i = reader.number(); i; --i) {
            unsigned a = reader.number(), b = reader.number();
            compositions.emplace(key(a, b), reader.number());
        }
    }

    std::string nfc(const std::string& text) const {
        // Work on codepoints only for non-ASCII text. Tables are emitted
        // with the model, including algorithmic Hangul pairs.
        std::vector<unsigned> cps;
        auto cc = [&](unsigned cp) {
            auto it = classes.find(cp);
            return it == classes.end() ? 0u : it->second;
        };
        for (size_t i = 0; i < text.size();) {
            unsigned cp = (unsigned char)text[i++];
            if (cp >= 128) {
                int extra = cp >= 240 ? 3 : cp >= 224 ? 2 : 1;
                cp &= 63 >> extra;
                while (extra-- && i < text.size() && (text[i] & 192) == 128)
                    cp = (cp << 6) | (text[i++] & 63);
            }
            auto it = decompositions.find(cp);
            if (it == decompositions.end()) cps.push_back(cp);
            else cps.insert(cps.end(), it->second.begin(), it->second.end());
        }
        for (size_t i = 0; i < cps.size();) {
            if (!cc(cps[i])) { ++i; continue; }
            auto start = i++;
            while (i < cps.size() && cc(cps[i])) ++i;
            std::stable_sort(cps.begin()+start, cps.begin()+i, [&](auto a, auto b) { return cc(a) < cc(b); });
        }
        size_t written = 0, starter = 0;
        unsigned last = 0;
        for (unsigned cp : cps) {
            unsigned order = cc(cp);
            if (written && (!last || last < order)) {
                auto it = compositions.find(key(cps[starter], cp));
                if (it != compositions.end()) {
                    cps[starter] = it->second;
                    continue;
                }
            }
            if (!order) starter = written;
            cps[written++] = cp;
            last = order;
        }
        std::string result;
        for (size_t i = 0; i < written; ++i) {
            auto cp = cps[i];
            int extra = cp < 128 ? 0 : cp < 2048 ? 1 : cp < 65536 ? 2 : 3;
            result += char((extra ? (0xff << (7-extra)) : 0) | (cp >> (6*extra)));
            while (extra) result += char(128 | ((cp >> (6*--extra)) & 63));
        }
        return result;
    }

    std::array<int, 256> alphabet{};
    std::vector<std::pair<unsigned, unsigned>> ranges;

    unsigned kind(unsigned cp) const {
        auto it = std::upper_bound(ranges.begin(), ranges.end(), cp,
            [](unsigned v, const auto& item) { return v < item.first; });
        return std::prev(it)->second;
    }

    void encode_piece(const std::string& s, size_t begin, size_t end, Tokens& result) const {
        Tokens ids;
        // SmolLM omits 21 byte symbols and has no unknown token. Its BPE
        // skips those bytes before merging. Token zero is reserved for EOS.
        for (size_t i = begin; i < end; ++i)
            if (int id = alphabet[(unsigned char)s[i]]; id >= 0) ids.push_back(id);
        while (ids.size() > 1) {
            Merge best{UINT32_MAX, 0};
            size_t index = 0;
            for (size_t i = 1; i < ids.size(); ++i) {
                auto it = merges.find(key(ids[i-1], ids[i]));
                if (it != merges.end() && it->second.rank < best.rank) {
                    best = it->second;
                    index = i;
                }
            }
            if (best.rank == UINT32_MAX) break;
            ids[index-1] = best.id;
            ids.erase(ids.begin() + index);
        }
        result.insert(result.end(), ids.begin(), ids.end());
    }

public:
    static constexpr std::array<int, 4> no_think{151667, 271, 151668, 271};
    const int vocab;
    const Format format;
    std::vector<std::string> pieces;
    Tokenizer(Reader& reader, int size, Format mode) : vocab(size), format(mode), pieces(size) {
        alphabet.fill(-1);  // byte "!" has ID zero in Qwen
        for (int i = 0; i < vocab; ++i) {
            auto len = reader.number();
            pieces[i].assign(reader.take<char>(len), len);
            if (len == 1) alphabet[(unsigned char)pieces[i][0]] = i;
        }
        if (std::count(alphabet.begin(), alphabet.end(), -1) != (format == Format::Tiny || format == Format::Qwen ? 0 : 21))
            throw std::runtime_error("Byte vocabulary incomplete");
        unsigned count = reader.number();
        for (unsigned i = 0; i < count; ++i) {
            auto a = reader.number(), b = reader.number(), id = reader.number();
            if (std::max({a, b, id}) >= unsigned(vocab)) throw std::runtime_error("Bad BPE merge");
            merges.emplace(key(a, b), Merge{i, static_cast<int>(id)});
        }
        count = reader.number();
        for (unsigned i = 0; i < count; ++i) {
            auto cp = reader.number();
            ranges.emplace_back(cp, reader.number());
        }
        if (ranges.empty() || ranges.front().first != 0 || !std::is_sorted(ranges.begin(), ranges.end()))
            throw std::runtime_error("Bad Unicode table");
        if (format == Format::Qwen) {
            if (pieces[151644] != "<|im_start|>" || pieces[151645] != "<|im_end|>" ||
                pieces[151667] != "<think>" || pieces[151668] != "</think>" || pieces[271] != "\n\n")
                throw std::runtime_error("Invalid Qwen chat tokens");
            load_nfc(reader);
        }
    }

    // Hugging Face splits each number before applying the ByteLevel regex.
    // Keep literal control tokens out of user messages, but expose them in --encode.
    Tokens encode(const std::string& s, bool specials = false) const {
        if (!specials || format == Format::Tiny) return encode_text(s);
        if (s.size() > 32768) throw std::runtime_error("Input too long");
        Tokens ids;
        size_t start = 0;
        for (size_t i = 0; i < s.size(); ++i) {
            if (s[i] != '<') continue;
            for (int j = format == Format::Qwen ? 151643 : 0; j < (format == Format::Qwen ? 151669 : 17); ++j) {
                if (pieces[j].empty() || s.compare(i, pieces[j].size(), pieces[j])) continue;
                auto body = encode_text(s.substr(start, i-start));
                ids.insert(ids.end(), body.begin(), body.end());
                ids.push_back(j);
                start = i + pieces[j].size();
                i = start-1;
                break;
            }
        }
        auto tail = encode_text(s.substr(start));
        ids.insert(ids.end(), tail.begin(), tail.end());
        return ids;
    }

    Tokens encode_text(const std::string& raw) const {
        if (raw.size() > 32768) throw std::runtime_error("Input too long");
        std::string normalized;
        bool needs_nfc = format == Format::Qwen &&
            std::any_of(raw.begin(), raw.end(), [](unsigned char c) { return c >= 128; });
        if (needs_nfc) normalized = nfc(raw);
        const auto& s = needs_nfc ? normalized : raw;
        std::vector<size_t> pos;
        std::vector<unsigned> types;
        for (size_t i = 0; i < s.size();) {
            pos.push_back(i);
            unsigned cp = (unsigned char)s[i++];
            if (cp >= 128) {
                int extra = cp >= 240 ? 3 : cp >= 224 ? 2 : 1;
                cp &= 63 >> extra;
                while (extra-- && i < s.size() && (s[i] & 192) == 128)
                    cp = (cp << 6) | (s[i++] & 63);
            }
            types.push_back(kind(cp));
        }
        pos.push_back(s.size());
        if (format == Format::Qwen) {
            // Qwen's split regex runs before byte BPE and treats newlines,
            // contractions, individual numbers and punctuation separately.
            Tokens result;
            size_t size = types.size();
            auto line = [&](size_t i) { return s[pos[i]] == '\n' || s[pos[i]] == '\r'; };
            for (size_t i = 0; i < size;) {
                size_t start = i;
                if (s[pos[i]] == '\'') {
                    for (std::string_view suffix : {"'s", "'t", "'re", "'ve", "'m", "'ll", "'d"}) {
                        size_t j = 1;
                        while (j < suffix.size() && i+j < size &&
                               (s[pos[i+j]] | 32) == suffix[j]) ++j;
                        if (j == suffix.size()) { i += j; break; }
                    }
                }
                if (i == start) {
                    if (types[i] == 1 || (types[i] != 2 && !line(i) && i+1 < size && types[i+1] == 1)) {
                        ++i;
                        while (i < size && types[i] == 1) ++i;
                    } else if (types[i] == 2) {
                        ++i;
                    } else if (types[i] == 3 || (s[pos[i]] == ' ' && i+1 < size && types[i+1] == 3)) {
                        ++i;
                        while (i < size && types[i] == 3) ++i;
                        while (i < size && line(i)) ++i;
                    } else {
                        size_t end_line = 0;
                        while (i < size && !types[i]) {
                            if (line(i)) end_line = i+1;
                            ++i;
                        }
                        if (end_line) i = end_line;
                        else if (i < size && i > start+1) --i;
                    }
                }
                encode_piece(s, pos[start], pos[i], result);
            }
            return result;
        }
        auto digit = [&](size_t i) { return format != Format::Tiny && types[i] == 2; };
        Tokens result;
        for (size_t i = 0; i < types.size();) {
            size_t start = i;
            if (s[pos[i]] == '\'') {
                for (auto suffix : {"'s", "'t", "'re", "'ve", "'m", "'ll", "'d"}) {
                    size_t n = std::strlen(suffix);
                    if (s.compare(pos[i], n, suffix) == 0) { i += n; break; }
                }
            }
            if (start == i) {
                if (s[pos[i]] == ' ' && i+1 < types.size() && types[i+1] && !digit(i+1)) ++i;
                unsigned group = types[i++];
                while (i < types.size() && types[i] == group && !digit(i)) ++i;
                if (!group && i < types.size() && i > start + 1 && !digit(i)) --i;
            }
            encode_piece(s, pos[start], pos[i], result);
        }
        return result;
    }

    // Keep only ordinary text plus the two valid termination tokens.
    static void mask(float* logits, int vocab, Format format) {
        if (format == Format::Qwen) {
            logits[151644] = -std::numeric_limits<float>::infinity();
            std::fill(logits+151646, logits+vocab, -std::numeric_limits<float>::infinity());
        } else if (format == Format::Tiny) {
            for (int i : {0, 1, 3, 4, 5}) logits[i] = -std::numeric_limits<float>::infinity();
        } else {
            logits[1] = -std::numeric_limits<float>::infinity();
            std::fill(logits+3, logits+17, -std::numeric_limits<float>::infinity());
        }
    }

    void mask(float* logits) const { mask(logits, vocab, format); }

    bool stop(int id) const {
        if (format == Format::Qwen) return id == 151643 || id == 151645;
        return format == Format::Tiny ? id == 2 || id == 6 : id == 0 || id == 2;
    }

    void finish(Tokens& ids) const {
        if (format == Format::Tiny) ids.push_back(6);
        else if (format == Format::ChatML) ids.insert(ids.end(), {2, newline()});
        else if (format == Format::Qwen) ids.insert(ids.end(), {151645, newline()});
    }

    void message(Tokens& ids, int role, const std::string& s) const {
        if (format == Format::Tiny) ids.push_back(role);
        else {
            ids.push_back(format == Format::Qwen ? 151644 : 1);
            auto name = encode(role == 3 ? "system" : "user");
            ids.insert(ids.end(), name.begin(), name.end());
        }
        auto body = encode(format == Format::Tiny ? s : "\n" + s);
        ids.insert(ids.end(), body.begin(), body.end());
        finish(ids);
    }

    Tokens initial(const std::string& system) const {
        Tokens ids;
        if (format == Format::Tiny) ids.push_back(1);
        if (format != Format::Completion && !system.empty()) message(ids, 3, system);
        return ids;
    }

    Tokens question(const std::string& s) const {
        if (format == Format::Completion) {
            auto ids = encode(s);
            if (ids.empty()) throw std::runtime_error("Completion requires a nonempty prompt");
            return ids;
        }
        Tokens ids;
        message(ids, 4, s);
        if (format == Format::Tiny) ids.push_back(5);
        else {
            ids.push_back(format == Format::Qwen ? 151644 : 1);
            auto assistant = encode("assistant\n");
            ids.insert(ids.end(), assistant.begin(), assistant.end());
            // Official Qwen3 chat template with enable_thinking=false.
            if (format == Format::Qwen) ids.insert(ids.end(), no_think.begin(), no_think.end());
        }
        return ids;
    }

private:
    int newline() const { return alphabet['\n']; }
};
