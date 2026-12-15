#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#ifdef __linux__
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

using Tokens = std::vector<int>;
enum class Format { Tiny, ChatML, Completion };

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
    std::unordered_map<unsigned, Merge> merges;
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
            if (int id = alphabet[(unsigned char)s[i]]) ids.push_back(id);
        while (ids.size() > 1) {
            Merge best{UINT32_MAX, 0};
            size_t index = 0;
            for (size_t i = 1; i < ids.size(); ++i) {
                auto it = merges.find(unsigned(ids[i-1]) * vocab + ids[i]);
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
    const int vocab;
    const Format format;
    std::vector<std::string> pieces;
    Tokenizer(Reader& reader, int size, Format mode) : vocab(size), format(mode), pieces(size) {
        for (int i = 0; i < vocab; ++i) {
            auto len = reader.number();
            pieces[i].assign(reader.take<char>(len), len);
            if (len == 1) alphabet[(unsigned char)pieces[i][0]] = i;
        }
        if (std::count(alphabet.begin(), alphabet.end(), 0) != (format == Format::Tiny ? 0 : 21))
            throw std::runtime_error("Byte vocabulary incomplete");
        unsigned count = reader.number();
        for (unsigned i = 0; i < count; ++i) {
            auto a = reader.number(), b = reader.number(), id = reader.number();
            if (a >= vocab || b >= vocab || id >= vocab) throw std::runtime_error("Bad BPE merge");
            merges.emplace(a * vocab + b, Merge{i, static_cast<int>(id)});
        }
        count = reader.number();
        for (unsigned i = 0; i < count; ++i) {
            auto cp = reader.number();
            ranges.emplace_back(cp, reader.number());
        }
        if (ranges.empty() || ranges.front().first != 0 || !std::is_sorted(ranges.begin(), ranges.end()))
            throw std::runtime_error("Bad Unicode table");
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
            for (int j = 0; j < 17; ++j) {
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

    Tokens encode_text(const std::string& s) const {
        if (s.size() > 32768) throw std::runtime_error("Input too long");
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

    bool stop(int id) const {
        return format == Format::Tiny ? id == 2 || id == 6 : id == 0 || id == 2;
    }

    void finish(Tokens& ids) const {
        if (format == Format::Tiny) ids.push_back(6);
        else if (format == Format::ChatML) ids.insert(ids.end(), {2, newline()});
    }

    void message(Tokens& ids, int role, const std::string& s) const {
        if (format == Format::Tiny) ids.push_back(role);
        else {
            ids.push_back(1);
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
            ids.push_back(1);
            auto assistant = encode("assistant\n");
            ids.insert(ids.end(), assistant.begin(), assistant.end());
        }
        return ids;
    }

private:
    int newline() const { return alphabet['\n']; }
};
