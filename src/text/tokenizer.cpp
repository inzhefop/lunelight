#include "text/tokenizer.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <queue>

namespace lune {
namespace {

constexpr std::string_view kSpace = "\xE2\x96\x81";  // U+2581
constexpr std::string_view kReplacement = "\xEF\xBF\xBD";

[[noreturn]] void bad_file(const std::string& path) {
    std::fprintf(stderr, "fatal: cannot read tokenizer %s\n", path.c_str());
    std::exit(1);
}

// Length of the valid UTF-8 character at the start of s. 0 if invalid, -1 if s is a valid but cut-off prefix.
int utf8_length(std::string_view s) {
    const auto b = [&](size_t i) { return static_cast<unsigned char>(s[i]); };
    const unsigned c = b(0);
    if (c < 0x80) return 1;
    const int n = c >= 0xC2 && c <= 0xDF ? 2 : (c & 0xF0) == 0xE0 ? 3 : c >= 0xF0 && c <= 0xF4 ? 4 : 0;
    if (n == 0) return 0;
    if (s.size() > 1) {
        const unsigned lo = c == 0xE0 ? 0xA0 : c == 0xF0 ? 0x90 : 0x80;
        const unsigned hi = c == 0xED ? 0x9F : c == 0xF4 ? 0x8F : 0xBF;
        if (b(1) < lo || b(1) > hi) return 0;
    }
    for (int i = 2; i < n && i < int(s.size()); ++i)
        if ((b(i) & 0xC0) != 0x80) return 0;
    return int(s.size()) < n ? -1 : n;
}

}  // namespace

Tokenizer::Tokenizer(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    char magic[4];
    uint32_t h[5];  // version, n_vocab, n_merges, n_special, blob_bytes
    if (!f.read(magic, 4) || std::memcmp(magic, "LTOK", 4) != 0) bad_file(path);
    if (!f.read(reinterpret_cast<char*>(h), sizeof h) || h[0] != 1) bad_file(path);
    const auto read_u32 = [&](size_t n) {
        std::vector<uint32_t> v(n);
        if (!f.read(reinterpret_cast<char*>(v.data()), std::streamsize(n * 4))) bad_file(path);
        return v;
    };
    const uint32_t n_vocab = h[1];
    const std::vector<uint32_t> offsets = read_u32(n_vocab + 1);
    const std::vector<uint32_t> merges = read_u32(size_t(h[2]) * 3);
    const std::vector<uint32_t> special = read_u32(h[3]);
    std::string blob(h[4], '\0');
    if (!f.read(blob.data(), std::streamsize(blob.size()))) bad_file(path);

    special_.assign(n_vocab, false);
    for (uint32_t t : special) {
        special_[t] = true;
        special_texts_.emplace_back(blob.substr(offsets[t], offsets[t + 1] - offsets[t]), Token(t));
    }

    merges_.reserve(h[2]);
    for (uint32_t r = 0; r < h[2]; ++r)
        merges_.try_emplace(uint64_t(merges[r * 3]) << 32 | merges[r * 3 + 1], Merge{r, Token(merges[r * 3 + 2])});

    // Byte tokens sit in one run of 256 consecutive ids, right after the first control tokens.
    Token first_byte = -1;
    for (uint32_t t = 0; t + 256 <= n_vocab && first_byte < 0; ++t) {
        bool run = true;
        for (uint32_t i = 0; i < 256 && run; ++i)
            run = offsets[t + i + 1] - offsets[t + i] == 1 && static_cast<unsigned char>(blob[offsets[t + i]]) == i;
        if (run) first_byte = Token(t);
    }
    if (first_byte < 0) bad_file(path);
    for (int i = 0; i < 256; ++i) bytes_[size_t(i)] = first_byte + i;

    decoded_offsets_.reserve(n_vocab + 1);
    for (uint32_t t = 0; t < n_vocab; ++t) {
        decoded_offsets_.push_back(uint32_t(decoded_.size()));
        const std::string_view s = std::string_view(blob).substr(offsets[t], offsets[t + 1] - offsets[t]);
        const bool byte = Token(t) >= first_byte && Token(t) < first_byte + 256;
        if (!byte && !special_[t] && !s.empty() && utf8_length(s) == int(s.size())) characters_[std::string(s)] = Token(t);
        for (size_t i = 0; i < s.size();) {
            if (!byte && s.substr(i, kSpace.size()) == kSpace) {
                decoded_ += ' ';
                i += kSpace.size();
            } else {
                decoded_ += s[i++];
            }
        }
    }
    decoded_offsets_.push_back(uint32_t(decoded_.size()));
}

std::vector<Token> Tokenizer::encode(std::string_view text, bool parse_special) const {
    std::vector<Token> out;
    size_t start = 0;
    for (size_t i = 0; parse_special && i < text.size();) {
        const std::pair<std::string, Token>* hit = nullptr;
        if (text[i] == '<')  // every control token starts with '<'
            for (const auto& s : special_texts_)
                if (text.substr(i, s.first.size()) == s.first && (!hit || s.first.size() > hit->first.size())) hit = &s;
        if (!hit) {
            ++i;
            continue;
        }
        encode_plain(text.substr(start, i - start), out);
        out.push_back(hit->second);
        start = i += hit->first.size();
    }
    encode_plain(text.substr(start), out);
    return out;
}

void Tokenizer::encode_plain(std::string_view text, std::vector<Token>& out) const {
    struct Symbol {
        Token token;
        int prev, next;
    };
    struct Candidate {
        uint32_t rank;
        int left;
        Token left_token, right_token, result;
        bool operator<(const Candidate& o) const { return rank != o.rank ? rank > o.rank : left > o.left; }
    };
    std::vector<Symbol> symbols;
    symbols.reserve(text.size());
    const auto add = [&](Token t) {
        const int i = int(symbols.size());
        symbols.push_back({t, i - 1, i + 1});
    };
    std::string character;
    for (size_t i = 0; i < text.size();) {
        const int n = std::max(1, utf8_length(text.substr(i, 4)));
        character = text[i] == ' ' ? kSpace : text.substr(i, size_t(n));
        if (const auto it = characters_.find(character); it != characters_.end()) {
            add(it->second);
        } else {
            for (char c : character) add(bytes_[static_cast<unsigned char>(c)]);
        }
        i += size_t(n);
    }
    if (symbols.empty()) return;
    symbols.back().next = -1;

    std::priority_queue<Candidate> queue;
    const auto consider = [&](int left) {
        if (left < 0 || symbols[size_t(left)].next < 0) return;
        const Token a = symbols[size_t(left)].token, b = symbols[size_t(symbols[size_t(left)].next)].token;
        const auto it = merges_.find(uint64_t(uint32_t(a)) << 32 | uint32_t(b));
        if (it != merges_.end()) queue.push({it->second.rank, left, a, b, it->second.result});
    };
    for (int i = 0; i + 1 < int(symbols.size()); ++i) consider(i);
    while (!queue.empty()) {
        const Candidate c = queue.top();
        queue.pop();
        Symbol& left = symbols[size_t(c.left)];
        // Entries go stale when a neighbor merges first; merged-away symbols have token -1.
        if (left.token != c.left_token || left.next < 0 || symbols[size_t(left.next)].token != c.right_token) continue;
        Symbol& right = symbols[size_t(left.next)];
        left.token = c.result;
        right.token = -1;
        left.next = right.next;
        if (left.next >= 0) symbols[size_t(left.next)].prev = c.left;
        consider(left.prev);
        consider(c.left);
    }
    for (int i = 0; i >= 0; i = symbols[size_t(i)].next) out.push_back(symbols[size_t(i)].token);
}

std::string Detokenizer::push(Token t) {
    pending_ += tokenizer_.piece(t);
    return take(false);
}

std::string Detokenizer::flush() { return take(true); }

std::string Detokenizer::take(bool final) {
    std::string out;
    size_t i = 0;
    while (i < pending_.size()) {
        const int n = utf8_length(std::string_view(pending_).substr(i));
        if (n < 0 && !final) break;
        if (n > 0) {
            out.append(pending_, i, size_t(n));
            i += size_t(n);
        } else {
            out += kReplacement;
            ++i;
        }
    }
    pending_.erase(0, i);
    return out;
}

}  // namespace lune
