#pragma once
#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace lune {

using Token = int32_t;

namespace token {
inline constexpr Token kEos = 1, kBos = 2, kToolResponse = 50, kChannelOpen = 100, kChannelClose = 101,
                       kTurnOpen = 105, kTurnClose = 106;
}

// Gemma BPE: spaces become U+2581, the whole text is one word, unknown characters fall back to bytes.
class Tokenizer {
public:
    explicit Tokenizer(const std::string& path);  // file written by scripts/make_tokenizer.py

    // With parse_special, control tokens such as <|turn> in the text become single tokens.
    // Never adds BOS.
    std::vector<Token> encode(std::string_view text, bool parse_special = true) const;

    // Raw output bytes of a token. May be part of a UTF-8 character.
    std::string_view piece(Token t) const {
        return std::string_view(decoded_).substr(decoded_offsets_[t], decoded_offsets_[t + 1] - decoded_offsets_[t]);
    }
    bool is_special(Token t) const { return special_[t]; }
    size_t vocab_size() const { return special_.size(); }

private:
    struct Merge {
        uint32_t rank;
        Token result;
    };
    void encode_plain(std::string_view text, std::vector<Token>& out) const;

    std::unordered_map<uint64_t, Merge> merges_;          // (left << 32 | right)
    std::unordered_map<std::string, Token> characters_;   // tokens that are exactly one character
    std::array<Token, 256> bytes_{};
    std::vector<std::pair<std::string, Token>> special_texts_;
    std::vector<bool> special_;
    std::string decoded_;
    std::vector<uint32_t> decoded_offsets_;
};

// Turns a token stream into text, holding back bytes until they form complete UTF-8 characters.
class Detokenizer {
public:
    explicit Detokenizer(const Tokenizer& tokenizer) : tokenizer_(tokenizer) {}
    std::string push(Token t);
    std::string flush();  // whatever is left, invalid bytes replaced by U+FFFD

private:
    std::string take(bool final);
    const Tokenizer& tokenizer_;
    std::string pending_;
};

}  // namespace lune
