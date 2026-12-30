#include "test.h"
#include "text/tokenizer.h"

using lune::Token;
using Tokens = std::vector<Token>;

// Expected ids come from Hugging Face `tokenizers`. scripts/check_tokenizer.py runs the large comparison.
static const lune::Tokenizer& tokenizer() {
    static const lune::Tokenizer t(LUNE_MODELS_DIR "/lunelight/tokenizer.bin");
    return t;
}

TEST(tokenizer_matches_reference_ids) {
    const auto& t = tokenizer();
    CHECK(t.encode("Hello world") == (Tokens{9259, 1902}));
    CHECK(t.encode("\"Don't,\"  she said.\n\n*Why?*") ==
          (Tokens{236775, 8993, 236789, 236745, 2098, 138, 12053, 1176, 236761, 108, 236829, 11355, 236881, 236829}));
    CHECK(t.encode("é\r\n\U0001F701") == (Tokens{236859, 251, 107, 478, 397, 394, 367}));
    CHECK(t.encode("") == Tokens{});
}

TEST(tokenizer_parses_control_tokens_only_when_asked) {
    const auto& t = tokenizer();
    const char* text = "<|turn>model\n<|channel>thought\n<channel|>";
    CHECK(t.encode(text) == (Tokens{105, 4368, 107, 100, 45518, 107, 101}));
    const Tokens plain = t.encode(text, false);
    CHECK(plain.size() > 7);
    for (Token id : plain) CHECK(!t.is_special(id));
}

TEST(detokenizer_round_trips_and_never_splits_characters) {
    const auto& t = tokenizer();
    const std::string text = "  Marrow spits.\n\n\"Já, 日本語 \U0001F701 👩‍👩‍👧\"\r\n";
    lune::Detokenizer d(t);
    std::string out;
    for (Token id : t.encode(text)) {
        const std::string part = d.push(id);
        CHECK(part.empty() || (static_cast<unsigned char>(part[0]) & 0xC0) != 0x80);
        out += part;
    }
    CHECK(out == text);
    CHECK(d.flush().empty());
}

TEST(detokenizer_replaces_broken_utf8) {
    const auto& t = tokenizer();
    lune::Detokenizer d(t);
    const Token lead = t.encode("\r").at(0) - '\r' + 0xE6;  // byte token 0xE6 starts a three-byte character
    CHECK(d.push(lead).empty());
    CHECK(d.push(t.encode("a").at(0)) == "\xEF\xBF\xBD" "a");
    CHECK(d.push(lead).empty());
    CHECK(d.flush() == "\xEF\xBF\xBD");
}
