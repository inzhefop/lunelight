#include <cmath>
#include <cstdlib>
#include <stdexcept>

#include "server/request.h"
#include "server/server.h"
#include "test.h"

using namespace lune;

TEST(stop_finder_holds_back_partial_matches) {
    StopFinder f({"<turn|>", "\nTeodor:"});
    CHECK(f.push("Hello") == "Hello");
    CHECK(f.push(" there\n") == " there");
    CHECK(f.push("Teo") == "");
    CHECK(f.push("logy") == "\nTeology");
    CHECK(f.push("x\nTeodor") == "x");
    CHECK(f.push(": hi") == "");
    CHECK(f.found() == "\nTeodor:");
    CHECK(f.push("more").empty() && f.flush().empty());
    StopFinder g({"abc"});
    CHECK(g.push("ab") == "" && g.flush() == "ab");
}

TEST(request_reads_llama_cpp_fields) {
    using Stage = SamplerSettings::Stage;
    const auto r = CompletionRequest::parse(nlohmann::json::parse(R"({"prompt": "x", "temperature": 1.1, "rep_pen": 1.05, "min_p": 0.03, "top_p": 1, "top_k": 0,
        "n_predict": 300, "stream": true, "seed": 5, "stop": ["a", ""], "stopping_strings": ["a", "b"], "logit_bias": [[7, false], [9, 2.5]],
        "samplers": ["penalties", "dry", "min_p", "temperature"], "dry_multiplier": 0.8, "xtc_probability": 0.5, "grammar": "", "json_schema": null,
        "dry_base": 0.5, "dry_allowed_length": 4, "dry_penalty_last_n": 8192, "dry_sequence_breakers": ["\n", ""]})"));
    CHECK(r.sampling.temperature == 1.1f && r.sampling.repeat_penalty == 1.05f && r.max_tokens == 300 && r.stream && r.seed == 5);
    CHECK((r.stop == std::vector<std::string>{"a", "b"}));
    CHECK(std::isinf(r.sampling.logit_bias[0].second) && r.sampling.logit_bias[1].second == 2.5f);
    CHECK((r.sampling.order == std::vector<Stage>{Stage::Penalties, Stage::MinP, Stage::Temperature}));
    CHECK((r.ignored == std::vector<std::string>{"xtc_probability"}));
    CHECK(r.sampling.dry_multiplier == 0.8f && r.sampling.dry_base == 1.75f && r.sampling.dry_allowed_length == 4 && r.sampling.dry_last_n == 8192);
    CHECK((r.dry_breakers == std::vector<std::string>{"\n"}));
    CHECK(CompletionRequest::parse({{"prompt", "x"}, {"dry_multiplier", 1}, {"samplers", {"min_p"}}}).sampling.dry_multiplier == 0);
}

TEST(settings_are_checked) {
    using nlohmann::json;
    const auto rejects = [](const json& j) {
        try { ServerSettings::parse(j); } catch (const std::exception&) { return true; }
        return false;
    };
    const ServerSettings s = ServerSettings::parse({{"context", 33000}, {"weights", "a.bin"}, {"cache_gb", 0.5}, {"cache_folder", "~/cache"}});
    CHECK(s.context == 32960 && s.weights == "a.bin" && s.port == 8765 && s.has_cache() && s.cache_folder == std::string(std::getenv("HOME")) + "/cache");
    CHECK(!ServerSettings::parse({{"cache_gb", 0}}).has_cache() && !ServerSettings::parse({{"cache_folder", ""}}).has_cache() && ServerSettings::parse(json::object()).has_cache());
    CHECK(rejects({{"context", 100}}) && rejects({{"context", "x"}}) && rejects({{"port", 0}}) && rejects({{"port", 70000}}) && rejects({{"host", 5}}));
    CHECK(rejects({{"cache_gb", -1}}) && rejects({{"cache_gb", "24"}}) && rejects({{"cache_folder", nullptr}}) && rejects(json::array()));
    CHECK(ServerSettings::parse({{"idle_minutes", 0}}).idle_minutes == 0 && rejects({{"idle_minutes", -1}}) && rejects({{"idle_minutes", 2.5}}));
}

TEST(other_web_pages_cannot_send_requests) {
    CHECK(same_site("", "127.0.0.1:8080") && same_site("", ""));
    CHECK(same_site("http://127.0.0.1:8080", "127.0.0.1:8080") && same_site("http://localhost:8080", "localhost:8080"));
    CHECK(!same_site("https://example.com", "127.0.0.1:8080") && !same_site("null", "127.0.0.1:8080"));
    CHECK(!same_site("http://example.com:8080", "example.com:8080"));
}
