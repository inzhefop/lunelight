#pragma once
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

#include "sample/sampler.h"

namespace lune {

// A /completion request in llama.cpp's format, as SillyTavern sends it: many samplers at once and several names per value.
struct CompletionRequest {
    std::string prompt;
    SamplerSettings sampling;
    int max_tokens = 512;  // -1: until the context is full
    uint64_t seed = 0;
    bool stream = false;
    bool ignore_end = false;
    std::vector<std::string> stop;
    std::vector<std::string> dry_breakers{"\n", ":", "\"", "*"};  // texts that no repeated sequence may contain
    std::vector<std::string> ignored;  // active settings that Lunelight does not support, for the log and the web UI

    static CompletionRequest parse(const nlohmann::json& body);
};

// Changes from the settings page, merged into the stored settings. Throws std::invalid_argument for values the server could not start with.
nlohmann::json merge_settings(nlohmann::json stored, const nlohmann::json& changes);

// Whether a browser may send this request: other web pages must not reach the server through the user's browser.
// origin, host: the request's headers, "" if missing. Programs such as SillyTavern send no origin.
bool same_site(const std::string& origin, const std::string& host);

// Finds stop strings in a growing text and holds back text that may be the start of one.
class StopFinder {
public:
    explicit StopFinder(std::vector<std::string> stop) : stop_(std::move(stop)) {}
    // Adds text and returns what can be shown. After a match, found() is the stop string and nothing more comes.
    std::string push(const std::string& text);
    std::string flush();
    const std::string& found() const { return found_; }

private:
    std::vector<std::string> stop_;
    std::string pending_, found_;
};

}  // namespace lune
