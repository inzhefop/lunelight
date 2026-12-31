#pragma once
#include <nlohmann/json.hpp>
#include <string>

namespace lune {

struct ServerSettings {
    std::string weights = "models/lunelight/lunelight.bin", tokenizer = "models/lunelight/tokenizer.bin";
    std::string chat_template = "models/G4-LuneLight-v1.1-31B/chat_template.jinja";
    std::string host = "127.0.0.1";
    int port = 8765, context = 65536;
    std::string cache_folder = "cache";  // prompt cache on SSD, "": none
    double cache_gb = 60;               // 0: no cache, the files in the folder stay
    bool has_cache() const { return !cache_folder.empty() && cache_gb > 0; }
    int idle_minutes = 10;  // without a request for this long, the model's memory is freed until the next one. 0: never
    // Both throw std::exception for text that is not JSON and for values the server could not work with.
    static ServerSettings parse(const nlohmann::json& j);  // missing fields: defaults
    static ServerSettings load(const std::string& path);   // missing file: defaults
};

// Runs the SillyTavern-compatible server (llama.cpp's API). Does not return normally.
int run_server(const ServerSettings& settings);

}  // namespace lune
