#include "server/request.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <utility>

namespace lune {

using nlohmann::json;

template <class T>
static T pick(const json& body, std::initializer_list<const char*> names, T fallback) {
    for (const char* name : names)
        if (const auto it = body.find(name); it != body.end() && (it->is_number() || it->is_boolean())) return it->is_boolean() ? T(it->get<bool>()) : it->get<T>();
    return fallback;
}

CompletionRequest CompletionRequest::parse(const json& body) {
    CompletionRequest r;
    const auto& prompt = body.at("prompt");
    if (!prompt.is_string()) throw std::runtime_error("prompt must be a string");
    r.prompt = prompt;
    SamplerSettings& s = r.sampling;
    s.temperature = pick(body, {"temperature", "temp"}, 0.8f);
    s.top_k = pick(body, {"top_k"}, 40);
    s.top_p = pick(body, {"top_p"}, 0.95f);
    s.min_p = pick(body, {"min_p"}, 0.05f);
    s.typical_p = pick(body, {"typical_p", "typ_p", "typical"}, 1.0f);
    s.repeat_penalty = pick(body, {"repeat_penalty", "repetition_penalty", "rep_pen"}, 1.0f);
    s.penalty_last_n = pick(body, {"repeat_last_n", "repetition_penalty_range", "rep_pen_range"}, 64);
    s.presence_penalty = pick(body, {"presence_penalty"}, 0.0f);
    s.frequency_penalty = pick(body, {"frequency_penalty"}, 0.0f);
    if (!(s.repeat_penalty > 0)) s.repeat_penalty = 1;
    s.dry_multiplier = pick(body, {"dry_multiplier"}, 0.0f);
    s.dry_base = pick(body, {"dry_base"}, 1.75f);
    if (!(s.dry_base >= 1)) s.dry_base = 1.75f;
    s.dry_allowed_length = pick(body, {"dry_allowed_length"}, 2);
    s.dry_last_n = pick(body, {"dry_penalty_last_n"}, -1);
    if (const auto it = body.find("dry_sequence_breakers"); it != body.end() && it->is_array()) {
        r.dry_breakers.clear();
        for (const auto& x : *it)
            if (x.is_string() && !x.get<std::string>().empty()) r.dry_breakers.push_back(x);
    }
    r.max_tokens = pick(body, {"n_predict", "max_tokens", "max_new_tokens", "max_length"}, 512);
    r.stream = pick(body, {"stream"}, false);
    r.ignore_end = pick(body, {"ignore_eos", "ban_eos_token"}, false);
    const int64_t seed = pick<int64_t>(body, {"seed"}, -1);
    r.seed = seed < 0 ? std::random_device{}() : uint64_t(seed);

    for (const char* name : {"stop", "stopping_strings", "stop_sequence"})
        if (const auto it = body.find(name); it != body.end() && it->is_array())
            for (const auto& x : *it) {
                const std::string text = x.is_string() ? x.get<std::string>() : "";
                if (!text.empty() && std::find(r.stop.begin(), r.stop.end(), text) == r.stop.end()) r.stop.push_back(text);
            }

    if (const auto it = body.find("logit_bias"); it != body.end() && it->is_array())
        for (const auto& pair : *it) {
            if (!pair.is_array() || pair.size() != 2 || !pair[0].is_number_integer()) continue;
            const float value = pair[1].is_number() ? pair[1].get<float>() : pair[1].is_boolean() && !pair[1].get<bool>() ? -INFINITY : 0.0f;
            const int id = pair[0];
            if (id >= 0 && id < 262144) s.logit_bias.push_back({id, value});
        }

    if (const auto it = body.find("samplers"); it != body.end() && it->is_array()) {
        using enum SamplerSettings::Stage;
        s.order.clear();
        for (const auto& x : *it) {
            const std::string name = x.is_string() ? x.get<std::string>() : "";
            const auto add = [&](SamplerSettings::Stage stage) { if (std::find(s.order.begin(), s.order.end(), stage) == s.order.end()) s.order.push_back(stage); };
            if (name == "penalties") add(Penalties);
            if (name == "top_k") add(TopK);
            if (name == "typ_p" || name == "typical_p") add(TypicalP);
            if (name == "top_p") add(TopP);
            if (name == "min_p") add(MinP);
            if (name == "temperature") add(Temperature);
        }
        // A sampler that is missing from the list is off, as in llama.cpp.
        const auto off = [&](SamplerSettings::Stage stage) { return std::find(s.order.begin(), s.order.end(), stage) == s.order.end(); };
        if (off(Penalties)) s.repeat_penalty = 1, s.presence_penalty = s.frequency_penalty = 0;
        if (std::find(it->begin(), it->end(), "dry") == it->end()) s.dry_multiplier = 0;
        if (off(Temperature) && s.temperature > 0) s.temperature = 1;
    }

    const auto number = [&](const char* name, double neutral) {
        if (const auto it = body.find(name); it != body.end() && it->is_number() && std::fabs(it->get<double>() - neutral) > 1e-6) r.ignored.push_back(name);
    };
    number("xtc_probability", 0), number("mirostat", 0), number("dynatemp_range", 0);
    number("top_n_sigma", body.contains("top_n_sigma") && body["top_n_sigma"].is_number() && body["top_n_sigma"].get<double>() <= 0 ? body["top_n_sigma"].get<double>() : -1);
    number("smoothing_factor", 0), number("top_a", 0), number("tfs_z", 1), number("tfs", 1), number("n_probs", 0);
    for (const char* name : {"grammar", "json_schema", "grammar_string"})
        if (const auto it = body.find(name); it != body.end() && !it->is_null() && !it->empty() && !(it->is_string() && it->get<std::string>().empty())) r.ignored.push_back(name);
    return r;
}

nlohmann::json merge_settings(nlohmann::json stored, const nlohmann::json& changes) {
    const auto need = [](bool ok, const char* message) { if (!ok) throw std::invalid_argument(message); };
    if (!stored.is_object()) stored = nlohmann::json::object();
    if (const auto x = changes.find("context"); x != changes.end()) {
        need(x->is_number_integer() && *x >= 4096 && *x <= 131072, "The context must be between 4096 and 131072 tokens.");
        stored["context"] = x->get<int>() / 1024 * 1024;
    }
    if (const auto x = changes.find("port"); x != changes.end()) {
        need(x->is_number_integer() && *x >= 1024 && *x <= 65535, "The port must be between 1024 and 65535.");
        stored["port"] = *x;
    }
    if (const auto x = changes.find("cache_gb"); x != changes.end()) {
        need(x->is_number() && (*x == 0 || (*x >= 1 && *x <= 2000)), "The SSD cache must be between 1 and 2000 GB, or 0 for no cache.");
        stored["cache_gb"] = *x;
    }
    if (const auto x = changes.find("idle_minutes"); x != changes.end()) {
        need(x->is_number_integer() && *x >= 0 && *x <= 1440, "The idle time must be between 0 and 1440 minutes.");
        stored["idle_minutes"] = *x;
    }
    if (const auto x = changes.find("cache_folder"); x != changes.end()) {
        need(x->is_string(), "The cache folder must be text.");
        std::string folder = x->get<std::string>();
        folder.erase(0, folder.find_first_not_of(" \t\r\n"));
        folder.erase(folder.find_last_not_of(" \t\r\n") + 1);
        if (const char* home = std::getenv("HOME"); home && (folder == "~" || folder.starts_with("~/"))) folder.replace(0, 1, home);
        need(folder.empty() || folder[0] == '/', "The cache folder must be a full path that starts with / or ~/.");
        stored["cache_folder"] = folder;
    }
    if (const auto x = changes.find("host"); x != changes.end()) {
        need(*x == "127.0.0.1" || *x == "0.0.0.0", "The address must be 127.0.0.1 or 0.0.0.0.");
        stored["host"] = *x;
    }
    return stored;
}

bool same_site(const std::string& origin, const std::string& host) {
    const std::string name = host.substr(0, host.rfind(':'));
    // A name instead of an address could be another site's name that was pointed at this computer.
    const bool address = name.empty() || name == "localhost" || name.find_first_not_of("0123456789.") == std::string::npos || name.ends_with(".local");
    return origin.empty() || (address && origin == "http://" + host);
}

std::string StopFinder::push(const std::string& text) {
    if (!found_.empty()) return "";
    pending_ += text;
    size_t first = std::string::npos;
    for (const auto& s : stop_)
        if (const size_t at = pending_.find(s); at < first) first = at, found_ = s;
    if (!found_.empty()) {
        std::string out = pending_.substr(0, first);
        pending_.clear();
        return out;
    }
    size_t hold = 0;
    for (const auto& s : stop_)
        for (size_t n = std::min(s.size() - 1, pending_.size()); n > hold; --n)
            if (pending_.compare(pending_.size() - n, n, s, 0, n) == 0) hold = n;
    std::string out = pending_.substr(0, pending_.size() - hold);
    pending_.erase(0, out.size());
    return out;
}

std::string StopFinder::flush() { return found_.empty() ? std::exchange(pending_, {}) : ""; }

}  // namespace lune
