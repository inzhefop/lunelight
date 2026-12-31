#include "server/server.h"

#include <fcntl.h>
#include <malloc/malloc.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <ctime>
#include <csignal>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <thread>

#include "engine/generator.h"
#include "server/http.h"
#include "server/request.h"
#include "text/tokenizer.h"

namespace lune {

using nlohmann::json;
using Clock = std::chrono::steady_clock;

ServerSettings ServerSettings::parse(const json& j) {
    const auto need = [](bool ok, const std::string& message) { if (!ok) throw std::invalid_argument(message); };
    need(j.is_object(), "the settings must be a JSON object");
    const auto text = [&](const char* key, std::string& to) {
        if (const auto x = j.find(key); x != j.end()) need(x->is_string(), std::string(key) + " must be text"), to = x->get<std::string>();
    };
    const auto whole = [&](const char* key, int& to, int least, int most) {
        if (const auto x = j.find(key); x != j.end())
            need(x->is_number_integer() && *x >= least && *x <= most, std::string(key) + " must be a whole number between " + std::to_string(least) + " and " + std::to_string(most)), to = x->get<int>();
    };
    ServerSettings s;
    text("weights", s.weights), text("tokenizer", s.tokenizer), text("host", s.host), text("cache_folder", s.cache_folder);
    whole("port", s.port, 1, 65535), whole("context", s.context, 4096, 131072), whole("idle_minutes", s.idle_minutes, 0, 1000000);
    s.context = s.context / LUNE_CHUNK * LUNE_CHUNK;
    if (const auto x = j.find("cache_gb"); x != j.end()) need(x->is_number() && *x >= 0 && *x <= 1000000, "cache_gb must be a number, 0 for no cache"), s.cache_gb = x->get<double>();
    if (const char* home = std::getenv("HOME"); home && (s.cache_folder == "~" || s.cache_folder.starts_with("~/"))) s.cache_folder.replace(0, 1, home);
    return s;
}

ServerSettings ServerSettings::load(const std::string& path) {
    std::ifstream f(path);
    return f ? parse(json::parse(f)) : ServerSettings();
}

static std::string read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    std::stringstream s;
    s << f.rdbuf();
    return s.str();
}

// Creates the folder if needed.
static bool can_write_in(const std::string& folder) {
    std::error_code error;
    std::filesystem::create_directories(folder, error);
    const std::string probe = folder + "/lunelight-probe-" + std::to_string(getpid());
    const int fd = open(probe.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
    if (fd < 0) return false;
    const bool good = write(fd, "x", 1) == 1;
    close(fd);
    unlink(probe.c_str());
    std::filesystem::directory_iterator readable(folder, error);
    return good && !error;
}

static std::atomic<bool> server_stopping = false;

// JSON text, with broken UTF-8 replaced instead of thrown.
static std::string dump(const json& j) { return j.dump(-1, ' ', false, json::error_handler_t::replace); }

namespace {

class Server {
public:
    explicit Server(const ServerSettings& s)
        : settings_(s), tokenizer_(s.tokenizer), template_(read_file(s.chat_template)) { load(); }

    void handle(const http::Request& r, http::Connection& c);
    // Saves the current chat once nothing has happened for a while, and later frees the model's memory. Runs in its own thread.
    void watch_idle();
    void save_now() {
        std::lock_guard lock(generating_);
        if (model_) model_->generator.save();
    }
    double gigabytes() const { return memory_gb_; }

private:
    void complete(const json& body, http::Connection& c);
    json properties() const {
        return {{"default_generation_settings", {{"n_ctx", settings_.context}, {"model", name()}}}, {"total_slots", 1}, {"model_path", settings_.weights},
                {"chat_template", template_}, {"bos_token", "<bos>"}, {"eos_token", "<turn|>"}, {"build_info", "lunelight"}};
    }
    // Everything that takes gigabytes. generating_ must be held to use, load or free it.
    struct Model {
        Model(const MetalContext& ctx, const ServerSettings& s) : engine(ctx, s.weights, s.context), store(open_store(engine, s)), generator(engine, store.get()) {}
        Engine engine;
        std::unique_ptr<KvStore> store;
        Generator generator;
    };
    void load();
    void unload();
    static std::unique_ptr<KvStore> open_store(Engine& engine, const ServerSettings& s) {
        if (!s.has_cache()) return nullptr;
        if (!can_write_in(s.cache_folder)) {  // for example a drive that is not connected
            std::fprintf(stderr, "cannot use the cache folder %s, running without a cache\n", s.cache_folder.c_str());
            return nullptr;
        }
        const auto time = std::filesystem::last_write_time(s.weights).time_since_epoch();
        return std::make_unique<KvStore>(engine, s.cache_folder, s.weights + std::to_string(std::filesystem::file_size(s.weights)) + "/" + std::to_string(std::chrono::duration_cast<std::chrono::seconds>(time).count()), size_t(s.cache_gb * 1e9));
    }
    static std::string name() { return "LuneLight-v1.1-31B"; }

    ServerSettings settings_;
    Tokenizer tokenizer_;
    MetalContext ctx_;
    std::unique_ptr<Model> model_;
    std::string template_;
    std::mutex generating_;  // one reply at a time
    std::atomic<int> waiting_ = 0;
    std::atomic<int64_t> changed_ = 0;  // time of the last reply that is not saved yet, 0: none
    std::atomic<int64_t> used_ = 0;     // time of the end of the last request
    std::atomic<bool> replying_ = false;
    std::atomic<double> memory_gb_ = 0;  // 0: the model is not loaded
};

}  // namespace

void Server::load() {
    const auto start = Clock::now();
    @autoreleasepool { model_ = std::make_unique<Model>(ctx_, settings_); }
    memory_gb_ = double(model_->engine.bytes_reserved()) / 1e9;
    used_ = std::time(nullptr);
    std::printf("model loaded in %.1f s, %.1f GB\n", std::chrono::duration<double>(Clock::now() - start).count(), gigabytes());
    std::fflush(stdout);
}

void Server::unload() {
    @autoreleasepool { model_.reset(); }
    memory_gb_ = 0;
    malloc_zone_pressure_relief(nullptr, 0);
    std::printf("no request for %d minutes, memory freed\n", settings_.idle_minutes);
    std::fflush(stdout);
}

static void fail(http::Connection& c, int status, const std::string& message) {
    std::fprintf(stderr, "error %d: %s\n", status, message.c_str());
    c.reply(status, "application/json", dump({{"error", {{"code", status}, {"message", message}, {"type", "invalid_request_error"}}}}));
}

void Server::handle(const http::Request& r, http::Connection& c) {
    const auto send = [&](const json& j) { c.reply(200, "application/json", dump(j)); };
    if (r.method == "GET") {
        if (r.path == "/health" || r.path == "/v1/health") return send({{"status", "ok"}});
        if (r.path == "/v1/models" || r.path == "/models")
            return send({{"object", "list"}, {"data", {{{"id", name()}, {"object", "model"}, {"owned_by", "lunelight"}, {"meta", {{"n_ctx_train", 262144}, {"n_vocab", cfg::kVocab}}}}}}});
        if (r.path == "/props") return send(properties());
        if (r.path == "/slots") return send(json::array({{{"id", 0}, {"n_ctx", settings_.context}, {"is_processing", replying_.load()}}}));
    }
    if (r.method == "POST") {
        const auto header = [&](const char* key) { const auto it = r.headers.find(key); return it == r.headers.end() ? std::string() : it->second; };
        if (!same_site(header("origin"), header("host"))) return fail(c, 403, "requests from other web pages are not allowed");
        const auto body = json::parse(r.body.empty() ? "{}" : r.body);
        if (r.path == "/tokenize") {
            json tokens = json::array();
            const std::string text = body.value("content", "");
            if (body.value("add_special", false)) tokens.push_back(token::kBos);
            for (const Token t : tokenizer_.encode(text, body.value("parse_special", true))) tokens.push_back(t);
            return send({{"tokens", tokens}});
        }
        if (r.path == "/detokenize") {
            std::string text;
            for (const Token t : body.at("tokens").get<std::vector<Token>>())
                if (t >= 0 && size_t(t) < tokenizer_.vocab_size()) text += tokenizer_.piece(t);
            return send({{"content", text}});
        }
        if (r.path == "/completion" || r.path == "/completions") return complete(body, c);
        if (r.path == "/props") return send({{"success", true}});
    }
    fail(c, 404, "no such address: " + r.method + " " + r.path);
}

void Server::complete(const json& body, http::Connection& c) {
    CompletionRequest request = CompletionRequest::parse(body);
    std::vector<Token> prompt = tokenizer_.encode(request.prompt);
    if (prompt.empty() || prompt[0] != token::kBos) prompt.insert(prompt.begin(), token::kBos);
    const int room = settings_.context - LUNE_NODES - 1 - int(prompt.size());
    if (prompt.size() < 2) return fail(c, 400, "the prompt is empty");
    if (room < 1) return fail(c, 400, "the prompt has " + std::to_string(prompt.size()) + " tokens, but the context holds " + std::to_string(settings_.context));
    const int limit = request.max_tokens < 0 ? room : std::min(request.max_tokens, room);
    const auto is_end = [](Token t) { return t == token::kEos || t == token::kTurnClose || t == token::kToolResponse; };
    if (request.ignore_end)
        for (const Token t : {token::kEos, token::kTurnClose, token::kToolResponse}) request.sampling.logit_bias.push_back({t, -INFINITY});

    request.sampling.dry_breaker = [this, breakers = request.dry_breakers](Token t) {
        return std::ranges::any_of(breakers, [&](const std::string& s) { return tokenizer_.piece(t).find(s) != std::string_view::npos; });
    };

    ++waiting_;
    std::lock_guard lock(generating_);
    --waiting_;
    if (!c.alive()) return;
    if (request.stream && !c.start_events()) return;
    struct Finally {  // the idle time counts from the end of the request
        Server& s;
        ~Finally() { s.replying_ = false, s.used_ = std::time(nullptr); }
    } finally{*this};
    if (!model_) load();
    Generator& generator = model_->generator;
    replying_ = true;
    generator.stats = {};
    const int reused = generator.start(prompt, request.sampling, request.seed, [&](int, int) { return c.alive() && !server_stopping; });
    const auto& s = generator.stats;
    if (reused < 0) return;

    StopFinder stop(request.stop);
    Detokenizer text(tokenizer_);
    std::string reply, reason;
    int count = 0;
    const auto first = Clock::now();
    const auto timings = [&] {
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - first).count();
        return json{{"prompt_n", s.prefilled}, {"cache_n", reused}, {"prompt_ms", s.prefill_ms}, {"prompt_per_second", s.prefilled / std::max(s.prefill_ms, 1e-3) * 1e3},
                    {"predicted_n", count}, {"predicted_ms", ms}, {"predicted_per_second", count / std::max(ms, 1e-3) * 1e3}, {"tokens_per_round", double(s.tokens) / std::max(s.rounds, 1)}};
    };
    const auto show = [&](const std::string& part) {
        reply += part;
        if (part.empty() || !request.stream) return true;
        return c.event(dump({{"index", 0}, {"content", part}, {"stop", false}, {"tokens_predicted", count}, {"tokens_evaluated", prompt.size()}}));
    };
    while (reason.empty()) {
        std::string part;
        for (const Token t : generator.step()) {
            if (count >= limit) reason = "limit";
            else if (is_end(t)) reason = "eos";
            if (!reason.empty()) break;
            ++count;
            part += stop.push(text.push(t));
            if (!stop.found().empty()) reason = "word";
            if (!reason.empty()) break;
        }
        if (count >= limit && reason.empty()) reason = "limit";
        if (!reason.empty()) part += stop.push(text.flush()) + stop.flush();
        if (!show(part) || !c.alive() || server_stopping) reason = "stopped";
    }
    const json last = {{"index", 0}, {"content", request.stream ? "" : reply}, {"stop", true}, {"stop_type", reason == "stopped" ? "none" : reason}, {"stopping_word", stop.found()},
                       {"model", name()}, {"tokens_predicted", count}, {"tokens_evaluated", prompt.size()}, {"tokens_cached", reused}, {"truncated", false}, {"timings", timings()}};
    if (request.stream) c.event(dump(last));
    else c.reply(200, "application/json", dump(last));
    const json t = timings();
    std::printf("prompt %zu tokens (%d reused, %.1f s), reply %d tokens at %.1f tok/s, %.2f per round, end: %s%s", prompt.size(), reused, s.prefill_ms / 1e3, count,
                t["predicted_per_second"].get<double>(), double(s.tokens) / s.rounds, reason.c_str(), request.ignored.empty() ? "" : ", not supported:");
    for (const auto& x : request.ignored) std::printf(" %s", x.c_str());
    std::puts("");
    std::fflush(stdout);
    changed_ = std::time(nullptr);
}

void Server::watch_idle() {
    for (;;) {
        std::this_thread::sleep_for(std::chrono::seconds(5));
        const auto passed = [](int64_t since, int64_t seconds) { return std::time(nullptr) - since >= seconds; };
        const auto idle = [&] { return memory_gb_ > 0 && settings_.idle_minutes > 0 && passed(used_, settings_.idle_minutes * 60); };
        const auto unsaved = [&] { return changed_ && (passed(changed_, 90) || idle()); };
        if (!unsaved() && !idle()) continue;
        std::lock_guard lock(generating_);
        if (!model_) continue;
        if (unsaved()) {
            changed_ = 0;
            @autoreleasepool { model_->generator.save([this] { return waiting_ > 0; }); }  // without the pool, this thread would keep the KV buffers
            if (waiting_ > 0) changed_ = std::time(nullptr);
        }
        if (idle() && !changed_ && waiting_ == 0) unload();
    }
}

static Server* server_to_save = nullptr;

int run_server(const ServerSettings& settings) {
    std::printf("loading %s\n", settings.weights.c_str());
    std::fflush(stdout);
    Server server(settings);
    server_to_save = &server;
    std::printf("%.1f GB reserved. SillyTavern: API type llama.cpp, address http://%s:%d\n", server.gigabytes(), settings.host.c_str(), settings.port);
    std::fflush(stdout);
    std::thread([&server] { server.watch_idle(); }).detach();
    // Ctrl-C and a normal quit save the chat first.
    static dispatch_source_t sources[2];
    const int signals[2] = {SIGINT, SIGTERM};
    for (int i = 0; i < 2; ++i) {
        signal(signals[i], SIG_IGN);
        sources[i] = dispatch_source_create(DISPATCH_SOURCE_TYPE_SIGNAL, uintptr_t(signals[i]), 0, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0));
        dispatch_source_set_event_handler(sources[i], ^{
            server_stopping = true;
            server_to_save->save_now();
            std::_Exit(0);
        });
        dispatch_resume(sources[i]);
    }
    if (!http::serve(settings.host, settings.port, [&](const http::Request& r, http::Connection& c) { @autoreleasepool { server.handle(r, c); } }))
        return std::fprintf(stderr, "cannot open %s:%d, is another server running?\n", settings.host.c_str(), settings.port), 1;
    return 0;
}

}  // namespace lune
