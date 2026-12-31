#include "server/server.h"

#include <fcntl.h>
#include <mach-o/dyld.h>
#include <malloc/malloc.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <ctime>
#include <csignal>
#include <deque>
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

ServerSettings ServerSettings::load(const std::string& path) {
    ServerSettings s;
    s.file = path;
    std::ifstream f(path);
    if (!f) return s;
    const auto j = json::parse(f);
    s.weights = j.value("weights", s.weights), s.tokenizer = j.value("tokenizer", s.tokenizer), s.host = j.value("host", s.host);
    s.port = j.value("port", s.port), s.context = j.value("context", s.context) / LUNE_CHUNK * LUNE_CHUNK;
    s.cache_folder = j.value("cache_folder", s.cache_folder), s.cache_gb = j.value("cache_gb", s.cache_gb);
    s.idle_minutes = j.value("idle_minutes", s.idle_minutes);
    return s;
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

// Numbers for the statistics page. Written by the generating thread, read by page requests.
class Statistics {
public:
    void begin(int prompt, int reused, std::vector<std::string> ignored) {
        std::lock_guard lock(mutex_);
        now_ = {{"phase", "prompt"}, {"prompt_tokens", prompt}, {"reused", reused}, {"done", 0}, {"tokens", 0}, {"ignored", ignored}, {"time", std::time(nullptr)}};
    }
    void set(const char* key, json value) {
        std::lock_guard lock(mutex_);
        now_[key] = std::move(value);
    }
    void finish(const std::string& reason) {
        std::lock_guard lock(mutex_);
        now_["reason"] = reason;
        now_.erase("phase");
        history_.push_front(now_);
        if (history_.size() > 200) history_.pop_back();
        now_ = nullptr;
    }
    json read() {
        std::lock_guard lock(mutex_);
        return {{"now", now_}, {"history", history_}};
    }

private:
    std::mutex mutex_;
    json now_;
    std::deque<json> history_;
};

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
    void change_settings(const json& body, http::Connection& c);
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
    void count_cache() {
        if (!model_) return;
        if (const KvStore* store = model_->store.get()) cache_bytes_ = store->bytes(), cached_chats_ = store->snapshots();
        cache_open_ = model_->store != nullptr;
    }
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
    // For the statistics page, which does not wait for generating_.
    std::atomic<const char*> state_ = "asleep";  // or "loading", "ready"
    std::atomic<double> memory_gb_ = 0;
    std::atomic<size_t> cache_bytes_ = 0, cached_chats_ = 0;
    std::atomic<bool> cache_open_ = false;
    Statistics statistics_;
};

}  // namespace

void Server::load() {
    state_ = "loading";
    const auto start = Clock::now();
    @autoreleasepool { model_ = std::make_unique<Model>(ctx_, settings_); }
    memory_gb_ = double(model_->engine.bytes_reserved()) / 1e9;
    count_cache();
    used_ = std::time(nullptr);
    state_ = "ready";
    std::printf("model loaded in %.1f s, %.1f GB\n", std::chrono::duration<double>(Clock::now() - start).count(), gigabytes());
    std::fflush(stdout);
}

void Server::unload() {
    count_cache();
    state_ = "asleep";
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
        if (r.path == "/" || r.path == "/index.html") return c.reply(200, "text/html; charset=utf-8", read_file(LUNE_WEB_DIR "/index.html"));
        if (r.path == "/health" || r.path == "/v1/health") return send({{"status", "ok"}});
        if (r.path == "/v1/models" || r.path == "/models")
            return send({{"object", "list"}, {"data", {{{"id", name()}, {"object", "model"}, {"owned_by", "lunelight"}, {"meta", {{"n_ctx_train", 262144}, {"n_vocab", cfg::kVocab}}}}}}});
        if (r.path == "/props") return send(properties());
        if (r.path == "/slots") return send(json::array({{{"id", 0}, {"n_ctx", settings_.context}, {"is_processing", !statistics_.read()["now"].is_null()}}}));
        if (r.path == "/api/settings")
            return send({{"context", settings_.context}, {"port", settings_.port}, {"host", settings_.host}, {"cache_gb", settings_.cache_gb}, {"idle_minutes", settings_.idle_minutes},
                         {"cache_folder", settings_.cache_folder.empty() ? "" : std::filesystem::absolute(settings_.cache_folder).string()}});
        if (r.path == "/api/stats") {
            json j = statistics_.read();
            j["engine"] = {{"context", settings_.context}, {"memory_gb", gigabytes()}, {"weights", settings_.weights}, {"cache_gb", double(cache_bytes_) / 1e9}, {"cached_chats", cached_chats_.load()}, {"state", state_.load()},
                           {"cache_max_gb", settings_.cache_gb}, {"cache_state", cache_open_ ? "on" : settings_.has_cache() ? "failed" : "off"}};
            return send(j);
        }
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
        if (r.path == "/api/settings") return change_settings(body, c);
    }
    fail(c, 404, "no such address: " + r.method + " " + r.path);
}

// Stores the settings, then replaces this process with a new one that uses them. A running reply finishes first.
void Server::change_settings(const json& body, http::Connection& c) {
    json stored;
    if (std::ifstream f(settings_.file); f) stored = json::parse(f);
    try {
        stored = merge_settings(stored, body);
    } catch (const std::invalid_argument& e) {
        return fail(c, 400, e.what());
    }
    if (const std::string folder = body.contains("cache_folder") ? stored["cache_folder"].get<std::string>() : ""; !folder.empty() && stored.value("cache_gb", 1.0) > 0 && !can_write_in(folder))
        return fail(c, 400, "Lunelight cannot write to the cache folder " + folder);
    const std::string partial = settings_.file + ".partial";
    {
        std::ofstream f(partial);
        f << stored.dump(2) << "\n";
        if (!f.flush()) return fail(c, 500, "cannot write " + settings_.file);
    }
    std::filesystem::rename(partial, settings_.file);
    c.reply(200, "application/json", R"({"restarting": true})");
    std::lock_guard lock(generating_);
    if (model_) model_->generator.save();
    char program[4096];
    uint32_t size = sizeof program;
    if (_NSGetExecutablePath(program, &size)) return;
    std::puts("restarting with new settings");
    std::fflush(stdout);
    char* const arguments[] = {program, settings_.file.data(), nullptr};
    execv(program, arguments);
    std::perror("cannot restart");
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
        ~Finally() { s.count_cache(), s.used_ = std::time(nullptr); }
    } finally{*this};
    if (!model_) load();
    Generator& generator = model_->generator;
    statistics_.begin(int(prompt.size()), 0, request.ignored);
    generator.stats = {};
    const int reused = generator.start(prompt, request.sampling, request.seed, [&](int done, int total) {
        statistics_.set("done", done);
        statistics_.set("reused", int(prompt.size()) - 1 - total);
        return c.alive() && !server_stopping;
    });
    const auto& s = generator.stats;
    if (reused < 0) return statistics_.finish("stopped");
    statistics_.set("reused", reused);
    statistics_.set("prompt_ms", s.prefill_ms);
    statistics_.set("phase", "reply");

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
        statistics_.set("tokens", count);
        statistics_.set("tokens_per_second", timings()["predicted_per_second"]);
        statistics_.set("per_round", double(s.tokens) / s.rounds);
        statistics_.set("round_ms", s.wall_ms / s.rounds);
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
    statistics_.finish(reason);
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
            count_cache();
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
    std::printf("%.1f GB reserved. SillyTavern: API type llama.cpp, address http://%s:%d . The same address shows statistics in a browser.\n", server.gigabytes(), settings.host.c_str(), settings.port);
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
