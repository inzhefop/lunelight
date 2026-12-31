#include "server/console.h"

#include <sys/ioctl.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <format>

namespace lune {

static int columns() {
    winsize size{};
    return ioctl(STDOUT_FILENO, TIOCGWINSZ, &size) == 0 && size.ws_col ? size.ws_col : 80;
}

static std::string clock_time() {
    const std::time_t now = std::time(nullptr);
    std::tm local{};
    localtime_r(&now, &local);
    char text[16];
    std::strftime(text, sizeof text, "%H:%M:%S", &local);
    return text;
}

std::string thousands(int64_t n) {
    std::string s = std::to_string(n);
    for (int64_t at = int64_t(s.size()) - 3; at > (n < 0 ? 1 : 0); at -= 3) s.insert(size_t(at), ",");
    return s;
}

Console::Console() {
    const char* const term = std::getenv("TERM");
    const char* const plain = std::getenv("NO_COLOR");
    terminal_ = isatty(STDOUT_FILENO) && term && std::strcmp(term, "dumb") != 0;
    colors_ = terminal_ && !(plain && *plain);
}

std::string Console::paint(const char* code, const std::string& text) const {
    return colors_ ? std::format("\x1b[{}m{}\x1b[0m", code, text) : text;
}

void Console::print(const std::string& text) {
    if (status_) std::fputs("\r\x1b[K", stdout);
    status_ = false;
    std::fputs(text.c_str(), stdout);
    std::fflush(stdout);
}

void Console::banner() {
    // The font is "ANSI Shadow". The colors are those of the moon in the icon.
    static constexpr struct { const char *color, *text; } rows[] = {
        {"38;5;221", "██╗     ██╗   ██╗███╗   ██╗███████╗██╗     ██╗ ██████╗ ██╗  ██╗████████╗"},
        {"38;5;220", "██║     ██║   ██║████╗  ██║██╔════╝██║     ██║██╔════╝ ██║  ██║╚══██╔══╝"},
        {"38;5;214", "██║     ██║   ██║██╔██╗ ██║█████╗  ██║     ██║██║  ███╗███████║   ██║"},
        {"38;5;208", "██║     ██║   ██║██║╚██╗██║██╔══╝  ██║     ██║██║   ██║██╔══██║   ██║"},
        {"38;5;202", "███████╗╚██████╔╝██║ ╚████║███████╗███████╗██║╚██████╔╝██║  ██║   ██║"},
        {"38;5;166", "╚══════╝ ╚═════╝ ╚═╝  ╚═══╝╚══════╝╚══════╝╚═╝ ╚═════╝ ╚═╝  ╚═╝   ╚═╝"},
    };
    std::lock_guard lock(mutex_);
    if (!terminal_) return;
    std::string text = "\n";
    if (columns() < 76) text += "  " + accent("Lunelight") + "\n";
    else for (const auto& row : rows) text += "  " + paint(row.color, row.text) + "\n";
    print(text + "\n");
}

void Console::line(const std::string& text) {
    std::lock_guard lock(mutex_);
    print(text.empty() ? "\n" : "  " + text + "\n");
}

void Console::note(const std::string& text) { line(soft(clock_time() + "  " + text)); }

void Console::error(const std::string& text) {
    std::string shown = text;  // may quote a request, which must not control the terminal
    for (char& c : shown)
        if (static_cast<unsigned char>(c) < 32 || c == 127) c = '?';
    std::lock_guard lock(mutex_);
    print("");
    std::fprintf(stderr, "  %s  %s\n", colors_ && isatty(STDERR_FILENO) ? "\x1b[1;31merror\x1b[0m" : "error", shown.c_str());
}

void Console::status(const std::string& text, bool now) {
    std::lock_guard lock(mutex_);
    const auto time = std::chrono::steady_clock::now();
    if (!terminal_ || columns() < 76 || (!now && time - drawn_ < std::chrono::milliseconds(100))) return;  // a line that wraps could not be replaced
    drawn_ = time;
    print("  " + text);
    status_ = true;
}

void Console::reply(const Reply& r) {
    std::lock_guard lock(mutex_);
    std::string text;
    if (rows_++ % 20 == 0) text += "\n  " + soft(std::format("{:<8}  {:>7}  {:>6}  {:>7}  {:>6}  {:>8}  {:>9}  {}", "Time", "Prompt", "Reused", "Read in", "Reply", "Tokens/s", "Per round", "End")) + "\n";
    const bool read = r.reused >= 0;
    const auto known = [&](const std::string& value) { return read ? value : std::string("-"); };
    text += "  " + soft(clock_time()) + std::format("  {:>7}  {:>6}  {:>7}  {:>6}  ", thousands(int64_t(r.prompt)), known(std::format("{:.0f}%", 100.0 * r.reused / double(r.prompt))), known(std::format("{:.1f} s", r.read_seconds)), known(thousands(r.tokens)));
    text += accent(std::format("{:>8}", known(std::format("{:.1f}", r.per_second)))) + std::format("  {:>9}  ", known(std::format("{:.2f}", r.per_round))) + r.end + "\n";
    print(text);
}

}  // namespace lune
