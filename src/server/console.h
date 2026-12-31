#pragma once
#include <chrono>
#include <mutex>
#include <string>

namespace lune {

// What the server shows in the terminal. Colors, the banner and the status line appear only in a terminal, not in a file or pipe.
class Console {
public:
    Console();
    void banner();
    void line(const std::string& text = "");
    void note(const std::string& text);   // with the time in front, for events between replies
    void error(const std::string& text);  // to stderr
    // A line that the next output replaces, for what is happening right now. Drawn at most 10 times a second unless `now` is set.
    void status(const std::string& text, bool now = false);
    struct Reply {
        size_t prompt = 0;
        int reused = -1;  // -1: cancelled before the prompt was read, the rest is unknown
        double read_seconds = 0;
        int tokens = 0;
        double per_second = 0, per_round = 0;
        std::string end;
    };
    void reply(const Reply& r);  // one row of a table

    std::string soft(const std::string& text) const { return paint("2", text); }
    std::string accent(const std::string& text) const { return paint("1;38;5;208", text); }

private:
    std::string paint(const char* code, const std::string& text) const;
    void print(const std::string& text);  // mutex_ must be held

    std::mutex mutex_;
    bool terminal_, colors_, status_ = false;
    int rows_ = 0;  // replies since the last table head
    std::chrono::steady_clock::time_point drawn_{};
};

std::string thousands(int64_t n);  // 65,536

}  // namespace lune
