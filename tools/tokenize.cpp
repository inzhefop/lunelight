// Prints token ids for each NUL-separated text on stdin, one line per text.
// Usage: lune-tokenize TOKENIZER.bin [--plain] < texts
#include "text/tokenizer.h"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <iostream>

int main(int argc, char** argv) {
    if (argc < 2) return std::fprintf(stderr, "usage: lune-tokenize TOKENIZER.bin [--plain]\n"), 2;
    using Clock = std::chrono::steady_clock;
    const auto seconds = [](Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); };
    const auto t0 = Clock::now();
    const lune::Tokenizer tokenizer(argv[1]);
    const bool special = argc < 3 || std::strcmp(argv[2], "--plain") != 0;
    const std::string input{std::istreambuf_iterator<char>(std::cin), {}};
    const auto t1 = Clock::now();
    size_t count = 0;
    std::string out;
    for (size_t start = 0; start < input.size();) {
        size_t end = input.find('\0', start);
        if (end == std::string::npos) end = input.size();
        for (lune::Token t : tokenizer.encode(std::string_view(input).substr(start, end - start), special)) {
            out += std::to_string(t) + ' ';
            ++count;
        }
        out += '\n';
        start = end + 1;
    }
    const auto t2 = Clock::now();
    std::fwrite(out.data(), 1, out.size(), stdout);
    std::fprintf(stderr, "load+read %.3f s, %zu tokens from %zu bytes in %.3f s\n", seconds(t0, t1), count, input.size(), seconds(t1, t2));
}
