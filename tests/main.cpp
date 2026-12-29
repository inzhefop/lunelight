#include "test.h"

#include <cstring>

int g_test_failures = 0;
std::vector<TestCase>& test_registry() {
    static std::vector<TestCase> tests;
    return tests;
}

int main(int argc, char** argv) {
    int ran = 0;
    for (const TestCase& t : test_registry()) {
        if (argc > 1 && std::strcmp(argv[1], t.name) != 0) continue;
        const int before = g_test_failures;
        t.run();
        std::printf("%s %s\n", g_test_failures == before ? "ok  " : "FAIL", t.name);
        ++ran;
    }
    if (ran == 0) {
        std::fprintf(stderr, "no matching test\n");
        return 2;
    }
    return g_test_failures ? 1 : 0;
}
