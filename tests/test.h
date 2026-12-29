#pragma once
// Minimal test registry. `lune-tests NAME` runs one test, no argument runs all.
#include <cstdio>
#include <functional>
#include <vector>

struct TestCase {
    const char* name;
    std::function<void()> run;
};
std::vector<TestCase>& test_registry();
extern int g_test_failures;

struct TestRegistrar {
    TestRegistrar(const char* name, std::function<void()> fn) { test_registry().push_back({name, std::move(fn)}); }
};

#define TEST(name)                                          \
    static void test_##name();                              \
    static TestRegistrar registrar_##name(#name, test_##name); \
    static void test_##name()

#define CHECK(cond)                                                          \
    do {                                                                     \
        if (!(cond)) {                                                       \
            std::fprintf(stderr, "%s:%d: CHECK(%s)\n", __FILE__, __LINE__, #cond); \
            ++g_test_failures;                                               \
        }                                                                    \
    } while (0)
