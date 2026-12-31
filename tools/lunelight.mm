// The server. Usage: lunelight [SETTINGS.json]   (from the repository root; default lunelight.json, see src/server/server.h)
#include "server/server.h"

#include <cstdio>

int main(int argc, char** argv) {
    const char* file = argc > 1 ? argv[1] : "lunelight.json";
    lune::ServerSettings settings;
    try {
        settings = lune::ServerSettings::load(file);
    } catch (const std::exception& e) {
        return std::fprintf(stderr, "%s: %s\n", file, e.what()), 1;
    }
    return lune::run_server(settings);
}
