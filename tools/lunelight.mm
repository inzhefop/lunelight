// The server. Usage: lunelight [SETTINGS.json]   (from the repository root; default lunelight.json, see src/server/server.h)
#include "server/server.h"

int main(int argc, char** argv) { return lune::run_server(lune::ServerSettings::load(argc > 1 ? argv[1] : "lunelight.json")); }
