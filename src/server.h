// zeninfer - server.h : Minimal zero-dependency OpenAI-compatible HTTP/SSE inference server.
#pragma once

#include <string>

namespace zen {

struct ServerConfig {
    std::string model_path;
    std::string host = "127.0.0.1";
    int port = 8080;
    int ctx = 2048;
    bool prefix_cache = true;
};

// Blocks serving requests until SIGINT/SIGTERM or fatal socket error.
int run_http_server(const ServerConfig& cfg);

}  // namespace zen
