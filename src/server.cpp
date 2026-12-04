// zeninfer - server.cpp : Zero-dependency HTTP/1.1 + SSE OpenAI-compatible server with Prefix KV Cache reuse.
#include "server.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "gguf.h"
#include "kernels.h"
#include "model.h"
#include "sample.h"
#include "tokenizer.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
using SocketFd = SOCKET;
static constexpr SocketFd kInvalidSock = INVALID_SOCKET;
static inline void close_sock(SocketFd s) { closesocket(s); }
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
using SocketFd = int;
static constexpr SocketFd kInvalidSock = -1;
static inline void close_sock(SocketFd s) { close(s); }
#endif

namespace zen {

namespace {

std::string json_escape(const std::string& s) {
    std::string o;
    o.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\t': o += "\\t"; break;
            case '\r': o += "\\r"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof buf, "\\u%04x", c);
                    o += buf;
                } else {
                    o += static_cast<char>(c);
                }
        }
    }
    return o;
}

bool send_all(SocketFd fd, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
#ifdef _WIN32
        const int n = ::send(fd, data + sent, static_cast<int>(len - sent), 0);
#else
        const ssize_t n = ::send(fd, data + sent, len - sent, 0);
#endif
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

bool send_str(SocketFd fd, const std::string& s) {
    return send_all(fd, s.data(), s.size());
}

void send_http_json(SocketFd fd, int status, const char* status_text, const std::string& body) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status << " " << status_text << "\r\n"
        << "Content-Type: application/json; charset=utf-8\r\n"
        << "Access-Control-Allow-Origin: *\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Connection: close\r\n\r\n"
        << body;
    send_str(fd, oss.str());
}

struct HttpRequest {
    std::string method;
    std::string path;
    std::string body;
};

bool read_http_request(SocketFd fd, HttpRequest& req) {
    std::string buf;
    buf.reserve(4096);
    char chunk[4096];
    size_t header_end = std::string::npos;
    while (header_end == std::string::npos) {
#ifdef _WIN32
        const int n = ::recv(fd, chunk, sizeof chunk, 0);
#else
        const ssize_t n = ::recv(fd, chunk, sizeof chunk, 0);
#endif
        if (n <= 0) return false;
        buf.append(chunk, static_cast<size_t>(n));
        header_end = buf.find("\r\n\r\n");
        if (buf.size() > (1u << 20)) return false;
    }

    const std::string header_part = buf.substr(0, header_end);
    size_t content_length = 0;
    {
        std::istringstream hs(header_part);
        std::string line;
        if (!std::getline(hs, line)) return false;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        std::istringstream rl(line);
        if (!(rl >> req.method >> req.path)) return false;
        while (std::getline(hs, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            std::string lower = line;
            for (char& c : lower) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            const std::string key = "content-length:";
            if (lower.rfind(key, 0) == 0) {
                content_length = static_cast<size_t>(std::strtoull(line.c_str() + key.size(), nullptr, 10));
            }
        }
    }

    const size_t body_start = header_end + 4;
    if (content_length > (4u << 20)) return false;
    while (buf.size() - body_start < content_length) {
#ifdef _WIN32
        const int n = ::recv(fd, chunk, sizeof chunk, 0);
#else
        const ssize_t n = ::recv(fd, chunk, sizeof chunk, 0);
#endif
        if (n <= 0) break;
        buf.append(chunk, static_cast<size_t>(n));
    }
    req.body = buf.substr(body_start, std::min(content_length, buf.size() - body_start));
    return true;
}

// ---------------------------------------------------------------- Minimal JSON parser

struct JCursor {
    const std::string& s;
    size_t i = 0;

    void skip_ws() {
        while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
    }

    bool consume(char c) {
        skip_ws();
        if (i < s.size() && s[i] == c) { ++i; return true; }
        return false;
    }

    std::string parse_string() {
        skip_ws();
        if (i >= s.size() || s[i] != '"') throw std::runtime_error("json: expected '\"'");
        ++i;
        std::string out;
        while (i < s.size()) {
            char c = s[i++];
            if (c == '"') return out;
            if (c != '\\') { out.push_back(c); continue; }
            if (i >= s.size()) throw std::runtime_error("json: unterminated escape");
            char e = s[i++];
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'u': {
                    if (i + 4 > s.size()) throw std::runtime_error("json: bad \\u escape");
                    const unsigned cp = static_cast<unsigned>(std::strtoul(s.substr(i, 4).c_str(), nullptr, 16));
                    i += 4;
                    if (cp < 0x80) {
                        out.push_back(static_cast<char>(cp));
                    } else if (cp < 0x800) {
                        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                    } else {
                        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                    }
                    break;
                }
                default: out.push_back(e); break;
            }
        }
        throw std::runtime_error("json: unterminated string");
    }

    double parse_number() {
        skip_ws();
        const char* start = s.c_str() + i;
        char* end = nullptr;
        const double v = std::strtod(start, &end);
        if (end == start) throw std::runtime_error("json: expected number");
        i = static_cast<size_t>(end - s.c_str());
        return v;
    }

    bool parse_bool() {
        skip_ws();
        if (s.compare(i, 4, "true") == 0) { i += 4; return true; }
        if (s.compare(i, 5, "false") == 0) { i += 5; return false; }
        throw std::runtime_error("json: expected bool");
    }

    void skip_value() {
        skip_ws();
        if (i >= s.size()) return;
        char c = s[i];
        if (c == '"') { (void)parse_string(); return; }
        if (c == '{') {
            ++i;
            if (consume('}')) return;
            for (;;) {
                (void)parse_string();
                if (!consume(':')) throw std::runtime_error("json: expected ':'");
                skip_value();
                if (consume('}')) return;
                if (!consume(',')) throw std::runtime_error("json: expected ','");
            }
        }
        if (c == '[') {
            ++i;
            if (consume(']')) return;
            for (;;) {
                skip_value();
                if (consume(']')) return;
                if (!consume(',')) throw std::runtime_error("json: expected ','");
            }
        }
        if (c == 't') { i += 4; return; }
        if (c == 'f') { i += 5; return; }
        if (c == 'n') { i += 4; return; }
        (void)parse_number();
    }
};

struct ChatMessage {
    std::string role;
    std::string content;
};

struct ChatRequest {
    std::vector<ChatMessage> messages;
    int max_tokens = 64;
    float temperature = 0.0f;
    int top_k = 40;
    float top_p = 1.0f;
    bool stream = false;
    uint64_t seed = 42;
};

ChatRequest parse_chat_request(const std::string& body) {
    ChatRequest req;
    JCursor c{body, 0};
    if (!c.consume('{')) throw std::runtime_error("json: expected object");
    if (c.consume('}')) return req;
    for (;;) {
        const std::string key = c.parse_string();
        if (!c.consume(':')) throw std::runtime_error("json: expected ':'");
        if (key == "messages") {
            if (!c.consume('[')) throw std::runtime_error("json: messages must be array");
            if (!c.consume(']')) {
                for (;;) {
                    ChatMessage m;
                    if (!c.consume('{')) throw std::runtime_error("json: message must be object");
                    if (!c.consume('}')) {
                        for (;;) {
                            const std::string mk = c.parse_string();
                            if (!c.consume(':')) throw std::runtime_error("json: expected ':'");
                            if (mk == "role") m.role = c.parse_string();
                            else if (mk == "content") m.content = c.parse_string();
                            else c.skip_value();
                            if (c.consume('}')) break;
                            if (!c.consume(',')) throw std::runtime_error("json: expected ','");
                        }
                    }
                    req.messages.push_back(std::move(m));
                    if (c.consume(']')) break;
                    if (!c.consume(',')) throw std::runtime_error("json: expected ','");
                }
            }
        } else if (key == "max_tokens") {
            req.max_tokens = std::max(1, static_cast<int>(c.parse_number()));
        } else if (key == "temperature") {
            req.temperature = static_cast<float>(c.parse_number());
        } else if (key == "top_k") {
            req.top_k = static_cast<int>(c.parse_number());
        } else if (key == "top_p") {
            req.top_p = static_cast<float>(c.parse_number());
        } else if (key == "stream") {
            req.stream = c.parse_bool();
        } else if (key == "seed") {
            req.seed = static_cast<uint64_t>(c.parse_number());
        } else {
            c.skip_value();
        }
        if (c.consume('}')) break;
        if (!c.consume(',')) throw std::runtime_error("json: expected ','");
    }
    return req;
}

std::string format_qwen2_chatml(const std::vector<ChatMessage>& messages) {
    std::string prompt;
    for (const auto& m : messages) {
        prompt += "<|im_start|>" + m.role + "\n" + m.content + "<|im_end|>\n";
    }
    prompt += "<|im_start|>assistant\n";
    return prompt;
}

double ms_since(const std::chrono::steady_clock::time_point& t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

}  // namespace

int run_http_server(const ServerConfig& cfg) {
#ifdef _WIN32
    WSADATA wsa{};
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        throw std::runtime_error("server: WSAStartup failed");
    }
#endif

    GGUFFile g(cfg.model_path);
    Tokenizer tok;
    tok.load_from_gguf(g);
    Model model(g);
    const int use_ctx = std::min(cfg.ctx, model.cfg().n_ctx);
    model.reserve_cache(use_ctx);
    const int32_t eos = static_cast<int32_t>(g.get_u32("tokenizer.ggml.eos_token_id", 151645));
    const std::string model_id = g.get_str("general.name", "zeninfer-qwen2.5");

    SocketFd srv = ::socket(AF_INET, SOCK_STREAM, 0);
    if (srv == kInvalidSock) throw std::runtime_error("server: socket() failed");

    int opt = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&opt), sizeof opt);

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(cfg.port));
    if (inet_pton(AF_INET, cfg.host.c_str(), &addr.sin_addr) != 1) {
        close_sock(srv);
        throw std::runtime_error("server: invalid bind host " + cfg.host);
    }
    if (::bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof addr) != 0) {
        close_sock(srv);
        throw std::runtime_error("server: bind() failed on " + cfg.host + ":" + std::to_string(cfg.port));
    }
    if (::listen(srv, 16) != 0) {
        close_sock(srv);
        throw std::runtime_error("server: listen() failed");
    }

    uint64_t total_requests = 0;
    uint64_t total_prefix_saved = 0;

    std::fprintf(stderr,
                 "zeninfer server listening on http://%s:%d (model=%s, weights=%s, impl=%s, threads=%d, ctx=%d, prefix_cache=%s)\n",
                 cfg.host.c_str(), cfg.port, model_id.c_str(),
                 weights_mode_name(model.mode()), impl_name(impl()), threads(),
                 use_ctx, cfg.prefix_cache ? "on" : "off");
    std::fflush(stderr);

    for (;;) {
        SocketFd cli = ::accept(srv, nullptr, nullptr);
        if (cli == kInvalidSock) continue;

        try {
            HttpRequest req;
            if (!read_http_request(cli, req)) {
                close_sock(cli);
                continue;
            }

            if (req.method == "OPTIONS") {
                send_str(cli,
                         "HTTP/1.1 204 No Content\r\n"
                         "Access-Control-Allow-Origin: *\r\n"
                         "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                         "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
                         "Connection: close\r\n\r\n");
                close_sock(cli);
                continue;
            }

            if (req.method == "GET" && req.path == "/health") {
                char buf[512];
                std::snprintf(
                    buf, sizeof buf,
                    "{\"status\":\"ok\",\"model\":\"%s\",\"weights_mode\":\"%s\",\"impl\":\"%s\","
                    "\"threads\":%d,\"ctx\":%d,\"prefix_cache\":%s,\"requests\":%llu,\"prefix_tokens_saved\":%llu}",
                    json_escape(model_id).c_str(), weights_mode_name(model.mode()), impl_name(impl()),
                    threads(), use_ctx, cfg.prefix_cache ? "true" : "false",
                    static_cast<unsigned long long>(total_requests),
                    static_cast<unsigned long long>(total_prefix_saved));
                send_http_json(cli, 200, "OK", buf);
                close_sock(cli);
                continue;
            }

            if (req.method == "GET" && req.path == "/v1/models") {
                std::string body = "{\"object\":\"list\",\"data\":[{\"id\":\"" + json_escape(model_id) +
                                   "\",\"object\":\"model\",\"owned_by\":\"zeninfer\"}]}";
                send_http_json(cli, 200, "OK", body);
                close_sock(cli);
                continue;
            }

            if (req.method == "POST" && req.path == "/v1/chat/completions") {
                ChatRequest creq = parse_chat_request(req.body);
                if (creq.messages.empty()) {
                    send_http_json(cli, 400, "Bad Request", "{\"error\":\"messages cannot be empty\"}");
                    close_sock(cli);
                    continue;
                }

                const std::string prompt_text = format_qwen2_chatml(creq.messages);
                const std::vector<int32_t> prompt_ids = tok.encode(prompt_text, true);
                if (static_cast<int>(prompt_ids.size()) + creq.max_tokens + 4 > use_ctx) {
                    send_http_json(cli, 400, "Bad Request", "{\"error\":\"prompt + max_tokens exceeds server ctx\"}");
                    close_sock(cli);
                    continue;
                }

                ++total_requests;
                const auto t_req0 = std::chrono::steady_clock::now();
                int64_t cached_tokens = 0;
                const std::vector<float>& init_logits =
                    model.eval_with_prefix_cache(prompt_ids, cfg.prefix_cache, &cached_tokens);
                total_prefix_saved += static_cast<uint64_t>(cached_tokens);
                std::vector<float> logits(init_logits.begin(), init_logits.end());

                Rng rng(creq.seed);
                SamplingParams sp;
                sp.temp = creq.temperature;
                sp.top_k = creq.top_k;
                sp.top_p = creq.top_p;

                if (creq.stream) {
                    send_str(cli,
                             "HTTP/1.1 200 OK\r\n"
                             "Content-Type: text/event-stream; charset=utf-8\r\n"
                             "Cache-Control: no-cache\r\n"
                             "Access-Control-Allow-Origin: *\r\n"
                             "Connection: close\r\n\r\n");
                }

                std::vector<int32_t> gen;
                std::string full_text;
                std::string finish_reason = "length";
                double ttft_ms = 0.0;
                double decode_ms = 0.0;

                for (int step = 0; step < creq.max_tokens; ++step) {
                    const int32_t next = sample_token(logits.data(), model.cfg().n_vocab, sp, gen, rng);
                    if (step == 0) ttft_ms = ms_since(t_req0);
                    if (next == eos) {
                        finish_reason = "stop";
                        break;
                    }
                    gen.push_back(next);
                    const std::string piece = tok.decode({next});
                    full_text += piece;

                    if (creq.stream) {
                        std::string chunk = "data: {\"id\":\"chatcmpl-zen\",\"object\":\"chat.completion.chunk\","
                                            "\"model\":\"" + json_escape(model_id) + "\","
                                            "\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" +
                                            json_escape(piece) + "\"},\"finish_reason\":null}]}\n\n";
                        if (!send_str(cli, chunk)) break;
                    }

                    if (step + 1 < creq.max_tokens) {
                        const auto d0 = std::chrono::steady_clock::now();
                        const std::vector<float>& row = model.eval({next});
                        logits.assign(row.begin(), row.end());
                        decode_ms += ms_since(d0);
                    }
                }
                if (gen.empty()) ttft_ms = ms_since(t_req0);
                const double tpot_ms = gen.size() > 1 ? decode_ms / static_cast<double>(gen.size() - 1) : 0.0;

                if (creq.stream) {
                    char tail[512];
                    std::snprintf(
                        tail, sizeof tail,
                        "data: {\"id\":\"chatcmpl-zen\",\"object\":\"chat.completion.chunk\","
                        "\"model\":\"%s\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"%s\"}],"
                        "\"timings\":{\"ttft_ms\":%.3f,\"tpot_ms\":%.3f,\"prefix_cached_tokens\":%lld,"
                        "\"prompt_tokens\":%zu,\"completion_tokens\":%zu}}\n\ndata: [DONE]\n\n",
                        json_escape(model_id).c_str(), finish_reason.c_str(), ttft_ms, tpot_ms,
                        static_cast<long long>(cached_tokens), prompt_ids.size(), gen.size());
                    send_str(cli, tail);
                } else {
                    std::ostringstream oss;
                    oss << "{\"id\":\"chatcmpl-zen\",\"object\":\"chat.completion\",\"model\":\""
                        << json_escape(model_id) << "\",\"choices\":[{\"index\":0,"
                        << "\"message\":{\"role\":\"assistant\",\"content\":\"" << json_escape(full_text)
                        << "\"},\"finish_reason\":\"" << finish_reason << "\"}],"
                        << "\"usage\":{\"prompt_tokens\":" << prompt_ids.size()
                        << ",\"completion_tokens\":" << gen.size()
                        << ",\"total_tokens\":" << (prompt_ids.size() + gen.size()) << "},"
                        << "\"timings\":{\"ttft_ms\":" << ttft_ms
                        << ",\"tpot_ms\":" << tpot_ms
                        << ",\"prefix_cached_tokens\":" << cached_tokens << "}}";
                    send_http_json(cli, 200, "OK", oss.str());
                }
                close_sock(cli);
                continue;
            }

            send_http_json(cli, 404, "Not Found", "{\"error\":\"not found\"}");
            close_sock(cli);
        } catch (const std::exception& e) {
            send_http_json(cli, 400, "Bad Request", "{\"error\":\"" + json_escape(e.what()) + "\"}");
            close_sock(cli);
        }
    }
    return 0;
}

}  // namespace zen
