#include "server/http.h"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <exception>
#include <thread>

namespace lune::http {

static constexpr size_t kMaxBody = size_t(64) << 20, kMaxHead = 64 << 10;

bool Connection::send_all(std::string_view data) {
    while (!data.empty()) {
        const ssize_t n = send(fd_, data.data(), data.size(), 0);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        data.remove_prefix(size_t(n));
    }
    return true;
}

void Connection::reply(int status, std::string_view type, std::string_view body) {
    const char* reason = status == 200 ? "OK" : status == 400 ? "Bad Request" : status == 403 ? "Forbidden" : status == 404 ? "Not Found" : status == 503 ? "Service Unavailable" : "Error";
    std::string out = "HTTP/1.1 " + std::to_string(status) + " " + reason + "\r\nContent-Type: " + std::string(type) +
                      "\r\nContent-Length: " + std::to_string(body.size()) + "\r\nCache-Control: no-store\r\n\r\n";
    out += body;
    send_all(out);
}

bool Connection::start_events() {
    streaming_ = true;
    return send_all("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n");
}

bool Connection::event(std::string_view data) { return send_all("data: " + std::string(data) + "\n\n"); }

bool Connection::alive() const {
    pollfd p{fd_, POLLIN, 0};
    if (poll(&p, 1, 0) <= 0) return true;
    if (p.revents & (POLLHUP | POLLERR | POLLNVAL)) return false;
    char c;
    return recv(fd_, &c, 1, MSG_PEEK | MSG_DONTWAIT) != 0;
}

static bool read_request(int fd, std::string& buffer, Request& r) {
    size_t end;
    char part[16384];
    while ((end = buffer.find("\r\n\r\n")) == std::string::npos) {
        if (buffer.size() > kMaxHead) return false;
        const ssize_t n = recv(fd, part, sizeof part, 0);
        if (n <= 0) return false;
        buffer.append(part, size_t(n));
    }
    r = {};
    size_t at = buffer.find("\r\n");
    const std::string line = buffer.substr(0, at);
    const size_t a = line.find(' '), b = line.find(' ', a + 1);
    if (a == std::string::npos || b == std::string::npos) return false;
    r.method = line.substr(0, a);
    r.path = line.substr(a + 1, b - a - 1);
    r.path = r.path.substr(0, r.path.find('?'));
    while (at < end) {
        const size_t from = at + 2, to = std::min(buffer.find("\r\n", from), end), colon = buffer.find(':', from);
        if (colon < to) {
            std::string name = buffer.substr(from, colon - from);
            std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) { return char(std::tolower(c)); });
            size_t value = colon + 1;
            while (value < to && buffer[value] == ' ') ++value;
            r.headers[name] = buffer.substr(value, to - value);
        }
        at = to;
    }
    const auto length = r.headers.find("content-length");
    const size_t size = length == r.headers.end() ? 0 : std::strtoull(length->second.c_str(), nullptr, 10);
    if (size > kMaxBody || r.headers.contains("transfer-encoding")) return false;
    if (r.headers.contains("expect")) send(fd, "HTTP/1.1 100 Continue\r\n\r\n", 25, 0);
    buffer.erase(0, end + 4);
    while (buffer.size() < size) {
        const ssize_t n = recv(fd, part, sizeof part, 0);
        if (n <= 0) return false;
        buffer.append(part, size_t(n));
    }
    r.body = buffer.substr(0, size);
    buffer.erase(0, size);
    return true;
}

bool serve(const std::string& host, int port, std::function<void(const Request&, Connection&)> handler) {
    const int listener = socket(AF_INET, SOCK_STREAM, 0), on = 1;
    setsockopt(listener, SOL_SOCKET, SO_REUSEADDR, &on, sizeof on);
    fcntl(listener, F_SETFD, FD_CLOEXEC);  // a restart replaces the process and opens the port again
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_port = htons(uint16_t(port));
    if (inet_pton(AF_INET, host.c_str(), &address.sin_addr) != 1 || bind(listener, reinterpret_cast<sockaddr*>(&address), sizeof address) || listen(listener, 16)) {
        close(listener);
        return false;
    }
    for (;;) {
        const int fd = accept(listener, nullptr, nullptr);
        if (fd < 0) continue;
        fcntl(fd, F_SETFD, FD_CLOEXEC);
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &on, sizeof on);
        setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &on, sizeof on);
        std::thread([fd, handler] {
            std::string buffer;
            Request r;
            while (read_request(fd, buffer, r)) {
                Connection c(fd);
                try {
                    handler(r, c);
                } catch (const std::exception& e) {
                    if (!c.streaming()) c.reply(400, "text/plain", e.what());
                }
                if (c.streaming() || (r.headers.contains("connection") && r.headers["connection"] == "close")) break;
            }
            close(fd);
        }).detach();
    }
}

}  // namespace lune::http
