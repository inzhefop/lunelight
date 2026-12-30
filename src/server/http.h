#pragma once
#include <functional>
#include <map>
#include <string>
#include <string_view>

// A small HTTP/1.1 server for a trusted local client: one thread per connection, bodies need a Content-Length.
namespace lune::http {

struct Request {
    std::string method, path, body;
    std::map<std::string, std::string> headers;  // lower-case names
};

class Connection {
public:
    explicit Connection(int fd) : fd_(fd) {}
    void reply(int status, std::string_view type, std::string_view body);
    // Server-sent events. Returns false once the client is gone.
    bool start_events();
    bool event(std::string_view data);
    bool alive() const;  // false when the client has closed the connection
    bool streaming() const { return streaming_; }

private:
    bool send_all(std::string_view data);
    int fd_;
    bool streaming_ = false;
};

// Serves until the process ends. Returns false if the port cannot be opened.
bool serve(const std::string& host, int port, std::function<void(const Request&, Connection&)> handler);

}  // namespace lune::http
