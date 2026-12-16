#pragma once
// Trained models behind an HTTP API that OpenAI clients understand.
//
//   class MyModel : public ml::ServedModel { ... chat() writes the answer piece by piece ... };
//   std::vector<std::unique_ptr<ml::ServedModel>> models;  // any number, chosen by "model"
//   ml::ChatServer(std::move(models)).listen("127.0.0.1", 8080);
//
//   GET  /v1/models, /v1/models/{id}
//   POST /v1/chat/completions    messages, stream, stream_options.include_usage, temperature,
//                                top_p, seed, stop, max_tokens / max_completion_tokens
//   POST /v1/completions         the same with "prompt", which is sent as one user message
//
// Only n = 1. Other settings (tools, penalties, ...) are accepted and have no effect. One thread
// per connection; the models run one request at a time. No encryption and no passwords: listen on
// 127.0.0.1 unless everybody in the network may use it.

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "ml/base.hpp"

namespace ml {

struct ChatMessage {
    std::string role, content;  // "system", "user", "assistant", ...
};

struct ChatRequest {
    std::vector<ChatMessage> messages;         // at least one
    float                    temperature = 0;  // 0 = always the most likely token (default)
    float                    top_p       = 1;
    std::uint64_t            seed        = 0;  // random if the client sends none
    int                      max_tokens  = 0;  // 0 = the model decides
};

struct ChatResult {
    int  prompt_tokens     = 0;
    int  completion_tokens = 0;
    bool truncated         = false;  // stopped by max_tokens or the end of the context
};

// Sends a piece of the answer. False: the client has enough, stop writing.
using EmitText = std::function<bool(std::string_view)>;

// A request the model cannot answer: the client gets status 400 and this message.
class BadRequest : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

class ServedModel {
public:
    ServedModel()                              = default;
    virtual ~ServedModel()                     = default;
    ServedModel(const ServedModel&)            = delete;
    ServedModel& operator=(const ServedModel&) = delete;

    virtual std::string id() const = 0;  // the "model" of a request
    // Never called from two threads at once. Pieces may end inside a UTF-8 character.
    virtual ChatResult chat(const ChatRequest& request, const EmitText& emit) = 0;
};

// The next token from its scores: the best one (temperature 0), or a random one among the most
// likely that together have the probability top_p.
int sample_token(std::span<const float> scores, float temperature, float top_p, Rng& rng);

// The two directions of a connection (a socket, or strings in the tests).
class Connection {
public:
    Connection()                                           = default;
    virtual ~Connection()                                  = default;
    Connection(const Connection&)                          = delete;
    Connection&         operator=(const Connection&)       = delete;
    virtual std::size_t read(char* data, std::size_t size) = 0;  // 0 = closed or too slow
    virtual bool        write(std::string_view data)       = 0;  // false = closed
};

class ChatServer {
public:
    explicit ChatServer(std::vector<std::unique_ptr<ServedModel>> models);

    // GET `path` answers with this file, e.g. the parts of a web page. Call before listen().
    void add_file(const std::string& path, std::string type, std::string content);

    void              handle(Connection& c);  // every request of one connection
    [[noreturn]] void listen(const std::string& host, int port);

private:
    struct File {
        std::string type, content;
    };
    ServedModel& find(std::string_view id) const;
    bool         respond(
                Connection&        c,
                const std::string& method,
                const std::string& target,
                const std::string& body,
                bool               keep_alive
            );

    std::vector<std::unique_ptr<ServedModel>> models_;
    std::map<std::string, File>               files_;  // by path
    std::int64_t                              started_;
    std::mutex                                busy_;
};

}  // namespace ml
