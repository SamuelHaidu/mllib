#include "ml/serve.hpp"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <numeric>
#include <optional>
#include <random>
#include <thread>
#include <utility>

#include "ml/json.hpp"
#include "platform.hpp"

namespace ml {

namespace {

constexpr std::size_t kMaxHeader      = 64 << 10;
constexpr std::size_t kMaxBody        = 16 << 20;
constexpr int         kTimeoutSeconds = 60;

// ---- HTTP ------------------------------------------------------------------------------------

struct HttpError {
    int         status;
    std::string message;
    std::string code = {};
};

struct HttpRequest {
    std::string                                      method, path, body;
    std::vector<std::pair<std::string, std::string>> headers;  // names in lower case
    bool                                             keep_alive = true;

    std::string header(std::string_view name) const {
        for (const auto& [k, v] : headers) {
            if (k == name) {
                return v;
            }
        }
        return {};
    }
};

std::string lower(std::string s) {
    for (char& c : s) {
        c = c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c;
    }
    return s;
}

std::string trim(std::string_view s) {
    const auto first = s.find_first_not_of(" \t\r\n");
    return first == s.npos
               ? std::string()
               : std::string(s.substr(first, s.find_last_not_of(" \t\r\n") - first + 1));
}

// Cuts the part before `mark` off the text (all of it without one).
std::string_view cut(std::string_view& text, std::string_view mark) {
    const auto             at   = text.find(mark);
    const std::string_view part = text.substr(0, at);
    text.remove_prefix(at == text.npos ? text.size() : at + mark.size());
    return part;
}

class HttpReader {
public:
    explicit HttpReader(Connection& c) : c_(c) {}

    // Nothing if the client closed the connection between two requests.
    std::optional<HttpRequest> next() {
        while (buffer_.starts_with("\r\n")) {  // some clients send one too many
            buffer_.erase(0, 2);
        }
        const std::size_t end = find("\r\n\r\n", kMaxHeader, 431);
        if (end == std::string::npos) {
            return std::nullopt;
        }
        const std::string head = take(end + 4).substr(0, end);
        std::string_view  rest = head;
        HttpRequest       r;
        std::string_view  line    = cut(rest, "\r\n");
        r.method                  = cut(line, " ");
        std::string_view target   = cut(line, " ");
        r.path                    = cut(target, "?");
        const std::string version = std::string(line);
        if (!version.starts_with("HTTP/1.")) {
            throw HttpError{400, "not an HTTP/1.1 request"};
        }
        while (!rest.empty()) {
            std::string_view field = cut(rest, "\r\n");
            const auto       name  = cut(field, ":");
            r.headers.emplace_back(lower(std::string(name)), trim(field));
        }
        const std::string connection = lower(r.header("connection"));
        r.keep_alive = version == "HTTP/1.0" ? connection == "keep-alive" : connection != "close";
        if (lower(r.header("expect")) == "100-continue") {
            c_.write("HTTP/1.1 100 Continue\r\n\r\n");
        }
        if (lower(r.header("transfer-encoding")) == "chunked") {
            read_chunks(r.body);
        } else if (const std::string length = r.header("content-length"); !length.empty()) {
            r.body = need(size(length, 10));
        }
        return r;
    }

private:
    bool more() {
        char              part[4096];
        const std::size_t n = c_.read(part, sizeof part);
        buffer_.append(part, n);
        return n > 0;
    }
    std::string take(std::size_t n) {
        std::string s = buffer_.substr(0, n);
        buffer_.erase(0, n);
        return s;
    }
    // Where `mark` starts in the buffer, read on until it is there; npos: the connection ended.
    std::size_t find(std::string_view mark, std::size_t limit, int status) {
        std::size_t at = 0;
        while ((at = buffer_.find(mark)) == std::string::npos) {
            if (buffer_.size() > limit) {
                throw HttpError{status, "the request is too large"};
            }
            if (!more()) {
                return at;
            }
        }
        return at;
    }
    std::string need(std::size_t n) {
        if (n > kMaxBody) {
            throw HttpError{413, "the request is too large"};
        }
        while (buffer_.size() < n) {
            if (!more()) {
                throw HttpError{400, "the request ended early"};
            }
        }
        return take(n);
    }
    static std::size_t size(std::string_view digits, int base) {
        std::size_t n = 0;
        const auto  r = std::from_chars(digits.data(), digits.data() + digits.size(), n, base);
        if (r.ec != std::errc{} || r.ptr != digits.data() + digits.size()) {
            throw HttpError{400, "a wrong length in the request"};
        }
        return n;
    }
    void read_chunks(std::string& body) {
        while (true) {
            const std::size_t end = find("\r\n", kMaxHeader, 400);
            if (end == std::string::npos) {
                throw HttpError{400, "the request ended early"};
            }
            const std::string line = take(end + 2).substr(0, end);
            std::string_view  rest = line;
            const std::size_t n    = size(trim(cut(rest, ";")), 16);
            if (n == 0) {
                while (true) {  // fields after the body, up to an empty line
                    const std::size_t stop = find("\r\n", kMaxHeader, 400);
                    if (stop == std::string::npos || stop == 0) {
                        take(stop == 0 ? 2 : 0);
                        return;
                    }
                    take(stop + 2);
                }
            }
            if (n > kMaxBody || body.size() + n > kMaxBody) {
                throw HttpError{413, "the request is too large"};
            }
            body += need(n + 2).substr(0, n);
        }
    }

    Connection& c_;
    std::string buffer_;
};

const char* reason(int status) {
    switch (status) {
        case 200:
            return "OK";
        case 204:
            return "No Content";
        case 400:
            return "Bad Request";
        case 404:
            return "Not Found";
        case 405:
            return "Method Not Allowed";
        case 413:
            return "Content Too Large";
        case 431:
            return "Request Header Fields Too Large";
        default:
            return "Internal Server Error";
    }
}

// Web pages of any origin may call the server.
std::string head(int status, const std::string& fields) {
    return "HTTP/1.1 " + std::to_string(status) + " " + reason(status)
           + "\r\nAccess-Control-Allow-Origin: *\r\n" + fields + "\r\n";
}

bool send_body(
    Connection& c, int status, const std::string& type, const std::string& body, bool keep_alive
) {
    return c.write(
        head(
            status,
            "Content-Type: " + type + "\r\nContent-Length: " + std::to_string(body.size()) + "\r\n"
                + (keep_alive ? "" : "Connection: close\r\n")
        )
        + body
    );
}

bool send_json(Connection& c, int status, const Json& body, bool keep_alive) {
    return send_body(c, status, "application/json", body.dump(), keep_alive);
}

Json error_json(const HttpError& e) {
    const char* type = e.status < 500 ? "invalid_request_error" : "server_error";
    return Json::Object{
        {"error",
         Json::Object{
             {"message", e.message},
             {"type", type},
             {"param", Json()},
             {"code", e.code.empty() ? Json() : Json(e.code)}
         }}
    };
}

// ---- the OpenAI format -----------------------------------------------------------------------

// Numbers and texts of a request; null is the same as not there.
std::optional<double> number(const Json& body, const char* key, double low, double high) {
    const Json& v = body[key];
    if (v.is_null()) {
        return std::nullopt;
    }
    if (v.number() == nullptr || *v.number() < low || *v.number() > high) {
        char range[64];
        std::snprintf(range, sizeof range, " must be a number from %g to %g", low, high);
        throw BadRequest(std::string(key) + range);
    }
    return *v.number();
}

bool flag(const Json& v, const char* name) {
    if (!v.is_null() && v.boolean() == nullptr) {
        throw BadRequest(std::string(name) + " must be true or false");
    }
    return v.boolean() != nullptr && *v.boolean();
}

// The content of a message: a text, or parts {"type": "text", "text": ...}.
std::string content_text(const Json& content) {
    if (content.is_null()) {  // e.g. an assistant message with tool calls only
        return {};
    }
    if (const std::string* s = content.string()) {
        return *s;
    }
    std::string out;
    if (content.array() == nullptr) {
        throw BadRequest("the content of a message must be a text or a list of parts");
    }
    for (const Json& part : *content.array()) {
        const std::string* text = part["text"].string();
        if (text == nullptr) {
            throw BadRequest("only text parts are supported in a message");
        }
        out += *text;
    }
    return out;
}

struct Call {
    ChatRequest              chat;
    std::vector<std::string> stop;
    bool                     stream = false, include_usage = false;
};

Call read_call(const Json& body, bool is_chat) {
    Call call;
    if (is_chat) {
        const Json::Array* messages = body["messages"].array();
        if (messages == nullptr || messages->empty()) {
            throw BadRequest("messages must be a list with at least one message");
        }
        for (const Json& m : *messages) {
            const std::string* role = m["role"].string();
            if (role == nullptr) {
                throw BadRequest("every message needs a role");
            }
            call.chat.messages.push_back({*role, content_text(m["content"])});
        }
    } else {
        const Json&        prompt = body["prompt"];
        const Json::Array* list   = prompt.array();
        const std::string* text =
            list != nullptr && list->size() == 1 ? list->front().string() : prompt.string();
        if (text == nullptr) {
            throw BadRequest("prompt must be one text");
        }
        call.chat.messages.push_back({"user", *text});
    }
    if (number(body, "n", 1, 128).value_or(1) != 1) {
        throw BadRequest("only n = 1 is supported");
    }
    ChatRequest& c   = call.chat;
    c.temperature    = static_cast<float>(number(body, "temperature", 0, 2).value_or(0));
    c.top_p          = static_cast<float>(number(body, "top_p", 0, 1).value_or(1));
    const auto limit = number(body, "max_completion_tokens", 1, 1e9);
    c.max_tokens =
        static_cast<int>(limit ? *limit : number(body, "max_tokens", 1, 1e9).value_or(0));
    const auto seed = number(body, "seed", -9.2e18, 9.2e18);
    c.seed          = seed ? static_cast<std::uint64_t>(static_cast<std::int64_t>(*seed))
                           : std::random_device{}();
    if (const Json& stop = body["stop"]; stop.string() != nullptr) {
        call.stop.push_back(*stop.string());
    } else if (stop.array() != nullptr) {
        for (const Json& s : *stop.array()) {
            if (s.string() == nullptr) {
                throw BadRequest("stop must be a text or a list of texts");
            }
            call.stop.push_back(*s.string());
        }
    } else if (!stop.is_null()) {
        throw BadRequest("stop must be a text or a list of texts");
    }
    std::erase(call.stop, "");
    call.stream        = flag(body["stream"], "stream");
    call.include_usage = flag(body["stream_options"]["include_usage"], "include_usage");
    return call;
}

// Holds back what is not safe to send yet: half a UTF-8 character, and what may be the beginning
// of a stop text.
class TextFilter {
public:
    explicit TextFilter(const std::vector<std::string>& stop) : stop_(stop) {}

    // The text to send now. After a stop text was found, stopped() is true and nothing follows.
    std::string push(std::string_view piece) {
        if (stopped_) {
            return {};
        }
        held_ += piece;
        std::size_t end = std::string::npos;
        for (const std::string& s : stop_) {
            end = std::min(end, held_.find(s));
        }
        if (end != std::string::npos) {
            stopped_ = true;
            return held_.substr(0, end);
        }
        std::size_t safe = held_.size();
        for (const std::string& s : stop_) {
            for (std::size_t n = std::min(s.size() - 1, held_.size()); n > 0; --n) {
                if (held_.ends_with(std::string_view(s).substr(0, n))) {
                    safe = std::min(safe, held_.size() - n);
                    break;
                }
            }
        }
        for (std::size_t i = held_.size() - std::min<std::size_t>(3, held_.size()); i < safe; ++i) {
            safe = utf8_length(held_, i) < 0 ? i : safe;
        }
        std::string out = held_.substr(0, safe);
        held_.erase(0, safe);
        return out;
    }
    std::string rest() { return stopped_ ? std::string() : std::exchange(held_, {}); }
    bool        stopped() const { return stopped_; }

private:
    const std::vector<std::string>& stop_;
    std::string                     held_;
    bool                            stopped_ = false;
};

// Writes the answer of one request, whole or as a stream of events.
class Answer {
public:
    Answer(Connection& c, const Call& call, bool is_chat, std::string model, bool keep_alive)
        : c_(c),
          call_(call),
          chat_(is_chat),
          keep_alive_(keep_alive),
          model_(std::move(model)),
          created_(static_cast<std::int64_t>(std::time(nullptr))) {
        static std::atomic<int> count{0};
        id_ = (chat_ ? "chatcmpl-" : "cmpl-") + std::to_string(created_) + "-"
              + std::to_string(++count);
    }

    bool started() const { return started_; }  // a stream that has sent something

    bool text(const std::string& piece) {  // false: the client has gone
        if (!call_.stream) {
            all_ += piece;
            return true;
        }
        return begin() && (piece.empty() || event(choice(piece, Json())));
    }

    // False if the connection has to be closed.
    bool finish(const ChatResult& r) {
        const Json why   = r.truncated ? "length" : "stop";
        const Json usage = Json::Object{
            {"prompt_tokens", r.prompt_tokens},
            {"completion_tokens", r.completion_tokens},
            {"total_tokens", r.prompt_tokens + r.completion_tokens}
        };
        if (!call_.stream) {
            Json::Object body = common(chat_ ? "chat.completion" : "text_completion");
            Json::Object c{{"index", 0}};
            if (chat_) {
                c.emplace_back(
                    "message",
                    Json::Object{{"role", "assistant"}, {"content", all_}, {"refusal", Json()}}
                );
            } else {
                c.emplace_back("text", all_);
            }
            c.emplace_back("logprobs", Json());
            c.emplace_back("finish_reason", why);
            body.emplace_back("choices", Json::Array{std::move(c)});
            body.emplace_back("usage", usage);
            return send_json(c_, 200, std::move(body), keep_alive_) && keep_alive_;
        }
        if (begin() && event(choice("", why))) {
            if (call_.include_usage) {
                Json::Object body = chunk();
                body.emplace_back("choices", Json::Array{});
                body.emplace_back("usage", usage);
                event(std::move(body));
            }
            c_.write("data: [DONE]\n\n");
        }
        return false;  // the end of the connection is the end of the stream
    }

    void fail(const HttpError& e) { event(error_json(e)); }

private:
    Json::Object common(const char* object) const {
        return {{"id", id_}, {"object", object}, {"created", created_}, {"model", model_}};
    }
    Json::Object chunk() const {
        return common(chat_ ? "chat.completion.chunk" : "text_completion");
    }
    bool event(const Json& body) { return c_.write("data: " + body.dump() + "\n\n"); }

    Json choice(const std::string& piece, const Json& why) const {
        Json::Object c{{"index", 0}};
        if (chat_) {
            c.emplace_back(
                "delta", piece.empty() ? Json::Object{} : Json::Object{{"content", piece}}
            );
        } else {
            c.emplace_back("text", piece);
        }
        c.emplace_back("logprobs", Json());
        c.emplace_back("finish_reason", why);
        Json::Object body = chunk();
        body.emplace_back("choices", Json::Array{std::move(c)});
        return body;
    }

    bool begin() {
        if (started_) {
            return true;
        }
        started_ = true;
        if (!c_.write(head(
                200,
                "Content-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
                "Connection: close\r\n"
            ))) {
            return false;
        }
        if (!chat_) {
            return true;
        }
        Json::Object body = chunk();
        body.emplace_back(
            "choices",
            Json::Array{Json::Object{
                {"index", 0},
                {"delta", Json::Object{{"role", "assistant"}, {"content", ""}}},
                {"logprobs", Json()},
                {"finish_reason", Json()}
            }}
        );
        return event(std::move(body));
    }

    Connection&  c_;
    const Call&  call_;
    bool         chat_, keep_alive_, started_ = false;
    std::string  id_, model_, all_;
    std::int64_t created_;
};

class SocketConnection final : public Connection {
public:
    explicit SocketConnection(platform::Socket s) : s_(std::move(s)) {}
    std::size_t read(char* data, std::size_t size) override { return s_.read(data, size); }
    bool        write(std::string_view data) override { return s_.write(data); }

private:
    platform::Socket s_;
};

}  // namespace

int sample_token(std::span<const float> scores, float temperature, float top_p, Rng& rng) {
    ML_CHECK(!scores.empty(), "sample_token: no scores");
    const auto best = std::max_element(scores.begin(), scores.end());
    if (temperature <= 0 || top_p <= 0) {
        return static_cast<int>(best - scores.begin());
    }
    std::vector<int> order(scores.size());
    std::iota(order.begin(), order.end(), 0);
    const auto score = [&](int i) {
        return scores[static_cast<std::size_t>(i)];
    };
    std::sort(order.begin(), order.end(), [&](int a, int b) { return score(a) > score(b); });
    std::vector<double> p;
    double              sum = 0;
    for (const int i : order) {
        p.push_back(std::exp((static_cast<double>(score(i)) - *best) / temperature));
        sum += p.back();
    }
    double kept = 0;
    for (std::size_t i = 0; i < p.size(); ++i) {
        kept += p[i];
        if (kept >= top_p * sum) {
            p.resize(i + 1);
        }
    }
    double draw = rng.uniform() * kept;
    for (std::size_t i = 0; i < p.size(); ++i) {
        draw -= p[i];
        if (draw < 0) {
            return order[i];
        }
    }
    return order[0];
}

ChatServer::ChatServer(std::vector<std::unique_ptr<ServedModel>> models)
    : models_(std::move(models)),
      started_(static_cast<std::int64_t>(std::time(nullptr))) {
    ML_CHECK(!models_.empty(), "ChatServer: no model");
}

ServedModel& ChatServer::find(std::string_view id) const {
    for (const auto& m : models_) {
        if (m->id() == id) {
            return *m;
        }
    }
    throw HttpError{404, "the model '" + std::string(id) + "' does not exist", "model_not_found"};
}

void ChatServer::add_file(const std::string& path, std::string type, std::string content) {
    files_[path] = {std::move(type), std::move(content)};
}

void ChatServer::handle(Connection& c) {
    HttpReader reader(c);
    try {
        while (const auto r = reader.next()) {
            if (r->method == "OPTIONS") {  // a browser asks what a page may send
                if (!c.write(head(
                        204,
                        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                        "Access-Control-Allow-Headers: "
                            + r->header("access-control-request-headers") + "\r\n"
                    ))) {
                    return;
                }
                continue;
            }
            bool open = false;
            try {
                open = respond(c, r->method, r->path, r->body, r->keep_alive);
            } catch (const HttpError& e) {
                open = send_json(c, e.status, error_json(e), r->keep_alive) && r->keep_alive;
            }
            if (!open) {
                return;
            }
        }
    } catch (const HttpError& e) {  // what follows in the connection cannot be read
        send_json(c, e.status, error_json(e), false);
    }
}

// False if the connection has to be closed.
bool ChatServer::respond(
    Connection&        c,
    const std::string& method,
    const std::string& target,
    const std::string& body,
    bool               keep_alive
) {
    if (const auto file = files_.find(target); file != files_.end() && method == "GET") {
        const File& f = file->second;
        return send_body(c, 200, f.type, f.content, keep_alive) && keep_alive;
    }
    std::string path = target;
    while (path.ends_with('/')) {
        path.pop_back();
    }
    const std::string models = "/v1/models", one = models + "/";
    const bool        is_chat = path == "/v1/chat/completions";
    const bool        is_get  = path == models || path.starts_with(one);
    if (!is_get && !is_chat && path != "/v1/completions") {
        throw HttpError{404, "there is no " + target + " here"};
    }
    if (method != (is_get ? "GET" : "POST")) {
        throw HttpError{405, target + " needs " + (is_get ? "GET" : "POST")};
    }
    if (is_get) {
        const auto describe = [&](const ServedModel& m) {
            return Json::Object{
                {"id", m.id()}, {"object", "model"}, {"created", started_}, {"owned_by", "mllib"}
            };
        };
        if (path != models) {
            const Json about = describe(find(path.substr(one.size())));
            return send_json(c, 200, about, keep_alive) && keep_alive;
        }
        Json::Array all;
        for (const auto& m : models_) {
            all.emplace_back(describe(*m));
        }
        const Json list = Json::Object{{"object", "list"}, {"data", std::move(all)}};
        return send_json(c, 200, list, keep_alive) && keep_alive;
    }

    Json json;
    try {
        json = Json::parse(body);
    } catch (const std::exception& e) {
        throw HttpError{400, e.what()};
    }
    const std::string*    name  = json["model"].string();
    ServedModel&          model = name == nullptr ? *models_.front() : find(*name);
    std::optional<Call>   call;
    std::optional<Answer> answer;
    try {
        call.emplace(read_call(json, is_chat));
        answer.emplace(c, *call, is_chat, model.id(), keep_alive);
        TextFilter            filter(call->stop);
        const std::lock_guard one_at_a_time(busy_);
        const ChatResult      result = model.chat(call->chat, [&](std::string_view piece) {
            const std::string text = filter.push(piece);
            return (text.empty() || answer->text(text)) && !filter.stopped();
        });
        answer->text(filter.rest());
        return answer->finish(result);
    } catch (const std::exception& e) {
        const bool      theirs = dynamic_cast<const BadRequest*>(&e) != nullptr;
        const HttpError error{theirs ? 400 : 500, e.what()};
        if (answer && answer->started()) {  // too late for another status
            answer->fail(error);
            return false;
        }
        throw error;
    }
}

void ChatServer::listen(const std::string& host, int port) {
    const platform::Socket door = platform::Socket::listen(host, port);
    while (true) {
        platform::Socket s = door.accept(kTimeoutSeconds);
        if (!s.is_open()) {  // too many open files, or a client that gave up
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            continue;
        }
        std::thread([this, c = std::make_shared<SocketConnection>(std::move(s))] {
            try {
                handle(*c);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "connection: %s\n", e.what());
            }
        }).detach();
    }
}

}  // namespace ml
