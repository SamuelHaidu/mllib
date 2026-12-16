// The server without sockets: requests and answers as strings, and a model that repeats the
// question one byte at a time.

#include <algorithm>
#include <string>

#include "check.hpp"
#include "ml/json.hpp"
#include "ml/serve.hpp"

namespace {

class Echo final : public ml::ServedModel {
public:
    std::string    id() const override { return "echo"; }
    ml::ChatResult chat(const ml::ChatRequest& r, const ml::EmitText& emit) override {
        const std::string& text = r.messages.back().content;
        if (text == "bad") {
            throw ml::BadRequest("bad question");
        }
        ml::ChatResult out{.prompt_tokens = 3};
        for (const char c : text) {
            if (text == "broken" && c == 'k') {
                throw std::runtime_error("broken model");
            }
            ++out.completion_tokens;
            if (!emit(std::string(1, c))) {
                return out;
            }
            if (out.completion_tokens == r.max_tokens) {
                out.truncated = true;
                return out;
            }
        }
        return out;
    }
};

class Strings final : public ml::Connection {
public:
    explicit Strings(std::string in) : in_(std::move(in)) {}
    std::size_t read(char* data, std::size_t size) override {
        const std::size_t n = in_.copy(data, std::min<std::size_t>(size, 7));  // in small pieces
        in_.erase(0, n);
        return n;
    }
    bool write(std::string_view data) override {
        out += data;
        return true;
    }
    std::string out;

private:
    std::string in_;
};

std::string talk(const std::string& in) {
    std::vector<std::unique_ptr<ml::ServedModel>> models;
    models.push_back(std::make_unique<Echo>());
    ml::ChatServer server(std::move(models));
    server.add_file("/", "text/html", "<p>page</p>");
    Strings c(in);
    server.handle(c);
    return c.out;
}

std::string post(const std::string& path, const std::string& body) {
    return talk(
        "POST " + path + " HTTP/1.1\r\nHost: x\r\nContent-Length: " + std::to_string(body.size())
        + "\r\n\r\n" + body
    );
}

std::string chat(const std::string& text, const std::string& more = "") {
    return post(
        "/v1/chat/completions",
        ml::Json(ml::Json::Object{
                     {"model", "echo"},
                     {"messages",
                      ml::Json::Array{ml::Json::Object{{"role", "user"}, {"content", text}}}}
                 })
            .dump()
            .insert(1, more)
    );
}

bool has(const std::string& text, const std::string& part) {
    return text.find(part) != std::string::npos;
}

ml::Json body_of(const std::string& out) {
    return ml::Json::parse(std::string_view(out).substr(out.find("\r\n\r\n") + 4));
}

std::string content_of(const std::string& out) {
    const ml::Json  body = body_of(out);
    const ml::Json& c    = body["choices"].array()->at(0);
    return *c["message"]["content"].string();
}

// The pieces of a stream, joined with '|'.
std::string pieces_of(const std::string& out) {
    std::string all;
    for (std::size_t at = out.find("data: "); at != std::string::npos;
         at             = out.find("data: ", at)) {
        at += 6;
        const std::string line = out.substr(at, out.find('\n', at) - at);
        if (line == "[DONE]") {
            break;
        }
        const ml::Json         event   = ml::Json::parse(line);
        const ml::Json::Array* choices = event["choices"].array();
        if (choices != nullptr && !choices->empty()) {
            const std::string* text = (*choices)[0]["delta"]["content"].string();
            all += text == nullptr || text->empty() ? "" : *text + "|";
        }
    }
    return all;
}

bool rejects(const std::string& text) {
    try {
        (void)ml::Json::parse(text);
    } catch (const std::runtime_error&) {
        return true;
    }
    return false;
}

void test_json() {
    const std::string text = R"({"a":[1,-2.5,1e3,true,null],"b":{"c":"x\n\"\u00e9\ud83d\ude00"}})";
    const ml::Json    v    = ml::Json::parse(" " + text + "\n");
    CHECK(
        v.dump()
        == "{\"a\":[1,-2.5,1000,true,null],\"b\":{\"c\":\"x\\n\\\"\xC3\xA9\xF0\x9F\x98\x80\"}}"
    );
    CHECK(v["b"]["c"].string() != nullptr && v["none"]["x"].is_null());
    CHECK(ml::Json("\xFF\xC3").dump() == "\"\xEF\xBF\xBD\xEF\xBF\xBD\"");
    for (const char* bad :
         {"", "{", "[1,]", "{\"a\" 1}", "\"a", "\"\\x\"", "\"\\u12\"", "nan", "1 2", "\"\n\"", "-"
         }) {
        CHECK(rejects(bad));
    }
    CHECK(rejects(std::string(100000, '[')));
}

void test_models() {
    const std::string list = talk("GET /v1/models HTTP/1.1\r\n\r\n");
    CHECK(list.starts_with("HTTP/1.1 200 OK\r\n"));
    CHECK(*body_of(list)["data"].array()->at(0)["id"].string() == "echo");
    CHECK(talk("GET /v1/models/echo HTTP/1.1\r\n\r\n").starts_with("HTTP/1.1 200"));
    CHECK(talk("GET /v1/models/other HTTP/1.1\r\n\r\n").starts_with("HTTP/1.1 404"));
    CHECK(talk("GET /v1/nothing HTTP/1.1\r\n\r\n").starts_with("HTTP/1.1 404"));
    CHECK(talk("GET /v1/chat/completions HTTP/1.1\r\n\r\n").starts_with("HTTP/1.1 405"));
    const std::string cors =
        talk("OPTIONS /v1/models HTTP/1.1\r\nAccess-Control-Request-Headers: authorization\r\n\r\n"
        );
    CHECK(has(cors, "204") && has(cors, "Access-Control-Allow-Headers: authorization\r\n"));
}

void test_chat() {
    const std::string out = chat("hello");
    CHECK(content_of(out) == "hello");
    CHECK(has(out, "\"finish_reason\":\"stop\"") && has(out, "\"total_tokens\":8"));
    CHECK(content_of(chat("hello", "\"max_tokens\":2,")) == "he");
    CHECK(has(chat("hello", "\"max_tokens\":2,"), "\"finish_reason\":\"length\""));
    CHECK(content_of(chat("hello", "\"stop\":[\"zz\",\"lo\"],")) == "hel");
    CHECK(content_of(chat("hell", "\"stop\":\"lo\",")) == "hell");  // only looked like a stop
    CHECK(has(post("/v1/completions", R"({"prompt":"abc"})"), "\"text\":\"abc\""));
    const std::string parts = post(
        "/v1/chat/completions",
        R"({"messages":[{"role":"user","content":[{"type":"text","text":"a"},{"type":"text","text":"b"}]}]})"
    );
    CHECK(content_of(parts) == "ab");
}

void test_stream() {
    const std::string out =
        chat("h\xC3\xA9!", "\"stream\":true,\"stream_options\":{\"include_usage\":true},");
    CHECK(has(out, "Content-Type: text/event-stream\r\n"));
    CHECK(pieces_of(out) == "h|\xC3\xA9|!|");  // a character is never cut
    CHECK(has(out, "\"choices\":[],\"usage\":{\"prompt_tokens\":3,"));
    CHECK(out.ends_with("data: [DONE]\n\n"));
    CHECK(pieces_of(chat("hello", "\"stream\":true,\"stop\":\"lo\",")) == "h|e|l|");
    CHECK(has(chat("broken", "\"stream\":true,"), "\"message\":\"broken model\""));
    CHECK(chat("bad", "\"stream\":true,").starts_with("HTTP/1.1 400"));  // nothing sent before
}

void test_errors() {
    CHECK(chat("bad").starts_with("HTTP/1.1 400"));
    CHECK(chat("broken").starts_with("HTTP/1.1 500"));
    CHECK(chat("x", "\"n\":2,").starts_with("HTTP/1.1 400"));
    CHECK(chat("x", "\"temperature\":\"hot\",").starts_with("HTTP/1.1 400"));
    CHECK(post("/v1/chat/completions", "{").starts_with("HTTP/1.1 400"));
    CHECK(post("/v1/chat/completions", "{}").starts_with("HTTP/1.1 400"));
    CHECK(post("/v1/chat/completions", R"({"model":"other"})").starts_with("HTTP/1.1 404"));
    CHECK(talk("nonsense\r\n\r\n").starts_with("HTTP/1.1 400"));
    CHECK(talk("POST /v1/completions HTTP/1.1\r\nContent-Length: -1\r\n\r\n")
              .starts_with("HTTP/1.1 400"));
    CHECK(talk("POST /v1/completions HTTP/1.1\r\nContent-Length: 99999999999\r\n\r\n")
              .starts_with("HTTP/1.1 413"));
    CHECK(talk("GET / HTTP/1.1\r\nA: " + std::string(70000, 'x')).starts_with("HTTP/1.1 431"));
    CHECK(talk("").empty());
}

void test_connection() {
    const std::string get   = "GET /v1/models HTTP/1.1\r\n\r\n";
    const auto        count = [](const std::string& s) {
        std::size_t n = 0;
        for (std::size_t at = 0; (at = s.find("HTTP/1.1 200", at)) != std::string::npos; ++at) {
            ++n;
        }
        return n;
    };
    CHECK(count(talk(get + get)) == 2);
    CHECK(count(talk("GET /v1/models HTTP/1.1\r\nConnection: close\r\n\r\n" + get)) == 1);
    const std::string chunked = talk(
        "POST /v1/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n"
        "5\r\n{\"pro\r\nc;x=1\r\nmpt\":\"abcd\"}\r\n0\r\n\r\n"
        + get
    );
    CHECK(has(chunked, "\"text\":\"abcd\"") && count(chunked) == 2);
}

void test_sampling() {
    const std::vector<float> scores{0.0F, 2.0F, 1.0F, -50.0F};
    ml::Rng                  rng(3);
    std::vector<int>         n(4, 0);
    for (int i = 0; i < 4000; ++i) {
        ++n[static_cast<std::size_t>(ml::sample_token(scores, 1.0F, 1.0F, rng))];
        CHECK(ml::sample_token(scores, 0.0F, 1.0F, rng) == 1);
        CHECK(ml::sample_token(scores, 1.0F, 0.5F, rng) == 1);  // it alone has 67%
        CHECK(ml::sample_token(scores, 1.0F, 0.8F, rng) != 0);
    }
    CHECK_NEAR(n[1] / 4000.0, 0.665, 0.03);
    CHECK_NEAR(n[0] / 4000.0, 0.090, 0.02);
    CHECK(n[3] == 0);
}

}  // namespace

int main() {
    test_json();
    test_models();
    test_chat();
    test_stream();
    test_errors();
    test_connection();
    test_sampling();
    TEST_MAIN_END();
}
