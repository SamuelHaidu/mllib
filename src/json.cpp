#include "ml/json.hpp"

#include <charconv>
#include <cmath>
#include <cstdio>

#include "ml/base.hpp"

namespace ml {

namespace {

constexpr int kMaxDepth = 100;

void append_utf8(std::string& out, std::uint32_t c) {
    const auto put = [&](std::uint32_t byte) {
        out += static_cast<char>(byte);
    };
    if (c < 0x80) {
        put(c);
    } else if (c < 0x800) {
        put(0xC0 | (c >> 6));
        put(0x80 | (c & 0x3F));
    } else if (c < 0x10000) {
        put(0xE0 | (c >> 12));
        put(0x80 | ((c >> 6) & 0x3F));
        put(0x80 | (c & 0x3F));
    } else {
        put(0xF0 | (c >> 18));
        put(0x80 | ((c >> 12) & 0x3F));
        put(0x80 | ((c >> 6) & 0x3F));
        put(0x80 | (c & 0x3F));
    }
}

class Parser {
public:
    explicit Parser(std::string_view s) : s_(s) {}

    Json document() {
        Json v = value(0);
        space();
        check(at_ == s_.size(), "text after the value");
        return v;
    }

private:
    void check(bool ok, const char* what) const {
        ML_CHECK(ok, std::string("JSON: ") + what + " at byte " + std::to_string(at_));
    }
    char peek() const { return at_ < s_.size() ? s_[at_] : '\0'; }
    void space() {
        while (at_ < s_.size() && std::string_view(" \t\r\n").find(s_[at_]) != s_.npos) {
            ++at_;
        }
    }
    bool take(char c) {
        space();
        if (peek() != c) {
            return false;
        }
        ++at_;
        return true;
    }
    bool word(std::string_view w) {
        if (s_.substr(at_, w.size()) != w) {
            return false;
        }
        at_ += w.size();
        return true;
    }

    Json value(int depth) {
        check(depth < kMaxDepth, "nested too deeply");
        space();
        switch (peek()) {
            case '{':
                return object(depth);
            case '[':
                return array(depth);
            case '"':
                return string();
            default:
                break;
        }
        if (word("true")) {
            return true;
        }
        if (word("false")) {
            return false;
        }
        if (word("null")) {
            return {};
        }
        double       v     = 0;
        const char*  first = s_.data() + at_;
        const auto   end   = std::from_chars(first, s_.data() + s_.size(), v);
        const size_t sign  = peek() == '-' ? 1 : 0;
        const bool digit = at_ + sign < s_.size() && s_[at_ + sign] >= '0' && s_[at_ + sign] <= '9';
        check(digit && end.ec == std::errc{}, "a value expected");  // digit: no "inf", "nan"
        at_ += static_cast<std::size_t>(end.ptr - first);
        return v;
    }

    Json object(int depth) {
        Json::Object out;
        ++at_;
        if (take('}')) {
            return out;
        }
        do {
            space();
            check(peek() == '"', "a key expected");
            std::string key = string();
            check(take(':'), "':' expected");
            out.emplace_back(std::move(key), value(depth + 1));
        } while (take(','));
        check(take('}'), "'}' expected");
        return out;
    }

    Json array(int depth) {
        Json::Array out;
        ++at_;
        if (take(']')) {
            return out;
        }
        do {
            out.push_back(value(depth + 1));
        } while (take(','));
        check(take(']'), "']' expected");
        return out;
    }

    std::uint32_t hex4() {
        std::uint32_t v = 0;
        check(at_ + 4 <= s_.size(), "\\u needs 4 digits");
        const char* first = s_.data() + at_;
        check(std::from_chars(first, first + 4, v, 16).ptr == first + 4, "\\u needs 4 digits");
        at_ += 4;
        return v;
    }

    std::string string() {
        std::string out;
        ++at_;
        while (true) {
            check(at_ < s_.size(), "a string without an end");
            const char c = s_[at_++];
            if (c == '"') {
                return out;
            }
            check(static_cast<unsigned char>(c) >= 0x20, "a control character in a string");
            if (c != '\\') {
                out += c;
                continue;
            }
            const char e = peek();
            ++at_;
            constexpr std::string_view from = "\"\\/bfnrt", to = "\"\\/\b\f\n\r\t";
            if (const auto i = from.find(e); i != from.npos) {
                out += to[i];
                continue;
            }
            check(e == 'u', "an unknown escape");
            std::uint32_t code = hex4();
            if (code >= 0xD800 && code < 0xDC00 && word("\\u")) {  // the first half of a pair
                const std::uint32_t low = hex4();
                check(low >= 0xDC00 && low < 0xE000, "half a surrogate pair");
                code = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00);
            }
            append_utf8(out, code >= 0xD800 && code < 0xE000 ? 0xFFFD : code);
        }
    }

    std::string_view s_;
    std::size_t      at_ = 0;
};

void write_string(std::string& out, const std::string& s) {
    out += '"';
    for (std::size_t i = 0; i < s.size();) {
        const char c = s[i];
        if (c == '"' || c == '\\') {
            out += '\\';
            out += c;
            ++i;
        } else if (static_cast<unsigned char>(c) < 0x20) {
            char code[8];
            std::snprintf(code, sizeof code, "\\u%04x", static_cast<unsigned>(c));
            out += c == '\n' ? "\\n" : code;
            ++i;
        } else if (const int n = utf8_length(s, i); n > 0) {
            out.append(s, i, static_cast<std::size_t>(n));
            i += static_cast<std::size_t>(n);
        } else {
            out += "\xEF\xBF\xBD";
            ++i;
        }
    }
    out += '"';
}

void write(std::string& out, const Json& v) {
    if (const bool* b = v.boolean()) {
        out += *b ? "true" : "false";
    } else if (const double* n = v.number()) {
        char text[32];
        // Whole numbers as such, everything else with the shortest text that reads back the same.
        const bool whole = std::floor(*n) == *n && std::fabs(*n) < 1e15;
        const auto end =
            whole ? std::to_chars(text, text + sizeof text, static_cast<std::int64_t>(*n))
                  : std::to_chars(text, text + sizeof text, *n);
        out += std::isfinite(*n) ? std::string(text, end.ptr) : "null";
    } else if (const std::string* s = v.string()) {
        write_string(out, *s);
    } else if (const Json::Array* a = v.array()) {
        out += '[';
        for (std::size_t i = 0; i < a->size(); ++i) {
            out += i > 0 ? "," : "";
            write(out, (*a)[i]);
        }
        out += ']';
    } else if (const Json::Object* o = v.object()) {
        out += '{';
        for (std::size_t i = 0; i < o->size(); ++i) {
            out += i > 0 ? "," : "";
            write_string(out, (*o)[i].first);
            out += ':';
            write(out, (*o)[i].second);
        }
        out += '}';
    } else {
        out += "null";
    }
}

}  // namespace

Json Json::parse(std::string_view text) {
    return Parser(text).document();
}

std::string Json::dump() const {
    std::string out;
    write(out, *this);
    return out;
}

const Json& Json::operator[](std::string_view key) const {
    static const Json none;
    if (const Object* o = object()) {
        for (const auto& [k, v] : *o) {
            if (k == key) {
                return v;
            }
        }
    }
    return none;
}

int utf8_length(std::string_view s, std::size_t i) {
    const auto at = [&](std::size_t k) {
        return static_cast<unsigned char>(s[k]);
    };
    const int first = at(i);
    if (first < 0x80) {
        return 1;
    }
    const int n = first >= 0xC2 && first < 0xE0   ? 2
                  : (first & 0xF0) == 0xE0        ? 3
                  : first >= 0xF0 && first < 0xF5 ? 4
                                                  : 0;
    for (int k = 1; k < n; ++k) {
        if (i + static_cast<std::size_t>(k) >= s.size()) {
            return -1;
        }
        const int next = at(i + static_cast<std::size_t>(k));
        // The second byte also rules out longer forms than needed, surrogates and > U+10FFFF.
        const int low  = k > 1 ? 0x80 : first == 0xE0 ? 0xA0 : first == 0xF0 ? 0x90 : 0x80;
        const int high = k > 1 ? 0xBF : first == 0xED ? 0x9F : first == 0xF4 ? 0x8F : 0xBF;
        if (next < low || next > high) {
            return 0;
        }
    }
    return n;
}

}  // namespace ml
