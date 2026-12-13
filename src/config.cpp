#include "ml/config.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <fstream>
#include <sstream>

#include "ml/base.hpp"

namespace ml {

namespace {

std::string trim(const std::string& s) {
    const auto b = s.find_first_not_of(" \t\r");
    if (b == std::string::npos) {
        return "";
    }
    return s.substr(b, s.find_last_not_of(" \t\r") - b + 1);
}

std::string unquote(const std::string& v) {
    if (v.size() >= 2 && (v.front() == '"' || v.front() == '\'') && v.back() == v.front()) {
        return v.substr(1, v.size() - 2);
    }
    return v;
}

// Strips a trailing comment that is not inside quotes.
std::string strip_comment(const std::string& line) {
    char q = 0;
    for (std::size_t i = 0; i < line.size(); ++i) {
        const char c = line[i];
        if (q != 0) {
            q = c == q ? 0 : q;
        } else if (c == '"' || c == '\'') {
            q = c;
        } else if (c == '#') {
            return line.substr(0, i);
        }
    }
    return line;
}

}  // namespace

Config Config::parse(const std::string& text, const std::string& source) {
    Config             c;
    std::istringstream in(text);
    std::string        line, section;
    int                lineno = 0;
    while (std::getline(in, line)) {
        ++lineno;
        line = trim(strip_comment(line));
        if (line.empty()) {
            continue;
        }
        if (line.front() == '[') {
            ML_CHECK(line.back() == ']', source + ":" + std::to_string(lineno) + ": bad section");
            section = trim(line.substr(1, line.size() - 2));
            continue;
        }
        const auto eq = line.find('=');
        ML_CHECK(
            eq != std::string::npos,
            source + ":" + std::to_string(lineno) + ": expected key = value"
        );
        const std::string key = trim(line.substr(0, eq));
        c.set(section.empty() ? key : section + "." + key, unquote(trim(line.substr(eq + 1))));
    }
    return c;
}

Config Config::load(const std::string& path) {
    std::ifstream in(path);
    ML_CHECK(in.good(), "cannot read config " + path);
    std::stringstream ss;
    ss << in.rdbuf();
    return parse(ss.str(), path);
}

Config Config::from_args(int argc, char** argv, const std::string& default_file) {
    int    first = 1;
    Config c;
    if (argc > 1 && std::string(argv[1]).ends_with(".toml")) {
        c     = load(argv[1]);
        first = 2;
    } else if (!default_file.empty()) {
        c = load(default_file);
    }
    for (int i = first; i < argc; ++i) {
        std::string a = argv[i];
        if (a.starts_with("--")) {
            a = a.substr(2);
        }
        const auto eq = a.find('=');
        ML_CHECK(eq != std::string::npos && eq > 0, "argument '" + a + "': expected key=value");
        c.set(a.substr(0, eq), unquote(a.substr(eq + 1)));
    }
    return c;
}

void Config::set(const std::string& key, const std::string& value) {
    for (Entry& e : entries_) {
        if (e.key == key) {
            e.value = value;
            return;
        }
    }
    entries_.push_back({key, value});
}

const Config::Entry* Config::find(const std::string& key) const {
    for (const Entry& e : entries_) {
        if (e.key == key) {
            e.used = true;
            return &e;
        }
    }
    return nullptr;
}

bool Config::has(const std::string& key) const {
    return find(key) != nullptr;
}

namespace {

template <class T>
T convert(const std::string& key, const std::string& v) {
    const auto bad = [&]() {
        fail("config '" + key + "': cannot parse '" + v + "'");
    };
    if constexpr (std::is_same_v<T, std::string>) {
        return v;
    } else if constexpr (std::is_same_v<T, bool>) {
        if (v == "true" || v == "1") {
            return true;
        }
        if (v == "false" || v == "0") {
            return false;
        }
        bad();
        return false;
    } else {
        char* end = nullptr;
        errno     = 0;
        if constexpr (std::is_floating_point_v<T>) {
            const double d = std::strtod(v.c_str(), &end);
            if (end == v.c_str() || *end != '\0' || errno != 0) {
                bad();
            }
            return static_cast<T>(d);
        } else {
            const long long n = std::strtoll(v.c_str(), &end, 10);
            if (end == v.c_str() || *end != '\0' || errno != 0) {
                bad();
            }
            return static_cast<T>(n);
        }
    }
}

template <class T>
std::string to_text(const T& v) {
    if constexpr (std::is_same_v<T, std::string>) {
        return v;
    } else if constexpr (std::is_same_v<T, bool>) {
        return v ? "true" : "false";
    } else {
        std::ostringstream ss;
        ss << v;
        return ss.str();
    }
}

}  // namespace

template <class T>
T Config::get(const std::string& key) const {
    const Entry* e = find(key);
    ML_CHECK(e != nullptr, "config: missing required key '" + key + "'");
    return convert<T>(key, e->value);
}

template <class T>
T Config::get(const std::string& key, const T& fallback) const {
    if (const Entry* e = find(key)) {
        return convert<T>(key, e->value);
    }
    if (std::none_of(defaults_.begin(), defaults_.end(), [&](const Entry& d) {
            return d.key == key;
        })) {
        defaults_.push_back({key, to_text(fallback), true});
    }
    return fallback;
}

std::string Config::dump() const {
    std::vector<Entry> all = entries_;
    all.insert(all.end(), defaults_.begin(), defaults_.end());
    std::stable_sort(all.begin(), all.end(), [](const Entry& a, const Entry& b) {
        return a.key < b.key;
    });
    std::string out, section;
    for (const Entry& e : all) {
        const auto        dot = e.key.rfind('.');
        const std::string sec = dot == std::string::npos ? "" : e.key.substr(0, dot);
        if (sec != section) {
            out += (out.empty() ? "" : "\n") + std::string("[") + sec + "]\n";
            section = sec;
        }
        const std::string k = dot == std::string::npos ? e.key : e.key.substr(dot + 1);
        const bool        number_like =
            !e.value.empty()
            && (e.value == "true" || e.value == "false"
                || e.value.find_first_not_of("0123456789+-.eE") == std::string::npos);
        out += k + " = " + (number_like ? e.value : "\"" + e.value + "\"") + "\n";
    }
    return out;
}

void Config::check_unused() const {
    std::string unused;
    for (const Entry& e : entries_) {
        if (!e.used) {
            unused += (unused.empty() ? "" : ", ") + e.key;
        }
    }
    ML_CHECK(unused.empty(), "config: unknown keys (typo?): " + unused);
}

template std::string  Config::get<std::string>(const std::string&) const;
template int          Config::get<int>(const std::string&) const;
template std::int64_t Config::get<std::int64_t>(const std::string&) const;
template float        Config::get<float>(const std::string&) const;
template double       Config::get<double>(const std::string&) const;
template bool         Config::get<bool>(const std::string&) const;
template std::string  Config::get<std::string>(const std::string&, const std::string&) const;
template int          Config::get<int>(const std::string&, const int&) const;
template std::int64_t Config::get<std::int64_t>(const std::string&, const std::int64_t&) const;
template float        Config::get<float>(const std::string&, const float&) const;
template double       Config::get<double>(const std::string&, const double&) const;
template bool         Config::get<bool>(const std::string&, const bool&) const;

}  // namespace ml
