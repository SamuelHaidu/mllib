#pragma once
// Run configuration: a small TOML subset plus command-line overrides.
//
//   # comment
//   [train]              -> keys below are "train.<key>"
//   epochs = 10
//   lr = 1e-3
//   name = "logreg"      (quotes optional)
//
// Command line: `prog config.toml train.lr=3e-4 --train.epochs=20`.
// Every key the program reads is marked; check_unused() fails on keys nobody read, so a
// typo in a config file or override is an error instead of a silently ignored setting.

#include <cstdint>
#include <string>
#include <vector>

namespace ml {

class Config {
public:
    static Config parse(const std::string& text, const std::string& source = "<string>");
    static Config load(const std::string& path);
    // argv[1] may be a config file (ends in .toml); every other argument is key=value.
    static Config from_args(int argc, char** argv, const std::string& default_file = "");

    void set(const std::string& key, const std::string& value);
    bool has(const std::string& key) const;

    // Typed getters. Without a default the key is required.
    template <class T>
    T get(const std::string& key) const;
    template <class T>
    T get(const std::string& key, const T& fallback) const;

    std::string dump() const;  // TOML text of every key (with defaults that were read)
    void        check_unused() const;

private:
    struct Entry {
        std::string  key, value;
        mutable bool used = false;
    };
    const Entry*               find(const std::string& key) const;
    std::vector<Entry>         entries_;
    mutable std::vector<Entry> defaults_;  // defaults read, for dump()
};

extern template std::string  Config::get<std::string>(const std::string&) const;
extern template int          Config::get<int>(const std::string&) const;
extern template std::int64_t Config::get<std::int64_t>(const std::string&) const;
extern template float        Config::get<float>(const std::string&) const;
extern template double       Config::get<double>(const std::string&) const;
extern template bool         Config::get<bool>(const std::string&) const;
extern template std::string  Config::get<std::string>(const std::string&, const std::string&) const;
extern template int          Config::get<int>(const std::string&, const int&) const;
extern template std::int64_t Config::get<std::int64_t>(const std::string&, const std::int64_t&)
    const;
extern template float  Config::get<float>(const std::string&, const float&) const;
extern template double Config::get<double>(const std::string&, const double&) const;
extern template bool   Config::get<bool>(const std::string&, const bool&) const;

}  // namespace ml
