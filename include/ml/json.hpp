#pragma once
// A JSON value: parse() reads a text, dump() writes one on a single line.

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace ml {

class Json {
public:
    using Array  = std::vector<Json>;
    using Object = std::vector<std::pair<std::string, Json>>;  // in the order written

    Json() = default;  // null
    Json(bool v) : v_(v) {}
    Json(int v) : v_(static_cast<double>(v)) {}
    Json(std::int64_t v) : v_(static_cast<double>(v)) {}
    Json(double v) : v_(v) {}
    Json(const char* v) : v_(std::string(v)) {}
    Json(std::string v) : v_(std::move(v)) {}
    Json(Array v) : v_(std::move(v)) {}
    Json(Object v) : v_(std::move(v)) {}

    static Json parse(std::string_view text);  // throws std::runtime_error
    std::string dump() const;                  // bytes that are not UTF-8 become U+FFFD

    bool is_null() const { return std::holds_alternative<std::monostate>(v_); }
    // nullptr if the value is of another type.
    const bool*        boolean() const { return std::get_if<bool>(&v_); }
    const double*      number() const { return std::get_if<double>(&v_); }
    const std::string* string() const { return std::get_if<std::string>(&v_); }
    const Array*       array() const { return std::get_if<Array>(&v_); }
    const Object*      object() const { return std::get_if<Object>(&v_); }
    // The member of an object; a null value if there is none.
    const Json& operator[](std::string_view key) const;

private:
    std::variant<std::monostate, bool, double, std::string, Array, Object> v_;
};

// Bytes of the UTF-8 character that starts at s[i]: 0 = not valid, -1 = the text ends inside it.
int utf8_length(std::string_view s, std::size_t i);

}  // namespace ml
