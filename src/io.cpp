// safetensors read / write with a minimal JSON reader (objects, arrays, strings, integers):
// enough for safetensors headers written by us, PyTorch or the reference implementation.

#include "ml/io.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>

namespace ml {

const Tensor* TensorFile::find(const std::string& name) const {
    for (const auto& [n, t] : tensors) {
        if (n == name) {
            return &t;
        }
    }
    return nullptr;
}

const std::string* TensorFile::meta(const std::string& key) const {
    for (const auto& [k, v] : metadata) {
        if (k == key) {
            return &v;
        }
    }
    return nullptr;
}

namespace {

std::string json_string(const std::string& s) {
    std::string out = "\"";
    for (const char c : s) {
        if (c == '"' || c == '\\') {
            out += '\\';
            out += c;
        } else if (static_cast<unsigned char>(c) < 0x20) {
            char buf[8];
            std::snprintf(buf, sizeof buf, "\\u%04x", c);
            out += buf;
        } else {
            out += c;
        }
    }
    return out + "\"";
}

class Json {
public:
    Json(const std::string& s, const std::string& path) : s_(s), path_(path) {}

    void expect(char c) {
        ws();
        if (i_ >= s_.size() || s_[i_] != c) {
            fail(
                path_ + ": bad safetensors header (expected '" + std::string(1, c) + "' at byte "
                + std::to_string(i_) + ")"
            );
        }
        ++i_;
    }
    bool peek(char c) {
        ws();
        return i_ < s_.size() && s_[i_] == c;
    }
    std::string str() {
        expect('"');
        std::string out;
        while (i_ < s_.size() && s_[i_] != '"') {
            char c = s_[i_++];
            if (c == '\\' && i_ < s_.size()) {
                c = s_[i_++];
                if (c == 'u' && i_ + 4 <= s_.size()) {
                    out +=
                        static_cast<char>(std::stoi(s_.substr(i_, 4), nullptr, 16));  // ASCII only
                    i_ += 4;
                    continue;
                }
                c = c == 'n' ? '\n' : c == 't' ? '\t' : c;
            }
            out += c;
        }
        expect('"');
        return out;
    }
    std::int64_t integer() {
        ws();
        std::size_t used = 0;
        const auto  v    = std::stoll(s_.substr(i_, 24), &used);
        i_ += used;
        return v;
    }
    std::vector<std::int64_t> int_array() {
        std::vector<std::int64_t> out;
        expect('[');
        while (!peek(']')) {
            out.push_back(integer());
            if (peek(',')) {
                expect(',');
            }
        }
        expect(']');
        return out;
    }

private:
    void ws() {
        while (i_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[i_])) != 0) {
            ++i_;
        }
    }
    const std::string& s_;
    const std::string& path_;
    std::size_t        i_ = 0;
};

}  // namespace

void save_safetensors(const std::string& path, const TensorFile& f) {
    std::string header = "{";
    if (!f.metadata.empty()) {
        header += "\"__metadata__\":{";
        for (std::size_t i = 0; i < f.metadata.size(); ++i) {
            header += (i ? "," : "") + json_string(f.metadata[i].first) + ":"
                      + json_string(f.metadata[i].second);
        }
        header += "}";
    }
    std::size_t offset = 0;
    for (const auto& [name, t] : f.tensors) {
        ML_CHECK(name != "__metadata__", "reserved tensor name");
        header += (header.size() > 1 ? "," : "") + json_string(name) + ":{\"dtype\":\""
                  + dtype_name(t.dtype()) + "\",\"shape\":[";
        for (int d = 0; d < t.shape().rank(); ++d) {
            header += (d ? "," : "") + std::to_string(t.shape()[d]);
        }
        header += "],\"data_offsets\":[" + std::to_string(offset) + ","
                  + std::to_string(offset + t.bytes()) + "]}";
        offset += t.bytes();
    }
    header += "}";
    while (header.size() % 8 != 0) {  // align the data section to 8 bytes
        header += ' ';
    }

    const std::string tmp = path + ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        ML_CHECK(out.good(), "cannot write " + tmp);
        const auto    n = static_cast<std::uint64_t>(header.size());
        unsigned char le[8];
        for (int i = 0; i < 8; ++i) {
            le[i] = static_cast<unsigned char>(n >> (8 * i));
        }
        out.write(reinterpret_cast<const char*>(le), 8);
        out.write(header.data(), static_cast<std::streamsize>(header.size()));
        for (const auto& [name, t] : f.tensors) {
            out.write(
                reinterpret_cast<const char*>(t.raw()), static_cast<std::streamsize>(t.bytes())
            );
        }
        ML_CHECK(out.good(), "write failed: " + tmp);
    }
    std::filesystem::rename(tmp, path);
}

TensorFile load_safetensors(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    ML_CHECK(in.good(), "cannot open " + path);
    unsigned char le[8];
    in.read(reinterpret_cast<char*>(le), 8);
    std::uint64_t n = 0;
    for (int i = 0; i < 8; ++i) {
        n |= static_cast<std::uint64_t>(le[i]) << (8 * i);
    }
    ML_CHECK(in.good() && n < (1ULL << 30), path + ": not a safetensors file");
    std::string header(static_cast<std::size_t>(n), '\0');
    in.read(header.data(), static_cast<std::streamsize>(n));
    ML_CHECK(in.good(), path + ": truncated header");

    const auto data_start = static_cast<std::uint64_t>(8 + n);
    const auto file_size  = static_cast<std::uint64_t>(std::filesystem::file_size(path));

    TensorFile f;
    Json       j(header, path);
    j.expect('{');
    while (!j.peek('}')) {
        const std::string key = j.str();
        j.expect(':');
        j.expect('{');
        if (key == "__metadata__") {
            while (!j.peek('}')) {
                std::string k = j.str();
                j.expect(':');
                f.metadata.emplace_back(std::move(k), j.str());
                if (j.peek(',')) {
                    j.expect(',');
                }
            }
        } else {
            DType                     dt{};
            std::vector<std::int64_t> shape, offs;
            while (!j.peek('}')) {
                const std::string field = j.str();
                j.expect(':');
                if (field == "dtype") {
                    const std::string d = j.str();
                    ML_CHECK(
                        dtype_from_name(d, dt), path + ": unsupported dtype " + d + " of " + key
                    );
                } else if (field == "shape") {
                    shape = j.int_array();
                } else if (field == "data_offsets") {
                    offs = j.int_array();
                } else {
                    fail(path + ": unknown field '" + field + "'");
                }
                if (j.peek(',')) {
                    j.expect(',');
                }
            }
            ML_CHECK(offs.size() == 2, path + ": bad data_offsets of " + key);
            Tensor t = Tensor::empty(Shape(std::span<const std::int64_t>(shape)), dt);
            ML_CHECK(
                static_cast<std::int64_t>(t.bytes()) == offs[1] - offs[0]
                    && data_start + static_cast<std::uint64_t>(offs[1]) <= file_size,
                path + ": size mismatch for " + key
            );
            in.seekg(static_cast<std::streamoff>(data_start + static_cast<std::uint64_t>(offs[0])));
            in.read(reinterpret_cast<char*>(t.raw()), static_cast<std::streamsize>(t.bytes()));
            ML_CHECK(in.good(), path + ": truncated data for " + key);
            f.tensors.emplace_back(key, std::move(t));
        }
        j.expect('}');
        if (j.peek(',')) {
            j.expect(',');
        }
    }
    j.expect('}');
    return f;
}

}  // namespace ml
