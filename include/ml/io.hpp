#pragma once
// safetensors read / write (https://github.com/huggingface/safetensors):
//   u64 little-endian header size N | N bytes of JSON header | raw tensor bytes.
// Header: {"name": {"dtype": "F32", "shape": [..], "data_offsets": [begin, end]}, ...,
//          "__metadata__": {"key": "value", ...}}. Metadata values are strings.

#include <string>
#include <utility>
#include <vector>

#include "ml/tensor.hpp"

namespace ml {

struct TensorFile {
    std::vector<std::pair<std::string, Tensor>>      tensors;
    std::vector<std::pair<std::string, std::string>> metadata;

    const Tensor*      find(const std::string& name) const;
    const std::string* meta(const std::string& key) const;
};

// Writes to path + ".tmp", then renames: a crash never leaves a half-written checkpoint.
void       save_safetensors(const std::string& path, const TensorFile& f);
TensorFile load_safetensors(const std::string& path);  // tensors on CPU

}  // namespace ml
