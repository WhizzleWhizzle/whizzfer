// Muse Glimmer 1.5 engine: safetensors index/header parsing and positional file reads.
#pragma once
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace mg {

struct STensor {
    int file = -1;
    std::string dtype;  // "U8", "F8_E4M3", "BF16", "F32", "F16"
    std::vector<int64_t> shape;
    uint64_t off = 0;   // byte offset in shard file
    uint64_t nbytes = 0;
};

class SafeTensors {
public:
    ~SafeTensors();
    // Opens either a sharded directory (model.safetensors.index.json) or single-file directory (model.safetensors).
    bool open(const std::string& dir, std::string* err);
    const STensor* find(const std::string& name) const;
    // Thread-safe positional read into caller buffer dst (must hold at least t.nbytes).
    bool read(const STensor& t, void* dst, std::string* err) const;
    // Convenience: find + read into dst.
    bool read_name(const std::string& name, void* dst, size_t expected_bytes, std::string* err) const;

    std::vector<std::string> paths;
    std::unordered_map<std::string, STensor> tensors;
private:
#ifndef _WIN32
    std::vector<int> fds;
#endif
};

std::string read_text_file(const std::string& path);

}  // namespace mg
