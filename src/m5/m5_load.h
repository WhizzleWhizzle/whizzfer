// Mistral 5 Nano engine: reading the consolidated safetensors shards.
#pragma once
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace m5 {

struct STensor {
    int file = -1;
    std::string dtype;           // "BF16", "F32", "U8", ...
    std::vector<int64_t> shape;
    uint64_t off = 0, nbytes = 0;  // absolute offset in the file
};

struct SafeTensors {
    std::vector<std::string> paths;
#ifndef _WIN32
    std::vector<int> fds;
#endif
    std::unordered_map<std::string, STensor> t;
    SafeTensors() = default;
    ~SafeTensors();
    SafeTensors(const SafeTensors&) = delete;
    SafeTensors& operator=(const SafeTensors&) = delete;
    bool open(const std::string& dir, std::string* err);
    bool has(const std::string& n) const { return t.count(n) != 0; }
    const STensor& get(const std::string& n) const;
    // reads the tensor's bytes into dst (thread-safe; opens its own handle)
    void read(const STensor& s, void* dst, uint64_t off = 0, uint64_t n = ~0ull) const;
    void read(const std::string& n, void* dst) const { read(get(n), dst); }
    std::vector<uint8_t> bytes(const std::string& n) const;
};

std::string read_text_file(const std::string& path);

}  // namespace m5
