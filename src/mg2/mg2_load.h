// Whizzfer mg2: fast zero-dependency safetensors loader (persistent OS handles + multi-shard).
#pragma once
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace mg2 {

struct STensor {
    int file = -1;
    std::string dtype;   // "I16", "I32", "F16", "BF16", "F32", "U8", "F8_E4M3"
    std::vector<int64_t> shape;
    uint64_t off = 0;    // absolute byte offset in shard file
    uint64_t nbytes = 0;
};

class SafeTensors {
public:
    ~SafeTensors();

    // Opens a directory (model.safetensors.index.json or single model.safetensors)
    // OR a direct .safetensors file path.
    bool open(const std::string& path_or_dir, std::string* err);
    void close();

    const STensor* find(const std::string& name) const;
    bool read(const STensor& t, void* dst, std::string* err) const;
    bool read_name(const std::string& name, void* dst, size_t expected_bytes, std::string* err) const;

    std::vector<std::string> paths;
    std::unordered_map<std::string, STensor> tensors;

private:
#ifdef _WIN32
    std::vector<void*> handles;  // HANDLE per shard (kept open for fast overlapped ReadFile)
#else
    std::vector<int> fds;
#endif
};

std::string read_text_file(const std::string& path);

}  // namespace mg2
