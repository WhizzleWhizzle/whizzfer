// Qwen4 vision encoder: the mmproj GGUF (clip, projector qwen3vl_merger) turns an image into embeddings for the
// language model, one per 2x2 group of 16-pixel patches (a 32 x 32 pixel cell).
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

class VisionEncoder {
public:
    // Loads the weights (about 0.9 GB) onto the first device of `devs` with room for them plus `reserve_mb` of work
    // space. If none has room, keeps the large matrices in pinned host memory and streams them through two staging
    // buffers on the first device with room for those (~0.12 GB); throws if none has even that.
    VisionEncoder(const std::string& path, const std::vector<int>& devs, int reserve_mb, bool verbose);
    ~VisionEncoder();
    VisionEncoder(const VisionEncoder&) = delete;
    VisionEncoder& operator=(const VisionEncoder&) = delete;

    int cell() const;     // pixels per side of one output embedding (patch size x merge size = 32)
    int out_dim() const;  // embedding width (the language model's n_embd, 2048)
    int device() const;   // CUDA device holding the weights
    // rgb: H x W x 3 bytes, row-major, H and W multiples of cell(). out: (H / 32) * (W / 32) rows of out_dim() floats,
    // row-major over the 32-pixel cells (the order of the image's tokens in the prompt). Leaves the current device
    // set to the caller's.
    void encode(const uint8_t* rgb, int H, int W, float* out);
    // bytes of work space encode() needs for an H x W image
    size_t work_bytes(int H, int W) const;

    struct Impl;
private:
    std::unique_ptr<Impl> p_;
};
