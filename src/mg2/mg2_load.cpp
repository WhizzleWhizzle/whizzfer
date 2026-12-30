// Whizzfer mg2: fast safetensors loader with persistent shard handles.
#include "mg2_load.h"
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <unistd.h>
#endif
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace mg2 {

std::string read_text_file(const std::string& path) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return {};
    std::string s;
    char buf[65536];
    size_t n;
    while ((n = fread(buf, 1, sizeof buf, f)) > 0) s.append(buf, n);
    fclose(f);
    return s;
}

namespace {
struct J {
    const char* p;
    const char* e;
    bool ok = true;
    void ws() { while (p < e && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) p++; }
    bool lit(char c) { ws(); if (p < e && *p == c) { p++; return true; } return false; }
    std::string str() {
        ws();
        std::string s;
        if (p >= e || *p != '"') { ok = false; return s; }
        p++;
        while (p < e && *p != '"') {
            if (*p == '\\' && p + 1 < e) {
                p++;
                char c = *p++;
                if (c == 'u') { s += '?'; p += 4; continue; }
                s += c == 'n' ? '\n' : c == 't' ? '\t' : c;
                continue;
            }
            s += *p++;
        }
        if (p >= e) { ok = false; return s; }
        p++;
        return s;
    }
    int64_t num() {
        ws();
        char* end;
        long long v = strtoll(p, &end, 10);
        if (end == p) ok = false;
        p = end;
        if (p < e && (*p == '.' || *p == 'e' || *p == 'E')) { strtod(p, &end); p = end; }
        return v;
    }
    void skip() {
        ws();
        if (p >= e) { ok = false; return; }
        if (*p == '"') { str(); return; }
        if (*p == '{') { p++; if (lit('}')) return; do { str(); lit(':'); skip(); } while (ok && lit(',')); if (!lit('}')) ok = false; return; }
        if (*p == '[') { p++; if (lit(']')) return; do { skip(); } while (ok && lit(',')); if (!lit(']')) ok = false; return; }
        if (!strncmp(p, "true", 4)) { p += 4; return; }
        if (!strncmp(p, "false", 5)) { p += 5; return; }
        if (!strncmp(p, "null", 4)) { p += 4; return; }
        num();
    }
    std::vector<int64_t> ints() {
        std::vector<int64_t> v;
        if (!lit('[')) { ok = false; return v; }
        if (lit(']')) return v;
        do { v.push_back(num()); } while (ok && lit(','));
        if (!lit(']')) ok = false;
        return v;
    }
};

static bool ends_with(const std::string& s, const char* suf) {
    const size_t sl = strlen(suf);
    return s.size() >= sl && s.compare(s.size() - sl, sl, suf) == 0;
}
}  // namespace

SafeTensors::~SafeTensors() { close(); }

void SafeTensors::close() {
#ifdef _WIN32
    for (void* h : handles) if (h && h != INVALID_HANDLE_VALUE) CloseHandle((HANDLE)h);
    handles.clear();
#else
    for (int fd : fds) if (fd >= 0) ::close(fd);
    fds.clear();
#endif
    paths.clear();
    tensors.clear();
}

bool SafeTensors::open(const std::string& path_or_dir, std::string* err) {
    close();
    std::vector<std::string> full_paths;

    if (ends_with(path_or_dir, ".safetensors")) {
        full_paths.push_back(path_or_dir);
    } else {
        std::vector<std::string> shards;
        const std::string idx = read_text_file(path_or_dir + "/model.safetensors.index.json");
        if (!idx.empty()) {
            J j{idx.data(), idx.data() + idx.size()};
            if (!j.lit('{')) { if (err) *err = "bad model.safetensors.index.json"; return false; }
            do {
                std::string k = j.str();
                j.lit(':');
                if (k == "weight_map") {
                    j.lit('{');
                    if (!j.lit('}')) {
                        do {
                            j.str();
                            j.lit(':');
                            std::string v = j.str();
                            bool seen = false;
                            for (auto& s : shards) seen |= (s == v);
                            if (!seen) shards.push_back(v);
                        } while (j.ok && j.lit(','));
                        j.lit('}');
                    }
                } else {
                    j.skip();
                }
            } while (j.ok && j.lit(','));
            if (!j.ok || shards.empty()) { if (err) *err = "bad weight_map in " + path_or_dir; return false; }
            for (auto& sh : shards) full_paths.push_back(path_or_dir + "/" + sh);
        } else {
            const std::string single = path_or_dir + "/model.safetensors";
            FILE* f = fopen(single.c_str(), "rb");
            if (!f) { if (err) *err = "no safetensors found in " + path_or_dir; return false; }
            fclose(f);
            full_paths.push_back(single);
        }
    }

    for (const auto& path : full_paths) {
        FILE* f = fopen(path.c_str(), "rb");
        if (!f) { if (err) *err = "cannot open " + path; close(); return false; }
        uint64_t n = 0;
        if (fread(&n, 8, 1, f) != 1 || n > (1u << 30)) {
            fclose(f);
            if (err) *err = "bad safetensors header in " + path;
            close();
            return false;
        }
        std::string h(n, '\0');
        if (fread(&h[0], 1, n, f) != n) {
            fclose(f);
            if (err) *err = "short header in " + path;
            close();
            return false;
        }
        fclose(f);

        const int fi = (int)paths.size();
        paths.push_back(path);
#ifdef _WIN32
        HANDLE fh = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                                OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (fh == INVALID_HANDLE_VALUE) {
            if (err) *err = "CreateFile failed on " + path;
            close();
            return false;
        }
        handles.push_back((void*)fh);
#else
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            if (err) *err = "open failed on " + path;
            close();
            return false;
        }
        fds.push_back(fd);
#endif

        J j{h.data(), h.data() + h.size()};
        if (!j.lit('{')) { if (err) *err = "bad header json in " + path; close(); return false; }
        do {
            std::string name = j.str();
            j.lit(':');
            if (name == "__metadata__") { j.skip(); continue; }
            STensor st;
            st.file = fi;
            if (!j.lit('{')) { if (err) *err = "bad tensor entry in " + path; close(); return false; }
            do {
                std::string k = j.str();
                j.lit(':');
                if (k == "dtype") st.dtype = j.str();
                else if (k == "shape") st.shape = j.ints();
                else if (k == "data_offsets") {
                    auto o = j.ints();
                    if (o.size() == 2) {
                        st.off = 8 + n + (uint64_t)o[0];
                        st.nbytes = (uint64_t)(o[1] - o[0]);
                    }
                } else {
                    j.skip();
                }
            } while (j.ok && j.lit(','));
            if (!j.lit('}')) { if (err) *err = "bad tensor close in " + path; close(); return false; }
            tensors.emplace(std::move(name), std::move(st));
        } while (j.ok && j.lit(','));
        if (!j.ok) { if (err) *err = "json parse error in " + path; close(); return false; }
    }
    return true;
}

const STensor* SafeTensors::find(const std::string& name) const {
    auto it = tensors.find(name);
    return it == tensors.end() ? nullptr : &it->second;
}

bool SafeTensors::read(const STensor& t, void* dst, std::string* err) const {
    if (t.file < 0 || t.file >= (int)paths.size()) { if (err) *err = "bad shard index"; return false; }
    if (t.nbytes == 0) return true;
    uint8_t* p = (uint8_t*)dst;
    uint64_t rem = t.nbytes, pos = t.off;
#ifdef _WIN32
    HANDLE fh = (HANDLE)handles[t.file];
    while (rem > 0) {
        const DWORD chunk = (DWORD)(rem > (1u << 28) ? (1u << 28) : rem);
        OVERLAPPED ov{};
        ov.Offset = (DWORD)(pos & 0xFFFFFFFFu);
        ov.OffsetHigh = (DWORD)(pos >> 32);
        DWORD got = 0;
        if (!ReadFile(fh, p, chunk, &got, &ov) || got == 0) {
            if (err) *err = "ReadFile failed on " + paths[t.file];
            return false;
        }
        p += got; pos += got; rem -= got;
    }
#else
    const int fd = fds[t.file];
    while (rem > 0) {
        const size_t chunk = (size_t)(rem > (8u << 20) ? (8u << 20) : rem);
        const ssize_t got = pread(fd, p, chunk, (off_t)pos);
        if (got <= 0) {
            if (got < 0 && errno == EINTR) continue;
            if (err) *err = "pread failed on " + paths[t.file];
            return false;
        }
        p += (size_t)got; pos += (uint64_t)got; rem -= (uint64_t)got;
    }
#endif
    return true;
}

bool SafeTensors::read_name(const std::string& name, void* dst, size_t expected_bytes, std::string* err) const {
    const STensor* t = find(name);
    if (!t) { if (err) *err = "missing tensor: " + name; return false; }
    if (expected_bytes && t->nbytes != expected_bytes) {
        if (err) *err = "size mismatch on " + name + ": got " + std::to_string(t->nbytes) +
                        ", expected " + std::to_string(expected_bytes);
        return false;
    }
    return read(*t, dst, err);
}

}  // namespace mg2
