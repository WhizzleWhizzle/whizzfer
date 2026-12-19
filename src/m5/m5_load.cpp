// Mistral 5 Nano engine: safetensors index and header parsing, positional file reads.
#include "m5_load.h"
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

namespace m5 {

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
// Minimal JSON reader for safetensors headers and the index: objects, arrays, strings, numbers, true/false/null.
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
        p++;
        return s;
    }
    int64_t num() {
        ws();
        char* end;
        long long v = strtoll(p, &end, 10);
        if (end == p) ok = false;
        p = end;
        if (p < e && (*p == '.' || *p == 'e' || *p == 'E')) { strtod(p, &end); p = end; }  // ignore fractions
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
}  // namespace

SafeTensors::~SafeTensors() {
#ifndef _WIN32
    for (int fd : fds) if (fd >= 0) close(fd);
    fds.clear();
#endif
}

bool SafeTensors::open(const std::string& dir, std::string* err) {
    const std::string idx = read_text_file(dir + "/consolidated.safetensors.index.json");
    if (idx.empty()) { *err = "cannot read consolidated.safetensors.index.json in " + dir; return false; }
    // weight_map values: shard names
    std::vector<std::string> shards;
    {
        J j{idx.data(), idx.data() + idx.size()};
        if (!j.lit('{')) { *err = "bad index"; return false; }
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
                        for (auto& s : shards) seen |= s == v;
                        if (!seen) shards.push_back(v);
                    } while (j.ok && j.lit(','));
                    j.lit('}');
                }
            } else {
                j.skip();
            }
        } while (j.ok && j.lit(','));
        if (!j.ok || shards.empty()) { *err = "bad index weight_map"; return false; }
    }
    for (auto& sh : shards) {
        const std::string path = dir + "/" + sh;
        FILE* f = fopen(path.c_str(), "rb");
        if (!f) { *err = "cannot open " + path; return false; }
        uint64_t n = 0;
        if (fread(&n, 8, 1, f) != 1 || n > (1u << 30)) { fclose(f); *err = "bad header in " + path; return false; }
        std::string h(n, '\0');
        if (fread(&h[0], 1, n, f) != n) { fclose(f); *err = "short header in " + path; return false; }
        fclose(f);
        const int fi = (int)paths.size();
        paths.push_back(path);
#ifndef _WIN32
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) { *err = "cannot open " + path; return false; }
        fds.push_back(fd);
#endif
        J j{h.data(), h.data() + h.size()};
        if (!j.lit('{')) { *err = "bad header json in " + path; return false; }
        do {
            std::string name = j.str();
            j.lit(':');
            if (name == "__metadata__") { j.skip(); continue; }
            STensor st;
            st.file = fi;
            j.lit('{');
            do {
                std::string k = j.str();
                j.lit(':');
                if (k == "dtype") st.dtype = j.str();
                else if (k == "shape") st.shape = j.ints();
                else if (k == "data_offsets") {
                    auto v = j.ints();
                    if (v.size() == 2) { st.off = 8 + n + (uint64_t)v[0]; st.nbytes = (uint64_t)(v[1] - v[0]); }
                } else j.skip();
            } while (j.ok && j.lit(','));
            j.lit('}');
            t[name] = st;
        } while (j.ok && j.lit(','));
        if (!j.ok) { *err = "header parse error in " + path; return false; }
    }
    return true;
}

const STensor& SafeTensors::get(const std::string& n) const {
    auto it = t.find(n);
    if (it == t.end()) { fprintf(stderr, "m5: tensor %s not found\n", n.c_str()); exit(1); }
    return it->second;
}

void SafeTensors::read(const STensor& s, void* dst, uint64_t off, uint64_t n) const {
    if (n == ~0ull) n = s.nbytes - off;
#ifdef _WIN32
    // one handle per thread and file, kept open
    thread_local std::vector<HANDLE> handles;
    if (handles.size() < paths.size()) handles.resize(paths.size(), INVALID_HANDLE_VALUE);
    HANDLE& h = handles[s.file];
    if (h == INVALID_HANDLE_VALUE) {
        h = CreateFileA(paths[s.file].c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                        FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h == INVALID_HANDLE_VALUE) { fprintf(stderr, "m5: cannot open %s\n", paths[s.file].c_str()); exit(1); }
    }
    uint64_t pos = s.off + off, got = 0;
    while (got < n) {
        OVERLAPPED ov = {};
        ov.Offset = (DWORD)(pos + got);
        ov.OffsetHigh = (DWORD)((pos + got) >> 32);
        const DWORD want = (DWORD)((n - got) < (64ull << 20) ? (n - got) : (64ull << 20));
        DWORD rd = 0;
        if (!ReadFile(h, (uint8_t*)dst + got, want, &rd, &ov) || rd == 0) {
            fprintf(stderr, "m5: read error in %s at %llu\n", paths[s.file].c_str(), (unsigned long long)(pos + got));
            exit(1);
        }
        got += rd;
    }
#else
    const int fd = fds[s.file];
    uint64_t pos = s.off + off, got = 0;
    while (got < n) {
        const size_t want = (size_t)((n - got) < (64ull << 20) ? (n - got) : (64ull << 20));
        ssize_t rd = pread(fd, (uint8_t*)dst + got, want, (off_t)(pos + got));
        if (rd < 0 && errno == EINTR) continue;
        if (rd <= 0) {
            fprintf(stderr, "m5: read error in %s at %llu\n", paths[s.file].c_str(), (unsigned long long)(pos + got));
            exit(1);
        }
        got += (uint64_t)rd;
    }
#endif
}

std::vector<uint8_t> SafeTensors::bytes(const std::string& n) const {
    const STensor& s = get(n);
    std::vector<uint8_t> v(s.nbytes);
    read(s, v.data());
    return v;
}

}  // namespace m5
