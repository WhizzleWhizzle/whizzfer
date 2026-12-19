// OS process tuning for low per-token latency and large sequential file region loads (Windows + Linux).
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include <cstdio>
#include <cstdlib>
#include <vector>

// logical processors (group 0) of the cores with the highest efficiency class: the P-cores of a hybrid CPU, every
// core of a uniform one; 0 if unknown
static unsigned long long perf_core_mask() {
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (!len) return 0;
    std::vector<char> buf(len);
    auto* first = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)buf.data();
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore, first, &len)) return 0;
    BYTE best = 0;
    for (DWORD off = 0; off < len;) {
        auto* p = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)(buf.data() + off);
        if (p->Processor.EfficiencyClass > best) best = p->Processor.EfficiencyClass;
        off += p->Size;
    }
    unsigned long long mask = 0;
    for (DWORD off = 0; off < len;) {
        auto* p = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)(buf.data() + off);
        if (p->Processor.EfficiencyClass == best)
            for (WORD g = 0; g < p->Processor.GroupCount; ++g)
                if (p->Processor.GroupMask[g].Group == 0) mask |= (unsigned long long)p->Processor.GroupMask[g].Mask;
        off += p->Size;
    }
    return mask;
}

void tune_process_for_latency(bool verbose) {
    // MODELATOR_CPU_MASK (hex) overrides the automatic performance-core mask
    unsigned long long mask = perf_core_mask();
    if (const char* m = getenv("MODELATOR_CPU_MASK")) mask = strtoull(m, nullptr, 16);
    HANDLE proc = GetCurrentProcess();
    DWORD_PTR pm = 0, sm = 0;
    GetProcessAffinityMask(proc, &pm, &sm);
    if (mask && (mask & sm)) SetProcessAffinityMask(proc, (DWORD_PTR)(mask & sm));
    PROCESS_POWER_THROTTLING_STATE pt = {};
    pt.Version = PROCESS_POWER_THROTTLING_CURRENT_VERSION;
    pt.ControlMask = PROCESS_POWER_THROTTLING_EXECUTION_SPEED | PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION;
    pt.StateMask = 0;  // opt out
    SetProcessInformation(proc, ProcessPowerThrottling, &pt, sizeof(pt));
    SetPriorityClass(proc, ABOVE_NORMAL_PRIORITY_CLASS);
    if (verbose) fprintf(stderr, "[modelator] host pinned to cpu mask 0x%llx, power throttling off\n", (unsigned long long)(mask & sm));
}

// Read [offset, offset+n) of a file into newly allocated private memory (sequential, large reads).
void* read_file_region(const char* path, unsigned long long offset, size_t n, bool verbose) {
    HANDLE f = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (f == INVALID_HANDLE_VALUE) return nullptr;
    void* buf = VirtualAlloc(nullptr, n, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (!buf) { CloseHandle(f); return nullptr; }
    LARGE_INTEGER li; li.QuadPart = (LONGLONG)offset;
    SetFilePointerEx(f, li, nullptr, FILE_BEGIN);
    const size_t chunk = 64ull << 20;
    size_t done = 0;
    while (done < n) {
        DWORD want = (DWORD)((n - done) < chunk ? (n - done) : chunk), got = 0;
        if (!ReadFile(f, (char*)buf + done, want, &got, nullptr) || got == 0) { VirtualFree(buf, 0, MEM_RELEASE); CloseHandle(f); return nullptr; }
        done += got;
    }
    CloseHandle(f);
    if (verbose) fprintf(stderr, "[modelator] loaded %.2f GB of %s into RAM\n", n / 1e9, path);
    return buf;
}

#else  // POSIX / Linux

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <unistd.h>
#include <vector>

static unsigned long long perf_core_mask() {
    // Detect hybrid P-cores via sysfs cpuinfo_max_freq when exposed by the kernel (returns 0 on uniform/virtual CPUs).
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    if (ncpu <= 0) return 0;
    if (ncpu > 64) ncpu = 64;
    std::vector<long long> freq((size_t)ncpu, 0);
    long long best = 0, worst = 0;
    int valid = 0;
    for (int i = 0; i < (int)ncpu; ++i) {
        char p[128];
        snprintf(p, sizeof p, "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", i);
        FILE* f = fopen(p, "r");
        if (!f) continue;
        long long v = 0;
        if (fscanf(f, "%lld", &v) == 1 && v > 0) {
            freq[i] = v;
            if (v > best) best = v;
            if (worst == 0 || v < worst) worst = v;
            valid++;
        }
        fclose(f);
    }
    if (valid == 0 || best == 0 || best <= worst + best / 20) return 0;
    unsigned long long mask = 0;
    for (int i = 0; i < (int)ncpu; ++i)
        if (freq[i] >= best - best / 20) mask |= (1ull << i);
    return mask;
}

static size_t available_ram_bytes() {
    FILE* f = fopen("/proc/meminfo", "r");
    if (!f) return 0;
    char line[256];
    size_t avail_kb = 0, free_kb = 0;
    while (fgets(line, sizeof line, f)) {
        unsigned long long v = 0;
        if (sscanf(line, "MemAvailable: %llu kB", &v) == 1) avail_kb = (size_t)v;
        else if (sscanf(line, "MemFree: %llu kB", &v) == 1) free_kb = (size_t)v;
    }
    fclose(f);
    return (avail_kb ? avail_kb : free_kb) * 1024ull;
}

void tune_process_for_latency(bool verbose) {
    unsigned long long mask = perf_core_mask();
    if (const char* m = getenv("MODELATOR_CPU_MASK")) mask = strtoull(m, nullptr, 16);
    if (mask) {
        cpu_set_t cs;
        CPU_ZERO(&cs);
        for (int i = 0; i < 64; ++i)
            if ((mask >> i) & 1ull) CPU_SET(i, &cs);
        if (sched_setaffinity(0, sizeof cs, &cs) == 0 && verbose)
            fprintf(stderr, "[modelator] host pinned to cpu mask 0x%llx\n", mask);
    }
    // Best-effort nice bump (requires CAP_SYS_NICE for negative nice, ignored cleanly if unprivileged)
    (void)setpriority(PRIO_PROCESS, 0, -5);
}

// Read [offset, offset+n) of a file into page-aligned anonymous RAM (suitable for cudaHostRegister).
// Checks MemAvailable first so Linux overcommit does not trigger the OOM killer when a host lacks RAM.
void* read_file_region(const char* path, unsigned long long offset, size_t n, bool verbose) {
    const size_t avail = available_ram_bytes();
    const size_t reserve = 1024ull << 20;  // keep at least 1 GiB headroom for OS + CUDA
    if (avail > 0 && n + reserve > avail) {
        if (verbose)
            fprintf(stderr, "[modelator] skipping RAM copy of %s (need %.2f GB, only %.2f GB MemAvailable)\n",
                    path, n / 1e9, avail / 1e9);
        return nullptr;
    }
    int fd = open(path, O_RDONLY);
    if (fd < 0) return nullptr;
    (void)posix_fadvise(fd, (off_t)offset, (off_t)n, POSIX_FADV_SEQUENTIAL);
    void* buf = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (buf == MAP_FAILED) { close(fd); return nullptr; }
    const size_t chunk = 64ull << 20;
    size_t done = 0;
    while (done < n) {
        const size_t want = (n - done) < chunk ? (n - done) : chunk;
        ssize_t got = pread(fd, (char*)buf + done, want, (off_t)(offset + done));
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) { munmap(buf, n); close(fd); return nullptr; }
        done += (size_t)got;
    }
    close(fd);
    if (verbose) fprintf(stderr, "[modelator] loaded %.2f GB of %s into RAM\n", n / 1e9, path);
    return buf;
}

#endif
