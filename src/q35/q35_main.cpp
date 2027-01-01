// Whizzfer q35 CLI Driver: benchmark & run Qwen3.5-9B / pewdsiepie/Ajax-9B (GGUF or EXL3) + Multi-LoRA!
#include "q35_engine.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

static std::vector<int> parse_ids(const std::string& s) {
    std::vector<int> out;
    std::istringstream iss(s);
    std::string tok;
    while (std::getline(iss, tok, ',')) {
        if (!tok.empty()) out.push_back(std::stoi(tok));
    }
    return out;
}

int main(int argc, char** argv) {
    q35::Options opt;
    int n_gen = 32;
    int bench_batch = 0;
    bool selftest_exl3 = false;
    std::vector<int> prompt_ids = {248045, 872, 198, 3838, 374, 220, 16, 22, 353, 220, 17, 18, 30, 248046, 198, 248045, 77091, 198, 248068, 271, 248069, 271};
    q35::SamplingParams sp{};
    int n_lora = 0;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--model" || a == "-m") opt.model_path = next();
        else if (a == "--lora") {
            if (n_lora < q35::Q35_MAX_LORAS) opt.lora_paths[n_lora++] = next();
        }
        else if (a == "--lora-scale") {
            const float s = std::stof(next());
            if (n_lora > 0) opt.lora_scales[n_lora - 1] = s;
            else opt.lora_scales[0] = s;
        }
        else if (a == "--ctx") opt.max_ctx = std::stoi(next());
        else if (a == "--max-slots") opt.max_slots = std::stoi(next());
        else if (a == "--gpu") opt.gpu = std::stoi(next());
        else if (a == "--kv-fp16") opt.kv_q8 = 0;
        else if (a == "--kv-q8") opt.kv_q8 = 1;
        else if (a == "--gdn-interleaved") opt.gdn_interleaved = std::stoi(next());
        else if (a == "--ids") prompt_ids = parse_ids(next());
        else if (a == "-n" || a == "--n-gen") n_gen = std::stoi(next());
        else if (a == "--temp") sp.temperature = std::stof(next());
        else if (a == "--top-p") sp.top_p = std::stof(next());
        else if (a == "--top-k") sp.top_k = std::stoi(next());
        else if (a == "--seed") sp.seed = (uint32_t)std::stoul(next());
        else if (a == "--bench-batch") bench_batch = std::stoi(next());
        else if (a == "--selftest-exl3") selftest_exl3 = true;
        else if (a == "--quiet") opt.verbose = 0;
    }

    q35::Engine eng;
    if (selftest_exl3) {
        std::string rep;
        if (!eng.run_exl3_selftest(&rep)) {
            fprintf(stderr, "EXL3 selftest FAILED!\n");
            return 1;
        }
        printf("%s", rep.c_str());
        if (opt.model_path.empty()) return 0;
    }

    if (opt.model_path.empty()) {
        fprintf(stderr, "Usage: q35 --model <model.gguf|exl3_dir> [--lora <path> --lora-scale 1.0] [--ctx 8192] [--max-slots 1] [--ids 1,2,3] [-n 32] [--bench-batch 8] [--selftest-exl3]\n");
        return 1;
    }

    std::string err;
    if (!eng.load(opt, &err)) {
        fprintf(stderr, "Load error: %s\n", err.c_str());
        return 1;
    }

    eng.set_slot_sampling(0, sp);
    auto t0 = std::chrono::steady_clock::now();
    int tok = eng.prefill_slot_chunk(0, prompt_ids.data(), (int)prompt_ids.size(), 0, true);
    auto t1 = std::chrono::steady_clock::now();
    double pf_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (tok < 0) { fprintf(stderr, "Prefill failed!\n"); return 1; }

    std::vector<int> gen;
    gen.push_back(tok);
    int sl0 = 0;
    auto td0 = std::chrono::steady_clock::now();
    for (int step = 1; step < n_gen; ++step) {
        int nxt = -1;
        if (!eng.decode_batch(&sl0, 1, &nxt)) { fprintf(stderr, "Decode failed at step %d\n", step); return 1; }
        gen.push_back(nxt);
        if (nxt == 248046 || nxt == 248044) break;
    }
    auto td1 = std::chrono::steady_clock::now();
    double dec_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
    const int n_dec = (int)gen.size() - 1;
    printf("[q35] prefill %zu tok in %.2f ms (%.1f tok/s) | decode %d tok in %.2f ms (%.1f tok/s, %.2f ms/tok)\n",
           prompt_ids.size(), pf_ms, prompt_ids.size() * 1000.0 / pf_ms,
           n_dec, dec_ms, n_dec > 0 ? (n_dec * 1000.0 / dec_ms) : 0.0, n_dec > 0 ? (dec_ms / n_dec) : 0.0);
    printf("GEN_IDS:");
    for (size_t i = 0; i < gen.size(); ++i) printf("%s%d", i ? "," : "", gen[i]);
    printf("\n");

    if (bench_batch > 1) {
        const int B = std::min(bench_batch, eng.max_slots());
        eng.reset();
        int first = eng.prefill_slot_chunk(0, prompt_ids.data(), (int)prompt_ids.size(), 0, true);
        for (int s = 1; s < B; ++s) {
            if (eng.fork_slot(0, s, (int)prompt_ids.size()) != (int)prompt_ids.size()) {
                fprintf(stderr, "fork_slot failed for slot %d\n", s);
                return 1;
            }
            eng.set_slot_sampling(s, sp);
        }
        std::vector<int> sids(B), outs(B);
        for (int i = 0; i < B; ++i) sids[i] = i;
        // Verify exact slot parity on 4 steps
        bool parity_ok = true;
        for (int k = 0; k < 4; ++k) {
            if (!eng.decode_batch(sids.data(), B, outs.data())) return 1;
            if (outs[0] != outs[B - 1]) parity_ok = false;
        }
        auto tb0 = std::chrono::steady_clock::now();
        const int steps = 16;
        for (int k = 0; k < steps; ++k) {
            if (!eng.decode_batch(sids.data(), B, outs.data())) return 1;
        }
        auto tb1 = std::chrono::steady_clock::now();
        double bms = std::chrono::duration<double, std::milli>(tb1 - tb0).count();
        printf("[q35 BATCH B=%d] %.2f ms/step -> %.1f tok/s | slot0==slot%d: %s | first=%d last0=%d\n",
               B, bms / steps, (B * steps) * 1000.0 / bms, B - 1, parity_ok ? "EXACT" : "DIFF", first, outs[0]);
    }
    return 0;
}
