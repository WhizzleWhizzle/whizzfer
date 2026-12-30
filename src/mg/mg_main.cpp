// Muse Glimmer 1.5 + DFlash-2 standalone CLI test & benchmark driver (build_mg/mg.exe).
#include "mg_engine.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;
static double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

int main(int argc, char** argv) {
    mg::Options opt;
    mg::SamplingParams sp;
    std::string toks_str;
    int max_gen = 64;
    int n_draft = 15;
    int bench_pf = 0;
    bool verify_match = false;

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--model") opt.model_dir = next();
        else if (a == "--draft") opt.draft_dir = next();
        else if (a == "--ctx") opt.max_ctx = std::stoi(next());
        else if (a == "--slots") opt.max_slots = std::stoi(next());
        else if (a == "--kv-bf16") opt.kv_fp4 = 0;
        else if (a == "--no-dflash") { opt.use_dflash = 0; n_draft = 0; }
        else if (a == "--no-graphs") opt.use_graphs = 0;
        else if (a == "--gpu0-layers") opt.gpu0_layers = std::stoi(next());
        else if (a == "--pf-chunk") opt.pf_chunk = std::stoi(next());
        else if (a == "--n-draft") n_draft = std::stoi(next());
        else if (a == "--max-gen" || a == "-n") max_gen = std::stoi(next());
        else if (a == "--temp") sp.temperature = std::stof(next());
        else if (a == "--top-p") sp.top_p = std::stof(next());
        else if (a == "--top-k") sp.top_k = std::stoi(next());
        else if (a == "--seed") sp.seed = (uint32_t)std::stoul(next());
        else if (a == "--df-embd-norm") opt.df_embd_norm = std::stoi(next());
        else if (a == "--df-softcap") opt.df_softcap_mode = std::stoi(next());
        else if (a == "--verbose" || a == "-v") opt.verbose = std::stoi(next());
        else if (a == "--tokens") toks_str = next();
        else if (a == "--bench-pf") bench_pf = std::stoi(next());
        else if (a == "--verify-match") verify_match = true;
    }

    if (opt.model_dir.empty()) {
        fprintf(stderr, "Usage: mg --model <dir> [--draft <dir>] [--ctx N] [--tokens id1,id2,...] [-n N] [--verify-match] [--bench-pf N]\n");
        return 1;
    }

    auto t_load = Clock::now();
    mg::Engine eng;
    std::string err;
    if (!eng.load(opt, &err)) {
        fprintf(stderr, "ERROR loading model: %s\n", err.c_str());
        return 1;
    }
    fprintf(stderr, "[mg] load time: %.2f s\n", ms_since(t_load) / 1000.0);

    // Parse input token IDs (or generate synthetic tokens for --bench-pf)
    std::vector<int> prompt;
    if (!toks_str.empty()) {
        std::istringstream ss(toks_str);
        std::string item;
        while (std::getline(ss, item, ',')) if (!item.empty()) prompt.push_back(std::stoi(item));
    } else if (bench_pf > 0) {
        prompt.resize(bench_pf);
        prompt[0] = 200000;
        for (int i = 1; i < bench_pf; i++) prompt[i] = 1000 + (i * 131) % 50000;
    } else {
        // Default prompt: <|begin_of_text|>Hello
        prompt = {200000, 9906};
    }

    const int eos_ids[2] = {200001, 200008};

    auto run_gen = [&](int use_n_draft, const char* tag) -> std::vector<int> {
        eng.reset();
        eng.set_seed(sp.seed);
        auto t0 = Clock::now();
        int cur = eng.prefill(prompt.data(), (int)prompt.size(), 0, sp);
        double pf_ms = ms_since(t0);
        int pos = (int)prompt.size();
        std::vector<int> out;
        if (cur >= 0 && cur != eos_ids[0] && cur != eos_ids[1]) out.push_back(cur);

        auto td = Clock::now();
        int steps = 0, total_prop = 0, total_acc = 0;
        while ((int)out.size() < max_gen && pos < opt.max_ctx && cur != eos_ids[0] && cur != eos_ids[1]) {
            mg::VerifyOut vo{};
            const int rem = max_gen - (int)out.size();
            const int nd = (eng.has_dflash() && use_n_draft > 0) ? std::min(use_n_draft, rem - 1) : 0;
            total_prop += std::max(0, nd);
            eng.decode_dflash(cur, pos, nd, rem, eos_ids, 2, sp, &vo);
            for (int k = 0; k < vo.n_emit; k++) out.push_back(vo.toks[k]);
            pos += vo.n_commit;
            cur = vo.next_tok;
            total_acc += vo.n_acc;
            steps++;
            if (vo.hit_eos) break;
        }
        double dec_ms = ms_since(td);
        double pf_tps = prompt.size() / (pf_ms / 1000.0);
        double dec_tps = (out.size() > 1 ? (out.size() - 1) : 0) / (dec_ms / 1000.0);
        double avg_emit = steps > 0 ? (double)(out.size() - 1) / steps : 0.0;
        double acc_rate = total_prop > 0 ? 100.0 * total_acc / total_prop : 0.0;
        fprintf(stderr,
                "[%s] prefill %zu tok in %.1f ms (%.1f tok/s) | decode %zu tok in %.1f ms (%.1f tok/s) | steps=%d avg_emit=%.2f acc=%d/%d (%.1f%%)\n",
                tag, prompt.size(), pf_ms, pf_tps, out.size(), dec_ms, dec_tps, steps, avg_emit, total_acc, total_prop, acc_rate);
        printf("%s_IDS:", tag);
        for (size_t i = 0; i < out.size(); i++) printf("%s%d", i ? "," : "", out[i]);
        printf("\n");
        fflush(stdout);
        return out;
    };

    if (verify_match) {
        sp.temperature = 0.0f;
        auto plain = run_gen(0, "PLAIN");
        auto df    = run_gen(n_draft, "DFLASH2");
        bool exact = (plain == df);
        fprintf(stderr, "[VERIFY] PLAIN vs DFLASH2 greedy match: %s (%zu vs %zu tokens)\n",
                exact ? "100% BIT-IDENTICAL PASS" : "MISMATCH FAIL", plain.size(), df.size());
        if (!exact) {
            for (size_t i = 0; i < std::min(plain.size(), df.size()); i++) {
                if (plain[i] != df[i]) {
                    fprintf(stderr, "  first diff at idx %zu: plain=%d vs dflash2=%d\n", i, plain[i], df[i]);
                    break;
                }
            }
            return 2;
        }
    } else {
        run_gen(eng.has_dflash() ? n_draft : 0, eng.has_dflash() && n_draft > 0 ? "DFLASH2" : "PLAIN");
    }
    return 0;
}
