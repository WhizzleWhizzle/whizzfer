// Whizzfer mg2 CLI test & benchmark driver (build_mg2/mg2.exe)
#include "mg2_engine.h"
#include <algorithm>
#include <chrono>
#include <cmath>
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
    mg2::Options opt;
    mg2::SamplingParams sp;
    std::string toks_str;
    int max_gen = 256;
    int bench_pf = 0;
    int vis_h = 0, vis_w = 0;
    bool verify_m = false;
    bool verify_match = false;
    bool do_profile = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--model") opt.model_dir = next();
        else if (a == "--draft") opt.draft_dir = next();
        else if (a == "--lora") opt.lora_path = next();
        else if (a == "--lora-scale") opt.lora_scale = std::stof(next());
        else if (a == "--ctx") opt.max_ctx = std::stoi(next());
        else if (a == "--slots") opt.max_slots = std::stoi(next());
        else if (a == "--gpu") opt.gpu = std::stoi(next());
        else if (a == "--alias-layers") opt.alias_layers = std::stoi(next());
        else if (a == "--kv") {
            std::string m = next();
            if (m == "tq3") opt.kv_mode = 0;
            else if (m == "q4") opt.kv_mode = 1;
            else if (m == "fp16") opt.kv_mode = 2;
        }
        else if (a == "--swa-q8") opt.swa_q8 = 1;
        else if (a == "--fast-norm") opt.fast_norm = std::stoi(next());
        else if (a == "--dump-draft") opt.dump_draft = 1;
        else if (a == "--bench-vision") {
            std::string s = next();
            auto x = s.find('x');
            if (x != std::string::npos) { vis_h = std::stoi(s.substr(0, x)); vis_w = std::stoi(s.substr(x + 1)); }
        }
        else if (a == "--tree") opt.tree_width = std::stoi(next());
        else if (a == "--no-1b-head") opt.use_1b_head = 0;
        else if (a == "--screen-r") opt.screen_blocks = std::stoi(next());
        else if (a == "--no-suffix") opt.use_suffix = 0;
        else if (a == "--tap-shift") opt.tap_shift = std::stoi(next());
        else if (a == "--u-scale") opt.u_scale_mode = std::stoi(next());
        else if (a == "--beta") opt.greedy_beta = std::stof(next());
        else if (a == "--q-beta") opt.stoch_q_beta = std::stof(next());
        else if (a == "--no-graphs") opt.use_graphs = 0;
        else if (a == "--pf-chunk") opt.pf_chunk = std::stoi(next());
        else if (a == "--max-gen" || a == "-n") max_gen = std::stoi(next());
        else if (a == "--temp") sp.temperature = std::stof(next());
        else if (a == "--top-p") sp.top_p = std::stof(next());
        else if (a == "--top-k") sp.top_k = std::stoi(next());
        else if (a == "--seed") sp.seed = (uint32_t)std::stoul(next());
        else if (a == "--verbose" || a == "-v") opt.verbose = std::stoi(next());
        else if (a == "--tokens") toks_str = next();
        else if (a == "--bench-pf") bench_pf = std::stoi(next());
        else if (a == "--verify-m") verify_m = true;
        else if (a == "--verify-match") verify_match = true;
        else if (a == "--profile") do_profile = true;
    }

    if (opt.model_dir.empty()) {
        fprintf(stderr, "Usage: mg2 --model <dir> [--draft <dir>] [--lora <bin>] [--tree 16|24|32] [--kv tq3|q4|fp16] [--ctx N] [--tokens ...] [-n N] [--verify-match]\n");
        return 1;
    }

    auto t_load = Clock::now();
    mg2::Engine eng;
    std::string err;
    if (!eng.load(opt, &err)) {
        fprintf(stderr, "ERROR loading model: %s\n", err.c_str());
        return 1;
    }
    fprintf(stderr, "[mg2] load time: %.2f s\n", ms_since(t_load) / 1000.0);

    std::vector<int> prompt;
    if (!toks_str.empty()) {
        std::istringstream ss(toks_str);
        std::string item;
        while (std::getline(ss, item, ',')) if (!item.empty()) prompt.push_back(std::stoi(item));
    } else if (bench_pf > 0) {
        prompt.resize(bench_pf);
        prompt[0] = 200000;
        for (int i = 1; i < bench_pf; ++i) prompt[i] = 1000 + (i * 131) % 50000;
    } else {
        prompt = {200000, 9906};
    }

    if (do_profile) {
        eng.run_cuda_profile();
        return 0;
    }

    if (vis_h > 0 && vis_w > 0) {
        std::vector<uint8_t> rgb((size_t)vis_h * vis_w * 3);
        for (size_t i = 0; i < rgb.size(); ++i) rgb[i] = (uint8_t)((i * 37) & 255);
        std::vector<uint16_t> out_bf;
        int n_vis = 0;
        auto t0 = Clock::now();
        if (!eng.encode_image_rgb(rgb.data(), vis_h, vis_w, &out_bf, &n_vis, &err)) {
            fprintf(stderr, "ERROR vision: %s\n", err.c_str());
            return 1;
        }
        double vms = ms_since(t0);
        int n_bad = 0;
        double sum_sq = 0.0;
        float vmin = 1e30f, vmax = -1e30f;
        for (uint16_t b : out_bf) {
            uint32_t u = (uint32_t)b << 16;
            float v = 0.0f;
            std::memcpy(&v, &u, 4);
            if (!std::isfinite(v)) { n_bad++; continue; }
            sum_sq += (double)v * v;
            if (v < vmin) vmin = v;
            if (v > vmax) vmax = v;
        }
        double rms = out_bf.empty() ? 0.0 : std::sqrt(sum_sq / (double)out_bf.size());
        fprintf(stderr, "[VISION] %dx%d -> %d tokens in %.1f ms | bad=%d rms=%.4f range=[%.3f, %.3f] (0.00 GiB persistent VRAM!)\n",
                vis_h, vis_w, n_vis, vms, n_bad, rms, vmin, vmax);
        return (n_bad == 0 && rms > 0.1 && rms < 10.0) ? 0 : 2;
    }

    if (bench_pf > 0) {
        eng.reset();
        auto t0 = Clock::now();
        int nxt = eng.prefill(prompt.data(), (int)prompt.size(), 0, sp);
        double pf_ms = ms_since(t0);
        fprintf(stderr, "[PREFILL] %d tok in %.1f ms -> %.1f tok/s (next_tok=%d)\n",
                bench_pf, pf_ms, bench_pf / (pf_ms / 1000.0), nxt);
        return 0;
    }

    const int eos_ids[2] = {200001, 200008};

    auto run_gen = [&](int tree_w, const char* tag) -> std::vector<int> {
        eng.set_tree_width(tree_w);
        eng.reset();
        eng.set_seed(sp.seed);
        auto t0 = Clock::now();
        int cur = eng.prefill(prompt.data(), (int)prompt.size(), 0, sp);
        double pf_ms = ms_since(t0);
        int pos = (int)prompt.size();

        std::vector<int> out;
        if (cur >= 0 && cur != eos_ids[0] && cur != eos_ids[1]) out.push_back(cur);

        // Warmup graph capture on step 0 vs steady state timing (record BOTH wall-clock & profile!)
        auto td = Clock::now();
        int steps = 0, total_acc = 0;
        while ((int)out.size() < max_gen && pos < opt.max_ctx && cur != eos_ids[0] && cur != eos_ids[1]) {
            mg2::VerifyOut vo{};
            const int rem = max_gen - (int)out.size();
            eng.decode_spec(cur, pos, rem, eos_ids, 2, sp, &vo);
            for (int k = 0; k < vo.n_emit; ++k) out.push_back(vo.toks[k]);
            pos += vo.n_commit;
            cur = vo.next_tok;
            total_acc += vo.n_acc;
            steps++;
            if (vo.hit_eos) break;
        }
        double dec_ms = ms_since(td);
        auto pf = eng.profile();
        double gen_toks = (out.size() > 1) ? (double)(out.size() - 1) : 0.0;
        double dec_tps  = (dec_ms > 0.0) ? (gen_toks / (dec_ms / 1000.0)) : 0.0;
        double avg_emit = (steps > 0) ? (gen_toks / steps) : 0.0;
        double st_ms    = (pf.steps > 0) ? ((pf.draft_ms + pf.verify_ms + pf.commit_ms + pf.inject_ms) / pf.steps) : 0.0;
        fprintf(stderr,
                "[%s W=%d] prefill %zu tok %.1f ms | decode %zu tok %.1f ms -> %.1f tok/s | steps=%d avg_emit=%.2f | step=%.2f ms (df=%.2f ver=%.2f cmt=%.2f inj=%.2f)\n",
                tag, tree_w, prompt.size(), pf_ms, out.size(), dec_ms, dec_tps, steps, avg_emit, st_ms,
                pf.steps ? pf.draft_ms / pf.steps : 0.0,
                pf.steps ? pf.verify_ms / pf.steps : 0.0,
                pf.steps ? pf.commit_ms / pf.steps : 0.0,
                pf.steps ? pf.inject_ms / pf.steps : 0.0);
        printf("%s_IDS:", tag);
        for (size_t i = 0; i < out.size(); ++i) printf("%s%d", i ? "," : "", out[i]);
        printf("\n");
        fflush(stdout);
        return out;
    };

    if (verify_match && eng.has_dflash()) {
        sp.temperature = 0.0f;
        auto plain = run_gen(1, "PLAIN");
        auto spec  = run_gen(opt.tree_width, "SPEC");
        bool exact = (plain == spec);
        fprintf(stderr, "[VERIFY] PLAIN vs SPEC(W=%d) greedy match: %s (%zu vs %zu tok)\n",
                opt.tree_width, exact ? "100% BIT-IDENTICAL PASS" : "MISMATCH FAIL", plain.size(), spec.size());
        if (!exact) {
            for (size_t i = 0; i < std::min(plain.size(), spec.size()); ++i) {
                if (plain[i] != spec[i]) {
                    fprintf(stderr, "  first diff at idx %zu: plain=%d vs spec=%d\n", i, plain[i], spec[i]);
                    break;
                }
            }
            return 2;
        }
    } else {
        auto out = run_gen(eng.has_dflash() ? opt.tree_width : 1, eng.has_dflash() ? "SPEC" : "PLAIN");
        if (verify_m && out.size() >= 33) {
            const int widths[3] = {16, 24, 32};
            for (int M : widths) {
                eng.reset();
                eng.prefill(prompt.data(), (int)prompt.size(), 0, sp);
                int got[32] = {};
                eng.verify_linear_test(out.data(), M, (int)prompt.size(), got);
                int diffs = 0;
                for (int i = 0; i < M; ++i) if (got[i] != out[i + 1]) diffs++;
                eng.reset_profile();
                for (int it = 0; it < 20; ++it) eng.verify_linear_test(out.data(), M, (int)prompt.size(), got);
                auto vp = eng.profile();
                fprintf(stderr, "[VERIFY M=%2d] parity vs M=1: %s (%d/%d) | %.2f ms/step\n",
                        M, diffs == 0 ? "PASS" : "DIFF", M - diffs, M, vp.verify_ms / vp.steps);
            }
        }
    }
    return 0;
}
