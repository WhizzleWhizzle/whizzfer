// Whizzfer ds41 CLI driver: benchmark, exactness dump, routing profiler, DSpark speculative decode, and F: stripe builder.
#define _CRT_SECURE_NO_WARNINGS
#include "ds41_engine.h"
#include "ds41_load.h"
#include "ds41_io.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

static double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(high_resolution_clock::now().time_since_epoch()).count();
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    setvbuf(stderr, nullptr, _IONBF, 0);
    ds41::EngineOptions opt;
    opt.main_dir = "D:\\LLM\\ds41-maya-s";
    opt.engram_path = "F:\\LLM\\ds41-maya-s\\DeepSeek-V4.1-Flash-1214-Maya-S-IQ2_XXS-00005-of-00005.gguf";

    std::vector<int32_t> prompt_toks = {0, 19923, 14, 15, 22, 16, 17, 18}; // default dummy if --prompt-file not given
    std::string prompt_file;
    std::string dump_logits_path;
    std::string dump_step_logits_path;
    std::string dump_routes_path;
    std::string build_stripe_path;
    int build_stripe_count = 3000;
    int gen_tokens = 32;
    int prefill_bench_n = 0;
    float temperature = 0.0f;
    float top_p = 0.95f;
    int top_k = 0;
    uint32_t seed = 42;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next_s = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        auto next_i = [&]() -> int { return (i + 1 < argc) ? atoi(argv[++i]) : 0; };
        auto next_f = [&]() -> float { return (i + 1 < argc) ? (float)atof(argv[++i]) : 0.0f; };

        if (a == "--dir") opt.main_dir = next_s();
        else if (a == "--engram") opt.engram_path = next_s();
        else if (a == "--no-engram") opt.engram_path.clear();
        else if (a == "--stripe-f") opt.stripe_f_path = next_s();
        else if (a == "--hot-file") opt.hot_file = next_s();
        else if (a == "--ram-gb") opt.ram_gb = next_f();
        else if (a == "--reserve0") opt.dev0_reserve_mb = next_i();
        else if (a == "--reserve1") opt.dev1_reserve_mb = next_i();
        else if (a == "--dense-q4") opt.dense_q4 = next_i();
        else if (a == "--max-ctx") opt.max_ctx = next_i();
        else if (a == "--threads") opt.cpu_threads = next_i();
        else if (a == "--no-gpu1") opt.use_gpu1 = 0;
        else if (a == "--no-dspark") opt.use_dspark = 0;
        else if (a == "--conf-thresh") opt.dspark_conf_thresh = next_f();
        else if (a == "--h2d-ram") opt.use_h2d_ram = next_i();
        else if (a == "--no-p3") opt.use_p3_ram = 0;
        else if (a == "--no-vram-swap") opt.use_vram_swap = 0;
        else if (a == "--tail-skip") opt.tail_skip_thresh = next_f();
        else if (a == "--host-skip") opt.host_skip_thresh = next_f();
        else if (a == "--shadow") opt.use_shadow = next_i();
        else if (a == "--no-experts") opt.no_experts = 1;
        else if (a == "--prompt-file") prompt_file = next_s();
        else if (a == "--gen") gen_tokens = next_i();
        else if (a == "--prefill-n") prefill_bench_n = next_i();
        else if (a == "--dump-logits") dump_logits_path = next_s();
        else if (a == "--dump-step-logits") dump_step_logits_path = next_s();
        else if (a == "--dump-routes") { dump_routes_path = next_s(); opt.dump_routes = 1; }
        else if (a == "--build-stripe-f") build_stripe_path = next_s();
        else if (a == "--stripe-count") build_stripe_count = next_i();
        else if (a == "--temp") temperature = next_f();
        else if (a == "--top-p") top_p = next_f();
        else if (a == "--top-k") top_k = next_i();
        else if (a == "--seed") seed = (uint32_t)next_i();
    }

    // Utility mode: build F:\LLM\ds41-maya-s\cold_stripe_f.bin for Dual-NVMe 10 GB/s!
    if (!build_stripe_path.empty()) {
        ds41::ModelFiles mf;
        std::string err;
        if (!mf.load(opt.main_dir, "", &err)) { fprintf(stderr, "Load err: %s\n", err.c_str()); return 1; }
        // Select ~build_stripe_count coldest experts (or 1/3 of all non-hot experts!)
        std::vector<std::pair<int,int>> all_e;
        if (!opt.hot_file.empty()) {
            FILE* hf = fopen(opt.hot_file.c_str(), "rb");
            if (hf) {
                std::vector<int32_t> cnt(40 * 384, 0);
                if (fread(cnt.data(), 4, cnt.size(), hf) == cnt.size()) {
                    std::vector<int> idx(cnt.size());
                    std::iota(idx.begin(), idx.end(), 0);
                    // Sort ascending by count (coldest first!), skip top ~6000 resident, take every 3rd for F:
                    std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return cnt[a] < cnt[b]; });
                    for (size_t k = 0; k < idx.size() && (int)all_e.size() < build_stripe_count; k += 3) {
                        all_e.push_back({idx[k] / 384, idx[k] % 384});
                    }
                }
                fclose(hf);
            }
        }
        if (all_e.empty()) {
            // Take every 3rd expert starting from the cold half (e >= 150) across all 40 layers -> 1/3 of cold!
            for (int il = 0; il < 40 && (int)all_e.size() < build_stripe_count; ++il) {
                for (int e = 150; e < 384 && (int)all_e.size() < build_stripe_count; e += 3) {
                    all_e.push_back({il, e});
                }
            }
        }
        printf("[ds41] Building F: Dual-NVMe stripe %s with %zu experts (%.2f GB)...\n",
               build_stripe_path.c_str(), all_e.size(), all_e.size() * (double)ds41::EXP_ALIGNED / 1e9);
        double t0 = now_ms();
        if (!ds41::ExpertStore::build_stripe_f(mf, build_stripe_path, all_e, &err)) {
            fprintf(stderr, "Stripe build failed: %s\n", err.c_str()); return 1;
        }
        printf("[ds41] Built stripe in %.1f s!\n", (now_ms() - t0) / 1e3);
        return 0;
    }

    if (!prompt_file.empty()) {
        prompt_toks.clear();
        FILE* pf = fopen(prompt_file.c_str(), "r");
        if (!pf) { fprintf(stderr, "Cannot open prompt file %s\n", prompt_file.c_str()); return 1; }
        int32_t v;
        while (fscanf(pf, "%d", &v) == 1) prompt_toks.push_back(v);
        fclose(pf);
    }

    if (prefill_bench_n > 0) {
        std::vector<int32_t> syn(prefill_bench_n);
        for (int i = 0; i < prefill_bench_n; ++i) syn[i] = (i == 0) ? 0 : (1000 + (i * 7919) % 50000);
        prompt_toks = std::move(syn);
    }

    ds41::Engine eng;
    std::string err;
    if (!eng.load(opt, &err)) {
        fprintf(stderr, "[ds41] Load failed: %s\n", err.c_str());
        return 1;
    }

    // 1. Prefill prompt
    int pos = 0;
    int32_t next_tok = 0;
    if ((int)prompt_toks.size() > 6) {
        printf("[ds41] Running layer-major batched prefill (%zu tokens)...\n", prompt_toks.size());
        next_tok = eng.prefill(prompt_toks.data(), (int)prompt_toks.size(), 0);
        pos = (int)prompt_toks.size();
        auto st = eng.stats();
        printf("[ds41] Prefill done: %d toks in %.1f ms -> %.1f tok/s (next_tok=%d)\n",
               st.prefill_tokens, st.prefill_ms, 1000.0 * st.prefill_tokens / st.prefill_ms, next_tok);
    } else {
        for (size_t i = 0; i < prompt_toks.size(); ++i) {
            ds41::StepResult sr;
            eng.step(&prompt_toks[i], 1, pos, &sr);
            eng.dspark_sync_main(0, 1, pos);
            next_tok = sr.argmax[0];
            pos++;
        }
    }

    if (!dump_logits_path.empty()) {
        std::vector<float> logits;
        eng.get_logits(0, logits);
        FILE* lf = fopen(dump_logits_path.c_str(), "wb");
        if (lf) { fwrite(logits.data(), sizeof(float), logits.size(), lf); fclose(lf); }
        printf("[ds41] Dumped %zu logits to %s\n", logits.size(), dump_logits_path.c_str());
    }

    // 2. Greedy decode loop (with optional DSpark speculative decoding!)
    eng.reset_stats();
    std::vector<int32_t> generated;
    generated.push_back(next_tok);

    double t_gen0 = now_ms();
    double t_steady0 = 0.0;
    int steady_toks = 0, step_idx = 0;
    int total_drafted = 0, total_accepted_draft = 0;

    if (!eng.has_dspark()) {
        for (int g = 0; g < gen_tokens; ++g) {
            if (g == 1) t_steady0 = now_ms();
            ds41::StepResult sr;
            eng.step(&next_tok, 1, pos, &sr);
            if (g == 0 && !dump_step_logits_path.empty()) {
                std::vector<float> lg; eng.get_logits(0, lg);
                FILE* lf = fopen(dump_step_logits_path.c_str(), "wb");
                if (lf) { fwrite(lg.data(), sizeof(float), lg.size(), lf); fclose(lf); }
            }
            pos++;
            next_tok = sr.argmax[0];
            generated.push_back(next_tok);
            if (g >= 1) steady_toks++;
        }
    } else {
        // DSpark speculative loop: draft 5 -> verify 6 -> accept 1..6 -> sync -> repeat!
        // Supports BOTH greedy (temp <= 0) and exact Leviathan stochastic speculative sampling (temp > 0)!
        const bool stochastic = (temperature > 1e-5f);
        uint64_t rng_state = (uint64_t)seed + 0x9e3779b97f4a7c15ULL;
        std::vector<ds41::DistEntry> draft_dists[5], target_dist, res_dist;
        std::vector<float> scratch_q((size_t)std::max(1, eng.vocab_size()), 0.0f);
        const int V = (int)scratch_q.size();

        int emitted = 0;
        while (emitted < gen_tokens) {
            if (step_idx == 1) t_steady0 = now_ms();
            ds41::StepResult dr;
            if (!stochastic) {
                eng.dspark_draft(next_tok, 0, pos - 1, &dr);
            } else {
                eng.dspark_draft_stochastic(next_tok, pos - 1, temperature, top_p, top_k, &rng_state, &dr, draft_dists);
            }
            int nd = dr.n_draft;
            int32_t batch[6];
            batch[0] = next_tok;
            for (int i = 0; i < nd; ++i) batch[1 + i] = dr.draft_toks[i];
            int nt = 1 + nd;

            ds41::StepResult vr;
            eng.step(batch, nt, pos, &vr);
            if (step_idx == 0 && !dump_step_logits_path.empty()) {
                std::vector<float> lg; eng.get_logits(0, lg);
                FILE* lf = fopen(dump_step_logits_path.c_str(), "wb");
                if (lf) { fwrite(lg.data(), sizeof(float), lg.size(), lf); fclose(lf); }
            }

            int acc_draft = 0;
            int bonus = -1;
            if (!stochastic) {
                for (int i = 0; i < nd; ++i) {
                    if (vr.argmax[i] == dr.draft_toks[i]) acc_draft++;
                    else break;
                }
                bonus = vr.argmax[acc_draft];
            } else {
                int lv = 0;
                const float* all_logits = eng.fetch_logits_pinned_batch(nt, &lv);
                for (int i = 0; i < nd; ++i) {
                    const int d_tok = dr.draft_toks[i];
                    float q_d = 0.0f;
                    for (const auto& e : draft_dists[i]) { if (e.id == d_tok) { q_d = e.p; break; } }
                    const float* lp = (all_logits && lv > 0) ? (all_logits + (size_t)i * lv) : eng.fetch_logits_pinned(i, &lv);
                    ds41::build_dist_from_logits(lp, lv, temperature, top_p, top_k, target_dist);
                    float p_d = 0.0f;
                    for (const auto& e : target_dist) { if (e.id == d_tok) { p_d = e.p; break; } }
                    if (q_d > 0.0f && ds41::rng_u01(rng_state) * (double)q_d < (double)p_d) {
                        acc_draft++;
                    } else {
                        for (const auto& e : draft_dists[i]) if (e.id >= 0 && e.id < V) scratch_q[e.id] = e.p;
                        res_dist.clear();
                        for (const auto& e : target_dist) {
                            if (e.id >= 0 && e.id < V) {
                                float diff = e.p - scratch_q[e.id];
                                if (diff > 0.0f) res_dist.push_back({e.id, diff});
                            }
                        }
                        for (const auto& e : draft_dists[i]) if (e.id >= 0 && e.id < V) scratch_q[e.id] = 0.0f;
                        bonus = res_dist.empty()
                            ? ds41::sample_dist_entries(target_dist, rng_state, vr.argmax[i])
                            : ds41::sample_dist_entries(res_dist,    rng_state, vr.argmax[i]);
                        break;
                    }
                }
                if (bonus < 0) {
                    const float* lp = (all_logits && lv > 0) ? (all_logits + (size_t)acc_draft * lv) : eng.fetch_logits_pinned(acc_draft, &lv);
                    ds41::build_dist_from_logits(lp, lv, temperature, top_p, top_k, target_dist);
                    bonus = ds41::sample_dist_entries(target_dist, rng_state, vr.argmax[acc_draft]);
                }
            }
            int n_acc = 1 + acc_draft;
            total_drafted += nd;
            total_accepted_draft += acc_draft;

            // Sync DSpark KV + roll back main ratio-2 compressor state if rejected
            eng.dspark_sync_main(0, n_acc, pos);
            pos += n_acc;

            for (int i = 0; i < acc_draft; ++i) generated.push_back(dr.draft_toks[i]);
            next_tok = bonus;
            generated.push_back(next_tok);
            emitted += n_acc;
            if (step_idx >= 1) steady_toks += n_acc;
            step_idx++;
        }
    }
    double gen_ms = now_ms() - t_gen0;
    double steady_ms = (t_steady0 > 0.0) ? (now_ms() - t_steady0) : 0.0;
    int n_emitted = (int)generated.size() - 1;
    printf("\n[ds41] Generated %d tokens in %.1f ms -> %.2f tok/s",
           n_emitted, gen_ms, gen_ms > 0 ? 1000.0 * n_emitted / gen_ms : 0.0);
    if (steady_toks > 0 && steady_ms > 0.0) {
        printf(" (steady-state: %d toks in %.1f ms -> %.2f tok/s)",
               steady_toks, steady_ms, 1000.0 * steady_toks / steady_ms);
    }
    if (total_drafted > 0) {
        printf(" (DSpark accept: %d/%d = %.1f%%, avg %.2f tok/step)",
               total_accepted_draft, total_drafted, 100.0 * total_accepted_draft / total_drafted,
               (double)n_emitted / (double)std::max<uint64_t>(1, eng.stats().steps));
    }
    printf("\nTokens:");
    for (int32_t t : generated) printf(" %d", t);
    printf("\n");

    eng.print_stats();

    if (!dump_routes_path.empty()) {
        const auto& rl = eng.route_log();
        FILE* rf = fopen(dump_routes_path.c_str(), "wb");
        if (rf) { fwrite(rl.data(), sizeof(int32_t), rl.size(), rf); fclose(rf); }
        printf("[ds41] Dumped %zu route IDs to %s\n", rl.size(), dump_routes_path.c_str());
    }

    return 0;
}
