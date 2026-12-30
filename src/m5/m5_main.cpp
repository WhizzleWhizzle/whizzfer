// Mistral 5 Nano engine: command-line test driver.
//   m5 --model DIR --tokens 1,2,3 [--gen N] [--no-quant] [--dev0 N] [--dev1 N] [--threads N] [--no-experts]
//      [--dump DIR] [--ctx N] [--bench f1,f2,...]
// Long prompts (>= --pf-min) run through the batched 3-way hybrid prefill path; --gen continues greedily with
// confidence-gated multi-draft MTP (1..3 drafts) and reports decode speed. --dump writes per position: logits
// (262144 f32), block-input streams (41x3x3072 f32), routes (28x10).
#include "m5_engine.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>

static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    m5::Options o;
    std::vector<int> toks;
    int gen = 0;
    std::string dump, cksum, routes_fn;
    std::vector<std::string> bench;
    int quiet = 0, nodraft = 0, pairs = 1;  // prompt two tokens per step (--single: one)
    int max_drafts = 3;                     // confidence-gated multi-draft MTP (1..3 drafts -> NT=2..4)
    float draft_thresh = 0.88f, draft_joint = 0.76f, draft1_thresh = 0.30f;
    int pfbench = 0;
    int pf_min = 32, batch_first = -1, step_prompt = 0;  // batched prompt: from pf_min tokens; --batch-first N: first N only
    std::vector<int> sweep;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", a.c_str()); exit(2); } return argv[++i]; };
        if (a == "--model") o.model_dir = next();
        else if (a == "--tokens") { std::string s = next(); for (char* p = &s[0]; *p;) { toks.push_back(strtol(p, &p, 10)); if (*p == ',') p++; } }
        else if (a == "--tokens-file") {
            FILE* f = fopen(next().c_str(), "rb");
            int v;
            while (f && fscanf(f, " %d ,", &v) == 1) toks.push_back(v);
            if (f) fclose(f);
        }
        else if (a == "--gen") gen = atoi(next().c_str());
        else if (a == "--no-quant") o.quant = 0;
        else if (a == "--dense") o.dense_attn = 1;
        else if (a == "--dev0") o.dev0_layers = atoi(next().c_str());
        else if (a == "--dev1") o.dev1_layers = atoi(next().c_str());
        else if (a == "--threads") o.cpu_threads = atoi(next().c_str());
        else if (a == "--no-experts") o.no_experts = 1;
        else if (a == "--zc") o.zc_experts = atoi(next().c_str());
        else if (a == "--stamps") o.stamps = 1;
        else if (a == "--sweep-zc") { std::string s = next(); for (char* p = &s[0]; *p;) { sweep.push_back(strtol(p, &p, 10)); if (*p == ',') p++; } }
        else if (a == "--zc-blocks") o.zc_blocks = atoi(next().c_str());
        else if (a == "--ctx") o.max_ctx = atoi(next().c_str());
        else if (a == "--slots") o.max_slots = std::max(1, std::min(64, atoi(next().c_str())));
        else if (a == "--dump") { dump = next(); o.dump = 1; }
        else if (a == "--checksum") cksum = next();
        else if (a == "--routes") { routes_fn = next(); o.routes = 1; }
        else if (a == "--quiet-stats") quiet = 1;
        else if (a == "--pairs") pairs = 1;
        else if (a == "--single") pairs = 0;
        else if (a == "--no-draft") nodraft = 1;
        else if (a == "--prof") o.prof = 1;
        else if (a == "--no-mtp") o.mtp = 0;
        else if (a == "--no-c12") o.c12 = 0;
        else if (a == "--draft-vocab") o.draft_vocab = atoi(next().c_str());
        else if (a == "--draft-file") o.draft_file = next();
        else if (a == "--hot") o.hot_file = next();
        else if (a == "--no-hot") o.hot = 0;
        else if (a == "--hot-split") o.hot_split = atoi(next().c_str());
        else if (a == "--dev0-reserve") o.dev0_reserve_mb = atoi(next().c_str());
        else if (a == "--no-batch") o.prefill = 0;
        else if (a == "--pf-bench") pfbench = 1;
        else if (a == "--step-prompt") step_prompt = 1;  // keep the batched path's memory but run the prompt in steps
        else if (a == "--pf-min") pf_min = atoi(next().c_str());
        else if (a == "--batch-first") batch_first = atoi(next().c_str());
        else if (a == "--pf-max") o.pf_max = atoi(next().c_str());
        else if (a == "--pf-sb") o.pf_sb = atoi(next().c_str());
        else if (a == "--pf-sa") o.pf_sa = atoi(next().c_str());
        else if (a == "--pf-ce") o.pf_ce = atoi(next().c_str());
        else if (a == "--pf-rc") o.pf_rc = atoi(next().c_str());
        else if (a == "--pf-cap") o.pf_cap = atoi(next().c_str());
        else if (a == "--pf-cpu-mb") o.pf_cpu_mb = atoi(next().c_str());
        else if (a == "--max-drafts") max_drafts = std::max(1, std::min(3, atoi(next().c_str())));
        else if (a == "--draft-thresh") draft_thresh = (float)atof(next().c_str());
        else if (a == "--draft-joint") draft_joint = (float)atof(next().c_str());
        else if (a == "--draft1-thresh") draft1_thresh = (float)atof(next().c_str());
        else if (a == "--bench") { std::string s = next(); size_t p0 = 0; for (;;) { size_t c = s.find(',', p0); bench.push_back(s.substr(p0, c - p0)); if (c == std::string::npos) break; p0 = c + 1; } }
        else { fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
    }
    if (!bench.empty() && toks.empty()) toks.push_back(1);
    if (o.hot_file.empty()) {  // default: data\m5_hot_counts.bin beside the build folder
        std::string d = argv[0];
        const size_t k = d.find_last_of("\\/");
        d = k == std::string::npos ? "." : d.substr(0, k);
        o.hot_file = d + "/../data/m5_hot_counts.bin";
        if (o.draft_file.empty()) o.draft_file = d + "/../data/m5_draft_vocab.bin";
    }
    if (o.model_dir.empty() || toks.empty()) { fprintf(stderr, "usage: m5 --model DIR --tokens a,b,c [--gen N] ...\n"); return 2; }
    m5::Engine e;
    std::string err;
    if (!e.load(o, &err)) { fprintf(stderr, "load failed: %s\n", err.c_str()); return 1; }
    if (pfbench) { e.prefill_bench(); e.unload(); return 0; }
    std::vector<float> streams(41 * 3 * 3072);
    std::vector<int> routes(28 * 10);
    auto do_dump = [&](int pos) {
        if (dump.empty()) return;
        char fn[1024];
        snprintf(fn, sizeof fn, "%s/pos%05d.bin", dump.c_str(), pos);
        FILE* f = fopen(fn, "wb");
        if (!f) { fprintf(stderr, "cannot write %s\n", fn); exit(1); }
        fwrite(e.logits_host(0), 4, 262144, f);
        e.dump_streams(0, streams.data());
        fwrite(streams.data(), 4, streams.size(), f);
        e.dump_routes(0, routes.data());
        fwrite(routes.data(), 4, routes.size(), f);
        fclose(f);
    };
    FILE* fck = cksum.empty() ? nullptr : fopen(cksum.c_str(), "w");
    FILE* frt = routes_fn.empty() ? nullptr : fopen(routes_fn.c_str(), "wb");
    auto do_check = [&](int pos, int am, int t = 0) {
        if (fck) {  // bit-exact fingerprint of the logits (FNV-1a over the float bits)
            const uint32_t* b = (const uint32_t*)e.logits_host(t);
            unsigned long long h = 1469598103934665603ull;
            for (int i = 0; i < 262144; i++) { h ^= b[i]; h *= 1099511628211ull; }
            fprintf(fck, "%d %d %016llx\n", pos, am, h);
        }
        if (frt) {
            e.dump_routes(0, routes.data());
            short r16[280];
            for (int i = 0; i < 280; i++) r16[i] = (short)routes[i];
            fwrite(r16, 2, 280, frt);
        }
    };
    m5::StepOut so;
    const bool mtp = e.has_mtp() && !nodraft;  // --no-draft: MTP loaded (same placement) but one token per step
    // prompt: two tokens per step (bit-identical to one per step), one per step for dumps; the MTP layer is fed the
    // known next tokens. Returns the first generated token and its draft.
    auto prefill = [&](const std::vector<int>& pt, int& pos, bool single, bool check, int* draft, float* dprob, int* dslot) {
        int last = 0;
        // batched: all tokens but the last (its logits and the first draft come from a step)
        int nb = 0;
        if (e.prefill_max() > 0 && !step_prompt && pt.size() > 1) {
            if (batch_first >= 0) nb = std::min<int>(batch_first, (int)pt.size() - 1);
            else if ((int)pt.size() - 1 >= pf_min && dump.empty()) nb = (int)pt.size() - 1;
        }
        if (nb > 0) {
            e.prefill(pt.data(), nb, pos);
            pos += nb;
        }
        for (size_t i = nb; i < pt.size();) {
            const int n = !single && pt.size() - i >= 2 && (pt.size() - i) % 2 == 0 ? 2 : 1;
            int nx[2];
            for (int k = 0; k < n; k++) nx[k] = i + k + 1 < pt.size() ? pt[i + k + 1] : -1;
            e.step(&pt[i], n, pos, &so, nx, 0);
            for (int k = 0; k < n; k++) {
                if (check) { if (n == 1) do_dump(pos + k); do_check(pos + k, so.argmax[k], k); }
            }
            last = n - 1;
            i += n, pos += n;
        }
        *draft = so.draft[last];
        *dprob = so.draft_prob[last];
        *dslot = last;
        return so.argmax[last];
    };
    // greedy decode; with confidence-gated multi-draft MTP each step verifies 1..4 tokens (bit-identical to one per step)
    struct GenStats { int steps = 0, acc = 0, prop = 0, chains = 0, acc_k[3] = {}, nt_cnt[5] = {}; };
    auto decode = [&](int pos, int x, int d1, float p1, int win, int gen, std::vector<int>& out, bool check, GenStats* gs) {
        out.push_back(x);
        if (x == 2) return;
        int rb_slot = 0;  // 0 = none, 1..3 = rollback GDP to after token (rb_slot - 1)
        while ((int)out.size() < gen) {
            if (!mtp || pos + 2 > o.max_ctx) {
                e.step(&x, 1, pos, &so, nullptr, rb_slot ? m5::STEP_RB(rb_slot) : 0);
                if (check) { do_dump(pos); do_check(pos, so.argmax[0]); }
                gs->steps++; gs->nt_cnt[1]++;
                x = so.argmax[0]; pos++; rb_slot = 0;
                if (x == 2) break;
                out.push_back(x);
                continue;
            }
            int tk[4];
            tk[0] = x;
            int n = 1;
            if (max_drafts >= 1 && d1 >= 0 && (int)out.size() + 1 < gen && p1 >= draft1_thresh) {
                tk[n++] = d1;
                int cur_d = d1, cur_src = win, cur_pos = pos;
                float p_joint = p1;
                while (n - 1 < max_drafts && pos + n + 1 <= o.max_ctx && (int)out.size() + n < gen && cur_d != 2 && p_joint >= draft_thresh) {
                    int nd = -1; float np = 0.f;
                    e.mtp_next(cur_d, cur_pos, cur_src, &nd, &np);
                    gs->chains++;
                    if (nd < 0) break;
                    p_joint *= np;
                    if (p_joint < draft_joint) break;
                    tk[n++] = nd;
                    cur_d = nd; cur_src = 0; cur_pos++;
                }
            }
            e.step(tk, n, pos, &so, nullptr, (n > 1 ? m5::STEP_SHADOW : 0) | (rb_slot ? m5::STEP_RB(rb_slot) : 0));
            gs->steps++;
            gs->nt_cnt[n]++;
            gs->prop += n - 1;
            if (check) do_check(pos, so.argmax[0], 0);
            int acc = 0;
            bool hit_eos = false;
            while (acc < n - 1 && so.argmax[acc] == tk[acc + 1]) {
                gs->acc++;
                gs->acc_k[acc]++;
                const int tok_ok = tk[acc + 1];
                acc++;
                if (tok_ok == 2) { hit_eos = true; break; }
                out.push_back(tok_ok);
                if (check && (int)out.size() < gen) do_check(pos + acc, so.argmax[acc], acc);
                if ((int)out.size() >= gen) break;
            }
            if (hit_eos || (int)out.size() >= gen) break;
            win = acc;
            x = so.argmax[win];
            d1 = so.draft[win];
            p1 = so.draft_prob[win];
            pos += acc + 1;
            rb_slot = (acc < n - 1) ? (acc + 1) : 0;
            if (x == 2) break;
            out.push_back(x);
        }
        if ((int)out.size() > gen) out.resize(gen);
    };
    double t0 = now_s();
    int pos = 0, draft = -1, dslot = 0;
    float dprob = 0.f;
    int cur = prefill(toks, pos, !pairs || !dump.empty(), true, &draft, &dprob, &dslot);
    const double tp = now_s() - t0;
    printf("prompt %zu tokens in %.2f s (%.1f tok/s); next %d\n", toks.size(), tp, toks.size() / tp, cur);
    std::vector<int> out;
    e.print_stats((int)toks.size());
    t0 = now_s();
    if (gen) {
        GenStats gs;
        decode(pos, cur, draft, dprob, dslot, gen, out, true, &gs);
        const double td = now_s() - t0;
        printf("generated %zu tokens in %.2f s: %.2f tok/s (%d steps, %d/%d drafts accepted [d1:%d d2:%d d3:%d], chains:%d, nt:%d/%d/%d/%d)\nids:",
               out.size(), td, out.size() / td, gs.steps, gs.acc, gs.prop, gs.acc_k[0], gs.acc_k[1], gs.acc_k[2], gs.chains,
               gs.nt_cnt[1], gs.nt_cnt[2], gs.nt_cnt[3], gs.nt_cnt[4]);
        e.print_stats(gs.steps);
        for (int v : out) printf(" %d", v);
        printf("\n");
        pos += (int)out.size();
        cur = out.back();
    }
    for (int z : sweep) {
        e.set_zc(z % 100, z / 100 ? z / 100 : o.zc_blocks);
        int c = cur;
        t0 = now_s();
        for (int g = 0; g < gen; g++, pos++) { e.step(&c, 1, pos, &so); c = so.argmax[0]; }
        const double td = now_s() - t0;
        printf("zc %d blocks %d: %.2f tok/s\n", z % 100, z / 100 ? z / 100 : o.zc_blocks, gen / td);
        e.print_stats(gen);
    }
    for (const auto& bf : bench) {  // chat benchmark: prompt, then --gen greedy tokens, from position 0
        std::vector<int> bt;
        { FILE* f = fopen(bf.c_str(), "r"); if (!f) { fprintf(stderr, "cannot read %s\n", bf.c_str()); return 1; }
          int v; while (fscanf(f, "%d", &v) == 1) { bt.push_back(v); fgetc(f); } fclose(f); }
        e.reset();
        int bp = 0, bd = -1, bsl = 0;
        float bpr = 0.f;
        double b0 = now_s();
        const int c = prefill(bt, bp, !pairs, false, &bd, &bpr, &bsl);
        const double bpt = now_s() - b0;
        std::vector<int> outb;
        e.print_stats(1 << 30);  // reset counters
        GenStats gs;
        b0 = now_s();
        decode(bp, c, bd, bpr, bsl, gen, outb, true, &gs);
        const double bdt = now_s() - b0;
        printf("bench %s: prompt %zu tokens %.1f tok/s; generated %zu tokens in %.2f s: %.2f tok/s (%d steps, %d/%d drafts accepted [d1:%d d2:%d d3:%d], chains:%d, nt:%d/%d/%d/%d)\nids:",
               bf.c_str(), bt.size(), bt.size() / bpt, outb.size(), bdt, outb.size() / bdt, gs.steps, gs.acc, gs.prop,
               gs.acc_k[0], gs.acc_k[1], gs.acc_k[2], gs.chains, gs.nt_cnt[1], gs.nt_cnt[2], gs.nt_cnt[3], gs.nt_cnt[4]);
        for (int v : outb) printf(" %d", v);
        printf("\n");
        e.print_stats((int)outb.size());
    }
    if (fck) fclose(fck);
    if (frt) fclose(frt);
    e.unload();
    return 0;
}
