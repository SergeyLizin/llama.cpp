// CacheBlend-style test: per-document KV cache, RoPE shift, splice, selective recompute.
// usage: llama-cacheblend model.gguf pieces.txt out.jsonl [gen_variants,comma,separated] [max_gen]
// pieces.txt: prefix, documents and suffix separated by 0x1e. Needs env LLAMA_ALLOW_POS_GAPS=1.
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct Cap {
    bool on = false;
    std::set<std::string> names;
    std::map<std::string, std::vector<float>> data;
    std::map<std::string, int64_t> width;
};

static bool cap_cb(struct ggml_tensor * t, bool ask, void * ud) {
    Cap * c = (Cap *) ud;
    if (!c->on) return false;
    bool want = c->names.count(t->name) > 0;
    if (ask) return want;
    if (!want) return true;
    GGML_ASSERT(t->type == GGML_TYPE_F32 && ggml_is_contiguous(t));
    int64_t n = ggml_nelements(t);
    int64_t w = t->ne[0] * t->ne[1];
    auto & v = c->data[t->name];
    size_t old = v.size();
    v.resize(old + n);
    ggml_backend_tensor_get(t, v.data() + old, 0, n * sizeof(float));
    c->width[t->name] = w;
    return true;
}

static std::vector<llama_token> tok(const llama_vocab * vocab, const std::string & s) {
    int n = -llama_tokenize(vocab, s.c_str(), s.size(), nullptr, 0, false, true);
    std::vector<llama_token> r(n);
    int m = llama_tokenize(vocab, s.c_str(), s.size(), r.data(), n, false, true);
    GGML_ASSERT(m == n);
    return r;
}

static std::string jesc(const std::string & s) {
    std::string o;
    for (unsigned char c : s) {
        if (c == '"') o += "\\\"";
        else if (c == '\\') o += "\\\\";
        else if (c == '\n') o += "\\n";
        else if (c == '\r') o += "\\r";
        else if (c == '\t') o += "\\t";
        else if (c < 0x20) { char b[8]; snprintf(b, 8, "\\u%04x", c); o += b; }
        else o += c;
    }
    return o;
}

struct Runner {
    llama_context * ctx;
    const llama_vocab * vocab;
    llama_memory_t mem;
    int n_vocab;
    int n_batch = 512;
    llama_batch batch;

    // decode tokens at given positions into seq; returns rows of logits requested (indices into toks)
    // want: -1 none, -2 last, -3 all
    void decode(const std::vector<llama_token> & toks, const std::vector<llama_pos> & pos, llama_seq_id seq, int want,
                std::vector<std::vector<float>> * out = nullptr) {
        size_t n = toks.size();
        for (size_t i0 = 0; i0 < n; i0 += n_batch) {
            size_t m = std::min((size_t) n_batch, n - i0);
            batch.n_tokens = m;
            for (size_t j = 0; j < m; j++) {
                batch.token[j] = toks[i0 + j];
                batch.pos[j] = pos[i0 + j];
                batch.n_seq_id[j] = 1;
                batch.seq_id[j][0] = seq;
                bool lg = (want == -3) || (want == -2 && i0 + j == n - 1);
                batch.logits[j] = lg;
            }
            int rc = llama_decode(ctx, batch);
            if (rc != 0) { fprintf(stderr, "decode failed rc=%d\n", rc); exit(1); }
            if (out) {
                for (size_t j = 0; j < m; j++) if (batch.logits[j]) {
                    float * l = llama_get_logits_ith(ctx, j);
                    out->emplace_back(l, l + n_vocab);
                }
            }
        }
    }
    void decode_range(const std::vector<llama_token> & toks, llama_pos p0, llama_seq_id seq, int want,
                      std::vector<std::vector<float>> * out = nullptr) {
        std::vector<llama_pos> pos(toks.size());
        std::iota(pos.begin(), pos.end(), p0);
        decode(toks, pos, seq, want, out);
    }
};

static void logsoftmax(std::vector<float> & v) {
    float mx = *std::max_element(v.begin(), v.end());
    double s = 0; for (float x : v) s += std::exp((double) x - mx);
    float lz = mx + (float) std::log(s);
    for (float & x : v) x -= lz;
}

int main(int argc, char ** argv) {
    if (argc < 4) { fprintf(stderr, "usage\n"); return 1; }
    std::string model_path = argv[1], qpath = argv[2], out_path = argv[3];
    std::set<std::string> gen_set;
    if (argc > 4) { std::stringstream ss(argv[4]); std::string x; while (std::getline(ss, x, ',')) gen_set.insert(x); }
    int max_gen = argc > 5 ? atoi(argv[5]) : 768;
    int n_threads = getenv("CB_THREADS") ? atoi(getenv("CB_THREADS")) : 4;

    std::ifstream f(qpath); std::stringstream buf; buf << f.rdbuf(); std::string all = buf.str();
    std::vector<std::string> parts; { size_t a = 0, b; while ((b = all.find('\x1e', a)) != std::string::npos) { parts.push_back(all.substr(a, b - a)); a = b + 1; } parts.push_back(all.substr(a)); }
    std::string qid = qpath.substr(qpath.find_last_of('/') + 1); qid = qid.substr(0, qid.find('.'));

    llama_backend_init();
    auto mp = llama_model_default_params(); mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    Cap cap;
    int L1 = 1, L6 = 6;
    for (int L : {L1, L6}) { cap.names.insert("Kcur_normed-" + std::to_string(L)); cap.names.insert("Vcur_normed-" + std::to_string(L)); }
    auto cp = llama_context_default_params();
    cp.n_ctx = 16384; cp.n_batch = 512; cp.n_ubatch = 512; cp.n_seq_max = 32; cp.kv_unified = true; cp.swa_full = true;
    cp.n_threads = n_threads; cp.n_threads_batch = n_threads;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.cb_eval = cap_cb; cp.cb_eval_user_data = &cap;
    llama_context * ctx = llama_init_from_model(model, cp);
    Runner R; R.ctx = ctx; R.vocab = llama_model_get_vocab(model); R.mem = llama_get_memory(ctx);
    R.n_vocab = llama_vocab_n_tokens(R.vocab);
    R.batch = llama_batch_init(512, 0, 1);
    if (!llama_memory_can_shift(R.mem)) { fprintf(stderr, "memory cannot shift\n"); return 1; }

    // tokenize pieces
    std::vector<std::vector<llama_token>> P;
    for (auto & s : parts) P.push_back(tok(R.vocab, s));
    auto & pre = P.front(); auto & suf = P.back();
    int nd = (int) P.size() - 2;
    std::vector<int> off(nd), len(nd);
    std::vector<llama_token> full(pre);
    for (int i = 0; i < nd; i++) { off[i] = full.size(); len[i] = P[i + 1].size(); full.insert(full.end(), P[i + 1].begin(), P[i + 1].end()); }
    int suf_off = full.size(); full.insert(full.end(), suf.begin(), suf.end());
    int N = full.size(), lenP = pre.size();
    fprintf(stderr, "%s: N=%d prefix=%d docs=%d suffix=%d\n", qid.c_str(), N, lenP, nd, (int) suf.size());

    auto gen = [&](std::vector<float> first, std::vector<llama_token> & outt, double & tg) -> std::string {
        // greedy with repeat penalty 1.1 over last 64 tokens (as the server runs)
        std::vector<llama_token> hist;
        std::string text; double t0 = now();
        std::vector<float> lg = first;
        llama_pos p = N;
        for (int k = 0; k < max_gen; k++) {
            int s = std::max(0, (int) hist.size() - 64);
            std::set<llama_token> seen(hist.begin() + s, hist.end());
            for (llama_token t : seen) lg[t] = lg[t] > 0 ? lg[t] / 1.1f : lg[t] * 1.1f;
            llama_token t = std::max_element(lg.begin(), lg.end()) - lg.begin();
            if (llama_vocab_is_eog(R.vocab, t)) break;
            outt.push_back(t); hist.push_back(t);
            char pc[256]; int n = llama_token_to_piece(R.vocab, t, pc, sizeof pc, 0, false); if (n > 0) text.append(pc, n);
            std::vector<std::vector<float>> o;
            R.decode_range({t}, p++, 0, -2, &o);
            lg = o[0];
        }
        tg = now() - t0;
        return text;
    };

    FILE * fo = fopen(out_path.c_str(), "a");

    // ---------- FULL ----------
    llama_memory_clear(R.mem, true);
    cap.data.clear(); cap.on = true;
    double t0 = now();
    std::vector<std::vector<float>> o;
    R.decode_range(full, 0, 0, -2, &o);
    double t_full = now() - t0;
    cap.on = false;
    auto KF = cap.data;
    std::vector<llama_token> ref; double tg;
    std::string text_full = gen(o[0], ref, tg);
    int m = ref.size();
    fprintf(stderr, "%s full: prefill %.1fs gen %d tok %.1fs\n", qid.c_str(), t_full, m, tg);
    // teacher-forced reference dists
    std::vector<std::vector<float>> refd;
    refd.push_back(o[0]);
    if (m > 1) {
        llama_memory_seq_rm(R.mem, 0, N, -1);
        std::vector<llama_token> tf(ref.begin(), ref.end() - 1);
        R.decode_range(tf, N, 0, -3, &refd);
    }
    std::vector<int> refarg(refd.size());
    for (size_t j = 0; j < refd.size(); j++) { refarg[j] = std::max_element(refd[j].begin(), refd[j].end()) - refd[j].begin(); logsoftmax(refd[j]); }
    fprintf(fo, "{\"qid\":\"%s\",\"variant\":\"full\",\"N\":%d,\"prefix\":%d,\"docs\":%d,\"suffix\":%d,\"t_prefill\":%.3f,\"gen_n\":%d,\"t_gen\":%.3f,\"text\":\"%s\"}\n",
            qid.c_str(), N, lenP, nd, (int) suf.size(), t_full, m, tg, jesc(text_full).c_str());
    fflush(fo);

    // ---------- BLEND build ----------
    llama_memory_clear(R.mem, true);
    t0 = now();
    R.decode_range(pre, 0, 0, -1);
    double t_pre = now() - t0;
    std::map<std::string, std::vector<float>> KB;
    for (auto & kv : KF) KB[kv.first] = std::vector<float>(kv.second.size(), 0.f);
    std::vector<double> t_doc(nd);
    for (int i = 0; i < nd; i++) {
        int s = 1 + (i % 30);
        llama_memory_seq_cp(R.mem, 0, s, 0, lenP);
        cap.data.clear(); cap.on = true;
        t0 = now();
        static const bool noshift = getenv("CB_NOSHIFT") != nullptr;
        const int p_at = noshift ? off[i] : lenP;
        R.decode_range(P[i + 1], p_at, s, -1);
        t_doc[i] = now() - t0;
        cap.on = false;
        for (auto & kv : cap.data) {
            int64_t w = cap.width[kv.first];
            GGML_ASSERT((int64_t) kv.second.size() == w * len[i]);
            std::copy(kv.second.begin(), kv.second.end(), KB[kv.first].begin() + (int64_t) off[i] * w);
        }
        if (off[i] != p_at) llama_memory_seq_add(R.mem, s, lenP, -1, off[i] - p_at);
        llama_memory_seq_cp(R.mem, s, 0, off[i], off[i] + len[i]);
        llama_memory_seq_rm(R.mem, s, -1, -1);
    }
    // apply pending shift with a dummy decode, then drop it
    t0 = now();
    R.decode_range({suf[0]}, suf_off, 0, -1);
    double t_shift = now() - t0;
    llama_memory_seq_rm(R.mem, 0, suf_off, -1);
    size_t ssz = llama_state_seq_get_size(ctx, 0);
    std::vector<uint8_t> state(ssz);
    llama_state_seq_get_data(ctx, state.data(), ssz, 0);
    fprintf(stderr, "%s blend: prefix %.1fs docs %.1fs shift %.2fs state %zu MB\n", qid.c_str(), t_pre, std::accumulate(t_doc.begin(), t_doc.end(), 0.0), t_shift, ssz >> 20);

    // deviations per doc token
    auto dev = [&](int L) {
        std::vector<double> d(N, -1);
        auto & kf = KF["Kcur_normed-" + std::to_string(L)]; auto & kb = KB["Kcur_normed-" + std::to_string(L)];
        auto & vf = KF["Vcur_normed-" + std::to_string(L)]; auto & vb = KB["Vcur_normed-" + std::to_string(L)];
        int64_t w = cap.width["Kcur_normed-" + std::to_string(L)], wv = cap.width["Vcur_normed-" + std::to_string(L)];
        for (int i = 0; i < nd; i++) for (int p = off[i]; p < off[i] + len[i]; p++) {
            double a = 0, b = 0, c = 0, e = 0;
            for (int64_t j = 0; j < w; j++) { double x = kb[p * w + j] - kf[p * w + j]; a += x * x; b += (double) kf[p * w + j] * kf[p * w + j]; }
            for (int64_t j = 0; j < wv; j++) { double x = vb[p * wv + j] - vf[p * wv + j]; c += x * x; e += (double) vf[p * wv + j] * vf[p * wv + j]; }
            d[p] = a / (b + 1e-12) + c / (e + 1e-12);
        }
        return d;
    };
    auto d1 = dev(L1), d6 = dev(L6);
    int ndoc = 0; for (int i = 0; i < nd; i++) ndoc += len[i];
    auto topk = [&](const std::vector<double> & d, double frac) {
        std::vector<int> idx; for (int p = 0; p < N; p++) if (d[p] >= 0) idx.push_back(p);
        int k = (int) std::lround(frac * ndoc);
        std::partial_sort(idx.begin(), idx.begin() + std::min<int>(k, idx.size()), idx.end(), [&](int a, int b) { return d[a] > d[b]; });
        idx.resize(std::min<int>(k, idx.size())); std::sort(idx.begin(), idx.end()); return idx;
    };
    auto head = [&](double frac) {
        std::vector<int> idx; for (int i = 0; i < nd; i++) { int k = (int) std::lround(frac * len[i]); for (int p = off[i]; p < off[i] + k; p++) idx.push_back(p); } return idx;
    };
    auto rnd = [&](double frac) {
        std::vector<int> idx; for (int i = 0; i < nd; i++) for (int p = off[i]; p < off[i] + len[i]; p++) idx.push_back(p);
        std::mt19937 g(1234); std::shuffle(idx.begin(), idx.end(), g); idx.resize((int) std::lround(frac * ndoc)); std::sort(idx.begin(), idx.end()); return idx;
    };
    double dm1 = 0, dm6 = 0; for (int p = 0; p < N; p++) if (d1[p] >= 0) { dm1 += d1[p]; dm6 += d6[p]; }
    std::vector<std::pair<std::string, std::vector<int>>> variants = {
        {"none", {}}, {"cb15", topk(d1, .15)}, {"cb5", topk(d1, .05)}, {"cb30", topk(d1, .30)},
        {"cb15L6", topk(d6, .15)}, {"head15", head(.15)}, {"rand15", rnd(.15)},
    };
    if (getenv("CB_ONLY")) { std::string only = getenv("CB_ONLY"); variants.erase(std::remove_if(variants.begin(), variants.end(), [&](auto & v) { return only.find("," + v.first + ",") == std::string::npos; }), variants.end()); }
    bool first = true;
    for (auto & v : variants) {
        if (nd <= 1 && v.first != "none") continue; // one document: blend == full by construction
        if (!first) {
            llama_memory_seq_rm(R.mem, 0, -1, -1);
            size_t r = llama_state_seq_set_data(ctx, state.data(), ssz, 0);
            if (r == 0) { fprintf(stderr, "state restore failed\n"); return 1; }
        }
        first = false;
        auto & sel = v.second;
        double t_rec = 0;
        if (!sel.empty()) {
            for (int p : sel) llama_memory_seq_rm(R.mem, 0, p, p + 1);
            std::vector<llama_token> tt; std::vector<llama_pos> pp;
            for (int p : sel) { tt.push_back(full[p]); pp.push_back(p); }
            t0 = now();
            R.decode(tt, pp, 0, -1);
            t_rec = now() - t0;
        }
        std::vector<std::vector<float>> o2;
        t0 = now();
        R.decode_range(suf, suf_off, 0, -2, &o2);
        double t_suf = now() - t0;
        std::string text; double tgv = 0; int gn = 0; int firstdiff = -1;
        if (gen_set.count(v.first)) {
            std::vector<llama_token> gt;
            text = gen(o2[0], gt, tgv);
            gn = gt.size();
            for (int j = 0; j < std::max<int>(gn, m); j++) { if (j >= gn || j >= m || gt[j] != ref[j]) { firstdiff = j; break; } }
            llama_memory_seq_rm(R.mem, 0, N, -1);
        }
        // teacher-forced metrics vs full
        std::vector<std::vector<float>> vd; vd.push_back(o2[0]);
        if (m > 1) { std::vector<llama_token> tf(ref.begin(), ref.end() - 1); R.decode_range(tf, N, 0, -3, &vd); }
        double kl = 0; int agree = 0; double nll = 0;
        for (size_t j = 0; j < vd.size(); j++) {
            int am = std::max_element(vd[j].begin(), vd[j].end()) - vd[j].begin();
            agree += am == refarg[j];
            logsoftmax(vd[j]);
            double s = 0; for (int t = 0; t < R.n_vocab; t++) { double pf = std::exp((double) refd[j][t]); if (pf > 1e-12) s += pf * (refd[j][t] - vd[j][t]); }
            kl += s; nll += -vd[j][ref[j]];
        }
        int nn = vd.size();
        llama_memory_seq_rm(R.mem, 0, suf_off, -1);
        fprintf(stderr, "%s %s: sel %zu rec %.2fs suf %.2fs kl %.4f agree %.3f firstdiff %d\n", qid.c_str(), v.first.c_str(), sel.size(), t_rec, t_suf, kl / nn, (double) agree / nn, firstdiff);
        fprintf(fo, "{\"qid\":\"%s\",\"variant\":\"%s\",\"N\":%d,\"docs\":%d,\"doc_tokens\":%d,\"sel\":%zu,\"t_prefix\":%.3f,\"t_docs\":%.3f,\"t_shift\":%.3f,\"t_rec\":%.3f,\"t_suf\":%.3f,"
                    "\"kl\":%.6f,\"agree\":%.5f,\"nll_ref\":%.5f,\"tf_n\":%d,\"dev1_mean\":%.5f,\"dev6_mean\":%.5f,\"gen_n\":%d,\"t_gen\":%.3f,\"firstdiff\":%d,\"text\":\"%s\"}\n",
                qid.c_str(), v.first.c_str(), N, nd, ndoc, sel.size(), t_pre, std::accumulate(t_doc.begin(), t_doc.end(), 0.0), t_shift, t_rec, t_suf,
                kl / nn, (double) agree / nn, nll / nn, nn, ndoc ? dm1 / ndoc : 0, ndoc ? dm6 / ndoc : 0, gn, tgv, firstdiff, jesc(text).c_str());
        fflush(fo);
    }
    fclose(fo);
    llama_batch_free(R.batch);
    llama_free(ctx); llama_model_free(model);
    return 0;
}
