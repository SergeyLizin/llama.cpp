// CacheBlend-style test: per-document KV cache, RoPE shift, splice, selective recompute.
// usage: llama-cacheblend model.gguf pieces.txt out.jsonl [gen_variants,comma,separated] [max_gen]
// pieces.txt: prefix, documents and suffix separated by 0x1e. Needs env LLAMA_ALLOW_POS_GAPS=1.
// Token selection for cb* variants is an oracle: it uses K/V of the full-prompt run, its cost is not in the timings.
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <algorithm>
#include <atomic>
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

[[noreturn]] static void die(const char * msg) {
    fprintf(stderr, "error: %s\n", msg);
    exit(1);
}

static std::atomic<int> g_n_purge{0};

static void log_cb(ggml_log_level level, const char * text, void *) {
    if (strstr(text, "purging positions")) {
        g_n_purge++;
    }
    if (level != GGML_LOG_LEVEL_DEBUG) {
        fputs(text, stderr);
    }
}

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
    auto & v = c->data[t->name];
    size_t old = v.size();
    v.resize(old + n);
    ggml_backend_tensor_get(t, v.data() + old, 0, n * sizeof(float));
    c->width[t->name] = t->ne[0] * t->ne[1];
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
    int n_batch;
    llama_batch_ext * batch;

    // want: -1 none, -2 last, -3 all
    void decode(const std::vector<llama_token> & toks, const std::vector<llama_pos> & pos, llama_seq_id seq, int want,
                std::vector<std::vector<float>> * out = nullptr) {
        size_t n = toks.size();
        for (size_t i0 = 0; i0 < n; i0 += n_batch) {
            size_t m = std::min((size_t) n_batch, n - i0);
            llama_batch_ext_clear(batch);
            std::vector<int32_t> out_idx;
            for (size_t j = 0; j < m; j++) {
                const int32_t idx = llama_batch_ext_add_token(batch, seq, toks[i0 + j]);
                GGML_ASSERT(idx >= 0);
                llama_batch_ext_set_pos(batch, idx, &pos[i0 + j]);
                if (want == -3 || (want == -2 && i0 + j == n - 1)) {
                    llama_batch_ext_set_output_logits(batch, idx, true);
                    out_idx.push_back(idx);
                }
            }
            int rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
            if (rc != 0) { fprintf(stderr, "decode failed rc=%d\n", rc); exit(1); }
            if (out) {
                for (int32_t idx : out_idx) {
                    float * l = llama_get_logits_ith(ctx, idx);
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
    if (argc < 4) {
        fprintf(stderr, "usage: %s model.gguf pieces.txt out.jsonl [gen_variants] [max_gen]\n", argv[0]);
        return 1;
    }
    std::string model_path = argv[1], qpath = argv[2], out_path = argv[3];
    std::set<std::string> gen_set;
    if (argc > 4) { std::stringstream ss(argv[4]); std::string x; while (std::getline(ss, x, ',')) gen_set.insert(x); }
    int max_gen = argc > 5 ? atoi(argv[5]) : 768;
    int n_threads = getenv("CB_THREADS") ? atoi(getenv("CB_THREADS")) : 4;
    const char * gaps = getenv("LLAMA_ALLOW_POS_GAPS");
    if (!gaps || strcmp(gaps, "1") != 0) die("set LLAMA_ALLOW_POS_GAPS=1");

    std::ifstream f(qpath);
    if (!f) die("cannot open pieces file");
    std::stringstream buf; buf << f.rdbuf(); std::string all = buf.str();
    std::vector<std::string> parts; { size_t a = 0, b; while ((b = all.find('\x1e', a)) != std::string::npos) { parts.push_back(all.substr(a, b - a)); a = b + 1; } parts.push_back(all.substr(a)); }
    if (parts.size() < 3) die("pieces file needs prefix, at least one document and suffix");
    std::string qid = qpath.substr(qpath.find_last_of('/') + 1); qid = qid.substr(0, qid.find('.'));

    llama_log_set(log_cb, nullptr);
    llama_backend_init();
    auto mp = llama_model_default_params(); mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) die("cannot load model");
    Cap cap;
    const int L1 = 1, L6 = 6;
    for (int L : {L1, L6}) { cap.names.insert("Kcur_normed-" + std::to_string(L)); cap.names.insert("Vcur_normed-" + std::to_string(L)); }
    auto cp = llama_context_default_params();
    cp.n_ctx = 16384; cp.n_batch = 512; cp.n_ubatch = 512; cp.n_seq_max = 32; cp.kv_unified = true; cp.swa_full = true;
    cp.n_threads = n_threads; cp.n_threads_batch = n_threads;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.cb_eval = cap_cb; cp.cb_eval_user_data = &cap;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) die("cannot create context");
    Runner R; R.ctx = ctx; R.vocab = llama_model_get_vocab(model); R.mem = llama_get_memory(ctx);
    R.n_vocab = llama_vocab_n_tokens(R.vocab);
    R.n_batch = cp.n_batch;
    R.batch = llama_batch_ext_init(ctx);
    if (!llama_memory_can_shift(R.mem)) die("memory cannot shift");

    std::vector<std::vector<llama_token>> P;
    for (auto & s : parts) P.push_back(tok(R.vocab, s));
    auto & pre = P.front(); auto & suf = P.back();
    int nd = (int) P.size() - 2;
    if (suf.empty() || pre.empty()) die("empty prefix or suffix");
    if (nd > (int) cp.n_seq_max - 1) die("too many documents");
    std::vector<int> off(nd), len(nd);
    std::vector<llama_token> full(pre);
    for (int i = 0; i < nd; i++) {
        if (P[i + 1].empty()) die("empty document");
        off[i] = full.size(); len[i] = P[i + 1].size(); full.insert(full.end(), P[i + 1].begin(), P[i + 1].end());
    }
    int suf_off = full.size(); full.insert(full.end(), suf.begin(), suf.end());
    int N = full.size(), lenP = pre.size();
    fprintf(stderr, "%s: N=%d prefix=%d docs=%d suffix=%d\n", qid.c_str(), N, lenP, nd, (int) suf.size());

    auto gen = [&](std::vector<float> lg, std::vector<llama_token> & outt, double & tg) -> std::string {
        // greedy with repeat penalty 1.1 over last 64 tokens, as llama-server with --repeat-penalty 1.1
        std::vector<llama_token> hist;
        std::string text; double t0 = now();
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

    auto check_tensors = [&](const std::map<std::string, std::vector<float>> & d, int64_t n_tok) {
        for (auto & name : cap.names) {
            auto it = d.find(name);
            if (it == d.end() || !cap.width.count(name)) { fprintf(stderr, "error: tensor %s not captured\n", name.c_str()); exit(1); }
            if ((int64_t) it->second.size() != cap.width[name] * n_tok) { fprintf(stderr, "error: tensor %s has %zu values, want %lld\n", name.c_str(), it->second.size(), (long long) (cap.width[name] * n_tok)); exit(1); }
        }
    };

    FILE * fo = fopen(out_path.c_str(), "a");
    if (!fo) die("cannot open output file");

    // ---------- FULL ----------
    llama_memory_clear(R.mem, true);
    cap.data.clear(); cap.on = true;
    double t0 = now();
    std::vector<std::vector<float>> o;
    R.decode_range(full, 0, 0, -2, &o);
    double t_full = now() - t0;
    cap.on = false;
    auto KF = cap.data;
    check_tensors(KF, N);
    std::vector<llama_token> ref; double tg;
    std::string text_full = gen(o[0], ref, tg);
    int m = ref.size();
    fprintf(stderr, "%s full: prefill %.1fs gen %d tok %.1fs\n", qid.c_str(), t_full, m, tg);
    // reference distributions: row 0 predicts ref[0], row j predicts ref[j]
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
    // each document is computed alone after the prefix, all shifts are applied together at the end
    llama_memory_clear(R.mem, true);
    g_n_purge = 0;
    t0 = now();
    R.decode_range(pre, 0, 0, -1);
    double t_pre = now() - t0;
    std::map<std::string, std::vector<float>> KB;
    for (auto & kv : KF) KB[kv.first] = std::vector<float>(kv.second.size(), 0.f);
    static const bool noshift = getenv("CB_NOSHIFT") != nullptr;
    std::vector<int> p_at(nd);
    double t_docs = 0;
    for (int i = 0; i < nd; i++) {
        const int s = 1 + i;
        llama_memory_seq_cp(R.mem, 0, s, 0, lenP);
        cap.data.clear(); cap.on = true;
        p_at[i] = noshift ? off[i] : lenP;
        t0 = now();
        R.decode_range(P[i + 1], p_at[i], s, -1);
        t_docs += now() - t0;
        cap.on = false;
        check_tensors(cap.data, len[i]);
        for (auto & kv : cap.data) {
            int64_t w = cap.width[kv.first];
            std::copy(kv.second.begin(), kv.second.end(), KB[kv.first].begin() + (int64_t) off[i] * w);
        }
    }
    for (int i = 0; i < nd; i++) {
        const int s = 1 + i;
        if (off[i] != p_at[i]) llama_memory_seq_add(R.mem, s, lenP, -1, off[i] - p_at[i]);
        llama_memory_seq_cp(R.mem, s, 0, off[i], off[i] + len[i]);
        llama_memory_seq_rm(R.mem, s, -1, -1);
    }
    // pending shifts are applied on the next decode: run one suffix token and drop it
    t0 = now();
    R.decode_range({suf[0]}, suf_off, 0, -1);
    double t_shift = now() - t0;
    llama_memory_seq_rm(R.mem, 0, suf_off, -1);
    if (g_n_purge > 0) die("KV cells were purged while building the blended cache");
    if (llama_memory_seq_pos_min(R.mem, 0) != 0 || llama_memory_seq_pos_max(R.mem, 0) != suf_off - 1) die("blended cache does not cover [0, suffix)");
    size_t ssz = llama_state_seq_get_size(ctx, 0);
    std::vector<uint8_t> state(ssz);
    if (llama_state_seq_get_data(ctx, state.data(), ssz, 0) != ssz) die("state save failed");
    fprintf(stderr, "%s blend: prefix %.1fs docs %.1fs shift %.2fs state %zu MB\n", qid.c_str(), t_pre, t_docs, t_shift, ssz >> 20);

    auto dev = [&](int L) {
        std::vector<double> d(N, -1);
        const std::string kn = "Kcur_normed-" + std::to_string(L), vn = "Vcur_normed-" + std::to_string(L);
        auto & kf = KF.at(kn); auto & kb = KB.at(kn);
        auto & vf = KF.at(vn); auto & vb = KB.at(vn);
        int64_t w = cap.width.at(kn), wv = cap.width.at(vn);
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
        int k = std::min<int>((int) std::lround(frac * ndoc), idx.size());
        std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) { return d[a] > d[b]; });
        idx.resize(k); std::sort(idx.begin(), idx.end()); return idx;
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
    for (auto & v : variants) {
        if (nd <= 1 && v.first != "none") continue; // one document: blend == full by construction
        // every variant starts from the same saved state
        llama_memory_seq_rm(R.mem, 0, -1, -1);
        if (llama_state_seq_set_data(ctx, state.data(), ssz, 0) != ssz) die("state restore failed");
        if (llama_memory_seq_pos_min(R.mem, 0) != 0 || llama_memory_seq_pos_max(R.mem, 0) != suf_off - 1) die("restored cache does not cover [0, suffix)");
        g_n_purge = 0;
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
        if (g_n_purge > 0) die("KV cells were purged during recompute or generation");
        GGML_ASSERT(vd.size() == refd.size());
        double kl = 0, nll = 0; int agree = 0;
        for (size_t j = 0; j < vd.size(); j++) {
            int am = std::max_element(vd[j].begin(), vd[j].end()) - vd[j].begin();
            agree += am == refarg[j];
            logsoftmax(vd[j]);
            double s = 0; for (int t = 0; t < R.n_vocab; t++) { double pf = std::exp((double) refd[j][t]); if (pf > 1e-12) s += pf * (refd[j][t] - vd[j][t]); }
            kl += s;
            if ((int) j < m) nll += -vd[j][ref[j]];
        }
        int nn = vd.size();
        const char * selection = v.first.rfind("cb", 0) == 0 ? "oracle" : (v.first == "none" ? "none" : "fixed");
        fprintf(stderr, "%s %s: sel %zu rec %.2fs suf %.2fs kl %.4f agree %.3f firstdiff %d\n", qid.c_str(), v.first.c_str(), sel.size(), t_rec, t_suf, kl / nn, (double) agree / nn, firstdiff);
        fprintf(fo, "{\"qid\":\"%s\",\"variant\":\"%s\",\"selection\":\"%s\",\"N\":%d,\"docs\":%d,\"doc_tokens\":%d,\"sel\":%zu,\"t_prefix\":%.3f,\"t_docs\":%.3f,\"t_shift\":%.3f,\"t_rec\":%.3f,\"t_suf\":%.3f,\"ttft_no_select\":%.3f,"
                    "\"kl\":%.6f,\"agree\":%.5f,\"nll_ref\":%.5f,\"tf_n\":%d,\"dev1_mean\":%.5f,\"dev6_mean\":%.5f,\"gen_n\":%d,\"t_gen\":%.3f,\"firstdiff\":%d,\"text\":\"%s\"}\n",
                qid.c_str(), v.first.c_str(), selection, N, nd, ndoc, sel.size(), t_pre, t_docs, t_shift, t_rec, t_suf, t_shift + t_rec + t_suf,
                kl / nn, (double) agree / nn, m > 0 ? nll / std::min(nn, m) : 0.0, nn, ndoc ? dm1 / ndoc : 0, ndoc ? dm6 / ndoc : 0, gn, tgv, firstdiff, jesc(text).c_str());
        fflush(fo);
    }
    fclose(fo);
    llama_batch_ext_free(R.batch);
    llama_free(ctx); llama_model_free(model);
    return 0;
}
