// MUL_MAT with the weights in the extra buffer types of the CPU backend (AMX, repack) against a reference
// computed from the dequantized weights

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

static int n_checks = 0;
static int n_failed = 0;

static void check(bool ok, const std::string & name, double value, double limit) {
    n_checks++;
    if (!ok) {
        n_failed++;
        printf("FAIL %s: %g, limit %g\n", name.c_str(), value, limit);
    }
}

struct weights {
    ggml_type type;
    int64_t   K, N;
    std::vector<uint8_t> q;
    std::vector<float>   f; // dequantized

    weights(ggml_type type, int64_t K, int64_t N, const std::function<float(int64_t, int64_t)> & value) : type(type), K(K), N(N) {
        f.resize(K * N);
        for (int64_t n = 0; n < N; n++) {
            for (int64_t k = 0; k < K; k++) {
                f[n * K + k] = value(n, k);
            }
        }
        q.resize(ggml_row_size(type, K) * N);
        ggml_quantize_chunk(type, f.data(), q.data(), 0, N, K, nullptr);
        ggml_get_type_traits(type)->to_float(q.data(), f.data(), K * N);
    }
};

// results and the sums of |w * x|, a limit for the error has to be relative to these
struct reference {
    std::vector<double> y, s;

    reference(const weights & w, const std::vector<float> & x) {
        const int64_t rows = x.size() / w.K;
        y.resize(rows * w.N);
        s.resize(rows * w.N);
        for (int64_t m = 0; m < rows; m++) {
            for (int64_t n = 0; n < w.N; n++) {
                double a = 0, b = 0;
                for (int64_t k = 0; k < w.K; k++) {
                    const double p = (double) w.f[n * w.K + k] * x[m * w.K + k];
                    a += p;
                    b += std::fabs(p);
                }
                y[m * w.N + n] = a;
                s[m * w.N + n] = b;
            }
        }
    }
};

struct op {
    const weights * w;
    const float   * x;
    int64_t ne1, ne2 = 1, ne3 = 1;
    bool geglu = false; // geglu_split of the product with itself and w1
    const weights * w1 = nullptr;
};

// empty if the buffer type does not support the op
static std::vector<std::vector<float>> compute(ggml_backend_buffer_type_t buft, int n_threads, const std::vector<op> & ops) {
    ggml_backend_ptr backend { ggml_backend_cpu_init() };
    ggml_backend_cpu_set_n_threads(backend.get(), n_threads);

    ggml_init_params params = { ggml_tensor_overhead() * (8 * ops.size() + 8) + ggml_graph_overhead(), nullptr, true };
    ggml_context_ptr ctx_w { ggml_init(params) };
    ggml_context_ptr ctx   { ggml_init(params) };

    std::vector<ggml_tensor *> tw, tx, ty;
    ggml_cgraph * gf = ggml_new_graph(ctx.get());
    for (const op & o : ops) {
        ggml_tensor * x = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, o.w->K, o.ne1, o.ne2, o.ne3);
        ggml_tensor * w = ggml_new_tensor_2d(ctx_w.get(), o.w->type, o.w->K, o.w->N);
        ggml_tensor * y = ggml_mul_mat(ctx.get(), w, x);
        tw.push_back(w);
        if (o.geglu) {
            ggml_tensor * w1 = ggml_new_tensor_2d(ctx_w.get(), o.w1->type, o.w1->K, o.w1->N);
            tw.push_back(w1);
            ggml_tensor * y1 = ggml_mul_mat(ctx.get(), w1, x);
            y = ggml_geglu_split(ctx.get(), y, y1);
        }
        tx.push_back(x);
        ty.push_back(y);
        ggml_build_forward_expand(gf, y);
    }

    ggml_backend_buffer_ptr buf_w { ggml_backend_alloc_ctx_tensors_from_buft(ctx_w.get(), buft) };
    for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
        if (!ggml_backend_supports_op(backend.get(), ggml_graph_node(gf, i))) {
            return {};
        }
    }
    size_t iw = 0;
    for (const op & o : ops) {
        ggml_backend_tensor_set(tw[iw++], o.w->q.data(), 0, o.w->q.size());
        if (o.geglu) {
            ggml_backend_tensor_set(tw[iw++], o.w1->q.data(), 0, o.w1->q.size());
        }
    }

    ggml_gallocr_ptr galloc { ggml_gallocr_new(ggml_backend_cpu_buffer_type()) };
    for (size_t i = 0; i < ops.size(); i++) {
        ggml_set_input(tx[i]);
        ggml_set_output(ty[i]);
    }
    GGML_ASSERT(ggml_gallocr_alloc_graph(galloc.get(), gf));
    for (size_t i = 0; i < ops.size(); i++) {
        memcpy(tx[i]->data, ops[i].x, ggml_nbytes(tx[i]));
    }
    GGML_ASSERT(ggml_backend_graph_compute(backend.get(), gf) == GGML_STATUS_SUCCESS);

    std::vector<std::vector<float>> res;
    for (ggml_tensor * y : ty) {
        res.emplace_back((const float *) y->data, (const float *) y->data + ggml_nelements(y));
    }
    return res;
}

static double max_error(const std::vector<float> & y, const reference & ref) {
    double e = 0;
    for (size_t i = 0; i < y.size(); i++) {
        const double d = std::fabs(y[i] - ref.y[i]);
        e = std::max(e, !std::isfinite(y[i]) ? INFINITY : d == 0 ? 0 : d / std::max(ref.s[i], 1e-30));
    }
    return e;
}

static void test_buft(ggml_backend_buffer_type_t buft, ggml_type type) {
    const std::string prefix = std::string(ggml_backend_buft_name(buft)) + " " + ggml_type_name(type);

    std::mt19937 rng(1234);
    std::normal_distribution<float> normal;
    auto random_x = [&](int64_t n) {
        std::vector<float> x(n);
        for (float & v : x) {
            v = normal(rng);
        }
        return x;
    };

    const int64_t N = 64;
    const int n_checks_start = n_checks;

    // sizes around the limits of the kernels, different scales of the blocks
    const int64_t Ms[] = { 1, 2, 15, 16, 17, 31, 32, 33, 63, 64, 65 };
    const int64_t Ks[] = { 32, 64, 224, 256, 288, 1024, 1056, 2560, 2592 };
    const char * modes[] = { "normal", "spread", "zero blocks" };
    for (int mode = 0; mode < 3; mode++) {
        for (int64_t K : Ks) {
            if (K % ggml_blck_size(type)) {
                continue;
            }
            float scale = 1;
            const weights w(type, K, N, [&](int64_t, int64_t k) {
                if (k % 32 == 0) {
                    scale = mode == 0 ? 1.0f : mode == 1 ? std::pow(2.0f, -(float) (rng() % 11)) : (float) (rng() % 2);
                }
                return scale * normal(rng);
            });
            const std::vector<float> x = random_x(65 * K);
            const reference ref(w, x);
            for (int64_t M : Ms) {
                for (int n_threads : { 1, 3 }) {
                    const auto y = compute(buft, n_threads, { { &w, x.data(), M } });
                    if (y.empty()) {
                        continue;
                    }
                    const double limit = 0.02;
                    const double e = max_error(y[0], ref);
                    check(e <= limit, prefix + " " + modes[mode] + " K=" + std::to_string(K) + " M=" + std::to_string(M) +
                        " threads=" + std::to_string(n_threads), e, limit);
                }
            }
        }
    }

    // blocks that are much smaller than the others, and the result depends only on them
    for (float ratio : { 2.0f, 7.9f, 8.1f, 256.0f, 4096.0f }) {
        const int64_t K = 512;
        const weights w(type, K, N, [&](int64_t, int64_t k) { return normal(rng) * (k / 32 % 8 == 0 ? 1.0f : 1.0f / ratio); });
        std::vector<float> x = random_x(33 * K);
        for (size_t i = 0; i < x.size(); i++) {
            x[i] = i / 32 % 8 == 0 ? 0.0f : x[i];
        }
        const reference ref(w, x);
        for (int64_t M : { 31, 32, 33 }) {
            const auto y = compute(buft, 1, { { &w, x.data(), M } });
            if (!y.empty()) {
                const double limit = 0.03;
                const double e = max_error(y[0], ref);
                check(e <= limit, prefix + " small blocks, ratio=" + std::to_string(ratio) + " M=" + std::to_string(M), e, limit);
            }
        }
    }

    // +q and -q with the same input cancel, a rounding with a bias does not
    for (int64_t K : { 256, 2560 }) {
        for (int v = 1; v < 8; v++) {
            const weights w(type, K, N, [&](int64_t, int64_t k) { return k % 32 == 0 ? -8.0f : k % 32 == 1 ? 0.0f : k % 2 ? (float) v : (float) -v; });
            std::vector<float> x(33 * K, 1.0f);
            for (size_t i = 0; i < x.size(); i++) {
                x[i] = i % 32 < 2 ? 0.0f : 1.0f;
            }
            const reference ref(w, x);
            for (int64_t M : { 31, 32, 33 }) {
                const auto y = compute(buft, 1, { { &w, x.data(), M } });
                if (!y.empty()) {
                    const double limit = type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q8_0 ? 1e-4 : 1e-3;
                    const double e = max_error(y[0], ref);
                    check(e <= limit, prefix + " cancellation, K=" + std::to_string(K) + " v=" + std::to_string(v) + " M=" + std::to_string(M), e, limit);
                }
            }
        }
    }

    // the same weights for all the batches
    for (int64_t M : { 1, 5, 33 }) {
        const int64_t K = 512;
        const weights w(type, K, N, [&](int64_t, int64_t) { return normal(rng); });
        const int64_t ne3 = strcmp(ggml_backend_buft_name(buft), "AMX") == 0 ? 2 : 1; // the repack kernels have no 4D batches
        const std::vector<float> x = random_x(K * M * 3 * ne3);
        const reference ref(w, x);
        for (int n_threads : { 1, 3 }) {
            const auto y = compute(buft, n_threads, { { &w, x.data(), M, 3, ne3 } });
            if (!y.empty()) {
                const double limit = 0.02;
                const double e = max_error(y[0], ref);
                check(e <= limit, prefix + " batches, M=" + std::to_string(M) + " threads=" + std::to_string(n_threads), e, limit);
            }
        }
    }

    // two products with the same input and their GEGLU
    for (int64_t M : { 1, 5, 18, 33, 100, 300, 600 }) {
        const int64_t K = 512;
        const weights w0(type, K, N, [&](int64_t, int64_t) { return 0.1f * normal(rng); });
        const weights w1(type, K, N, [&](int64_t, int64_t) { return 0.1f * normal(rng); });
        const std::vector<float> x = random_x(K * M);
        op o = { &w0, x.data(), M };
        o.geglu = true;
        o.w1    = &w1;
        for (int n_threads : { 1, 3 }) {
            const auto y = compute(buft, n_threads, { o });
            const auto p = compute(buft, n_threads, { { &w0, x.data(), M }, { &w1, x.data(), M } });
            if (y.empty() || p.empty()) {
                continue;
            }
            double e = 0;
            for (size_t i = 0; i < y[0].size(); i++) {
                // the table of GELU is indexed with F16
                const float a = p[0][i];
                const float g = a <= -10 ? 0 : a >= 10 ? a : 0.5f * a * (1.0f + std::tanh(0.79788456080286535588f * a * (1.0f + 0.044715f * a * a)));
                e = std::max(e, std::fabs(y[0][i] - p[1][i] * g) / (1.0 + std::fabs(p[1][i]) * (1.0 + std::fabs(g))));
            }
            const double limit = 0.005;
            check(e <= limit, prefix + " GEGLU, M=" + std::to_string(M) + " threads=" + std::to_string(n_threads), e, limit);
        }
    }

    printf("%s: %d checks\n", prefix.c_str(), n_checks - n_checks_start);
}

// the kernels use different tile configs, run them one after another in the same threads
static void test_sequence(ggml_backend_buffer_type_t buft, const std::vector<ggml_type> & types) {
    std::mt19937 rng(4321);
    std::normal_distribution<float> normal;
    const int64_t K = 768;
    std::vector<float> x(100 * K);
    for (float & v : x) {
        v = normal(rng);
    }
    std::vector<weights> ws;
    ws.reserve(types.size());
    std::vector<op> ops;
    for (ggml_type type : types) {
        ws.emplace_back(type, K, 64, [&](int64_t, int64_t) { return normal(rng); });
        if (!compute(buft, 1, { { &ws.back(), x.data(), 1 } }).empty()) {
            for (int64_t M : { 33, 2, 64, 1, 100, 17 }) {
                ops.push_back({ &ws.back(), x.data(), M });
            }
        }
    }
    std::shuffle(ops.begin(), ops.end(), rng);

    for (int n_threads : { 1, 4 }) {
        const auto all = compute(buft, n_threads, ops);
        for (size_t i = 0; i < ops.size(); i++) {
            const auto one = compute(buft, n_threads, { ops[i] });
            double e = 0;
            for (size_t j = 0; j < one[0].size(); j++) {
                e = std::max(e, (double) std::fabs(all[i][j] - one[0][j]));
            }
            check(e == 0, std::string(ggml_backend_buft_name(buft)) + " sequence, " + ggml_type_name(ops[i].w->type) + " M=" + std::to_string(ops[i].ne1), e, 0);
        }
    }
}

int main(void) {
    ggml_backend_dev_t dev = ggml_backend_reg_dev_get(ggml_backend_cpu_reg(), 0);
    auto get_extra_bufts = (ggml_backend_dev_get_extra_bufts_t)
        ggml_backend_reg_get_proc_address(ggml_backend_cpu_reg(), "ggml_backend_dev_get_extra_bufts");
    ggml_backend_buffer_type_t * bufts = get_extra_bufts ? get_extra_bufts(dev) : nullptr;

    const std::vector<ggml_type> types = { GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q4_1, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K };
    for (; bufts && *bufts; bufts++) {
        for (ggml_type type : types) {
            test_buft(*bufts, type);
        }
        test_sequence(*bufts, types);
    }

    printf("%d of %d checks failed\n", n_failed, n_checks);
    return n_failed ? 1 : 0;
}
