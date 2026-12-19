// GPU op test, no model needed: the ops that patches/ adds or changes run on a
// GPU backend and on the CPU backend with the same random inputs.
//
//   AVATARFORCING_TEST_BACKEND   cuda, rocm, vulkan or gpu; the test is skipped (77)
//                                when it is unset or "cpu"
//
// grid_sample must give the same bits (the fused GRID_SAMPLE + MUL too). The
// other graphs, which have the shapes of the decoder chains that the GPU
// backend fuses, must agree within a relative max error of 1e-5 (F16 GEMMs:
// 2e-3).

#include "backend.hpp"
#include "grid_sample.hpp"

#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <random>
#include <vector>

static int g_failures = 0;

static std::vector<float> randn(size_t n, unsigned seed, float mean = 0.0f, float sd = 1.0f) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> d(mean, sd);
    std::vector<float> v(n);
    for (float& x : v) x = d(rng);
    return v;
}

using Build = std::function<ggml_tensor*(af::Backend::Graph&)>;

static std::vector<float> run(af::Backend& be, const Build& build) {
    std::vector<float> out;
    ggml_tensor* res = nullptr;
    const bool ok = be.compute(
        [&](af::Backend::Graph& g) {
            res = build(g);
            ggml_set_output(res);
            ggml_build_forward_expand(g.gf, res);
            return true;
        },
        [&](af::Backend::Graph&) {
            out.resize((size_t)ggml_nelements(res));
            ggml_backend_tensor_get(res, out.data(), 0, ggml_nbytes(res));
        });
    if (!ok) out.clear();
    return out;
}

// max_rel == 0: bit-exact.
static void compare(const char* name, double max_rel, const std::vector<float>& a, const std::vector<float>& b) {
    if (a.empty() || b.size() != a.size()) {
        std::printf("FAIL %-24s graph did not run\n", name);
        ++g_failures;
        return;
    }
    double max_abs = 0, max_ref = 0;
    long n_diff = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = std::fabs((double)a[i] - (double)b[i]);
        max_abs = std::max(max_abs, std::isnan(d) ? HUGE_VAL : d);
        max_ref = std::max(max_ref, std::fabs((double)a[i]));
        n_diff += a[i] != b[i];
    }
    const double rel = max_ref > 0 ? max_abs / max_ref : max_abs;
    const bool ok = max_rel == 0 ? n_diff == 0 : rel <= max_rel;
    std::printf("%s %-24s max_abs %.3g max_rel %.3g differing %ld of %zu (gate %s)\n", ok ? "ok  " : "FAIL",
                name, max_abs, rel, n_diff, a.size(), max_rel == 0 ? "bit-exact" : "rel");
    if (!ok) ++g_failures;
}

static void check(af::Backend& cpu, af::Backend& gpu, const char* name, double max_rel, const Build& build) {
    compare(name, max_rel, run(cpu, build), run(gpu, build));
}

int main() {
    const std::string device = af::Backend::device_from_env("AVATARFORCING_TEST_BACKEND");
    if (device == "cpu") {
        std::printf("skip: set AVATARFORCING_TEST_BACKEND to a GPU backend\n");
        return 77;
    }
    af::Backend cpu(4, "cpu"), gpu(4, device);
    if (!cpu.ok() || !gpu.ok()) return 1;

    const int W = 67, H = 45, C = 32, CO = 48, B = 3;
    const float slope = 0.2f;
    const auto x = randn((size_t)W * H * C * B, 1);
    const auto style = randn((size_t)C * B, 2, 1.0f, 0.3f);
    const auto wconv = randn((size_t)CO * 3 * 3 * C, 3, 0.0f, 0.05f);
    const auto demod = randn((size_t)CO * B, 4, 1.0f, 0.3f);
    const auto bias = randn((size_t)CO, 5);
    const auto feat = randn((size_t)W * H * C, 6);
    const auto grid = randn((size_t)W * H * 2 * B, 7, 0.0f, 0.7f);   // part of it outside [-1, 1]
    const auto mask = randn((size_t)W * H * B, 8);
    const auto other = randn((size_t)W * H * C * B, 9);
    const auto blur = randn((size_t)4 * 4 * CO, 10, 0.0f, 0.2f);

    check(cpu, gpu, "grid_sample", 0, [&](af::Backend::Graph& g) {
        return af::grid_sample_bilinear_zeros(g.ctx, g.input(feat.data(), W, H, C), g.input(grid.data(), W, H, 2, B));
    });
    check(cpu, gpu, "grid_sample_mul", 0, [&](af::Backend::Graph& g) {
        ggml_tensor* y = af::grid_sample_bilinear_zeros(g.ctx, g.input(feat.data(), W, H, C),
                                                        g.input(grid.data(), W, H, 2, B));
        return ggml_mul(g.ctx, y, ggml_repeat(g.ctx, g.input(mask.data(), W, H, 1, B), y));
    });
    check(cpu, gpu, "warp_update", 1e-5, [&](af::Backend::Graph& g) {
        ggml_tensor* t = ggml_mul(g.ctx, g.input(x.data(), W, H, C, B), g.input(mask.data(), W, H, 1, B));
        return ggml_add(g.ctx, g.input(other.data(), W, H, C, B), t);
    });

    // A large mean and a small spread: a one-pass variance loses the digits.
    const auto offset = randn((size_t)512 * 64, 11, 300.0f, 1.0f);
    check(cpu, gpu, "norm", 1e-5, [&](af::Backend::Graph& g) {
        return ggml_norm(g.ctx, g.input(offset.data(), 512, 64), 1e-5f);
    });
    const auto ma = randn((size_t)1024 * 300, 12), mb = randn((size_t)1024 * 200, 13);
    check(cpu, gpu, "mul_mat", 1e-5, [&](af::Backend::Graph& g) {
        return ggml_mul_mat(g.ctx, g.input(ma.data(), 1024, 300), g.input(mb.data(), 1024, 200));
    });
    // F16 weights with an F32 operand, as in the F16 GGUF. A GEMM that rounds
    // the operand to F16 may differ by that rounding; one that also
    // accumulates in F16 is above the gate.
    const int shapes[][3] = {{768, 768, 549}, {768, 3072, 9}, {1024, 1024, 12}, {512, 1024, 50}, {64, 64, 7}};
    for (const auto& sh : shapes) {
        const int k = sh[0], m = sh[1], n = sh[2];
        const auto wa = randn((size_t)k * m, 14, 0.0f, 0.05f), xb = randn((size_t)k * n, 15);
        std::vector<ggml_fp16_t> half((size_t)k * m);
        ggml_fp32_to_fp16_row(wa.data(), half.data(), (int64_t)half.size());
        char name[64];
        std::snprintf(name, sizeof(name), "mul_mat_f16 %dx%dx%d", k, m, n);
        check(cpu, gpu, name, 2e-3, [&](af::Backend::Graph& g) {
            ggml_tensor* w = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F16, k, m);
            ggml_set_input(w);
            g.inputs.emplace_back(w, half.data());
            return ggml_mul_mat(g.ctx, w, g.input(xb.data(), k, n));
        });
    }
    check(cpu, gpu, "chan_affine_leaky", 1e-5, [&](af::Backend::Graph& g) {
        ggml_tensor* y = ggml_mul(g.ctx, g.input(x.data(), W, H, C, B), g.input(style.data(), 1, 1, C, B));
        y = ggml_add(g.ctx, y, g.input(bias.data(), 1, 1, C, 1));
        return ggml_leaky_relu(g.ctx, y, slope, false);
    });

    // The StyledConv chains of the decoder (MotionModel::styled_conv_gpu).
    auto modulated = [&](af::Backend::Graph& g, bool up, int b0, int nb) {
        ggml_tensor* in = g.input(x.data() + (size_t)b0 * W * H * C, W, H, C, nb);
        ggml_tensor* s = g.input(style.data() + (size_t)b0 * C, 1, 1, C, nb);
        ggml_tensor* d = g.input(demod.data() + (size_t)b0 * CO, 1, 1, CO, nb);
        // [kw, kh, ci, co] (conv) or [kw, kh, co, ci] (transposed conv),
        // contiguous: the CPU ops need it
        ggml_tensor* w = up ? g.input(wconv.data(), 3, 3, CO, C) : g.input(wconv.data(), 3, 3, C, CO);
        ggml_tensor* xs = ggml_mul(g.ctx, in, s);
        ggml_tensor* y = up ? ggml_conv_transpose_2d_p0(g.ctx, w, xs, 2)
                            : ggml_conv_2d_direct(g.ctx, w, xs, 1, 1, 1, 1, 1, 1);
        y->src[2] = in;
        return ggml_mul(g.ctx, y, d);
    };
    check(cpu, gpu, "modulated_conv", 1e-5, [&](af::Backend::Graph& g) {
        ggml_tensor* y = modulated(g, false, 0, B);
        y = ggml_add(g.ctx, y, g.input(bias.data(), 1, 1, CO, 1));
        return ggml_leaky_relu(g.ctx, y, slope, true);
    });
    // The CPU transposed convolution of ggml takes one batch only.
    std::vector<float> ref;
    for (int b = 0; b < B; ++b) {
        const auto one = run(cpu, [&](af::Backend::Graph& g) { return modulated(g, true, b, 1); });
        ref.insert(ref.end(), one.begin(), one.end());
    }
    compare("modulated_conv_transpose", 1e-5, ref,
            run(gpu, [&](af::Backend::Graph& g) { return modulated(g, true, 0, B); }));
    check(cpu, gpu, "blur_bias_leaky", 1e-5, [&](af::Backend::Graph& g) {
        ggml_tensor* in = g.input(other.data(), W, H, C, B);
        ggml_tensor* k = g.input(blur.data(), 4, 4, 1, C);
        ggml_tensor* y = ggml_conv_2d_dw_direct(g.ctx, k, in, 1, 1, 2, 2, 1, 1);
        y = ggml_add(g.ctx, y, g.input(bias.data(), 1, 1, C, 1));
        return ggml_leaky_relu(g.ctx, y, slope, true);
    });

    // Vulkan has no stream priority (docs/gpu.md, "Vulkan").
    if (gpu.device().rfind("Vulkan", 0) != 0 && !gpu.set_high_priority(true)) {
        std::printf("FAIL stream priority: the %s backend does not have it\n", gpu.device().c_str());
        ++g_failures;
    }

    std::printf("%s: %d failure(s) on %s\n", g_failures ? "FAIL" : "PASS", g_failures, gpu.device().c_str());
    return g_failures ? 1 : 0;
}
