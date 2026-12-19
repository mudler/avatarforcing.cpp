// GGML_OP_GRID_SAMPLE on a backend against the host reference and the ggml CPU
// kernel. Needs no model.
//
// Environment:
//   AVATARFORCING_TEST_BACKEND  cpu (default), cuda or gpu
// Exits 77 (skip) when the requested backend is not available.
//
// Gate: bit-identical results (two NaNs count as equal). Vulkan is the
// exception: a Vulkan driver may round fma() twice, as two operations (Mesa
// llvmpipe does), so there the gate is max_abs <= 1e-6, the grid_sample gate of
// test_motion_parity; a NaN or infinity on one side only still fails. The
// output says how many values differ. The inputs have
// samples inside the feature map, on pixel centres and edges, outside it (both
// near and very far) and non-finite grid values.

#include "backend.hpp"
#include "grid_sample.hpp"

#include "ggml.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

struct Case {
    const char* name;
    int w_in, h_in, c, b_feat, w, h, b;
    int offset;    // floats before each input inside its buffer (views)
    bool special;  // edge, far and non-finite grid values
};

const Case kCases[] = {
    {"small",              5,   3,   1, 1,   7,   4, 1, 0, false},
    {"edges",              8,   8,   4, 1,  16,   9, 2, 0, true},
    {"broadcast batch",   16,  12,   3, 1,  16,  12, 5, 0, false},
    {"batched features",  16,  12,   3, 4,  11,  13, 4, 0, true},
    {"view offset",        9,   7,   2, 1,  13,   5, 2, 1, false},
    {"view offset 3",      9,   7,   2, 1,  13,   5, 2, 3, true},
    {"non power of two",  17,  31,   7, 1,  33,  29, 3, 0, false},
    // more than 512 * 512 output elements
    {"large",             64,  64,  32, 1,  64,  64, 3, 0, true},
};

void fill(const Case& k, std::vector<float>& feat, std::vector<float>& grid) {
    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> val(-3.0f, 3.0f);
    std::uniform_real_distribution<float> pos(-1.3f, 1.3f);
    feat.resize((size_t)k.w_in * k.h_in * k.c * k.b_feat);
    grid.resize((size_t)k.w * k.h * 2 * k.b);
    for (float& v : feat) v = val(rng);
    for (float& v : grid) v = pos(rng);
    if (!k.special) return;
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float special[] = {
        -1.0f, 1.0f, 0.0f, -0.0f,
        -1.0f + 1.0f / (float)k.w_in,  1.0f - 1.0f / (float)k.w_in,   // pixel centres in x
        -1.0f + 1.0f / (float)k.h_in,  1.0f - 1.0f / (float)k.h_in,   // and in y
        -1.0f - 1.0f / (float)k.w_in,  1.0f + 1.0f / (float)k.w_in,
        std::nextafterf(1.0f, 2.0f), std::nextafterf(-1.0f, -2.0f),
        -7.5f, 7.5f, -1e10f, 1e10f, -3e38f, 3e38f, inf, -inf, nan,
    };
    const size_t n = sizeof(special) / sizeof(special[0]);
    const size_t plane = (size_t)k.w * k.h;
    for (size_t i = 0; i < plane; ++i) {
        grid[i] = special[i % n];                  // every value as x
        grid[plane + i] = special[(i / n) % n];    // and against every y
    }
}

size_t mismatches(const std::vector<float>& a, const std::vector<float>& b, double& max_abs) {
    size_t n = 0;
    max_abs = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::isnan(a[i]) && std::isnan(b[i])) continue;
        if (std::memcmp(&a[i], &b[i], sizeof(float)) == 0) continue;
        ++n;
        double d = std::fabs((double)a[i] - (double)b[i]);
        if (std::isnan(d)) d = std::numeric_limits<double>::infinity();
        if (d > max_abs) max_abs = d;
    }
    return n;
}

bool run(af::Backend& be, const Case& k, const std::vector<float>& feat,
         const std::vector<float>& grid, std::vector<float>& out) {
    std::vector<float> feat_pad((size_t)k.offset, 0.0f), grid_pad((size_t)k.offset, 0.0f);
    feat_pad.insert(feat_pad.end(), feat.begin(), feat.end());
    grid_pad.insert(grid_pad.end(), grid.begin(), grid.end());
    ggml_tensor* r = nullptr;
    auto build = [&](af::Backend::Graph& g) {
        ggml_tensor* f = g.input(feat_pad.data(), (int64_t)feat_pad.size());
        ggml_tensor* q = g.input(grid_pad.data(), (int64_t)grid_pad.size());
        const size_t off = (size_t)k.offset * sizeof(float);
        f = ggml_view_4d(g.ctx, f, k.w_in, k.h_in, k.c, k.b_feat,
                         f->nb[0] * k.w_in, f->nb[0] * k.w_in * k.h_in,
                         f->nb[0] * k.w_in * k.h_in * k.c, off);
        q = ggml_view_4d(g.ctx, q, k.w, k.h, 2, k.b,
                         q->nb[0] * k.w, q->nb[0] * k.w * k.h, q->nb[0] * k.w * k.h * 2, off);
        r = af::grid_sample_bilinear_zeros(g.ctx, f, q);
        ggml_set_output(r);
        ggml_build_forward_expand(g.gf, r);
        return true;
    };
    auto read = [&](af::Backend::Graph&) {
        out.resize((size_t)ggml_nelements(r));
        ggml_backend_tensor_get(r, out.data(), 0, ggml_nbytes(r));
    };
    return be.compute(build, read);
}

} // namespace

int main() {
    const std::string device = af::Backend::device_from_env("AVATARFORCING_TEST_BACKEND");
    af::Backend be(4, device);
    if (!be.ok()) {
        std::printf("SKIP: backend %s is not available\n", device.c_str());
        return 77;
    }
    af::Backend cpu(4, "cpu");
    if (!cpu.ok()) return 1;

    const double gate = be.device().rfind("Vulkan", 0) == 0 ? 1e-6 : 0.0;
    int failed = 0;
    for (const Case& k : kCases) {
        std::vector<float> feat, grid, got, ref_cpu;
        fill(k, feat, grid);
        std::vector<float> ref((size_t)k.w * k.h * k.c * k.b);
        af::grid_sample_bilinear_zeros_host(feat.data(), k.w_in, k.h_in, k.c, k.b_feat,
                                            grid.data(), k.w, k.h, k.b, ref.data());
        if (!run(be, k, feat, grid, got) || !run(cpu, k, feat, grid, ref_cpu) ||
            got.size() != ref.size() || ref_cpu.size() != ref.size()) {
            std::printf("FAIL %-18s graph did not run\n", k.name);
            ++failed;
            continue;
        }
        double d_host = 0, d_cpu = 0;
        const size_t n_host = mismatches(got, ref, d_host);
        const size_t n_cpu = mismatches(got, ref_cpu, d_cpu);
        const bool ok = d_host <= gate && d_cpu <= gate;
        std::printf("%s %-18s %8zu values, differ from host: %zu (max %.3g), from ggml CPU: %zu (max %.3g)\n",
                    ok ? "PASS" : "FAIL", k.name, got.size(), n_host, d_host, n_cpu, d_cpu);
        failed += ok ? 0 : 1;
    }
    std::printf("%s on %s\n", failed ? "FAILED" : "OK", be.device().c_str());
    return failed ? 1 : 0;
}
