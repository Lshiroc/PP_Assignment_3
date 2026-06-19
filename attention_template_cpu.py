"""
Assignment 3 – Attention Kernel Optimisation
CPU Template  (Intel / Apple Silicon / any x86 machine)

A sample code snippet is provided below to get you started.
Feel free to change the code in any way you see fit.

Parallelism tool : OpenMP  (CPU threads + SIMD vectorisation)
Profiling tool   : Intel Advisor or something similar (generates a roofline chart)
Reference        : torch.nn.functional.scaled_dot_product_attention
"""

import os
import torch
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# C++ / OpenMP source
#
# For CPU extensions the entire implementation goes in cpp_sources.
# There is no cuda_sources here — that is only used for .cu (CUDA) files.


_CPP_SRC = r"""
#include <torch/extension.h>
#include <cmath>
#include <cfloat>
#include <vector>

#ifdef _OPENMP
  #include <omp.h>
#endif

// attention forward: O = softmax(Q * K^T / sqrt(D)) * V
// inputs are [B, H, S, D] float32 tensors on CPU
torch::Tensor attention_forward(
    torch::Tensor Q,
    torch::Tensor K,
    torch::Tensor V
) {
    TORCH_CHECK(Q.dim() == 4, "need 4D input [B, H, S, D]");
    TORCH_CHECK(Q.dtype() == torch::kFloat32, "only float32 supported");

    int B = Q.size(0);
    int H = Q.size(1);
    int S = Q.size(2);
    int D = Q.size(3);

    // scale factor to prevent dot products from getting too large
    float scale = 1.0f / std::sqrt((float)D);

    auto O = torch::zeros({B, H, S, D}, Q.options());

    float* q = Q.data_ptr<float>();
    float* k = K.data_ptr<float>();
    float* v = V.data_ptr<float>();
    float* o = O.data_ptr<float>();

    int head_stride  = S * D;
    int batch_stride = H * S * D;

    // parallelize over batch, head, and query token dimensions
    // each thread gets its own scores buffer so they don't interfere
    #pragma omp parallel
    {
        std::vector<float> scores(S);

        #pragma omp for collapse(3) schedule(static)
        for (int b = 0; b < B; b++) {
            for (int h = 0; h < H; h++) {
                for (int i = 0; i < S; i++) {
                    float* Q_bh = q + b * batch_stride + h * head_stride;
                    float* K_bh = k + b * batch_stride + h * head_stride;
                    float* V_bh = v + b * batch_stride + h * head_stride;
                    float* O_bh = o + b * batch_stride + h * head_stride;

                    float* qi = Q_bh + i * D;

                    // step 1: compute dot product of query i with every key j
                    // also track the max score for numerical stability in softmax
                    float max_score = -FLT_MAX;
                    for (int j = 0; j < S; j++) {
                        float* kj = K_bh + j * D;
                        float dot = 0.0f;
                        #pragma omp simd reduction(+:dot)
                        for (int d = 0; d < D; d++) {
                            dot += qi[d] * kj[d];
                        }
                        scores[j] = dot * scale;
                        if (scores[j] > max_score) max_score = scores[j];
                    }

                    // step 2: softmax
                    // subtract max before exp to avoid overflow (numerically stable)
                    float sum_exp = 0.0f;
                    for (int j = 0; j < S; j++) {
                        scores[j] = std::exp(scores[j] - max_score);
                        sum_exp += scores[j];
                    }
                    for (int j = 0; j < S; j++) {
                        scores[j] /= sum_exp;
                    }

                    // step 3: weighted sum of value vectors
                    float* oi = O_bh + i * D;
                    for (int d = 0; d < D; d++) oi[d] = 0.0f;
                    for (int j = 0; j < S; j++) {
                        float* vj = V_bh + j * D;
                        float w = scores[j];
                        #pragma omp simd
                        for (int d = 0; d < D; d++) {
                            oi[d] += w * vj[d];
                        }
                    }
                }
            }
        }
    }

    return O;
}
"""

# ─────────────────────────────────────────────────────────────────────────────
# Compile the extension
#
# -O3           : full compiler optimisations
# -fopenmp      : enable OpenMP parallel regions and SIMD hints
# -march=native : use AVX2 / AVX-512 instructions available on this CPU
# -g            : keep debug symbols so Intel Advisor maps counters to lines
#
# macOS note: Apple clang does not ship OpenMP.
#   Install libomp first:  brew install libomp
#   Then replace the flags list below with:
#     ["-O3", "-Xpreprocessor", "-fopenmp", "-lomp", "-march=native", "-g"]
# Some Linux may also require -fopenmp=libomp and -lomp if using the LLVM toolchain instead of GNU.
# ─────────────────────────────────────────────────────────────────────────────

_attn_ext = load_inline(
    name="attn_cpu_ext",
    cpp_sources=_CPP_SRC,
    functions=["attention_forward"],
    extra_cflags=["-O3", "-fopenmp", "-march=native", "-g"],
    extra_ldflags=["-fopenmp"],
    # macOS: Apple clang does not bundle OpenMP.
    #   Install it first:  brew install libomp
    #   Then replace the flags above with:
    #   ["-O3", "-Xpreprocessor", "-fopenmp", "-lomp", "-march=native", "-g"]
    verbose=False,
)


def attention_cpu(Q, K, V):
    """Your C++ / OpenMP attention implementation."""
    return _attn_ext.attention_forward(Q.contiguous(), K.contiguous(), V.contiguous())


def attention_pytorch(Q, K, V):
    """PyTorch reference — optimised BLAS + fused softmax on CPU."""
    return F.scaled_dot_product_attention(Q, K, V)


def check_correctness():
    print("=" * 55)
    print("  Step 1: Correctness check")
    print("=" * 55)

    torch.manual_seed(42)
    configs = [
        (1, 1, 64, 64),  # minimal — easiest to debug
        (2, 4, 128, 64),  # small
        (2, 8, 512, 64),  # medium — closer to profiling size
    ]

    all_passed = True
    for B, H, S, D in configs:
        Q = torch.randn(B, H, S, D)
        K = torch.randn(B, H, S, D)
        V = torch.randn(B, H, S, D)

        out_cpu = attention_cpu(Q, K, V)
        out_pytorch = attention_pytorch(Q, K, V)

        max_err = (out_cpu - out_pytorch).abs().max().item()
        passed = max_err < 1e-3
        status = "✓  PASS" if passed else "✗  FAIL"
        all_passed = all_passed and passed

        print(f"  B={B} H={H} S={S:<4} D={D}  " f"max_err={max_err:.2e}  {status}")

    print()
    if all_passed:
        print("  All configurations passed. Proceed to Step 2.")
    else:
        print("  One or more configurations FAILED.")
        print("  Fix your kernel before running the benchmark or profiler.")
    print()
    return all_passed


# Step 2 — Performance benchmark
# Run after correctness passes.


def run_benchmark():
    """Benchmark the CPU implementation against PyTorch's reference."""
    import time

    print("=" * 65)
    print("  Step 2: Performance Benchmark")
    print("=" * 65)
    header = f"  {'Config':<28} {'Our C++ (ms)':>13} {'PyTorch (ms)':>13} {'Slowdown':>10}"
    print(header)
    print("  " + "-" * 63)

    torch.manual_seed(42)
    configs = [
        (1, 8, 128,  64),
        (1, 8, 512,  64),
        (1, 8, 1024, 64),
    ]
    WARMUP = 5
    REPS   = 20

    for B, H, S, D in configs:
        Q = torch.randn(B, H, S, D)
        K = torch.randn(B, H, S, D)
        V = torch.randn(B, H, S, D)

        for _ in range(WARMUP):
            attention_cpu(Q, K, V)
            attention_pytorch(Q, K, V)

        t0 = time.perf_counter()
        for _ in range(REPS):
            attention_cpu(Q, K, V)
        t_ours = (time.perf_counter() - t0) / REPS * 1000

        t0 = time.perf_counter()
        for _ in range(REPS):
            attention_pytorch(Q, K, V)
        t_pt = (time.perf_counter() - t0) / REPS * 1000

        label = f"B={B} H={H} S={S:<4} D={D}"
        print(f"  {label:<28} {t_ours:>12.3f}  {t_pt:>12.3f}  {t_ours/t_pt:>9.2f}x")

    print()


# Main

if __name__ == "__main__":
    passed = check_correctness()
    if passed:
        run_benchmark()

#  Step 3 - Intel Advisor profiling
#
#  Run these commands from your terminal after Step 1 and Step 2 pass.
#  Intel Advisor requires two separate passes to build the roofline chart.
#
#  Prerequisites:
#    Download Intel oneAPI Base Toolkit (free for students):
#      https://www.intel.com/content/www/us/en/developer/tools/oneapi/base-toolkit-download.html
#
#    Activate the environment before running the commands below:
#      source /opt/intel/oneapi/setvars.sh          # Linux
#      source ~/intel/oneapi/setvars.sh             # Linux, user install
#      C:\Intel\oneAPI\setvars.bat                  # Windows
#
#
#  ===========3a. Collect the profile (two passes required) =============
#  │
#  │  Note: Advisor cannot instrument Python JIT-loaded extensions directly.
#  │  Profile standalone_attention.cpp instead — it contains the same kernel.
#  │
#  │  Compile the standalone binary first (once):
#  │    g++ -O3 -fopenmp -march=native -g -o standalone_attention standalone_attention.cpp
#  │
#  │  Pass 1 — survey (timing and loop structure):
#  │    advisor --collect=survey \
#  │            --project-dir=./advisor_project2 \
#  │            -- ./standalone_attention
#  │
#  │  Pass 2 — trip counts and FLOP counting (needed for roofline):
#  │    advisor --collect=tripcounts \
#  │            --flop \
#  │            --project-dir=./advisor_project2 \
#  │            -- ./standalone_attention
#  │
#  │  Note: both passes must use the same --project-dir

#  ===========3b. Open and analyse the report =============
#  │
#  │  Option A — GUI (recommended):
#  │    advisor-gui advisor_project2/
#  │    Then click the "Roofline" tab — each loop appears as a labelled dot.
#  │
#  │  Option B — text/CSV report:
#  │    advisor --report=roofline \
#  │            --project-dir=./advisor_project2 \
#  │            --report-output=roofline_report.csv \
#  │            --format=csv
#  │    Then open roofline.html in any browser.