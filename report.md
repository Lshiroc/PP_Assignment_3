# Assignment 3 Report – Optimized Attention Kernel

---

## 1. Arithmetic Intensity Derivation

Arithmetic intensity (AI) is defined as AI = FLOPs / Bytes, where Bytes counts all data read from and written to DRAM.

### FLOPs

The attention formula is: `O = softmax(Q K^T / sqrt(D)) V`

For one (batch, head) pair with sequence length S and head dimension D:

- **Step 1 – QK^T:** SxS dot products, each of length D → `2 · S^2 · D` FLOPs
- **Step 2 – softmax:** exp, running sum, divide per row → `~3 · S^2` FLOPs (small, ignored below)
- **Step 3 – AV:** S output rows, each a weighted sum over S value vectors of length D → `2 · S^2 · D` FLOPs

**Total FLOPs ≈ 4 · S^2 · D**

---

### Bytes – Naive 3-Kernel Implementation

In the naive approach each step is a separate kernel. The SxS intermediate matrices (scores P and attention weights A) are written to DRAM and read back by the next kernel.

| Kernel | Reads | Writes |
|---|---|---|
| 1: QK^T | Q: S·D, K: S·D | P: S^2 |
| 2: softmax | P: S^2 | A: S^2 |
| 3: AV | A: S^2, V: S·D | O: S·D |

Total elements: `4·S·D + 4·S^2`  
Total bytes (float32): `(4·S·D + 4·S^2) x 4`

**AI (naive 3-kernel) = 4·S^2·D / [16·(S·D + S^2)] = S·D / [4·(D + S)]**

---

### Bytes – Our Row-by-Row Implementation

Our implementation processes one query row at a time. The S-element scores vector stays in CPU cache and is never written to DRAM. Only Q, K, V, and O touch main memory — each accessed once.

Total bytes: `4 · S · D x 4 = 16·S·D`

**AI (our kernel, DRAM only) = 4·S^2·D / (16·S·D) = S / 4**

---

### Summary Table

| S    | D  | FLOPs       | AI (naive 3-kernel) | AI (ours, DRAM-only) |
|------|----|-------------|---------------------|----------------------|
| 128  | 64 | 4,194,304   | 10.67 FLOP/byte     | 32.0 FLOP/byte       |
| 512  | 64 | 67,108,864  | 14.22 FLOP/byte     | 128.0 FLOP/byte      |
| 1024 | 64 | 268,435,456 | 15.06 FLOP/byte     | 256.0 FLOP/byte      |

Note: the DRAM-only AI above is theoretical and assumes K and V are read from DRAM exactly once. In practice the kernel re-reads K and V from cache on every query row, so Advisor measures a much lower effective AI (~0.09) because it counts all cache traffic, not just DRAM.

---

## 2. Profiler Evidence

Intel Advisor was run on a standalone C++ binary (`standalone_attention.cpp`) containing the same kernel as the Python extension. This was necessary because Advisor cannot properly instrument Python's JIT-loaded shared libraries.

```bash
advisor --collect=survey     --project-dir=./advisor_project2 -- ./standalone_attention
advisor --collect=tripcounts --flop --project-dir=./advisor_project2 -- ./standalone_attention
```

**Measured kernel performance:**

| Metric | Value |
|---|---|
| Program elapsed time | 0.43 s (200 iterations, S=512) |
| Measured throughput  | 33.65 GFLOPS |
| Vectorized loops     | 3 |

**Hardware ceilings measured by Advisor:**

| Memory Level | Bandwidth |
|---|---|
| L1 cache | 3500.22 GB/s |
| L2 cache | 1756.38 GB/s |
| L3 cache | 496.71 GB/s |
| DRAM     | 33.31 GB/s |

| Compute Roof | Peak |
|---|---|
| SP Vector FMA Peak | 789.91 GFLOPS |
| SP Vector Add Peak | 415.13 GFLOPS |
| Scalar Add Peak    | 74.15 GFLOPS |

**Ridge point** = 789.91 / 33.31 ≈ **23.7 FLOP/byte**

**Loop dots on the roofline chart:**

| Dot | AI (FLOP/byte) | Performance (GFLOPS) | Bound by |
|---|---|---|---|
| Red — hot loop (dot product + weighted sum) | ~0.09 | ~150 | L2 bandwidth |
| Yellow / Green — softmax normalization | ~0.07–0.09 | ~7–10 | L3 bandwidth |

![Roofline Screenshot](roofline.png)

---

## 3. Written Analysis

### Memory-bound or compute-bound?

The ridge point is **23.7 FLOP/byte**. The roofline chart shows all our loop dots at AI ≈ 0.09 FLOP/byte — well to the left of the ridge, so the kernel is **cache-bandwidth bound**, not compute-bound.

More specifically:
- The hot loop (red dot) sits on the **L2 bandwidth ceiling** at ~150 GFLOPS. The K and V matrices (131 KB each at S=512) fit in L2 cache, so data never reaches DRAM — but re-reading them 512 times (once per query row) saturates L2 bandwidth.
- The softmax loops (yellow/green) land on the **L3 bandwidth ceiling** at ~7–10 GFLOPS, meaning the scores vector spills out to L3 for those accesses.
- We achieve 33.65 GFLOPS — only 4.2% of the 789.91 GFLOPS FMA peak — confirming the kernel is far from using the compute units efficiently.

The Advisor AI of ~0.09 is lower than the theoretical DRAM-only formula (S/4 = 128 at S=512) because Advisor counts every cache read, including the repeated L2/L3 accesses to K and V.

---

### Performance gap

Benchmark results (averaged over 20 runs, 5 warmup):

| Config              | Our C++ (ms) | PyTorch (ms) | Slowdown |
|---------------------|-------------|-------------|---------|
| B=1 H=8 S=128  D=64 | ~0.4        | ~0.14       | ~2.9x   |
| B=1 H=8 S=512  D=64 | ~5.8        | ~2.0        | ~2.9x   |
| B=1 H=8 S=1024 D=64 | ~22.9       | ~7.9        | ~2.9x   |

The ~2.9x slowdown is constant across sequence lengths, which matches the roofline finding that we are cache-bandwidth bound. The main reasons PyTorch is faster:

1. **Cache-blocked GEMM.** PyTorch calls oneDNN/MKL for the QxK^T and AxV multiplications. MKL uses 2D tiled matrix multiplication that maximises register and L1 reuse, greatly reducing total L2/L3 traffic. Our row-by-row loop streams through all K rows for each query, causing more cache traffic.

2. **SIMD efficiency.** Our `#pragma omp simd` loops on the D=64 dimension are vectorized by GCC but not as efficiently as MKL's hand-written AVX2 intrinsics.

3. **Fused softmax.** PyTorch's Flash Attention backend computes softmax in the same pass as the matmuls, reducing extra cache traffic from the scores vector.

---

### Effect of sequence length

For the **naive 3-kernel** implementation, AI = S·D / [4·(D+S)]:

- S=128: AI = 10.7 FLOP/byte
- S=1024: AI = 15.1 FLOP/byte

AI increases slowly and plateaus near D/4 = 16 FLOP/byte — always below the ridge point of 23.7, so this implementation is **memory-bound at all sequence lengths**. The SxS intermediate matrices grow quadratically, meaning DRAM traffic also grows quadratically. For long-context models (S = 8k, 32k tokens), these intermediates become hundreds of MB per head, making the naive approach impractical in both memory and time.

For our **fused row-by-row** implementation, theoretical DRAM-only AI = S/4:

- S=128: 32 FLOP/byte
- S=1024: 256 FLOP/byte

The DRAM footprint stays at O(S) (only Q, K, V, O) which is why this approach scales to long sequences. However, the actual bottleneck shifts from DRAM to L2/L3 cache bandwidth due to the repeated streaming of K and V — as S grows, the total cache traffic grows as S^2 even though DRAM traffic stays at O(S).

---

### Impact of kernel fusion

Our row-by-row implementation fuses the three steps (QK^T, softmax, AV) into a single loop without materialising the SxS attention matrix in DRAM.

**DRAM traffic comparison (S=1024, D=64, single head):**

| Implementation | DRAM bytes | vs. baseline |
|---|---|---|
| Naive 3-kernel | 16 x (S·D + S^2) ≈ 17.8 MB | baseline |
| Our row-by-row | 16 x S·D ≈ 1.0 MB | **18x less** |

Eliminating the DRAM intermediate removes the most severe memory bottleneck. The remaining bottleneck shifts to L2/L3 cache bandwidth, which is still ~50–100x faster than DRAM (L2: 1756 GB/s vs DRAM: 33 GB/s). This is why the fused approach is substantially faster than a strict 3-kernel naive implementation, even though we are still cache-bandwidth limited rather than compute-limited.
