# NN-35: Multi-Core & `1×1` NEON GEMM-Backed CPU `tensor.Conv2DInto` & `GATE-M` (`v0.19.0`) Readiness Report

**Task:** NN-35 (`gpu-nn-35`, stacked on `gpu-nn-34` @ `3fe8ae0bc20e6f655f87818ae909c3c77d53d65f`)  
**Hardware:** Apple M3 (8 cores: 4P + 4E), macOS `darwin/arm64`, `go1.27.3`, `CGO_ENABLED=0`  
**Raw benchmark logs:** `.benchmarks/gpu-nn-35/run1/before_1t.txt`, `.benchmarks/gpu-nn-35/run1/before_mt.txt`, `.benchmarks/gpu-nn-35/run2/after_1t.txt`, `.benchmarks/gpu-nn-35/run2/after_mt.txt` (gitignored)

---

## Kernel & Parallelism Design

Zero public API changes. CPU `tensor.Conv2DInto` (and `Conv2D`) is accelerated in `tensor/conv2d.go` alongside a serial entry point `internal/float32product.StandardSerial` (`internal/float32product/product.go`, `internal/float32product/standard.go`):

1. **Zero-im2col `1×1` stride-1 pad-0 `groups == 1` NEON GEMM fast path (`conv2DPointwiseInto`):**
   - Applies when `kH == 1 && kW == 1 && strides == [1, 1] && pads == [0, 0, 0, 0] && groups == 1 && totalOps >= conv2DPointwiseMinOps` (`16,384` MACs; keeps tiny pointwise shapes such as `Pointwise` and `TinyPointwise` free of stack-panel setup overhead).
   - Maps each batch item `n` directly as `out[n] = W[M, C] × in[n][C, H*W] (+ bias[M])` via `NN-32`'s ARM64 NEON / cache-blocked `float32product.Standard` (zero im2col buffer, zero extra heap allocations in 1T).
   - **Avoiding nested goroutine oversubscription:**
     - When `batches == 1`, or `batches < min(8, GOMAXPROCS)` with `perBatchOps >= conv2DParallelMinOps`, each batch calls `float32product.Standard` (which parallelizes internally across spatial columns or rows).
     - When `batches > 1` and total work exceeds `conv2DParallelMinOps`, batches are distributed across up to `min(8, batches, totalOps/conv2DParallelOpsPerCPU, GOMAXPROCS)` workers via an `atomic.Int64` work-stealing counter, with each worker calling `float32product.StandardSerial` + `conv2DAddChannelBias`.
2. **Multi-core general `Conv2DInto` (`conv2DChannelBlocksParallelInto`, `conv2DScalarInto`):**
   - **Work thresholds:** `conv2DParallelMinOps = 1 << 20` (`1,048,576` MACs), `conv2DParallelOpsPerCPU = 1 << 19` (`524,288` MACs/worker), `conv2DParallelMaxCPU = 8`. Tiny `B=1` layers (`MNISTFirst` `156.8K` MACs, `MNISTSecond` `627.2K` MACs) exit on a single multiply/compare and execute the exact original `conv2DChannelBlocksInto` path with zero goroutine overhead and zero regression.
   - **Bit-exact tile partitioning:** General channel-block convolutions partition independent `(batch, group, channelTile)` tasks with `tileSize = 8` (when `filters >= 8`, else `4`), preserving exact 8-filter / 4-filter / 1-filter boundaries within each group and writing to disjoint output channel planes. General scalar/depthwise convolutions (`conv2DScalarInto`) partition `(batch, channel)` tasks.
   - **Dynamic `atomic.Int64` work-stealing:** On Apple Silicon heterogeneous 4P + 4E core topologies, dynamic task claiming allows Performance cores to claim more batches/channel tiles than Efficiency cores, improving MT throughput by ~30% over static range splitting.

---

## Paired Apple M3 CPU Benchmarks

Commands (`-benchtime=500ms -count=5 -benchmem`, median of 5 runs):
- 1T: `CGO_ENABLED=0 GOWORK=off GOMAXPROCS=1 go test -run=^$ -bench='^BenchmarkConv2DInto/(MNISTFirst|MNISTSecond|Pointwise|TinyPointwise|ResNet50_)' -benchmem -benchtime=500ms -count=5 ./tensor`
- MT: `CGO_ENABLED=0 GOWORK=off GOMAXPROCS=8 go test -run=^$ -bench='^BenchmarkConv2DInto/(MNISTFirst|MNISTSecond|Pointwise|TinyPointwise|ResNet50_)' -benchmem -benchtime=500ms -count=5 ./tensor`

### Single-Threaded (`GOMAXPROCS=1`)

| Benchmark | Shape (`[N,C,H,W] → M`) | Before (ms/op) | After (ms/op) | Speedup | Effective GFLOP/s | Before `B/op` (`allocs`) | After `B/op` (`allocs`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ResNet50_1x1_Reduce_B16` | `[16,256,28,28] → 64` `k1s1p0` | 9.6009 | **5.1694** | **1.86×** | 79.5 | 32 B (1) | 32 B (1) |
| `ResNet50_1x1_Expand_B16` | `[16,64,28,28] → 256` `k1s1p0` | 9.8349 | **5.5637** | **1.77×** | 73.9 | 32 B (1) | 32 B (1) |
| `ResNet50_3x3_B16` | `[16,64,28,28] → 64` `k3s1p1` | 19.9820 | 19.3883 | 1.03× | 47.7 | 32 B (1) | 32 B (1) |
| `ResNet50_1x1_Reduce_B1` | `[1,256,56,56] → 64` `k1s1p0` | 2.3442 | **1.2780** | **1.83×** | 80.4 | 32 B (1) | 32 B (1) |
| `ResNet50_3x3_B1` | `[1,64,56,56] → 64` `k3s1p1` | 4.4336 | 4.4229 | 1.00× | 52.3 | 32 B (1) | 32 B (1) |
| `MNISTFirst` (control) | `[1,1,28,28] → 8` `k5s1p2` | 0.0080 | 0.0079 | 1.01× | 39.6 | 32 B (1) | 32 B (1) |
| `MNISTSecond` (control) | `[1,8,14,14] → 16` `k5s1p2` | 0.0271 | 0.0271 | 1.00× | 46.2 | 32 B (1) | 32 B (1) |
| `Pointwise` (control) | `[1,8,8,16] → 8` `k1s1p0` | 0.0007 | 0.0007 | 0.99× | 22.3 | 32 B (1) | 32 B (1) |
| `TinyPointwise` (control) | `[1,1,1,1] → 4` `k1s1p0` | 0.0002 | 0.0002 | 0.98× | 0.1 | 32 B (1) | 32 B (1) |

### Multi-Threaded (`GOMAXPROCS=8`)

| Benchmark | Shape (`[N,C,H,W] → M`) | Before (ms/op) | After (ms/op) | Speedup | Effective GFLOP/s | Before `B/op` (`allocs`) | After `B/op` (`allocs`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ResNet50_1x1_Reduce_B16` | `[16,256,28,28] → 64` `k1s1p0` | 9.5146 | **1.0617** | **8.96×** | **387.2** | 32 B (1) | 728 B (10) |
| `ResNet50_1x1_Expand_B16` | `[16,64,28,28] → 256` `k1s1p0` | 9.8417 | **1.1614** | **8.47×** | **353.9** | 32 B (1) | 728 B (10) |
| `ResNet50_3x3_B16` | `[16,64,28,28] → 64` `k3s1p1` | 19.4358 | **4.2419** | **4.58×** | **218.0** | 32 B (1) | 1,176 B (10) |
| `ResNet50_1x1_Reduce_B1` | `[1,256,56,56] → 64` `k1s1p0` | 2.3446 | **0.3702** | **6.33×** | **277.6** | 32 B (1) | 945 B (9) |
| `ResNet50_3x3_B1` | `[1,64,56,56] → 64` `k3s1p1` | 4.4297 | **1.1438** | **3.87×** | **202.1** | 32 B (1) | 1,176 B (10) |
| `MNISTFirst` (control) | `[1,1,28,28] → 8` `k5s1p2` | 0.0080 | 0.0080 | 1.00× | 39.2 | 32 B (1) | 32 B (1) |
| `MNISTSecond` (control) | `[1,8,14,14] → 16` `k5s1p2` | 0.0272 | 0.0272 | 1.00× | 46.2 | 32 B (1) | 32 B (1) |
| `Pointwise` (control) | `[1,8,8,16] → 8` `k1s1p0` | 0.0007 | 0.0007 | 0.99× | 22.4 | 32 B (1) | 32 B (1) |
| `TinyPointwise` (control) | `[1,1,1,1] → 4` `k1s1p0` | 0.0002 | 0.0002 | 1.00× | 0.1 | 32 B (1) | 32 B (1) |

> Note: The baseline `32 B/op (1 alloc)` across all cases is the 4-element `[]int64` output shape slice returned by `Conv2DShape`. In `GOMAXPROCS=8`, the `+696..1,144 B/op (+8..9 allocs)` on large parallel ResNet shapes is solely the `sync.WaitGroup`, `atomic.Int64`, and 7 worker goroutine launch thunks (matching `NN-32`); tiny `MNIST` and `Pointwise` controls remain at exact `32 B/op (1 alloc)`. Combined ResNet-50 Bottleneck Conv2D time (`1×1 reduce + 3×3 + 1×1 expand`, `B=16`, MT-8) drops from `38.79 ms` to **`6.46 ms` (6.00×)**.

---

## Numerical Verification (Independent FP64 Reference)

Verified in `tensor/conv2d_parallel_test.go` (`Test_Conv2D_PointwiseAndParallel_FP64Parity`, `Test_Conv2D_PointwiseAndParallel_SpecialValues`, `Test_Conv2D_ConcurrentCallers`) and `internal/float32product/standard_test.go` (`TestStandardSerial`), alongside all existing `conv2d_*_test.go` bitwise/NaN tests:

| Case | Path | Output Elems | p50 Abs Err | p95 Abs Err | p99 Abs Err | Max Abs Err |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `1x1_resnet_reduce_B16_bias` | 1×1 Parallel GEMM | 200,704 | `2.93e-07` | `1.24e-06` | `1.79e-06` | `3.37e-06` |
| `1x1_resnet_expand_B16_nobias` | 1×1 Parallel GEMM | 802,816 | `8.23e-08` | `2.80e-07` | `4.07e-07` | `1.09e-06` |
| `1x1_resnet_reduce_B1_bias` | 1×1 B=1 GEMM | 50,176 | `5.97e-07` | `2.71e-06` | `4.08e-06` | `7.63e-06` |
| `1x1_odd_B3_bias` | 1×1 Odd Parallel GEMM | 64,923 | `4.52e-08` | `1.82e-07` | `2.88e-07` | `8.00e-07` |
| `1x1_batch_below_maxcpu_B2` | 1×1 Per-Batch GEMM | 32,768 | `7.96e-08` | `2.93e-07` | `4.38e-07` | `8.56e-07` |
| `3x3_resnet_B16_bias` | Parallel Channel Blocks | 200,704 | `1.21e-06` | `4.00e-06` | `5.65e-06` | `9.64e-06` |
| `3x3_resnet_B1_nobias` | Parallel Channel Blocks | 50,176 | `4.32e-07` | `1.60e-06` | `2.51e-06` | `5.38e-06` |
| `3x3_odd_B3_bias` | Parallel Channel Blocks | 35,853 | `4.08e-07` | `2.06e-06` | `3.10e-06` | `6.09e-06` |
| `5x5_strided_padded_B3` | Parallel Channel Blocks | 9,504 | `1.21e-06` | `5.71e-06` | `8.73e-06` | `2.34e-05` |
| `7x7_strided_padded_B2` | Parallel Channel Blocks | 5,928 | `3.74e-07` | `1.47e-06` | `2.20e-06` | `3.84e-06` |
| `3x3_dilated_B2` | Parallel Channel Blocks | 19,152 | `1.44e-07` | `5.36e-07` | `7.99e-07` | `1.56e-06` |
| `3x3_grouped4_B4` | Parallel Channel Blocks | 49,152 | `1.11e-07` | `4.09e-07` | `6.25e-07` | `1.33e-06` |
| `3x3_depthwise_scalar_parallel_B4` | Parallel Scalar | 73,728 | `1.60e-08` | `6.47e-08` | `9.58e-08` | `1.76e-07` |
| `3x3_filters3_scalar_parallel_B4` | Parallel Scalar | 9,408 | `2.33e-07` | `8.79e-07` | `1.20e-06` | `2.17e-06` |

- **Special values (`NaN`, `+Inf`, `-Inf`, `0 * Inf = NaN`, `-0.0`, subnormals):** Verified across `1×1` (`B=1`, `B=4`), `3×3` parallel channel blocks, and `3×3` parallel scalar paths.
- **Concurrency (`-race`):** 8-worker concurrent caller stress (`Test_Conv2D_ConcurrentCallers`) passed with zero races and bit-exact outputs across all 4 parallel paths.

---

## `GATE-M` Release Readiness Checklist (`v0.19.0`: `NN-34`, `NN-35`)

- [x] **NN-34 (`gpu-nn-34`, PR #175):** Fast CPU `tensor.TransposeInto` (`Float32` & `Int64`, zero-alloc stack planning for `rank <= 8`, identity `copy()`, `16×16` cache-blocked batched last-2-axes transpose, trailing contiguous-suffix chunk copy, and div/mod-free odometer fallback) and `tensor.SoftmaxInto` (`Float32`, contiguous last-axis fast path, `64`-element stack-chunked strided path, `< 1 ULP` non-positive float32 exp with max FP64 error `<= 1.51e-7`). Paired Apple M3 speedups: **6.74×–6.93×** (`AttnKT`), **41.05×–41.84×** (`AttnTo/FromHeads`), **4.24×–4.28×** (`Mat2D_512x2048`), **73.81×–78.78×** (`Identity`), and **2.66×–3.33×** (`SoftmaxInto`), all at `0 B/op (0 allocs)`. Report in `docs/gpu-nn-34-cpu-transpose-softmax.md`.
- [x] **NN-35 (`gpu-nn-35`):** Multi-core & `1×1` NEON GEMM-backed CPU `tensor.Conv2DInto` (`internal/float32product.StandardSerial` + zero-im2col `1×1` stride-1 pad-0 `groups == 1` fast path + `atomic.Int64` work-stealing multi-core channel-block and scalar dispatch). Paired Apple M3 speedups: **1.77×–1.86×** 1T / **6.33×–8.96×** MT-8 (`277.6–387.2 GFLOP/s`) on ResNet `1×1` and **3.87×–4.58×** MT-8 (`202.1–218.0 GFLOP/s`) on ResNet `3×3`, with **1.00×–1.01×** (`32 B/op`, `1 alloc`) zero regression on `MNISTFirst` / `MNISTSecond` and `Pointwise` controls. Independent FP64 max error `<= 2.34e-5`; special values and 8-worker `-race` concurrency verified. Report in `docs/gpu-nn-35-cpu-conv2d-mt.md`.
- [x] **Portability & Backward Compatibility:** All 14 entries of the Required Test Matrix pass across default CPU, `purego`, `CGO_ENABLED=0`, Linux `amd64` cross-builds, and `CGO_ENABLED=1 -tags=metal` (`-race` included). Zero public API changes; all existing `v0.12.1`–`v0.18.0` `gpu`, `tensor`, and ANN Metal (`Sequential`) contracts remain unchanged and passing.
- [x] **Numerics & Resource Safety:** Zero extra heap allocations in 1T; zero leaks on Metal (`ResourceSnapshot`); all existing bitwise `Conv2D`, `Transpose`, and `Softmax` tests pass unchanged.
- [ ] **Owner Action (`GATE-M`):** Review and merge PR #175 (`NN-34`) and the `NN-35` PR, tag and publish immutable `v0.19.0`, and record the commit SHA and module checksums in `TODO.md`.
