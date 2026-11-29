# NN-33: `Conv2D` `1×1` Stride-1 Pad-0 Zero-Div/Mod `simdgroup_float8x8` Fast Path & `GATE-L` (`v0.18.0`) Readiness Report

**Task:** NN-33 (`gpu-nn-33`, stacked on `gpu-nn-32` @ `ab4dde61e8b332730400445d13b10df0525e5ccf`)  
**Hardware:** Apple M3 (`darwin/arm64`, Metal, `CGO_ENABLED=1`)  
**Raw benchmark logs:** `.benchmarks/gpu-nn-33/run1/before.txt`, `.benchmarks/gpu-nn-33/run1/after.txt`, `.benchmarks/gpu-nn-33/run2/after_cool.txt`, `.benchmarks/gpu-nn-33/run2/after_isolated.txt` (gitignored)

---

## Kernel & Dispatch Design

Zero public API changes. `Scope.Conv2D` now dispatches pointwise `1×1` stride-1 pad-0 convolutions to a dedicated zero-div/mod `simdgroup_float8x8` Metal fast path (`nn_conv2d_1x1_{f32,f16,bf16}`) in `internal/device/conv2d_metal_source.h` and `internal/device/metal_backend.m`:

- **Lazy compilation & precision:** Compiled lazily alongside the existing `Conv2D` pipelines via `nnMetalTensorConv2DOnce` with `[options setFastMathEnabled:NO]` and FP32 accumulation. Preserves `NN-29`'s `nn_metal_scope_compute_encoder` coalescing (no `[encoder endEncoding]`).
- **Dispatch condition:**
  `kernelH == 1 && kernelW == 1 && strideH == 1 && strideW == 1 && padTop == 0 && padLeft == 0 && outH == inH && outW == inW && groups == 1 && outChannels >= 8 && inChannels >= 8 && inH*inW >= 8`
  (checking `outH == inH && outW == inW` with `padTop == 0 && padLeft == 0` guarantees `padBottom == 0 && padRight == 0` without altering `NNMetalConv2DParams`). All strided, padded, grouped, or below-threshold shapes fall back cleanly to `nn_conv2d_implicit_gemm_*` or `nn_conv2d_direct_*`.
- **Zero `div`/`mod` GEMM formulation over 3D grid `(ceil(spatial / 64), ceil(outChannels / 32), batch)`:**
  - Maps each batch `n = tgid.z` directly as `out[n, oc, s] = sum_ic W[oc, ic] * in[n, ic, s] (+ bias[oc])` (`[M, K] × [K, N]` with `M = outChannels`, `K = inChannels`, `N = H * W`).
  - **Coalesced vectorized loads on both operands:** `W[oc, ic]` is contiguous along `ic` (`float4`/`half4`/`bfloat4` loads into `As[32 * 36]`) and `in[n, ic, s]` is contiguous along `s` (`float4` loads into `Bs[32 * 68]`). Eliminates the strided `inSpatial` channel gathers and integer `div`/`mod` coordinate reconstruction of the general implicit-GEMM kernel.
  - **Tile geometry `(BM=32, BN=64, BK=32)`, 4 SIMD groups (128 threads), `13 KiB` threadgroup memory (`2` threadgroups/core on M3):** Empirically selected over `BM=64, BN=64` (spilled registers / dropped occupancy to `374 GFLOP/s`) and `BM=64, BN=32` (`506–796 GFLOP/s`).
  - **Coalesced writeback & fused optional bias:** Full interior tiles with `hasBias == 0` execute direct `simdgroup_store` to NCHW `result` with zero threadgroup staging. Biased or boundary tiles preload `BM = 32` bias elements into `As[0..31]`, stage into `Bs`, and flush with coalesced `float4` stores (with exact scalar tail when `N % 4 != 0` or `gCol + 4 > N`).
  - **Dual `k >= inChannels` zero-padding:** Both `As` and `Bs` zero-fill out-of-bounds `k >= K` lanes so padded lanes compute `0.0f * 0.0f = 0.0f` and never contaminate in-bounds `NaN`/`±Inf`, while preserving exact `0 * Inf = NaN` semantics for in-bounds lanes.

---

## Numerical Verification Against Independent FP64 References & `tensor.Conv2DInto`

Verified in `gpu/conv2d_metal_test.go` (`Test_Conv2D_Metal_1x1FastPath_Parity`, `Test_Conv2D_Metal_SpecialValues`, `Test_Conv2D_Metal_1x1_ConcurrentStress`) across `Float32`, `Float16`, and `BFloat16`, with all max absolute errors `< 4e-5`:

| Geometry | Path | Output Elems | `Float32` p50 / p95 / p99 / Max | `Float16` Max | `BFloat16` Max |
| --- | --- | ---: | --- | ---: | ---: |
| `resnet_reduce` `[8,256,56,56] -> 64` (no bias) | 1×1 Fast Path | 1,605,632 | `1.50e-6` / `6.42e-6` / `1.04e-5` / `3.32e-5` | `3.70e-5` | `3.63e-5` |
| `resnet_expand` `[8,64,56,56] -> 256` (bias) | 1×1 Fast Path | 6,422,528 | `3.85e-7` / `1.65e-6` / `2.66e-6` / `9.66e-6` | `1.20e-5` | `1.03e-5` |
| `resnet_b16` `[16,256,28,28] -> 64` (no bias) | 1×1 Fast Path | 802,816 | `1.50e-6` / `6.42e-6` / `1.04e-5` / `3.32e-5` | `3.66e-5` | `3.93e-5` |
| `odd_channels_spatial_bias` `[3,35,9,7] -> 67` | 1×1 Fast Path | 12,663 | `2.16e-7` / `9.15e-7` / `1.43e-6` / `3.79e-6` | `3.54e-6` | `3.14e-6` |
| `odd_channels_spatial_nobias` `[2,19,5,13] -> 37` | 1×1 Fast Path | 4,810 | `1.14e-7` / `5.01e-7` / `8.47e-7` / `2.13e-6` | `1.73e-6` | `2.00e-6` |
| `threshold_min_8x8x8_bias` `[1,8,2,4] -> 8` | 1×1 Fast Path | 64 | `7.98e-8` / `2.24e-7` / `2.62e-7` / `2.62e-7` | `4.16e-7` | `3.53e-7` |
| `strided_1x1_fallback` `[2,16,8,8] -> 16` (`s=2`) | Implicit-GEMM | 512 | `1.13e-7` / `5.37e-7` / `7.94e-7` / `1.30e-6` | `1.38e-6` | `7.86e-7` |
| `padded_1x1_fallback` `[2,16,6,6] -> 16` (`p=1`) | Implicit-GEMM | 2,048 | `1.80e-8` / `3.44e-7` / `5.81e-7` / `9.74e-7` | `1.53e-6` | `1.01e-6` |
| `asymmetric_br_pad_1x1` `[2,16,6,6] -> 16` (`p=[0,0,1,1]`) | Implicit-GEMM | 1,568 | `5.45e-8` / `3.62e-7` / `5.87e-7` / `9.72e-7` | `1.53e-6` | `1.01e-6` |
| `grouped_1x1_fallback` `[2,16,6,6] -> 16` (`g=2`) | Implicit-GEMM | 1,152 | `6.75e-8` / `2.72e-7` / `4.32e-7` / `7.12e-7` | `5.73e-7` | `5.09e-7` |

Additional Metal verification:
- **Special values (`NaN`, `+Inf`, `-Inf`, `0 * Inf = NaN`):** Passed on `1x1_fast_path_odd_K_and_0xInf` (`[2, 19, 5, 7] -> 11`, `K=19` not divisible by 4 or 32) alongside `implicit_gemm_odd_K_padded` and `direct_fallback_padded`.
- **Metal API Validation (`METAL_DEVICE_WRAPPER_TYPE=1`):** Passed with zero warnings/errors.
- **1-`Scope` ResNet Bottleneck:** `0.000e+00` max abs err vs paired CPU `tensor` execution.
- **Concurrency:** 8-worker × 16-iteration `-race -tags=metal` stress (`Test_Conv2D_Metal_1x1_ConcurrentStress` and `Test_Conv2D_Metal_ConcurrentStress`) passed with zero races and zero native leaks (`ResourceSnapshot`).

---

## Paired Apple M3 Benchmark Results

Command (`-benchtime=1s -count=3`, median of 3 runs; raw logs in `.benchmarks/gpu-nn-33/run1/`):
```bash
CGO_ENABLED=1 GOWORK=off go test -run=^$ -bench='Benchmark_Conv2DMetal|Benchmark_ResNetBottleneckMetal' -benchtime=1s -count=3 -tags=metal ./gpu
```

### Paired Full-Suite `Benchmark_Conv2DMetal` (Before vs After, Median of 3 runs)

| Shape / DType | Before (ms/op) | Before GFLOP/s | After (ms/op) | After GFLOP/s | Speedup (After vs Before) | Speedup vs CPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ResNet50_1x1` (`[8,256,56,56]→64`) `Float32` | 2.066 | 397.9 | **1.306** | **629.4** | **1.58×** | **15.2×** |
| `ResNet50_1x1` (`[8,256,56,56]→64`) `Float16` | 2.254 | 364.7 | **1.401** | **586.7** | **1.61×** | **14.2×** |
| `ResNet50_1x1` (`[8,256,56,56]→64`) `BFloat16` | 2.197 | 374.3 | **1.337** | **615.0** | **1.64×** | **14.9×** |
| `ResNet50_1x1` CPU `tensor.Conv2DInto` | 19.960 | 41.19 | 19.890 | 41.32 | 1.00× | 1.0× |
| `ResNet50_3x3` (`[8,64,56,56]→64`) `Float32` | 2.099 | 881.3 | 2.111 | 876.3 | 0.99× | 17.0× |
| `ResNet50_3x3` (`[8,64,56,56]→64`) `Float16` | 2.413 | 766.4 | 2.732 | 677.2 | 0.88× | 13.2× |
| `ResNet50_3x3` (`[8,64,56,56]→64`) `BFloat16` | 2.264 | 817.0 | 2.485 | 744.3 | 0.91× | 14.5× |
| `ResNet50_3x3` CPU `tensor.Conv2DInto` | 35.830 | 51.63 | 35.950 | 51.46 | 1.00× | 1.0× |
| `ViTPatch` (`[8,3,224,224]→768 k16s16`) `Float32` | 2.056 | 899.5 | 2.065 | 895.6 | 1.00× | 121.9× |
| `ViTPatch` (`[8,3,224,224]→768 k16s16`) `Float16` | 2.435 | 759.5 | 2.298 | 804.9 | 1.06× | 109.5× |
| `ViTPatch` (`[8,3,224,224]→768 k16s16`) `BFloat16` | 2.054 | 900.7 | 2.442 | 757.4 | 0.84× | 103.1× |
| `ViTPatch` CPU `tensor.Conv2DInto` | 251.700 | 7.35 | 251.700 | 7.35 | 1.00× | 1.0× |
| `MNIST` (`[32,1,28,28]→32 k5p2`) `Float32` | 0.810 | 49.57 | 0.995 | 40.33 | 0.81× | 1.02× |
| `MNIST` (`[32,1,28,28]→32 k5p2`) `Float16` | 1.074 | 37.38 | 1.013 | 39.63 | 1.06× | 1.00× |
| `MNIST` (`[32,1,28,28]→32 k5p2`) `BFloat16` | 1.028 | 39.04 | 1.013 | 39.64 | 1.01× | 1.00× |
| `MNIST` CPU `tensor.Conv2DInto` | 1.015 | 39.55 | 1.013 | 39.63 | 1.00× | 1.0× |

> **Thermal note (`run2/after_cool.txt`):** During the 73-second continuous full suite above, the fanless Apple M3 GPU thermally throttles after ~10 seconds (affecting unchanged `3×3`, `ViTPatch`, and `1×1` alike). When `ResNet50_1x1` runs isolated from a cool boost state (`.benchmarks/gpu-nn-33/run2/after_cool.txt`), medians reach **`0.7815 ms` (`1,052 GFLOP/s`)** for `Float32`, **`0.7803 ms` (`1,054 GFLOP/s`)** for `Float16`, and **`0.7769 ms` (`1,058 GFLOP/s`)** for `BFloat16` — **25.5×–25.6×** vs CPU (`19.89 ms`) and **1.40×–1.41×** faster than the cool `NN-28` baseline (`1.085–1.100 ms` / `747–757 GFLOP/s`).

### Complete 11-Op ResNet-50 Bottleneck in 1 `gpu.Scope` (`Benchmark_ResNetBottleneckMetal`, Median of 3 runs)

| Execution Mode | Before (ms/op) | After (ms/op) | Speedup (After vs Before) | Host Allocs / Op | Speedup vs CPU |
| --- | ---: | ---: | ---: | ---: | ---: |
| Metal `Float32` (1 `Scope`, 0 im2col) | 6.818 | **6.163** | **1.11×** (`-9.6%`) | `1,592 B / 17` | **26.0×** |
| Metal `Float16` (1 `Scope`, 0 im2col) | 7.017 | **6.145** | **1.14×** (`-12.4%`) | `1,592 B / 17` | **26.1×** |
| Metal `BFloat16` (1 `Scope`, 0 im2col) | 6.970 | **6.173** | **1.13×** (`-11.4%`) | `1,594 B / 17` | **26.0×** |
| CPU `tensor` (`Float32`) | 159.800 | 160.300 | 1.00× | `464 B / 16` | `1.0×` |

---

## `GATE-L` Release Readiness Checklist (`v0.18.0`: `NN-32`, `NN-33`)

- [x] **NN-32 (`gpu-nn-32`, PR #173):** ARMv8.0 NEON (`GOARM64=v8.0`) & cache-blocked acceleration for dynamic `internal/float32product.Standard` (used by `tensor.MatMulInto`, `tensor.GemmInto(transA=0, transB=0)`, 3D/4D attention matmuls, and `matrix` CPU paths) with zero extra heap allocations in 1T (`0 B/op`), portable Go/`purego`/`-race` fallback, independent FP64 verification (`max err <= 5.05e-6`), and Apple M3 speedups up to **73.99×** MT / **16.58×** 1T (`M32_1024x4096`) and **20.32×** (`AttnQK_4x8x32x64x32`). Report in `docs/gpu-nn-32-cpu-standard-neon.md`.
- [x] **NN-33 (`gpu-nn-33`):** Dedicated `Conv2D` `1×1` stride-1 pad-0 zero-div/mod `simdgroup_float8x8` fast path (`nn_conv2d_1x1_{f32,f16,bf16}`, `(BM=32, BN=64, BK=32)`), preserving `NN-29`'s `nn_metal_scope_compute_encoder` coalescing and all existing `implicit_gemm` / `direct` paths. Verified against independent FP64 references and `tensor.Conv2DInto` (`max err < 4e-5`), special values (`NaN`/`±Inf`/`0*Inf`), `METAL_DEVICE_WRAPPER_TYPE=1`, and 8-worker `-race -tags=metal` stress. Paired Apple M3 speedup: **1.58×–1.64×** warm (`1,052–1,058 GFLOP/s` cool isolated, **25.5×–25.6×** vs CPU) on `ResNet50_1x1` and **1.11×–1.14×** (`6.145–6.173 ms`, **26.0×–26.1×** vs CPU) on `Benchmark_ResNetBottleneckMetal`. Report in `docs/gpu-nn-33-conv2d-1x1.md`.
- [x] **Portability & Backward Compatibility:** All 14 entries of the Required Test Matrix pass across default CPU, `purego`, `CGO_ENABLED=0`, Linux `amd64` cross-builds, and `CGO_ENABLED=1 -tags=metal` (`-race` included). Zero public API changes; all existing `v0.12.1`–`v0.17.0` `gpu`, `tensor`, and ANN Metal (`Sequential`) contracts remain unchanged and passing.
- [x] **Numerics & Resource Safety:** All Metal kernels compile lazily via `pthread_once` with `[options setFastMathEnabled:NO]` and FP32 accumulation; `Tensor.View` storage-level alias rejection and `ResourceSnapshot` zero-leak invariants verified.
- [ ] **Owner Action (`GATE-L`):** Review and merge PR #173 (`NN-32`) and `NN-33`, tag and publish immutable `v0.18.0`, and record the commit SHA and module checksums in `TODO.md`.
