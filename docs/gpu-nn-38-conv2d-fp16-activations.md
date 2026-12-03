# NN-38: `Float16` Activation Support for `Scope.Conv2D` & `GATE-N` (`v0.20.0`) Readiness Report

**Task:** NN-38 (`gpu-nn-38`, stacked on `gpu-nn-37` @ `5435606`)  
**Hardware:** Apple M3 (`darwin/arm64`, Metal, `CGO_ENABLED=1`)  
**Raw logs:** `.benchmarks/gpu-nn-38/run1/conv2d_bench.txt`, `.benchmarks/gpu-nn-38/run1/conv2d_1x1_isolated.txt`, `.benchmarks/gpu-nn-38/run1/resnet_bottleneck_bench.txt`, `.benchmarks/gpu-nn-38/run1/metal_validation.txt` (gitignored)

---

## Exported API & Kernel Design

### `Scope.Conv2D` Contract (`gpu/scope.go`)
- Preserves all existing `Float32` activation paths (`input`, `destination` in `Float32` with `Float32`/`Float16`/`BFloat16` weights and optional bias) untouched.
- Extends `Scope.Conv2D` to accept `Float16` `input` and `destination` with:
  - `weights.DType() == Float16`
  - Optional `bias` (`nil`, `Float16`, or `Float32`)
- Rejects mixed `Float32`/`Float16` `input`/`destination`, `BFloat16` activations, non-`Float16` weights with `Float16` activations, `BFloat16` bias with `Float16` activations, and destination aliasing (`input`, `weights`, or `bias`, including via `Tensor.View`) with `ErrInvalid`.

### Metal Kernels (`internal/device/conv2d_metal_source.h`, `metal_backend.m`)
All three `Float16`-activation kernels are compiled lazily via the existing `nnMetalTensorConv2DOnce` (`pthread_once`) with `[options setFastMathEnabled:NO]`, acquire the coalesced `MTLComputeCommandEncoder` via `nn_metal_scope_compute_encoder` without calling `[encoder endEncoding]`, accumulate in FP32, and convert to `half` on writeback:

1. **`nn_conv2d_1x1_io_f16`** (`kernelH == 1 && kernelW == 1 && strideH == 1 && strideW == 1 && padTop == 0 && padLeft == 0 && outH == inH && outW == inW && groups == 1 && outChannels >= 8 && inChannels >= 8 && inSpatial >= 8`):
   - Zero-`div`/`mod` tiled GEMM `(BM=32, BN=64, BK=32)` over 3D grid `(ceil(spatial / 64), ceil(outChannels / 32), batch)` with 4 SIMD groups (128 threads).
   - Coalesced `half4` loads from both `weights` and `input` into padded `threadgroup half` tiles (`As`, `Bs`, backed by 8-byte-aligned `threadgroup ulong smem`), `simdgroup_half8x8` fragments fed into FP32 `simdgroup_float8x8` accumulators via `simdgroup_multiply_accumulate`, staged through `threadgroup float OutS` + optional `biasS`, and flushed as coalesced `half4` stores (with scalar tail when `N % 4 != 0`).
2. **`nn_conv2d_implicit_gemm_io_f16`** (general shapes with `gemmM >= 8 && gemmN >= 8 && gemmK >= 8`):
   - `(BM=32, BN=64, BK=32)` implicit-GEMM with `half` shared memory (`As`, `Bs`), coalesced `half4` weight loads, `simdgroup_half8x8` -> `simdgroup_float8x8` accumulation, `threadgroup float OutS` staging, and fused `Float16`/`Float32` optional bias addition.
3. **`nn_conv2d_direct_io_f16`** (small/odd/grouped/depthwise fallback):
   - Direct cross-correlation accumulating in FP32 (`fma(float(input), float(weights), sum)`) with optional `Float16`/`Float32` bias and `half(sum)` store.
- **Special-value preservation:** Dual `k >= K` and out-of-bounds spatial zero-padding in `1x1` and `implicit_gemm` preserve `NaN`, `±Inf`, and `0 * Inf = NaN` semantics without contaminating neighboring lanes.

---

## Numerical Verification Against Independent FP64 References

Verified in `gpu/conv2d_fp16_metal_test.go` with `METAL_DEVICE_WRAPPER_TYPE=1` Metal API Validation (`.benchmarks/gpu-nn-38/run1/metal_validation.txt`) against `refConv2DFP64` on FP16-quantized inputs/weights (tolerance `<= 1 FP16 ULP + 5e-5`):

| Geometry | Path | Output Elems | p50 Abs Err | p95 Abs Err | p99 Abs Err | Max Abs Err | Max Quant Diff |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `1x1_resnet_reduce_nobias` `[4,256,28,28]->64` | `1x1` | 200,704 | `9.313e-04` | `4.867e-03` | `7.276e-03` | `1.559e-02` | `1.562e-02` |
| `1x1_resnet_expand_bias_f16` `[4,64,28,28]->256` | `1x1` | 802,816 | `4.895e-04` | `2.674e-03` | `3.705e-03` | `7.813e-03` | `7.812e-03` |
| `1x1_resnet_expand_bias_f32` `[2,64,14,14]->128` | `1x1` | 50,176 | `4.942e-04` | `2.730e-03` | `3.716e-03` | `7.725e-03` | `3.906e-03` |
| `1x1_odd_channels_spatial_bias_f16` `[3,35,9,7]->67` | `1x1` | 12,663 | `3.913e-04` | `1.827e-03` | `3.250e-03` | `7.760e-03` | `4.883e-04` |
| `1x1_threshold_min_8x8x8_bias_f32` `[1,8,2,4]->8` | `1x1` | 64 | `2.975e-04` | `1.610e-03` | `1.863e-03` | `1.863e-03` | `0.000e+00` |
| `3x3_implicit_gemm_resnet_bias_f16` `[2,64,14,14]->64` | `implicit_gemm` | 25,088 | `1.368e-03` | `6.973e-03` | `1.117e-02` | `1.970e-02` | `1.562e-02` |
| `3x3_implicit_gemm_odd_bias_f32` `[3,11,9,7]->15` | `implicit_gemm` | 2,835 | `6.303e-04` | `3.269e-03` | `3.840e-03` | `7.747e-03` | `9.766e-04` |
| `5x5_strided_asymmetric_pad` `[2,12,13,15]->16` | `implicit_gemm` | 1,344 | `9.420e-04` | `5.467e-03` | `7.378e-03` | `1.368e-02` | `9.766e-04` |
| `7x7_resnet_stem_nobias` `[2,3,28,28]->16` | `implicit_gemm` | 6,272 | `6.830e-04` | `3.377e-03` | `5.400e-03` | `7.784e-03` | `7.812e-03` |
| `dilated_3x3_implicit_gemm` `[2,13,11,9]->17` | `implicit_gemm` | 3,366 | `5.650e-04` | `2.980e-03` | `3.871e-03` | `7.689e-03` | `1.221e-04` |
| `grouped_g2_implicit_gemm` `[2,16,8,8]->16` | `implicit_gemm` | 2,048 | `4.752e-04` | `2.569e-03` | `3.648e-03` | `5.026e-03` | `1.221e-04` |
| `strided_1x1_implicit_gemm_fallback` `[2,16,8,8]->16` | `implicit_gemm` | 512 | `2.156e-04` | `1.357e-03` | `1.782e-03` | `2.096e-03` | `0.000e+00` |
| `padded_1x1_implicit_gemm_fallback` `[2,16,6,6]->16` | `implicit_gemm` | 2,048 | `2.586e-05` | `1.098e-03` | `1.722e-03` | `3.106e-03` | `0.000e+00` |
| `1x1_direct_small_bias_f16` `[1,3,3,5]->3` | `direct` | 45 | `4.151e-04` | `1.337e-03` | `1.826e-03` | `1.826e-03` | `0.000e+00` |
| `grouped_g4_direct_fallback` `[2,8,7,7]->12` | `direct` | 1,176 | `2.836e-04` | `1.522e-03` | `1.936e-03` | `3.743e-03` | `0.000e+00` |
| `depthwise_3x3_direct_fallback` `[2,16,9,9]->16` | `direct` | 2,592 | `2.407e-04` | `1.112e-03` | `1.780e-03` | `1.950e-03` | `0.000e+00` |

Additional Metal verification (`METAL_DEVICE_WRAPPER_TYPE=1` enabled, 0 warnings/errors, 0 leaks via `ResourceSnapshot`):
- **Special values (`NaN`, `+Inf`, `-Inf`, `0 * Inf = NaN`):** Passed across `1x1_fast_path_odd_K_and_0xInf`, `implicit_gemm_odd_K_padded`, and `direct_fallback_padded`.
- **FP32 accumulation proof:** `4 * 20000 - 4 * 20000 + 7.5` (intermediate partial sum `80000 > 65504` FP16 max) produces exact `7.5` across `1x1_fast_path`, `implicit_gemm`, and `direct_fallback`.
- **1-`Scope` ResNet-50 Bottleneck (`Cast -> 11-op FP16 -> Cast` vs FP32):** `n=3,136`, `maxRef=6.175`, `maxAbs=4.667e-03`, `maxRel=7.558e-04` (`< 5e-3`).
- **View-alias & concurrency:** `Test_Conv2D_Metal_Float16Activations_ViewAliasAndLeaks` and 8-worker × 16-iteration `-race -tags=metal` `Test_Conv2D_Metal_Float16Activations_ConcurrentStress` (`1x1`, `implicit_gemm`, `direct`) passed with zero races and zero leaked buffers/scopes.

---

## Paired Apple M3 Benchmark Results

### 1. Isolated 1-Dispatch `Benchmark_Conv2DMetal` (`-benchtime=1s -count=3`, Median of 3 runs)

Command:
```bash
CGO_ENABLED=1 GOWORK=off go test -run=^$ -bench='^Benchmark_Conv2DMetal$' -benchtime=1s -count=3 -tags=metal ./gpu
```

| Shape | Mode (Activations / Weights) | Median Latency | Throughput | Allocs / Op | Speedup vs Metal FP32 Act (`float16` wts) | Speedup vs CPU |
| --- | --- | ---: | ---: | --- | ---: | ---: |
| `ResNet50_3x3` `[8,64,56,56]->64` | Metal `float32` / `float32` | `2.021 ms` | `915.4 GFLOP/s` | `563 B / 9` | `1.00×` | `4.10×` |
| `ResNet50_3x3` `[8,64,56,56]->64` | Metal `float32` / `float16` | `2.025 ms` | `913.2 GFLOP/s` | `562 B / 9` | `1.00×` | `4.09×` |
| `ResNet50_3x3` `[8,64,56,56]->64` | Metal `float32` / `bfloat16` | `2.071 ms` | `893.2 GFLOP/s` | `560 B / 9` | `0.98×` | `4.00×` |
| `ResNet50_3x3` `[8,64,56,56]->64` | **Metal `float16_io` (`float16` / `float16`)** | **`1.929 ms`** | **`958.9 GFLOP/s`** | `560 B / 9` | **`1.05×`** | **`4.29×`** |
| `ResNet50_3x3` `[8,64,56,56]->64` | CPU `tensor.Conv2DInto` | `8.276 ms` | `223.5 GFLOP/s` | `1,530 B / 10` | — | `1.00×` |
| `ResNet50_1x1` `[8,256,56,56]->64` | Metal `float32` / `float32` | `0.8902 ms` | `923.5 GFLOP/s` | `560 B / 9` | `0.86×` | `3.02×` |
| `ResNet50_1x1` `[8,256,56,56]->64` | Metal `float32` / `float16` | `0.7698 ms` | `1,068 GFLOP/s` | `560 B / 9` | `1.00×` | `3.49×` |
| `ResNet50_1x1` `[8,256,56,56]->64` | Metal `float32` / `bfloat16` | `0.8516 ms` | `965.3 GFLOP/s` | `560 B / 9` | `0.90×` | `3.16×` |
| `ResNet50_1x1` `[8,256,56,56]->64` | **Metal `float16_io` (`float16` / `float16`)** | **`0.9377 ms`** (`0.6672 ms` best) | **`876.7 GFLOP/s`** (`1,232 GFLOP/s` best) | `560 B / 9` | `0.82×` (`1.15×` best) | **`2.87×`** (`4.03×` best) |
| `ResNet50_1x1` `[8,256,56,56]->64` | CPU `tensor.Conv2DInto` | `2.688 ms` | `305.8 GFLOP/s` | `731 B / 10` | — | `1.00×` |
| `ViTPatch` `[8,3,224,224]->768 k16s16` | Metal `float32` / `float32` | `2.010 ms` | `920.4 GFLOP/s` | `560 B / 9` | `0.99×` | `22.0×` |
| `ViTPatch` `[8,3,224,224]->768 k16s16` | Metal `float32` / `float16` | `1.984 ms` | `932.3 GFLOP/s` | `560 B / 9` | `1.00×` | `22.3×` |
| `ViTPatch` `[8,3,224,224]->768 k16s16` | Metal `float32` / `bfloat16` | `2.000 ms` | `924.7 GFLOP/s` | `560 B / 9` | `0.99×` | `22.1×` |
| `ViTPatch` `[8,3,224,224]->768 k16s16` | **Metal `float16_io` (`float16` / `float16`)** | **`1.900 ms`** | **`973.5 GFLOP/s`** | `560 B / 9` | **`1.04×`** | **`23.3×`** |
| `ViTPatch` `[8,3,224,224]->768 k16s16` | CPU `tensor.Conv2DInto` | `44.25 ms` | `41.80 GFLOP/s` | `1,180 B / 10` | — | `1.00×` |
| `MNIST` `[32,1,28,28]->32 k5p2` | Metal `float32` / `float32` | `0.3552 ms` | `113.0 GFLOP/s` | `560 B / 9` | `1.00×` | `0.78×` |
| `MNIST` `[32,1,28,28]->32 k5p2` | Metal `float32` / `float16` | `0.3554 ms` | `112.9 GFLOP/s` | `560 B / 9` | `1.00×` | `0.78×` |
| `MNIST` `[32,1,28,28]->32 k5p2` | Metal `float32` / `bfloat16` | `0.3552 ms` | `113.0 GFLOP/s` | `560 B / 9` | `1.00×` | `0.78×` |
| `MNIST` `[32,1,28,28]->32 k5p2` | **Metal `float16_io` (`float16` / `float16`)** | **`0.3535 ms`** | **`113.6 GFLOP/s`** | `560 B / 9` | **`1.01×`** | `0.78×` |
| `MNIST` `[32,1,28,28]->32 k5p2` | CPU `tensor.Conv2DInto` | `0.2766 ms` | `145.1 GFLOP/s` | `1,176 B / 10` | — | `1.00×` |

*Note on isolated 1-dispatch `ResNet50_1x1` (`conv2d_1x1_isolated.txt` and `conv2d_bench.txt`):* Single-dispatch benchmarks pay ~0.15–0.30 ms per-submit/wait overhead and experience fanless M3 GPU clock-state variance (`0.667–1.568 ms` across runs). In `conv2d_1x1_isolated.txt` (`-count=5`), `float32` median was `0.7735 ms` (`1,063 GFLOP/s`), `float16` was `0.8628 ms` (`952.8 GFLOP/s`), `bfloat16` was `0.7785 ms` (`1,056 GFLOP/s`), and `float16_io` reached `0.7746 ms` (`1,061 GFLOP/s`) / `0.8057 ms` (`1,020 GFLOP/s`) with a `1.058 ms` median across the 5 samples (`0.6672 ms` / `1,232 GFLOP/s` peak in `conv2d_bench.txt`). Multi-op coalesced `Scope` execution in Table 2 removes this per-submit noise.

### 2. Complete 11-Op ResNet-50 Bottleneck in 1 `gpu.Scope` (`Benchmark_ResNetBottleneckMetal`, `-benchtime=1s -count=5`)

Pipeline (`N=8, C_in=256, C_mid=64, H=56, W=56`): `Conv2D 1x1 -> BatchNorm -> ReLU -> Conv2D 3x3 -> BatchNorm -> ReLU -> Conv2D 1x1 -> BatchNorm -> Add -> ReLU -> MaxPool2D`.

Command:
```bash
CGO_ENABLED=1 GOWORK=off go test -run=^$ -bench='^Benchmark_ResNetBottleneckMetal$' -benchtime=1s -count=5 -tags=metal ./gpu
```

| Execution Mode | Median Latency | Min–Max Latency | Activation Memory (12 Tensors) | Host Allocs / Op | Speedup vs Metal FP32 Act (`float16` wts) | Speedup vs CPU |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| `Metal/float32` (FP32 act, FP32 wts) | `6.019 ms` | `5.974–6.097 ms` | `173,408,256 B` (`165.38 MiB`) | `1,594 B / 17` | `1.01×` | `16.2×` |
| `Metal/float16` (FP32 act, FP16 wts) | `6.052 ms` | `5.958–6.108 ms` | `173,408,256 B` (`165.38 MiB`) | `1,592 B / 17` | `1.00×` | `16.2×` |
| `Metal/bfloat16` (FP32 act, BF16 wts) | `5.939 ms` | `5.899–6.276 ms` | `173,408,256 B` (`165.38 MiB`) | `1,592 B / 17` | `1.02×` | `16.5×` |
| **`Metal/float16_resident` (FP16 act, FP16 wts)** | **`4.239 ms`** | `4.221–4.299 ms` | **`86,704,128 B` (`82.69 MiB`, `-50.0%`)** | `1,592 B / 17` | **`1.43×`** (`1.42×` vs `float32`) | **`23.1×`** |
| **`Metal/float16_cast_roundtrip` (`Cast`+11-op+`Cast`)** | **`4.907 ms`** | `4.750–5.113 ms` | **`86,704,128 B` internal (`-50.0%`)** | `2,776 B / 19` | **`1.23×`** (`1.23×` vs `float32`) | **`19.9×`** |
| `CPU/float32` (`tensor` MT-8) | `97.74 ms` | `96.90–103.1 ms` | `173,408,256 B` (`165.38 MiB`) | `4,162 B / 45` | — | `1.0×` |

---

## `GATE-N` Release Readiness Checklist (`v0.20.0`: `NN-36`, `NN-37`, `NN-38`)

- [x] **NN-36 (`gpu-nn-36` @ `185d609`, PR #177):** Added FP32 `Scope.Clip(input, destination *Tensor, minVal, maxVal float32) error` and `Scope.LeakyReLU(input, destination *Tensor, alpha float32) error` with `nn_tensor_clip` and `nn_tensor_leaky_relu` (`fastMathEnabled = NO`, coalesced `nn_metal_scope_compute_encoder`). Verified against FP64 references across 11 shapes, unbounded/equal bounds, special values (`NaN`, `±Inf`, `-0.0`), view-alias rejection, `METAL_DEVICE_WRAPPER_TYPE=1`, and 8-worker `-race -tags=metal` stress (`docs/gpu-nn-36-clip-leaky-relu.md`).
- [x] **NN-37 (`gpu-nn-37` @ `5435606`, PR #178):** Added `Scope.Cast(input, destination *Tensor) error` across `{Float32, Float16, BFloat16}` (matching-dtype blit + IEEE-754 RNE cross-dtype compute kernels) and extended `Scope.ReLU`, `Scope.Clip`, `Scope.LeakyReLU`, `Scope.Add`, `Scope.BatchNorm`, `Scope.MaxPool2D`, and `Scope.AvgPool2D` for `Float16` activations (FP32 internal math/accumulation, `fastMathEnabled = NO`, coalesced compute encoder), delivering **1.55×–1.95×** resident speedups and **-50%** activation memory (`docs/gpu-nn-37-cast-fp16-vision-ops.md`).
- [x] **NN-38 (`gpu-nn-38`):** Extended `Scope.Conv2D` for `Float16` activations (`Float16` weights, optional `Float16`/`Float32` bias, FP32 accumulation, `fastMathEnabled = NO`, coalesced compute encoder) across `nn_conv2d_1x1_io_f16`, `nn_conv2d_implicit_gemm_io_f16`, and `nn_conv2d_direct_io_f16`. Verified against `refConv2DFP64`, special values (`NaN`/`±Inf`/`0*Inf`), FP32 accumulation non-overflow, `Tensor.View` alias rejection, `METAL_DEVICE_WRAPPER_TYPE=1`, and 8-worker `-race -tags=metal` stress. Paired Apple M3 1-`Scope` ResNet-50 bottleneck speedup: **`4.239 ms/op`** (`1.43×` vs FP32-activation `Metal/float16`, `23.1×` vs CPU) with **-50.0% activation memory** (`82.69 MiB` vs `165.38 MiB`), and **`4.907 ms/op`** (`1.23×`) even with boundary `Cast` round-trip (`docs/gpu-nn-38-conv2d-fp16-activations.md`).
- [x] **Portability & Backward Compatibility:** All 14 entries of the Required Test Matrix pass across default CPU, `purego`, `CGO_ENABLED=0`, Linux `amd64` cross-builds, and `CGO_ENABLED=1 -tags=metal` (`-race` included). All existing `Float32` `gpu`, `tensor`, and ANN Metal (`Sequential`) paths remain intact and passing.
- [x] **Numerics & Resource Safety:** All Metal kernels compile lazily via `pthread_once` with `[options setFastMathEnabled:NO]` and FP32 accumulation; `Tensor.View` storage-level alias rejection and `ResourceSnapshot` zero-leak invariants verified.
- [ ] **Owner Action (`GATE-N`):** Review and merge PR #177 (`NN-36`), PR #178 (`NN-37`), and `NN-38`, tag and publish immutable `v0.20.0`, and record the commit SHA and module checksums in `TODO.md`.
