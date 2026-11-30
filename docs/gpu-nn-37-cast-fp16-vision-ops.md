# NN-37: `Scope.Cast` & `Float16` Vision Ops Report

**Task:** NN-37 (`gpu-nn-37`, stacked on `gpu-nn-36` @ `185d6094b1077ee3c6bf6474a27de4cde693a139`)  
**Hardware:** Apple M3 (`darwin/arm64`, Metal, `CGO_ENABLED=1`)  
**Raw benchmark logs:** `.benchmarks/gpu-nn-37/run1/bench.txt` and `.benchmarks/gpu-nn-37/run1/bench_resident.txt` (gitignored)

---

## Exported API Summary

### New Method
- `(*Scope).Cast(input, destination *Tensor) (err error)`  
  Converts elements between any non-quantized floating-point dtypes (`Float32`, `Float16`, `BFloat16`) for tensors of identical shape on the same device with `count <= math.MaxUint32`. Rejects quantized dtypes (`Q8_0`, `Q4_0`, `Q4_1`), mismatched shapes, and aliased destinations (including via `Tensor.View`) with `ErrInvalid`.
  - **Matching dtype (`src.DType() == dst.DType()`):** fast-paths to `EncodeCopy` (Metal blit encoder, cleanly closing any open compute encoder via `nn_metal_scope_end_compute_encoder`).
  - **Cross-dtype pairs:** dispatches coalesced compute kernels (`f32↔f16`, `f32↔bf16`, `f16↔bf16`) matching `Float32ToFloat16` / `Float32ToBFloat16` IEEE-754 round-to-nearest-even (RNE) semantics.

### Extended `Float16` Activation Contracts (FP32 Preserved Untouched)
- `Scope.ReLU`, `Scope.Clip`, `Scope.LeakyReLU`, `Scope.Add`: accept matching `Float16` input and destination tensors (evaluated in FP32 and converted to `Float16` on store). Mixed `Float32`/`Float16` operands and unsupported dtypes (`BFloat16`, quantized) continue to return `ErrInvalid`. All other elementwise ops (`Mul`, `Sub`, `Div`, `SiLU`, `SwiGLU`, `Sigmoid`, `Tanh`, `GELU`, `GELUTanh`) remain strictly `Float32`.
- `Scope.BatchNorm`: accepts matching `Float16` `input` and `destination` with `Float32` rank-1 `[C]` `scale`, `bias`, `mean`, and `variance` parameters (normalized in FP32, stored as `Float16`).
- `Scope.MaxPool2D` & `Scope.AvgPool2D`: accept matching `Float16` `input` and `destination` (`MaxPool2D` tracks max in FP32 with exact `NaN` propagation; `AvgPool2D` accumulates sums in FP32 before dividing and converting to `Float16`, preventing intermediate FP16 sum overflow).

### Metal Kernel Design (`NN-29` Encoder Coalescing Preserved)
- All existing `Float32` kernels (`nn_tensor_add`, `nn_tensor_relu`, `nn_tensor_clip`, `nn_tensor_leaky_relu`, `nn_tensor_batch_norm`, `nn_tensor_batch_norm_vec4`, `nn_tensor_max_pool2d`, `nn_tensor_avg_pool2d`) remain bit-for-bit untouched.
- Added `internal/device/cast_metal_source.h` (12 scalar + `vec4` kernels across all 6 cross-dtype pairs, compiled lazily via `nnMetalTensorCastOnce` with `[options setFastMathEnabled:NO]`), plus `Float16` scalar + `vec4` kernels in `elementwise_metal_source.h`, `batchnorm_metal_source.h`, and `pool2d_metal_source.h` (all compiled lazily with `[options setFastMathEnabled:NO]`).
- Every new compute dispatch acquires the coalesced `MTLComputeCommandEncoder` via `nn_metal_scope_compute_encoder` and never calls `[encoder endEncoding]`.

---

## Numerical Verification

Verified in `gpu/cast_fp16_metal_test.go` with `METAL_DEVICE_WRAPPER_TYPE=1` Metal API Validation and `-race -tags=metal` (zero native leaks via `ResourceSnapshot`):

| Suite | Coverage | Result |
| --- | --- | --- |
| `Test_MetalCastBitExactAndRNE` | All 9 pairs among `{Float32, Float16, BFloat16}`, 11 scalar + `vec4` shapes (`[1]`..`[4096]`), normals, subnormals, RNE ties, overflow, underflow, `±0.0`, `±Inf`, `NaN`, plus compute → blit `Cast` → compute chaining | **Bit-exact** against `Float32ToFloat16` / `Float16ToFloat32` / `Float32ToBFloat16` / `BFloat16ToFloat32` |
| `Test_MetalFloat16VisionElementwise` | `ReLU`, `Clip` (`ReLU6`), `LeakyReLU` (`alpha=0.125`), `Add` across 10 scalar + `vec4` shapes, subnormals, `±65504`, overflow to `±Inf`, `+Inf + -Inf -> NaN`, `NaN` propagation | **Bit-exact** against `Float32ToFloat16(fp64_ref(Float16ToFloat32(x)))` |
| `Test_MetalFloat16BatchNorm` | Scalar (`[2, 3, 5, 7]`, `[1, 4, 1, 1]`) & `vec4` (`[2, 8, 4, 4]`, `[4, 16, 14, 14]`), `eps = 0` and `1e-5`, `NaN`, `+Inf` | `p50=0`, `p95=0`, `p99=0`, `maxAbs <= 0.00195`, `maxRel <= 0.000657` (≤ 1 FP16 ULP) |
| `Test_MetalFloat16Pool2D` | `MaxPool2D` & `AvgPool2D` (`CountIncludePad=false/true`), ResNet `3×3` s2 p1, dilated, all-padded windows (`-Inf` / `NaN`), `NaN` propagation, FP32 accumulation check (`4 × 30000 / 4 = 30000`, no FP16 sum overflow) | **Bit-exact** against FP64-on-FP16-inputs reference |
| `Test_MetalFloat16ViewAliasAndConcurrency` | `Tensor.View` alias rejection on `Cast` + all 7 FP16 ops; 8-worker `-race -tags=metal` stress running 9-op FP16 chains with interleaved blit `Cast` | **PASS**, 0 races, 0 Metal validation warnings, 0 leaked buffers/scopes |

---

## Apple M3 Benchmark Results

All benchmarks run on Apple M3 (`darwin/arm64`, `-benchtime=1s -count=5`, median of 5 runs reported) over ResNet-50 stem activation shape `[32, 64, 56, 56]` (`6,422,528` elements; `Pool2D` outputs `[32, 64, 28, 28]` with `3×3` stride 2 pad 1).

### 1. Paired FP32 vs FP16 Resident Coalesced Benchmarks (10 Dispatches / `Scope`, `NN-29`)

Command:
```bash
CGO_ENABLED=1 GOWORK=off go test -run=^$ -bench='Benchmark_FP32vsFP16VisionOpsResidentMetal' -benchtime=1s -count=5 -tags=metal ./gpu
```

| Operation | Shape | FP32 Median (`ms/disp`) | FP32 BW | FP16 Median (`ms/disp`) | FP16 BW | FP16 Speedup | Activation Memory |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ReLU` | `[32, 64, 56, 56]` | `0.6790 ms` | `75.67 GB/s` | `0.3477 ms` | `73.88 GB/s` | **1.95×** | `-50%` |
| `Clip` (`[0, 6]`) | `[32, 64, 56, 56]` | `0.6356 ms` | `80.83 GB/s` | `0.3330 ms` | `77.16 GB/s` | **1.91×** | `-50%` |
| `LeakyReLU` (`0.1`) | `[32, 64, 56, 56]` | `0.6416 ms` | `80.09 GB/s` | `0.3318 ms` | `77.42 GB/s` | **1.93×** | `-50%` |
| `Add` | `[32, 64, 56, 56]` | `0.9372 ms` | `82.23 GB/s` | `0.4895 ms` | `78.72 GB/s` | **1.91×** | `-50%` |
| `BatchNorm` | `[32, 64, 56, 56]` | `0.6594 ms` | `77.92 GB/s` | `0.3386 ms` | `75.87 GB/s` | **1.95×** | `-50%` |
| `MaxPool2D` | `[32, 64, 56, 56] -> [32, 64, 28, 28]` | `0.4579 ms` | `70.14 GB/s` | `0.2944 ms` | `54.53 GB/s` | **1.56×** | `-50%` |
| `AvgPool2D` | `[32, 64, 56, 56] -> [32, 64, 28, 28]` | `0.4600 ms` | `69.81 GB/s` | `0.2971 ms` | `54.05 GB/s` | **1.55×** | `-50%` |

### 2. Isolated 1-Dispatch Benchmarks (`NewScope -> Encode -> Submit -> Wait -> Close`)

Command:
```bash
CGO_ENABLED=1 GOWORK=off go test -run=^$ -bench='Benchmark_CastMetal|Benchmark_FP32vsFP16VisionOpsMetal' -benchtime=1s -count=5 -tags=metal ./gpu
```

#### `Scope.Cast` (`[32, 64, 56, 56]`, 6,422,528 elements)

| Conversion | Total Traffic | Median Latency | Min–Max Latency | Effective BW | Allocs / Op |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Float32 -> Float16` | `38.54 MB` | `0.7924 ms` | `0.7258–0.9524 ms` | `48.63 GB/s` | `528 B / 8` |
| `Float16 -> Float32` | `38.54 MB` | `0.7576 ms` | `0.7355–0.8223 ms` | `50.86 GB/s` | `528 B / 8` |
| `Float32 -> BFloat16` | `38.54 MB` | `0.7371 ms` | `0.7223–0.7779 ms` | `52.28 GB/s` | `528 B / 8` |
| `BFloat16 -> Float32` | `38.54 MB` | `0.7599 ms` | `0.7355–0.9761 ms` | `50.71 GB/s` | `528 B / 8` |
| `Float16 -> BFloat16` | `25.69 MB` | `0.5353 ms` | `0.5331–0.5857 ms` | `47.99 GB/s` | `528 B / 8` |
| `BFloat16 -> Float16` | `25.69 MB` | `0.5439 ms` | `0.5336–0.7926 ms` | `47.24 GB/s` | `528 B / 8` |
| `Float16 -> Float16` (Blit) | `25.69 MB` | `0.7573 ms` | `0.6314–0.7912 ms` | `33.92 GB/s` | `528 B / 8` |
| `Float32 -> Float32` (Blit) | `51.38 MB` | `1.081 ms` | `0.9680–1.245 ms` | `47.51 GB/s` | `528 B / 8` |

#### Paired FP32 vs FP16 Isolated 1-Dispatch (Includes Per-Submit Overhead)

| Operation | FP32 Median | FP32 BW | FP16 Median | FP16 BW | Isolated Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| `ReLU` | `1.049 ms` | `48.96 GB/s` | `0.6192 ms` | `41.49 GB/s` | **1.69×** |
| `Clip` (`[0, 6]`) | `0.9855 ms` | `52.14 GB/s` | `0.6696 ms` | `38.37 GB/s` | **1.47×** |
| `LeakyReLU` (`0.1`) | `0.9668 ms` | `53.15 GB/s` | `0.6661 ms` | `38.57 GB/s` | **1.45×** |
| `Add` | `1.191 ms` | `64.70 GB/s` | `0.8394 ms` | `45.91 GB/s` | **1.42×** |
| `BatchNorm` | `1.030 ms` | `49.89 GB/s` | `0.8770 ms` | `29.29 GB/s` | **1.17×** |
| `MaxPool2D` | `0.8555 ms` | `37.54 GB/s` | `0.8187 ms` | `19.61 GB/s` | **1.04×** |
| `AvgPool2D` | `0.8334 ms` | `38.53 GB/s` | `0.8551 ms` | `18.78 GB/s` | **0.97×** |

*Note:* Isolated 1-dispatch runs pay ~0.25–0.35 ms fixed command-buffer submission/wait overhead on every call, which dominates 16 MB FP16 `Pool2D` dispatches. In resident multi-op scopes (Table 1 above, matching real CNN execution), `NN-29` encoder coalescing amortizes submission overhead and exposes the full **1.55×–1.95×** FP16 speedup.

---

## Handoff Notes for NN-38 (`Float16` `Scope.Conv2D`)

- Every non-`Conv2D` Vision op (`Cast`, `ReLU`, `Clip`, `LeakyReLU`, `Add`, `BatchNorm`, `MaxPool2D`, `AvgPool2D`, `Concat`, `Transpose`, `Tensor.View`) now supports `Float16` activations end-to-end inside a single coalesced `gpu.Scope`.
- In `NN-38`, extending `Scope.Conv2D` (`1×1`, implicit-GEMM, and direct/depthwise) to accept `Float16` `input` + `destination` (with `Float16` weights and optional `Float16`/`Float32` bias, FP32 accumulation, `fastMathEnabled = NO`) completes 100% `Float16` CNN residency and enables end-to-end `Cast -> 11-op FP16 ResNet bottleneck -> Cast` benchmarking vs FP32.
