# NN-36: `Scope.Clip` & `Scope.LeakyReLU` Report

**Task:** NN-36 (`gpu-nn-36`, based on `v0.19.0` @ `2fddfdc822c40009c169655bb7252601462fae71`)  
**Hardware:** Apple M3 (`darwin/arm64`, Metal, `CGO_ENABLED=1`)  
**Raw benchmark logs:** `.benchmarks/gpu-nn-36/run2/bench.txt` (gitignored)

---

## Exported API Summary

- `(*Scope).Clip(input, destination *Tensor, minVal, maxVal float32) (err error)`  
  Records elementwise FP32 clamping `min(max(input, minVal), maxVal)` into `destination` while propagating `NaN` inputs. Follows the `Float32`, identical-shape, `count <= math.MaxUint32`, same-device, and storage-level `Tensor.View` non-aliasing rules of `Scope.Scale`. Accepts `-Inf` for `minVal` and `+Inf` for `maxVal` (representing unbounded ONNX `Clip` bounds), and rejects `NaN` bounds or `minVal > maxVal` with `ErrInvalid`.
- `(*Scope).LeakyReLU(input, destination *Tensor, alpha float32) (err error)`  
  Records elementwise FP32 leaky rectified linear activation `(x > 0 ? x : x * alpha)` into `destination` while propagating `NaN` inputs. Follows the `Float32`, identical-shape, `count <= math.MaxUint32`, same-device, and storage-level `Tensor.View` non-aliasing rules of `Scope.Scale`. Requires finite `alpha` (including `0`, `-0`, and negative values) and rejects `NaN` or `±Inf` `alpha` with `ErrInvalid`.

### Metal Kernel Design (`NN-29` Encoder Coalescing Preserved)

- Added `nn_tensor_clip` and `nn_tensor_leaky_relu` to `internal/device/elementwise_metal_source.h`, compiled lazily via `nnMetalTensorElementwiseOnce` (`pthread_once`) with `[options setFastMathEnabled:NO]`.
- Both `nn_metal_scope_encode_tensor_clip` and `nn_metal_scope_encode_tensor_leaky_relu` in `internal/device/metal_backend.m` acquire the coalesced `MTLComputeCommandEncoder` via `nn_metal_scope_compute_encoder` and do **not** call `[encoder endEncoding]`, keeping consecutive compute dispatches within a `Scope` in a single encoder.
- Buffer bindings: `input` at `[[buffer(0)]]`, `result` at `[[buffer(1)]]`, and scalar parameters (`minVal`/`maxVal` or `alpha`) via `setBytes`.

---

## Numerical Verification Against Independent FP64 References

Verified in `gpu/clip_leaky_relu_metal_test.go` across 11 shapes (1D–4D, odd/prime widths `1, 3, 17, 31, 32, 33`, `[2, 64]`, `[3, 5, 17]`, `[1, 257]`, `[2, 2, 4, 33]`, `[4096]`), edge values (`0`, `-0.0`, subnormals, `±MaxFloat32`, `±Inf`, `NaN`), view-alias rejection, coalesced multi-op chaining (`Scale -> LeakyReLU -> Clip -> Add -> Clip`), `METAL_DEVICE_WRAPPER_TYPE=1` Metal API validation, and 8-worker `-race -tags=metal` stress with zero native resource leaks (`ResourceSnapshot`):

| Operation | Configuration (`[4096]`) | Finite Points | p50 Abs Err | p95 Abs Err | p99 Abs Err | Max Abs Err | Max Rel Err | Notes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `Scope.Clip` | `ReLU6` (`min=0, max=6`) | 4,095 | `0` | `0` | `0` | `1e-40` | `0` | Bit-exact on normals/specials; FTZ on subnormals |
| `Scope.Clip` | `min=-Inf, max=6` | 4,094 | `0` | `0` | `0` | `0` | `0` | Unbounded lower bound |
| `Scope.Clip` | `min=0, max=+Inf` | 4,094 | `0` | `0` | `0` | `1e-40` | `0` | Unbounded upper bound |
| `Scope.Clip` | `min=-Inf, max=+Inf` | 4,093 | `0` | `0` | `0` | `0` | `0` | Identity pass-through |
| `Scope.Clip` | `min=2.5, max=2.5` | 4,095 | `0` | `0` | `0` | `0` | `0` | Equal bounds |
| `Scope.Clip` | `min=-5, max=-1` | 4,095 | `0` | `0` | `0` | `0` | `0` | Negative range |
| `Scope.Clip` | `min=-1, max=1` | 4,095 | `0` | `0` | `0` | `0` | `0` | Preserves `-0.0` bits inside open bounds |
| `Scope.LeakyReLU` | `alpha=0` / `alpha=-0` | 4,093 | `0` | `0` | `0` | `1e-40` | `0` | `-Inf * 0 -> NaN` (IEEE-754) |
| `Scope.LeakyReLU` | `alpha=0.01` | 4,093 | `0` | `2.72e-09` | `3.49e-09` | `1.14e+29` | `5.86e-08` | Max abs at `±MaxFloat32 * 0.01` (`<= 1e-6` rel) |
| `Scope.LeakyReLU` | `alpha=0.2` | 4,093 | `0` | `4.79e-08` | `5.41e-08` | `1.01e+30` | `5.56e-08` | `<= 1e-6` rel |
| `Scope.LeakyReLU` | `alpha=1.0` | 4,093 | `0` | `0` | `0` | `1e-40` | `0` | `<= 1e-6` rel |
| `Scope.LeakyReLU` | `alpha=-0.5` | 4,093 | `0` | `0` | `0` | `1e-40` | `0` | `-Inf * (-0.5) -> +Inf` |
| `Scope.LeakyReLU` | `alpha=2.0` | 4,092 | `0` | `0` | `0` | `2e-40` | `0` | `±MaxFloat32 * 2 -> ±Inf` |

---

## Apple M3 Benchmark Results

Command:
```bash
CGO_ENABLED=1 GOWORK=off go test -run=^$ -bench='Benchmark_ClipAndLeakyReLUMetal' -benchtime=1s -count=5 -tags=metal ./gpu
```

Median of 5 runs (`[32, 64, 56, 56]`, `6,422,528` FP32 elements = `51.38 MB` total read+write, isolated 1-dispatch `NewScope -> Encode -> Submit -> Wait -> Close`), paired against `Scope.ReLU` and `Scope.Scale`:

| Benchmark | Shape | Elements | Median Latency | Min–Max Latency | Effective BW | Allocs / Op |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `Scope.ReLU` (baseline) | `[32, 64, 56, 56]` | 6,422,528 | `0.9045 ms` | `0.8716–0.9840 ms` | `56.80 GB/s` | `528 B / 8` |
| `Scope.Scale` (baseline) | `[32, 64, 56, 56]` | 6,422,528 | `0.9439 ms` | `0.9150–0.9965 ms` | `54.43 GB/s` | `528 B / 8` |
| `Scope.Clip` (`ReLU6` `[0, 6]`) | `[32, 64, 56, 56]` | 6,422,528 | `1.013 ms` | `0.9890–1.054 ms` | `50.72 GB/s` | `528 B / 8` |
| `Scope.LeakyReLU` (`alpha=0.1`) | `[32, 64, 56, 56]` | 6,422,528 | `0.8927 ms` | `0.8755–0.9381 ms` | `57.56 GB/s` | `528 B / 8` |

---

## Handoff Notes for NN-37 (`Scope.Cast` & `Float16` Vision Activations)

- `Scope.Clip(input, destination *Tensor, minVal, maxVal float32) error` and `Scope.LeakyReLU(input, destination *Tensor, alpha float32) error` currently require `Float32` `input` and `destination` via `acquireUnaryFloat32` in `gpu/scope.go`.
- In `NN-37`, when extending `Scope.ReLU`, `Scope.Clip`, and `Scope.LeakyReLU` to accept matching `Float16` `input` and `destination`, preserve the existing `Float32` kernels (`nn_tensor_relu`, `nn_tensor_clip`, `nn_tensor_leaky_relu`) and their validation rules untouched, and add separate `Float16` compute kernels (accumulating/comparing in FP32 and converting to `half` on store) compiled lazily with `[options setFastMathEnabled:NO]` via `nn_metal_scope_compute_encoder`.
