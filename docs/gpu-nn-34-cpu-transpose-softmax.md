# NN-34: Fast CPU `tensor.TransposeInto` & Contiguous `tensor.SoftmaxInto`

## Overview

`NN-34` accelerates CPU `tensor.TransposeInto` (`Float32` and `Int64`) and `tensor.SoftmaxInto` (`Float32`) in `tensor/transpose.go` and `tensor/softmax.go` with zero public API changes, **0 B/op (0 allocs/op)** for ranks `<= 8`, and exact bit/numerical parity.

All existing validation contracts, error preservation guarantees, `purego`, `CGO_ENABLED=0`, Linux `amd64`, and Metal GPU paths remain unchanged.

## Optimization Design

### `tensor/transpose.go` (`Float32` & `Int64`)

1. **Zero-allocation stack planning (`planTransposeInto` & `reduceTransposePlan`):**
   - For `rank <= 8`, axis normalization, output shape validation, unit-dimension squeezing, and adjacent-axis coalescing run entirely on stack-resident fixed arrays (`0 B/op, 0 allocs/op`, down from `80–160 B/op, 5 allocs/op`), falling back cleanly to heap slices for `rank > 8`.
   - `reduceTransposePlan` removes size-1 dimensions and merges adjacent axes that remain consecutive and ordered in the permutation before dispatching.
2. **Identity / effective-identity fast path (`reducedRank <= 1`):**
   - Copies directly with Go's `copy(dst, src)` (covers both exact `perm[i] == i` and unit-dimension-only permutations).
3. **Cache-blocked batched last-2-axes fast path (`transposeBatched2D`):**
   - Handles 2D `[R, C] → [C, R]` and batched `[outer, R, C] → [outer, C, R]` (including `[4, 8, 32, 64]` with `perm [0, 1, 3, 2]` after coalescing `[4, 8]` into `outer = 32`) using a `16×16` tiled loop with zero integer division/modulo.
4. **Trailing contiguous-suffix fast path (`transposeBatched2DChunked` & `transposeOdometerChunked`):**
   - When trailing axes remain untouched (`reducedPerm[reducedRank-1] == reducedRank-1`, e.g., `[B, S, H, D] ↔ [B, H, S, D]` with `D = 64`), copies contiguous `suffixLen`-element chunks via `copy()` instead of per-element indexing.
5. **General odometer fallback (`transposeOdometer`):**
   - Replaces per-element `index / stride % dim` with an incremental coordinate odometer (zero div/mod, unit-stride inner writes) for arbitrary permutations.

### `tensor/softmax.go` (`Float32`)

1. **Contiguous last-axis fast path (`innerSize == 1`, `softmaxContiguousFloat32Into`):**
   - Slices each row directly (`srcRow = input[base : base+axisSize]`, `dstRow = destination[base : base+axisSize]`) with zero stride multiplication, computes row maximum, evaluates shifted exponentials and their sum in `softmaxExpRowFloat32`, and scales once by `invSum = 1 / sum`.
2. **Cache-friendly chunked strided path (`innerSize > 1`, `softmaxStridedFloat32Into`):**
   - Processes `innerSize` in stack-resident `64`-element chunks (`[64]float32` `maxBuf`/`sumBuf`, `0 B/op`) so all three passes (max, exp+sum, reciprocal scale) read and write contiguously along `inner`.
3. **Fast non-positive float32 exponential (`softmaxExpRowFloat32` / `softmaxExpChunkFloat32`):**
   - Since `diff = x - maximum <= 0` for all finite softmax inputs, `diff <= -104.0` short-circuits to exact `+0.0`, non-finite/positive edge cases fall back to `f32.Exp`, and `-104.0 < diff <= 0` uses float64 range reduction (`k = int64(x/ln2 - 0.5)`) with a degree-7 Estrin polynomial (`< 1 ULP` of float32, max FP64 error `<= 1.51e-7` across all tested shapes).

## Paired Apple M3 CPU Benchmarks

Hardware: Apple M3 (8 cores: 4P + 4E), macOS `darwin/arm64`, `go1.27.3`.  
Commands (`-benchtime=500ms -count=5 -benchmem`, median of 5 runs; raw logs in `.benchmarks/gpu-nn-34/run1/`):
- 1T: `CGO_ENABLED=0 GOWORK=off GOMAXPROCS=1 go test -run=^$ -bench='^Benchmark_(TransposeInto|SoftmaxInto)$' -benchmem -benchtime=500ms -count=5 ./tensor`
- MT: `CGO_ENABLED=0 GOWORK=off GOMAXPROCS=8 go test -run=^$ -bench='^Benchmark_(TransposeInto|SoftmaxInto)$' -benchmem -benchtime=500ms -count=5 ./tensor`

### Single-Threaded (`GOMAXPROCS=1`)

| Benchmark | Before (µs/op) | After (µs/op) | Speedup | Before `B/op` (`allocs`) | After `B/op` (`allocs`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `TransposeInto/AttnKT_4x8x32x64_0132` | 265.699 | 39.415 | **6.74×** | 160 B (5) | 0 B (0) |
| `TransposeInto/AttnToHeads_4x32x8x64_0213` | 272.978 | 6.650 | **41.05×** | 160 B (5) | 0 B (0) |
| `TransposeInto/AttnFromHeads_4x8x32x64_0213` | 279.298 | 6.675 | **41.84×** | 160 B (5) | 0 B (0) |
| `TransposeInto/Mat2D_512x2048_10` | 2,650.632 | 625.645 | **4.24×** | 80 B (5) | 0 B (0) |
| `TransposeInto/Identity_4x8x32x64_0123` | 274.225 | 3.481 | **78.78×** | 160 B (5) | 0 B (0) |
| `SoftmaxInto/AttnScores_4x8x32x32_axisM1` | 256.119 | 78.000 | **3.28×** | 0 B (0) | 0 B (0) |
| `SoftmaxInto/Batch_32x512_axisM1` | 128.604 | 47.733 | **2.69×** | 0 B (0) | 0 B (0) |
| `SoftmaxInto/Strided_4x32x8x64_axis2` | 468.891 | 176.486 | **2.66×** | 0 B (0) | 0 B (0) |

### Multi-Threaded (`GOMAXPROCS=8`)

| Benchmark | Before (µs/op) | After (µs/op) | Speedup | Before `B/op` (`allocs`) | After `B/op` (`allocs`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `TransposeInto/AttnKT_4x8x32x64_0132` | 275.737 | 39.779 | **6.93×** | 160 B (5) | 0 B (0) |
| `TransposeInto/AttnToHeads_4x32x8x64_0213` | 277.662 | 6.738 | **41.21×** | 160 B (5) | 0 B (0) |
| `TransposeInto/AttnFromHeads_4x8x32x64_0213` | 279.792 | 6.762 | **41.38×** | 160 B (5) | 0 B (0) |
| `TransposeInto/Mat2D_512x2048_10` | 2,701.339 | 630.633 | **4.28×** | 80 B (5) | 0 B (0) |
| `TransposeInto/Identity_4x8x32x64_0123` | 277.093 | 3.754 | **73.81×** | 160 B (5) | 0 B (0) |
| `SoftmaxInto/AttnScores_4x8x32x32_axisM1` | 262.735 | 78.833 | **3.33×** | 0 B (0) | 0 B (0) |
| `SoftmaxInto/Batch_32x512_axisM1` | 131.005 | 48.314 | **2.71×** | 0 B (0) | 0 B (0) |
| `SoftmaxInto/Strided_4x32x8x64_axis2` | 472.886 | 177.216 | **2.67×** | 0 B (0) | 0 B (0) |

## Verification Summary

- **`TransposeInto` (`tensor/transpose_softmax_test.go`, `tensor/transform_test.go`):**
  - Bit-exact (`math.Float32bits` and exact `int64`) parity across all 24 rank-4 permutations, ranks 0–6 & rank 9 heap fallback, odd/prime shapes, unit-dim coalescing, empty tensors, negative axes, special IEEE-754 payloads (`±0.0`, subnormals, `±Inf`, quiet/signaling `NaN` bit patterns), and 8-worker `-race` concurrency.
- **`SoftmaxInto` (`tensor/transpose_softmax_test.go`, `tensor/activation_test.go`):**
  - Independent FP64 parity across 1D–4D contiguous and strided shapes (including `innerSize = 63, 64, 65, 130` chunk boundaries, `±1e6` offsets, and underflow boundaries) with max absolute error `<= 1.513e-7` (`5.591e-8` on `[4, 8, 32, 32]`, `5.022e-9` on `[32, 512]`, `1.513e-7` on `[4, 32, 8, 64] axis=2`).
  - Exact preservation of `NaN`, `+Inf`, all-`-Inf`, mixed `-Inf` (`+0.0` zero bits), empty tensors, and existing 38 checked-in activation fixtures.
