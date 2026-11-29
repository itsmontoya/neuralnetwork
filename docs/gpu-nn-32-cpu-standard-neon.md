# NN-32: ARM64 NEON & Cache-Blocked Acceleration for `internal/float32product.Standard`

## Overview

`NN-32` accelerates `internal/float32product.Standard` (used by dynamic `tensor.MatMulInto`, `tensor.GemmInto(transA=false, transB=false)`, 3D/4D batched attention matmuls, and `matrix` pure-CPU multiplication) using ARMv8.0 NEON register-blocked broadcast-FMA microkernels, K-blocked cache tiling with a zero-heap-allocation stack panel, and cache-line-aligned multi-core dispatch.

All existing `RightTranspose`, `LeftTranspose`, `BothTranspose`, `PreparedRightTranspose`, `purego`, `CGO_ENABLED=0`, Linux `amd64`, and Metal GPU paths remain unchanged.

## Kernel & Blocking Design

- **ARMv8.0 NEON compliance (`GOARM64=v8.0`):** Uses only baseline ARMv8.0 NEON instructions (`VLD1`, `VST1`, `VEOR`, `VDUP`, `VFMLA`, `FMOVS`). Verified with `GOARM64=v8.0`.
- **Register-blocked broadcast-FMA microkernels (`internal/float32product/standard_arm64.s`, `//go:build arm64 && !purego && !race`):**
  - `standardTile16ARM64`: `4×16` register-blocked tile (16 accumulator vectors `V0..V15`, 4 contiguous right vectors `V16..V19`, 4-way K-unrolled left loads `V20..V23`, broadcasts `V24..V27`) with dedicated `1..4` row paths and exact `kc % 4` tail handling.
  - `standardTile8ARM64` (`4×8`) and `standardTile4ARM64` (`4×4`) handle column remainders before the scalar `1..3`-column tail.
  - Because `right[k, c:c+16]` is already contiguous in row-major `Standard`, zero dynamic transpose allocation is needed.
- **Ascending-K accumulation & stack-packed right panel (`internal/float32product/standard.go`):**
  - Contraction is blocked in chunks of `kc = 64` in strict ascending `k = 0..inner-1` order: `k0 == 0` initializes accumulators to `+0.0` (overwriting destination directly without reading initial `NaN`s); `k0 > 0` loads partial outputs and continues accumulating with `VFMLA`.
  - When `rows >= 8 && cols >= 256`, each `kc × 16` right panel (`4 KiB`) is copied into a stack-resident `[64 * 16]float32` array (verified non-escaping via `-gcflags=-m`) so the `4×16` microkernel streams contiguously from L1D without power-of-2 L1D set-associativity conflicts.
  - For `rows < 8` or `cols < 256` (including `M == 1` and 4D attention tiles), the microkernel reads `right` directly with zero packing overhead.
- **Multi-core dispatch:**
  - Splits columns in `32`-float (`128`-byte, 1 Apple Silicon cache line) chunks when `rows * inner * cols >= 524,288` (`1 << 19`) and at least 2 column chunks exist (zero false sharing; accelerates both `M == 1` and `M > 1` wide projections).
  - Falls back to `4`-row-aligned row-splitting when `cols < 64` and `rows >= 8` above the work threshold.
  - Small per-head attention tiles (`32×64×32`, `32×32×64` = `65,536` MACs) stay serial with zero goroutine overhead.
- **Portable Go / `purego` / `-race` fallback (`internal/float32product/standard_generic.go`, `//go:build !arm64 || purego || race`):**
  - Shares the same cache-blocked and parallel orchestration in `standard.go` with portable Go tile loops.

## Paired Apple M3 CPU Benchmarks

Hardware: Apple M3 (8 cores: 4P + 4E), macOS `darwin/arm64`, `go1.27.3`.  
Commands (`-benchtime=500ms -count=5 -benchmem`, median of 5 runs; raw logs in `.benchmarks/gpu-nn-32/run1/`):
- 1T: `CGO_ENABLED=0 GOWORK=off GOMAXPROCS=1 go test -run=^$ -bench=^Benchmark_MatMulInto$ -benchmem -benchtime=500ms -count=5 ./tensor`
- MT: `CGO_ENABLED=0 GOWORK=off GOMAXPROCS=8 go test -run=^$ -bench=^Benchmark_MatMulInto$ -benchmem -benchtime=500ms -count=5 ./tensor`

### `tensor.MatMulInto` — Single-Threaded (`GOMAXPROCS=1`)

| Shape | Before (ms/op) | After (ms/op) | Speedup | Effective GFLOP/s | Before `B/op` (`allocs`) | After `B/op` (`allocs`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `M1_1024x4096` (`[1,1024]×[1024,4096]`) | 2.1712 | 0.4009 | **5.42×** | 20.9 | 16,480 B (3) | 16,480 B (3) |
| `M32_1024x4096` (`[32,1024]×[1024,4096]`) | 69.5066 | 4.1931 | **16.58×** | 64.0 | 524,384 B (3) | 524,384 B (3) |
| `M32_512x512` (`[32,512]×[512,512]`) | 4.3479 | 0.2185 | **19.90×** | 76.8 | 65,632 B (3) | 65,632 B (3) |
| `AttnQK_4x8x32x64x32` (`[4,8,32,64]×[4,8,64,32]`) | 1.1584 | 0.0570 | **20.32×** | 73.6 | 131,248 B (7) | 131,248 B (7) |
| `AttnSV_4x8x32x32x64` (`[4,8,32,32]×[4,8,32,64]`) | 1.2438 | 0.0658 | **18.90×** | 63.7 | 262,320 B (7) | 262,320 B (7) |

### `tensor.MatMulInto` — Multi-Threaded (`GOMAXPROCS=8`)

| Shape | Before (ms/op) | After (ms/op) | Speedup | Effective GFLOP/s | Before `B/op` (`allocs`) | After `B/op` (`allocs`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `M1_1024x4096` (`[1,1024]×[1024,4096]`) | 2.2486 | 0.1837 | **12.24×** | 45.7 | 16,480 B (3) | 17,392 B (11) |
| `M32_1024x4096` (`[32,1024]×[1024,4096]`) | 71.5477 | 0.9670 | **73.99×** | 277.6 | 524,384 B (3) | 525,297 B (11) |
| `M32_512x512` (`[32,512]×[512,512]`) | 4.4533 | 0.0839 | **53.07×** | 199.9 | 65,632 B (3) | 66,545 B (11) |
| `AttnQK_4x8x32x64x32` (`[4,8,32,64]×[4,8,64,32]`) | 1.1587 | 0.0579 | **20.03×** | 72.5 | 131,248 B (7) | 131,248 B (7) |
| `AttnSV_4x8x32x32x64` (`[4,8,32,32]×[4,8,32,64]`) | 1.2166 | 0.0686 | **17.75×** | 61.2 | 262,320 B (7) | 262,321 B (7) |

> Note: In `GOMAXPROCS=8`, the `+912 B/op (+8 allocs)` on large 2D shapes is solely the `sync.WaitGroup` + 7 worker goroutine launch thunks (matching `right_transpose_parallel.go`); the NEON microkernels and `4 KiB` stack panel perform **0 heap allocations**.

### Direct `internal/float32product.Standard` (`BenchmarkStandard`)

| Shape | 1T (ms/op) | 1T GFLOP/s | 1T `B/op` (`allocs`) | MT-8 (ms/op) | MT-8 GFLOP/s | MT-8 `B/op` (`allocs`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `M1_1024x4096` | 0.4309 | 19.5 | 0 B (0) | 0.1801 | 46.6 | 912 B (8) |
| `M32_1024x4096` | 4.0961 | 65.5 | 0 B (0) | 0.9243 | 290.4 | 912 B (8) |
| `M32_512x512` | 0.2146 | 78.2 | 0 B (0) | 0.0792 | 211.8 | 912 B (8) |
| `AttnQK_32x64x32` | 0.0016 | 84.5 | 0 B (0) | 0.0015 | 84.6 | 0 B (0) |
| `AttnSV_32x32x64` | 0.0016 | 80.8 | 0 B (0) | 0.0016 | 80.8 | 0 B (0) |

## Numerical Verification (Independent FP64 Reference)

Verified in `internal/float32product/standard_test.go` and `tensor/standard_matmul_test.go` across all required dimensions (`0, 1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 31, 32, 33, 64, 65, 128, 257, 512`), special IEEE-754 values (`NaN`, `±Inf`, `0*Inf`, `Inf-Inf`, `-0.0`, subnormals), ascending-K cancellation, `tensor.MatMulInto` (2D/3D/4D + broadcast batch), `tensor.GemmInto(transA=0, transB=0)`, and `-race` concurrent callers.

| Shape | Elements | p50 Abs Err | p95 Abs Err | p99 Abs Err | Max Abs Err |
| --- | ---: | ---: | ---: | ---: | ---: |
| `M1_1024x4096` | 4,096 | `5.61e-07` | `1.76e-06` | `2.45e-06` | `2.57e-06` |
| `M32_512x512` | 16,384 | `2.43e-07` | `9.62e-07` | `1.81e-06` | `5.05e-06` |
| `Odd_17x257x257` | 4,369 | `1.01e-07` | `3.68e-07` | `6.44e-07` | `1.03e-06` |
| `AttnQK_32x64x32` | 1,024 | `4.48e-08` | `1.85e-07` | `2.65e-07` | `4.11e-07` |
| `AttnSV_32x32x64` | 2,048 | `1.66e-08` | `6.40e-08` | `9.39e-08` | `1.63e-07` |
