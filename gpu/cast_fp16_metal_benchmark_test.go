//go:build darwin && arm64 && cgo && metal && !purego

package gpu

import (
	"context"
	"testing"
	"time"
)

// Benchmark_CastMetal measures isolated Scope.Cast latency and effective
// memory bandwidth on Apple Silicon Metal across [32, 64, 56, 56] for all
// cross-dtype pairs and matching-dtype blit fast paths.
func Benchmark_CastMetal(b *testing.B) {
	var cases = []struct {
		name     string
		srcDType DType
		dstDType DType
	}{
		{name: "F32_to_F16", srcDType: Float32, dstDType: Float16},
		{name: "F16_to_F32", srcDType: Float16, dstDType: Float32},
		{name: "F32_to_BF16", srcDType: Float32, dstDType: BFloat16},
		{name: "BF16_to_F32", srcDType: BFloat16, dstDType: Float32},
		{name: "F16_to_BF16", srcDType: Float16, dstDType: BFloat16},
		{name: "BF16_to_F16", srcDType: BFloat16, dstDType: Float16},
		{name: "F16_to_F16_Blit", srcDType: Float16, dstDType: Float16},
		{name: "F32_to_F32_Blit", srcDType: Float32, dstDType: Float32},
	}

	var shape = []int64{32, 64, 56, 56}
	for _, tc := range cases {
		b.Run(tc.name, func(b *testing.B) {
			var (
				dev        = requireMetalDevice(b)
				ctx        = context.Background()
				src        = requireTensorWithDType(b, dev, tc.srcDType, shape...)
				dst        = requireTensorWithDType(b, dev, tc.dstDType, shape...)
				count      = int64(src.state.storage.count)
				totalBytes = float64(src.Bytes() + dst.Bytes())
				data       = attentionValues(count, 370, 1)
			)
			requireError(b, src.UploadFloat32As(data), nil)

			runOnce := func() (elapsed time.Duration) {
				var (
					start      = time.Now()
					scope, err = dev.NewScope()
				)
				requireError(b, err, nil)
				defer scope.Close()
				requireError(b, scope.Cast(src, dst), nil)
				requireError(b, scope.Submit(ctx), nil)
				requireError(b, scope.Wait(ctx), nil)
				requireError(b, scope.Close(), nil)
				return time.Since(start)
			}
			for range 3 {
				runOnce()
			}

			var total time.Duration
			b.ReportAllocs()
			b.ResetTimer()
			for b.Loop() {
				total += runOnce()
			}
			b.StopTimer()
			var (
				ms       = float64(total.Nanoseconds()) / float64(b.N) / 1e6
				gbPerSec = (totalBytes / 1e9) / (ms / 1e3)
			)
			b.ReportMetric(ms, "ms/op")
			b.ReportMetric(gbPerSec, "GB/s")
		})
	}
}

// Benchmark_FP32vsFP16VisionOpsMetal measures paired FP32 vs FP16 latency and
// effective memory bandwidth on Apple Silicon Metal for ReLU, Clip, LeakyReLU,
// Add, BatchNorm, MaxPool2D, and AvgPool2D over ResNet-50 [32, 64, 56, 56].
func Benchmark_FP32vsFP16VisionOpsMetal(b *testing.B) {
	var (
		shape    = []int64{32, 64, 56, 56}
		poolCfg  = Pool2DConfig{Kernel: [2]int64{3, 3}, Strides: [2]int64{2, 2}, Pads: [4]int64{1, 1, 1, 1}, Dilations: [2]int64{1, 1}}
		poolOut  = []int64{32, 64, 28, 28}
		dtypes   = []DType{Float32, Float16}
		channels = int64(64)
	)

	type opCase struct {
		name     string
		outShape []int64
		twoIn    bool
		bn       bool
		encode   func(s *Scope, a, bIn, dst, bnScale, bnBias, bnMean, bnVar *Tensor) error
	}
	var ops = []opCase{
		{
			name:     "ReLU",
			outShape: shape,
			encode: func(s *Scope, a, _, dst, _, _, _, _ *Tensor) error {
				return s.ReLU(a, dst)
			},
		},
		{
			name:     "Clip",
			outShape: shape,
			encode: func(s *Scope, a, _, dst, _, _, _, _ *Tensor) error {
				return s.Clip(a, dst, 0, 6)
			},
		},
		{
			name:     "LeakyReLU",
			outShape: shape,
			encode: func(s *Scope, a, _, dst, _, _, _, _ *Tensor) error {
				return s.LeakyReLU(a, dst, 0.1)
			},
		},
		{
			name:     "Add",
			outShape: shape,
			twoIn:    true,
			encode: func(s *Scope, a, bIn, dst, _, _, _, _ *Tensor) error {
				return s.Add(a, bIn, dst)
			},
		},
		{
			name:     "BatchNorm",
			outShape: shape,
			bn:       true,
			encode: func(s *Scope, a, _, dst, bnScale, bnBias, bnMean, bnVar *Tensor) error {
				return s.BatchNorm(a, bnScale, bnBias, bnMean, bnVar, dst, 1e-5)
			},
		},
		{
			name:     "MaxPool2D",
			outShape: poolOut,
			encode: func(s *Scope, a, _, dst, _, _, _, _ *Tensor) error {
				return s.MaxPool2D(a, dst, poolCfg)
			},
		},
		{
			name:     "AvgPool2D",
			outShape: poolOut,
			encode: func(s *Scope, a, _, dst, _, _, _, _ *Tensor) error {
				return s.AvgPool2D(a, dst, poolCfg)
			},
		},
	}

	for _, op := range ops {
		for _, dtype := range dtypes {
			b.Run(op.name+"/"+dtype.String(), func(b *testing.B) {
				var (
					dev     = requireMetalDevice(b)
					ctx     = context.Background()
					inA     = requireTensorWithDType(b, dev, dtype, shape...)
					dst     = requireTensorWithDType(b, dev, dtype, op.outShape...)
					count   = int64(inA.state.storage.count)
					dataA   = attentionValues(count, 371, 1)
					inB     *Tensor
					bnScale *Tensor
					bnBias  *Tensor
					bnMean  *Tensor
					bnVar   *Tensor
				)
				requireError(b, inA.UploadFloat32As(dataA), nil)
				var totalBytes = float64(inA.Bytes() + dst.Bytes())
				if op.twoIn {
					inB = requireTensorWithDType(b, dev, dtype, shape...)
					requireError(b, inB.UploadFloat32As(attentionValues(count, 372, 1)), nil)
					totalBytes += float64(inB.Bytes())
				}
				if op.bn {
					bnScale = requireTensor(b, dev, channels)
					bnBias = requireTensor(b, dev, channels)
					bnMean = requireTensor(b, dev, channels)
					bnVar = requireTensor(b, dev, channels)
					var (
						ones  = make([]float32, channels)
						zeros = make([]float32, channels)
					)
					for i := range ones {
						ones[i] = 1
					}
					requireError(b, bnScale.Upload(ones), nil)
					requireError(b, bnBias.Upload(zeros), nil)
					requireError(b, bnMean.Upload(zeros), nil)
					requireError(b, bnVar.Upload(ones), nil)
					totalBytes += float64(bnScale.Bytes() * 4)
				}

				runOnce := func() (elapsed time.Duration) {
					var (
						start      = time.Now()
						scope, err = dev.NewScope()
					)
					requireError(b, err, nil)
					defer scope.Close()
					requireError(b, op.encode(scope, inA, inB, dst, bnScale, bnBias, bnMean, bnVar), nil)
					requireError(b, scope.Submit(ctx), nil)
					requireError(b, scope.Wait(ctx), nil)
					requireError(b, scope.Close(), nil)
					return time.Since(start)
				}
				for range 3 {
					runOnce()
				}

				var total time.Duration
				b.ReportAllocs()
				b.ResetTimer()
				for b.Loop() {
					total += runOnce()
				}
				b.StopTimer()
				var (
					ms       = float64(total.Nanoseconds()) / float64(b.N) / 1e6
					gbPerSec = (totalBytes / 1e9) / (ms / 1e3)
				)
				b.ReportMetric(ms, "ms/op")
				b.ReportMetric(gbPerSec, "GB/s")
			})
		}
	}
}

// Benchmark_FP32vsFP16VisionOpsResidentMetal measures coalesced resident
// per-dispatch latency and effective memory bandwidth (10 dispatches per Scope,
// amortizing command-buffer submit/wait overhead as in real NN-29 CNN graphs)
// for Cast, ReLU, Clip, LeakyReLU, Add, BatchNorm, MaxPool2D, and AvgPool2D.
func Benchmark_FP32vsFP16VisionOpsResidentMetal(b *testing.B) {
	const dispatchesPerScope = 10
	var (
		shape    = []int64{32, 64, 56, 56}
		poolCfg  = Pool2DConfig{Kernel: [2]int64{3, 3}, Strides: [2]int64{2, 2}, Pads: [4]int64{1, 1, 1, 1}, Dilations: [2]int64{1, 1}}
		poolOut  = []int64{32, 64, 28, 28}
		dtypes   = []DType{Float32, Float16}
		channels = int64(64)
	)

	type opCase struct {
		name     string
		outShape []int64
		twoIn    bool
		bn       bool
		encode   func(s *Scope, a, bIn, dst, bnScale, bnBias, bnMean, bnVar *Tensor) error
	}
	var ops = []opCase{
		{
			name:     "ReLU",
			outShape: shape,
			encode: func(s *Scope, a, _, dst, _, _, _, _ *Tensor) error {
				return s.ReLU(a, dst)
			},
		},
		{
			name:     "Clip",
			outShape: shape,
			encode: func(s *Scope, a, _, dst, _, _, _, _ *Tensor) error {
				return s.Clip(a, dst, 0, 6)
			},
		},
		{
			name:     "LeakyReLU",
			outShape: shape,
			encode: func(s *Scope, a, _, dst, _, _, _, _ *Tensor) error {
				return s.LeakyReLU(a, dst, 0.1)
			},
		},
		{
			name:     "Add",
			outShape: shape,
			twoIn:    true,
			encode: func(s *Scope, a, bIn, dst, _, _, _, _ *Tensor) error {
				return s.Add(a, bIn, dst)
			},
		},
		{
			name:     "BatchNorm",
			outShape: shape,
			bn:       true,
			encode: func(s *Scope, a, _, dst, bnScale, bnBias, bnMean, bnVar *Tensor) error {
				return s.BatchNorm(a, bnScale, bnBias, bnMean, bnVar, dst, 1e-5)
			},
		},
		{
			name:     "MaxPool2D",
			outShape: poolOut,
			encode: func(s *Scope, a, _, dst, _, _, _, _ *Tensor) error {
				return s.MaxPool2D(a, dst, poolCfg)
			},
		},
		{
			name:     "AvgPool2D",
			outShape: poolOut,
			encode: func(s *Scope, a, _, dst, _, _, _, _ *Tensor) error {
				return s.AvgPool2D(a, dst, poolCfg)
			},
		},
	}

	for _, op := range ops {
		for _, dtype := range dtypes {
			b.Run(op.name+"/"+dtype.String(), func(b *testing.B) {
				var (
					dev     = requireMetalDevice(b)
					ctx     = context.Background()
					inA     = requireTensorWithDType(b, dev, dtype, shape...)
					dst     = requireTensorWithDType(b, dev, dtype, op.outShape...)
					count   = int64(inA.state.storage.count)
					dataA   = attentionValues(count, 373, 1)
					inB     *Tensor
					bnScale *Tensor
					bnBias  *Tensor
					bnMean  *Tensor
					bnVar   *Tensor
				)
				requireError(b, inA.UploadFloat32As(dataA), nil)
				var bytesPerDispatch = float64(inA.Bytes() + dst.Bytes())
				if op.twoIn {
					inB = requireTensorWithDType(b, dev, dtype, shape...)
					requireError(b, inB.UploadFloat32As(attentionValues(count, 374, 1)), nil)
					bytesPerDispatch += float64(inB.Bytes())
				}
				if op.bn {
					bnScale = requireTensor(b, dev, channels)
					bnBias = requireTensor(b, dev, channels)
					bnMean = requireTensor(b, dev, channels)
					bnVar = requireTensor(b, dev, channels)
					var (
						ones  = make([]float32, channels)
						zeros = make([]float32, channels)
					)
					for i := range ones {
						ones[i] = 1
					}
					requireError(b, bnScale.Upload(ones), nil)
					requireError(b, bnBias.Upload(zeros), nil)
					requireError(b, bnMean.Upload(zeros), nil)
					requireError(b, bnVar.Upload(ones), nil)
					bytesPerDispatch += float64(bnScale.Bytes() * 4)
				}

				runBatch := func() (elapsed time.Duration) {
					var (
						start      = time.Now()
						scope, err = dev.NewScope()
					)
					requireError(b, err, nil)
					defer scope.Close()
					for range dispatchesPerScope {
						requireError(b, op.encode(scope, inA, inB, dst, bnScale, bnBias, bnMean, bnVar), nil)
					}
					requireError(b, scope.Submit(ctx), nil)
					requireError(b, scope.Wait(ctx), nil)
					requireError(b, scope.Close(), nil)
					return time.Since(start)
				}
				for range 2 {
					runBatch()
				}

				var total time.Duration
				b.ReportAllocs()
				b.ResetTimer()
				for b.Loop() {
					total += runBatch()
				}
				b.StopTimer()
				var (
					msPerDispatch = float64(total.Nanoseconds()) / float64(b.N*dispatchesPerScope) / 1e6
					gbPerSec      = (bytesPerDispatch / 1e9) / (msPerDispatch / 1e3)
				)
				b.ReportMetric(msPerDispatch, "ms/disp")
				b.ReportMetric(gbPerSec, "GB/s")
			})
		}
	}
}
