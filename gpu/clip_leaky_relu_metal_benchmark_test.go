//go:build darwin && arm64 && cgo && metal && !purego

package gpu

import (
	"context"
	"testing"
	"time"
)

// Benchmark_ClipAndLeakyReLUMetal measures isolated Scope.Clip (ReLU6) and
// Scope.LeakyReLU latency and effective bandwidth on Apple Silicon Metal across
// [32, 64, 56, 56], paired against Scope.ReLU and Scope.Scale baselines.
func Benchmark_ClipAndLeakyReLUMetal(b *testing.B) {
	var ops = []struct {
		name   string
		encode func(*Scope, *Tensor, *Tensor) error
	}{
		{
			name: "ReLU/32x64x56x56",
			encode: func(s *Scope, input, dst *Tensor) error {
				return s.ReLU(input, dst)
			},
		},
		{
			name: "Scale/32x64x56x56",
			encode: func(s *Scope, input, dst *Tensor) error {
				return s.Scale(input, dst, 0.1)
			},
		},
		{
			name: "Clip/32x64x56x56",
			encode: func(s *Scope, input, dst *Tensor) error {
				return s.Clip(input, dst, 0, 6)
			},
		},
		{
			name: "LeakyReLU/32x64x56x56",
			encode: func(s *Scope, input, dst *Tensor) error {
				return s.LeakyReLU(input, dst, 0.1)
			},
		},
	}

	for _, op := range ops {
		b.Run(op.name, func(b *testing.B) {
			var (
				dev    = requireMetalDevice(b)
				ctx    = context.Background()
				input  = requireTensor(b, dev, 32, 64, 56, 56)
				output = requireTensor(b, dev, 32, 64, 56, 56)
				count  = int64(input.state.storage.count)
				data   = attentionValues(count, 360, 1)
			)
			requireError(b, input.Upload(data), nil)

			runOnce := func() (elapsed time.Duration) {
				var (
					start      = time.Now()
					scope, err = dev.NewScope()
				)
				requireError(b, err, nil)
				defer scope.Close()
				requireError(b, op.encode(scope, input, output), nil)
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
				gbPerSec = (float64(count*4*2) / 1e9) / (ms / 1e3)
			)
			b.ReportMetric(ms, "ms/op")
			b.ReportMetric(gbPerSec, "GB/s")
		})
	}
}
