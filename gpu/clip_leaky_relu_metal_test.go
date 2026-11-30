//go:build darwin && arm64 && cgo && metal && !purego

package gpu

import (
	"context"
	"fmt"
	"math"
	"math/rand/v2"
	"sync"
	"testing"
)

func clipReferenceFP64(x, minVal, maxVal float64) (out float64) {
	if math.IsNaN(x) {
		return x
	}
	if x < minVal {
		return minVal
	}
	if x > maxVal {
		return maxVal
	}
	return x
}

func leakyReLUReferenceFP64(x, alpha float64) (out float64) {
	if math.IsNaN(x) {
		return x
	}
	if x >= 0 {
		return x
	}
	return clampFP32Overflow(x * alpha)
}

func Test_MetalClipAgainstFP64(t *testing.T) {
	var (
		gpu     = requireMetalDevice(t)
		ctx     = context.Background()
		native  = gpu.state.backend.(metalBackend).runtime
		initial = native.ResourceSnapshot()
		inf     = float32(math.Inf(1))
		nan     = float32(math.NaN())
		negZero = float32(math.Copysign(0, -1))
		edges   = []float32{
			0, negZero, 1e-40, -1e-40, math.SmallestNonzeroFloat32, -math.SmallestNonzeroFloat32,
			1e-30, -1e-30, 1e-6, -1e-6, 0.5, -0.5, 1, -1, 2.5, -2.5, 5.999, 6, 6.001, -6,
			100, -100, math.MaxFloat32, -math.MaxFloat32, inf, -inf, nan,
		}
		shapes = [][]int64{
			{1},
			{3},
			{17},
			{31},
			{32},
			{33},
			{2, 64},
			{3, 5, 17},
			{1, 257},
			{2, 2, 4, 33},
			{4096},
		}
		configs = []struct {
			name   string
			minVal float32
			maxVal float32
		}{
			{name: "relu6", minVal: 0, maxVal: 6},
			{name: "unbounded_min", minVal: -inf, maxVal: 6},
			{name: "unbounded_max", minVal: 0, maxVal: inf},
			{name: "unbounded_both", minVal: -inf, maxVal: inf},
			{name: "equal_bounds", minVal: 2.5, maxVal: 2.5},
			{name: "negative_bounds", minVal: -5, maxVal: -1},
			{name: "symmetric_around_zero", minVal: -1, maxVal: 1},
		}
	)

	for _, shape := range shapes {
		t.Run(fmt.Sprint(shape), func(t *testing.T) {
			var (
				input  = requireTensor(t, gpu, shape...)
				count  = int(input.state.storage.count)
				random = rand.New(rand.NewPCG(0x4e4e36c, uint64(count)))
				values = make([]float32, count)
			)
			copy(values, edges)
			for i := len(edges); i < count; i++ {
				values[i] = 20*random.Float32() - 10
			}
			requireError(t, input.Upload(values), nil)

			for _, cfg := range configs {
				t.Run(cfg.name, func(t *testing.T) {
					var (
						destination = requireTensor(t, gpu, shape...)
						scope       = requireScope(t, gpu)
						got         = make([]float32, count)
						want        = make([]float64, count)
					)
					requireError(t, scope.Clip(input, destination, cfg.minVal, cfg.maxVal), nil)
					requireError(t, scope.Submit(ctx), nil)
					requireError(t, scope.Wait(ctx), nil)
					requireError(t, scope.Close(), nil)
					requireError(t, destination.DownloadInto(got), nil)

					for i, v := range values {
						want[i] = clipReferenceFP64(float64(v), float64(cfg.minVal), float64(cfg.maxVal))
					}
					checkAgainstFP64(t, fmt.Sprintf("clip/%s", cfg.name), got, want, 0)

					// Verify bit-exact IEEE-754 expectations for non-subnormal values
					// and signed -0.0 preservation when strictly inside bounds.
					for i, v := range values {
						if math.Abs(float64(v)) < 0x1p-126 && v != 0 {
							continue
						}
						var expected = float32(want[i])
						if math.IsNaN(float64(expected)) {
							if !math.IsNaN(float64(got[i])) {
								t.Fatalf("clip/%s element %d: expected NaN, got %g", cfg.name, i, got[i])
							}
							continue
						}
						if math.Float32bits(v) == math.Float32bits(negZero) && cfg.minVal < 0 && cfg.maxVal > 0 {
							if math.Float32bits(got[i]) != math.Float32bits(negZero) {
								t.Fatalf("clip/%s element %d: expected -0.0 bits, got 0x%08x", cfg.name, i, math.Float32bits(got[i]))
							}
							continue
						}
						if got[i] == 0 && expected == 0 {
							continue
						}
						if math.Float32bits(got[i]) != math.Float32bits(expected) {
							t.Fatalf("clip/%s element %d: got 0x%08x (%g), want 0x%08x (%g)",
								cfg.name, i, math.Float32bits(got[i]), got[i], math.Float32bits(expected), expected)
						}
					}
					requireError(t, destination.Close(), nil)
				})
			}
			requireError(t, input.Close(), nil)
		})
	}

	var after = native.ResourceSnapshot()
	if after.LiveBuffers != initial.LiveBuffers || after.LiveBufferBytes != initial.LiveBufferBytes || after.LiveScopes != initial.LiveScopes {
		t.Fatalf("clip tests leaked native resources: before %+v; after %+v", initial, after)
	}
}

func Test_MetalLeakyReLUAgainstFP64(t *testing.T) {
	var (
		gpu     = requireMetalDevice(t)
		ctx     = context.Background()
		native  = gpu.state.backend.(metalBackend).runtime
		initial = native.ResourceSnapshot()
		inf     = float32(math.Inf(1))
		nan     = float32(math.NaN())
		negZero = float32(math.Copysign(0, -1))
		edges   = []float32{
			0, negZero, 1e-40, -1e-40, math.SmallestNonzeroFloat32, -math.SmallestNonzeroFloat32,
			1e-30, -1e-30, 1e-6, -1e-6, 0.5, -0.5, 1, -1, 10, -10,
			100, -100, math.MaxFloat32, -math.MaxFloat32, inf, -inf, nan,
		}
		shapes = [][]int64{
			{1},
			{3},
			{17},
			{31},
			{32},
			{33},
			{2, 64},
			{3, 5, 17},
			{1, 257},
			{2, 2, 4, 33},
			{4096},
		}
		alphas = []float32{0, negZero, 0.01, 0.2, 1.0, -0.5, 2.0}
	)

	for _, shape := range shapes {
		t.Run(fmt.Sprint(shape), func(t *testing.T) {
			var (
				input  = requireTensor(t, gpu, shape...)
				count  = int(input.state.storage.count)
				random = rand.New(rand.NewPCG(0x4e4e36a, uint64(count)))
				values = make([]float32, count)
			)
			copy(values, edges)
			for i := len(edges); i < count; i++ {
				values[i] = 20*random.Float32() - 10
			}
			requireError(t, input.Upload(values), nil)

			for _, alpha := range alphas {
				t.Run(fmt.Sprintf("alpha=%g", alpha), func(t *testing.T) {
					var (
						destination = requireTensor(t, gpu, shape...)
						scope       = requireScope(t, gpu)
						got         = make([]float32, count)
						want        = make([]float64, count)
					)
					requireError(t, scope.LeakyReLU(input, destination, alpha), nil)
					requireError(t, scope.Submit(ctx), nil)
					requireError(t, scope.Wait(ctx), nil)
					requireError(t, scope.Close(), nil)
					requireError(t, destination.DownloadInto(got), nil)

					for i, v := range values {
						want[i] = leakyReLUReferenceFP64(float64(v), float64(alpha))
					}
					checkAgainstFP64(t, fmt.Sprintf("leaky_relu(%g)", alpha), got, want, 1e-6)
					requireError(t, destination.Close(), nil)
				})
			}
			requireError(t, input.Close(), nil)
		})
	}

	var after = native.ResourceSnapshot()
	if after.LiveBuffers != initial.LiveBuffers || after.LiveBufferBytes != initial.LiveBufferBytes || after.LiveScopes != initial.LiveScopes {
		t.Fatalf("leaky relu tests leaked native resources: before %+v; after %+v", initial, after)
	}
}

func Test_MetalClipLeakyReLUCoalescedChainAndConcurrency(t *testing.T) {
	var (
		gpu     = requireMetalDevice(t)
		ctx     = context.Background()
		native  = gpu.state.backend.(metalBackend).runtime
		initial = native.ResourceSnapshot()
	)

	t.Run("view_alias_rejected", func(t *testing.T) {
		var (
			input    = requireTensor(t, gpu, 4, 8)
			alias, e = input.View([]int64{4, 8})
		)
		requireError(t, e, nil)
		defer alias.Close()
		defer input.Close()
		requireError(t, input.Upload(make([]float32, 32)), nil)

		var scope = requireScope(t, gpu)
		requireError(t, scope.Clip(input, alias, 0, 6), ErrInvalid)
		requireError(t, scope.Close(), nil)

		scope = requireScope(t, gpu)
		requireError(t, scope.LeakyReLU(input, alias, 0.1), ErrInvalid)
		requireError(t, scope.Close(), nil)
	})

	t.Run("coalesced_multi_op_chain", func(t *testing.T) {
		const count = 257
		var (
			input   = requireTensor(t, gpu, 1, count)
			scaled  = requireTensor(t, gpu, 1, count)
			leaky   = requireTensor(t, gpu, 1, count)
			clipped = requireTensor(t, gpu, 1, count)
			added   = requireTensor(t, gpu, 1, count)
			final   = requireTensor(t, gpu, 1, count)
			values  = make([]float32, count)
			got     = make([]float32, count)
			want    = make([]float64, count)
			random  = rand.New(rand.NewPCG(0x4e4e36b, count))
		)
		defer func() {
			for _, tensor := range []*Tensor{input, scaled, leaky, clipped, added, final} {
				_ = tensor.Close()
			}
		}()
		for i := range values {
			values[i] = 16*random.Float32() - 8
		}
		requireError(t, input.Upload(values), nil)

		var scope = requireScope(t, gpu)
		requireError(t, scope.Scale(input, scaled, 1.25), nil)
		requireError(t, scope.LeakyReLU(scaled, leaky, 0.2), nil)
		requireError(t, scope.Clip(leaky, clipped, -0.5, 6.0), nil)
		requireError(t, scope.Add(clipped, scaled, added), nil)
		requireError(t, scope.Clip(added, final, -2.0, 8.0), nil)
		requireError(t, scope.Submit(ctx), nil)
		requireError(t, scope.Wait(ctx), nil)
		requireError(t, scope.Close(), nil)

		requireError(t, final.DownloadInto(got), nil)
		for i, v := range values {
			var (
				s = float64(v) * 1.25
				l = leakyReLUReferenceFP64(s, 0.2)
				c = clipReferenceFP64(l, -0.5, 6.0)
				a = c + s
			)
			want[i] = clipReferenceFP64(a, -2.0, 8.0)
		}
		checkAgainstFP64(t, "coalesced_chain", got, want, 1e-6)
	})

	t.Run("concurrent_scopes", func(t *testing.T) {
		const (
			workers    = 8
			iterations = 12
			count      = 1024
		)
		var (
			input  = requireTensor(t, gpu, 4, 256)
			values = make([]float32, count)
			wantC  = make([]float64, count)
			wantL  = make([]float64, count)
			random = rand.New(rand.NewPCG(0x4e4e36d, 1))
			wg     sync.WaitGroup
			errCh  = make(chan error, workers)
		)
		defer input.Close()
		for i := range values {
			values[i] = 20*random.Float32() - 10
			wantC[i] = clipReferenceFP64(float64(values[i]), 0, 6)
			wantL[i] = leakyReLUReferenceFP64(float64(values[i]), 0.1)
		}
		requireError(t, input.Upload(values), nil)

		for worker := range workers {
			wg.Add(1)
			go func(id int) {
				defer wg.Done()
				var (
					dstC = requireTensor(t, gpu, 4, 256)
					dstL = requireTensor(t, gpu, 4, 256)
					gotC = make([]float32, count)
					gotL = make([]float32, count)
				)
				defer dstC.Close()
				defer dstL.Close()

				for range iterations {
					var scope, err = gpu.NewScope()
					if err != nil {
						errCh <- fmt.Errorf("worker %d NewScope: %w", id, err)
						return
					}
					if err = scope.Clip(input, dstC, 0, 6); err != nil {
						_ = scope.Close()
						errCh <- fmt.Errorf("worker %d Clip: %w", id, err)
						return
					}
					if err = scope.LeakyReLU(input, dstL, 0.1); err != nil {
						_ = scope.Close()
						errCh <- fmt.Errorf("worker %d LeakyReLU: %w", id, err)
						return
					}
					if err = scope.Submit(ctx); err != nil {
						_ = scope.Close()
						errCh <- fmt.Errorf("worker %d Submit: %w", id, err)
						return
					}
					if err = scope.Wait(ctx); err != nil {
						_ = scope.Close()
						errCh <- fmt.Errorf("worker %d Wait: %w", id, err)
						return
					}
					if err = scope.Close(); err != nil {
						errCh <- fmt.Errorf("worker %d Close: %w", id, err)
						return
					}
					if err = dstC.DownloadInto(gotC); err != nil {
						errCh <- fmt.Errorf("worker %d Download Clip: %w", id, err)
						return
					}
					if err = dstL.DownloadInto(gotL); err != nil {
						errCh <- fmt.Errorf("worker %d Download LeakyReLU: %w", id, err)
						return
					}
					for i := range count {
						if float64(gotC[i]) != wantC[i] {
							errCh <- fmt.Errorf("worker %d Clip[%d]=%g want %g", id, i, gotC[i], wantC[i])
							return
						}
						if math.Abs(float64(gotL[i])-wantL[i]) > 1e-6*(1+math.Abs(wantL[i])) {
							errCh <- fmt.Errorf("worker %d LeakyReLU[%d]=%g want %g", id, i, gotL[i], wantL[i])
							return
						}
					}
				}
			}(worker)
		}
		wg.Wait()
		close(errCh)
		for err := range errCh {
			t.Fatal(err)
		}
	})

	var after = native.ResourceSnapshot()
	if after.LiveBuffers != initial.LiveBuffers || after.LiveBufferBytes != initial.LiveBufferBytes || after.LiveScopes != initial.LiveScopes {
		t.Fatalf("clip/leaky relu tests leaked native resources: before %+v; after %+v", initial, after)
	}
}
