//go:build darwin && arm64 && cgo && metal && !purego

package gpu

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"sync"
	"testing"
)

func isHalfNaN(bits uint16) (ok bool) {
	return bits&0x7c00 == 0x7c00 && bits&0x03ff != 0
}

func isBFloat16NaN(bits uint16) (ok bool) {
	return bits&0x7f80 == 0x7f80 && bits&0x007f != 0
}

func assertHalfBitsMatch(t *testing.T, label string, got, want []uint16) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: length mismatch got=%d want=%d", label, len(got), len(want))
	}
	for i := range want {
		if isHalfNaN(want[i]) {
			if !isHalfNaN(got[i]) {
				t.Fatalf("%s[%d]: got 0x%04x (%g), want NaN (0x%04x)", label, i, got[i], Float16ToFloat32(got[i]), want[i])
			}
			continue
		}
		if got[i] != want[i] {
			t.Fatalf("%s[%d]: got 0x%04x (%g), want 0x%04x (%g)",
				label, i, got[i], Float16ToFloat32(got[i]), want[i], Float16ToFloat32(want[i]))
		}
	}
}

func assertBFloat16BitsMatch(t *testing.T, label string, got, want []uint16) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: length mismatch got=%d want=%d", label, len(got), len(want))
	}
	for i := range want {
		if isBFloat16NaN(want[i]) {
			if !isBFloat16NaN(got[i]) {
				t.Fatalf("%s[%d]: got 0x%04x, want NaN (0x%04x)", label, i, got[i], want[i])
			}
			continue
		}
		if got[i] != want[i] {
			t.Fatalf("%s[%d]: got 0x%04x (%g), want 0x%04x (%g)",
				label, i, got[i], BFloat16ToFloat32(got[i]), want[i], BFloat16ToFloat32(want[i]))
		}
	}
}

func assertFloat32BitsMatch(t *testing.T, label string, got, want []float32) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: length mismatch got=%d want=%d", label, len(got), len(want))
	}
	for i := range want {
		if math.IsNaN(float64(want[i])) {
			if !math.IsNaN(float64(got[i])) {
				t.Fatalf("%s[%d]: got %g (0x%08x), want NaN", label, i, got[i], math.Float32bits(got[i]))
			}
			continue
		}
		if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
			t.Fatalf("%s[%d]: got %g (0x%08x), want %g (0x%08x)",
				label, i, got[i], math.Float32bits(got[i]), want[i], math.Float32bits(want[i]))
		}
	}
}

func Test_MetalCastBitExactAndRNE(t *testing.T) {
	var (
		dev     = requireMetalDevice(t)
		ctx     = context.Background()
		native  = dev.state.backend.(metalBackend).runtime
		initial = native.ResourceSnapshot()
		inf     = float32(math.Inf(1))
		nan     = float32(math.NaN())
		negZero = float32(math.Copysign(0, -1))
		f32Edge = []float32{
			0, negZero,
			math.SmallestNonzeroFloat32, -math.SmallestNonzeroFloat32,
			1e-10, -1e-10,
			Float16ToFloat32(0x0001), -Float16ToFloat32(0x0001), // smallest FP16 subnormal
			Float16ToFloat32(0x03ff), -Float16ToFloat32(0x03ff), // largest FP16 subnormal
			Float16ToFloat32(0x0400), -Float16ToFloat32(0x0400), // smallest FP16 normal
			Float16ToFloat32(0x0001) * 0.5,            // RNE tie -> 0 (even)
			Float16ToFloat32(0x0001) * 1.5,            // RNE tie -> 0x0002 (even)
			Float16ToFloat32(0x0001) * 2.5,            // RNE tie -> 0x0002 (even)
			1.0, -1.0, 1.0 + 0x1p-11, 1.0 + 3*0x1p-11, // FP16 RNE ties at normal
			math.Float32frombits(0x3f808000), // BF16 RNE tie -> even
			math.Float32frombits(0x3f818000), // BF16 RNE tie -> even (+1)
			65504, -65504, 65519, -65519, 65520, -65520, 70000, -70000,
			math.MaxFloat32, -math.MaxFloat32,
			inf, -inf, nan,
		}
		f16Edge = []uint16{
			0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x83ff, 0x0400, 0x8400,
			0x3c00, 0xbc00, 0x3c01, 0x7bff, 0xfbff, 0x7c00, 0xfc00, 0x7e00, 0xfe01,
		}
		bf16Edge = []uint16{
			0x0000, 0x8000, 0x0001, 0x8001, 0x007f, 0x807f, 0x0080, 0x8080,
			0x3f80, 0xbf80, 0x3f81, 0x477f, 0x4780, 0x7f7f, 0xff7f, 0x7f80, 0xff80, 0x7fc0, 0xffc1,
		}
		shapes = [][]int64{
			{1},
			{3},
			{4},
			{17},
			{32},
			{33},
			{2, 64},
			{3, 5, 17},
			{1, 257},
			{2, 2, 4, 33},
			{4096},
		}
		dtypes = []DType{Float32, Float16, BFloat16}
	)

	for _, srcDType := range dtypes {
		for _, dstDType := range dtypes {
			t.Run(srcDType.String()+"_to_"+dstDType.String(), func(t *testing.T) {
				for _, shape := range shapes {
					var (
						src   = mustNewTypedTensor(t, dev, srcDType, shape...)
						dst   = mustNewTypedTensor(t, dev, dstDType, shape...)
						count = int(src.state.storage.count)
						rng   = rand.New(rand.NewPCG(0x4e4e37, uint64(count)+uint64(srcDType)*17+uint64(dstDType)*31))
					)
					var (
						srcF32 []float32
						srcU16 []uint16
						scope  = requireScope(t, dev)
					)
					switch srcDType {
					case Float32:
						srcF32 = make([]float32, count)
						copy(srcF32, f32Edge)
						for i := len(f32Edge); i < count; i++ {
							srcF32[i] = (rng.Float32()*2 - 1) * 100
						}
						requireError(t, src.Upload(srcF32), nil)
					case Float16:
						srcU16 = make([]uint16, count)
						copy(srcU16, f16Edge)
						for i := len(f16Edge); i < count; i++ {
							srcU16[i] = Float32ToFloat16((rng.Float32()*2 - 1) * 100)
						}
						requireError(t, src.UploadBits(srcU16), nil)
					case BFloat16:
						srcU16 = make([]uint16, count)
						copy(srcU16, bf16Edge)
						for i := len(bf16Edge); i < count; i++ {
							srcU16[i] = Float32ToBFloat16((rng.Float32()*2 - 1) * 100)
						}
						requireError(t, src.UploadBits(srcU16), nil)
					}

					requireError(t, scope.Cast(src, dst), nil)
					requireError(t, scope.Submit(ctx), nil)
					requireError(t, scope.Wait(ctx), nil)
					requireError(t, scope.Close(), nil)

					switch {
					case srcDType == Float32 && dstDType == Float32:
						var got = make([]float32, count)
						requireError(t, dst.DownloadInto(got), nil)
						assertFloat32BitsMatch(t, fmt.Sprintf("f32->f32%v", shape), got, srcF32)
					case srcDType == Float16 && dstDType == Float16:
						var got = make([]uint16, count)
						requireError(t, dst.DownloadBitsInto(got), nil)
						assertHalfBitsMatch(t, fmt.Sprintf("f16->f16%v", shape), got, srcU16)
					case srcDType == BFloat16 && dstDType == BFloat16:
						var got = make([]uint16, count)
						requireError(t, dst.DownloadBitsInto(got), nil)
						assertBFloat16BitsMatch(t, fmt.Sprintf("bf16->bf16%v", shape), got, srcU16)
					case srcDType == Float32 && dstDType == Float16:
						var (
							got  = make([]uint16, count)
							want = make([]uint16, count)
						)
						requireError(t, dst.DownloadBitsInto(got), nil)
						for i, v := range srcF32 {
							want[i] = Float32ToFloat16(v)
						}
						assertHalfBitsMatch(t, fmt.Sprintf("f32->f16%v", shape), got, want)
					case srcDType == Float16 && dstDType == Float32:
						var (
							got  = make([]float32, count)
							want = make([]float32, count)
						)
						requireError(t, dst.DownloadInto(got), nil)
						for i, b := range srcU16 {
							want[i] = Float16ToFloat32(b)
						}
						assertFloat32BitsMatch(t, fmt.Sprintf("f16->f32%v", shape), got, want)
					case srcDType == Float32 && dstDType == BFloat16:
						var (
							got  = make([]uint16, count)
							want = make([]uint16, count)
						)
						requireError(t, dst.DownloadBitsInto(got), nil)
						for i, v := range srcF32 {
							want[i] = Float32ToBFloat16(v)
						}
						assertBFloat16BitsMatch(t, fmt.Sprintf("f32->bf16%v", shape), got, want)
					case srcDType == BFloat16 && dstDType == Float32:
						var (
							got  = make([]float32, count)
							want = make([]float32, count)
						)
						requireError(t, dst.DownloadInto(got), nil)
						for i, b := range srcU16 {
							want[i] = BFloat16ToFloat32(b)
						}
						assertFloat32BitsMatch(t, fmt.Sprintf("bf16->f32%v", shape), got, want)
					case srcDType == Float16 && dstDType == BFloat16:
						var (
							got  = make([]uint16, count)
							want = make([]uint16, count)
						)
						requireError(t, dst.DownloadBitsInto(got), nil)
						for i, b := range srcU16 {
							want[i] = Float32ToBFloat16(Float16ToFloat32(b))
						}
						assertBFloat16BitsMatch(t, fmt.Sprintf("f16->bf16%v", shape), got, want)
					case srcDType == BFloat16 && dstDType == Float16:
						var (
							got  = make([]uint16, count)
							want = make([]uint16, count)
						)
						requireError(t, dst.DownloadBitsInto(got), nil)
						for i, b := range srcU16 {
							want[i] = Float32ToFloat16(BFloat16ToFloat32(b))
						}
						assertHalfBitsMatch(t, fmt.Sprintf("bf16->f16%v", shape), got, want)
					}

					requireError(t, src.Close(), nil)
					requireError(t, dst.Close(), nil)
				}
			})
		}
	}

	// Verify compute -> matching-dtype Cast (blit) -> compute chaining in one Scope.
	t.Run("coalesced_compute_blit_compute_chain", func(t *testing.T) {
		var (
			count  = 128
			inF32  = requireTensor(t, dev, int64(count))
			h1     = mustNewTypedTensor(t, dev, Float16, int64(count))
			h2     = mustNewTypedTensor(t, dev, Float16, int64(count))
			h3     = mustNewTypedTensor(t, dev, Float16, int64(count))
			h4     = mustNewTypedTensor(t, dev, Float16, int64(count))
			outF32 = requireTensor(t, dev, int64(count))
			vals   = make([]float32, count)
			got    = make([]float32, count)
			scope  = requireScope(t, dev)
		)
		for i := range count {
			vals[i] = float32(i-64) * 0.25
		}
		requireError(t, inF32.Upload(vals), nil)
		requireError(t, scope.Cast(inF32, h1), nil)
		requireError(t, scope.ReLU(h1, h2), nil)
		requireError(t, scope.Cast(h2, h3), nil) // blit inside active compute scope
		requireError(t, scope.Add(h2, h3, h4), nil)
		requireError(t, scope.Cast(h4, outF32), nil)
		requireError(t, scope.Submit(ctx), nil)
		requireError(t, scope.Wait(ctx), nil)
		requireError(t, scope.Close(), nil)
		requireError(t, outF32.DownloadInto(got), nil)
		for i, v := range vals {
			var h = Float16ToFloat32(Float32ToFloat16(v))
			if h < 0 {
				h = 0
			}
			var want = Float16ToFloat32(Float32ToFloat16(h + h))
			if got[i] != want {
				t.Fatalf("chain[%d]: got %g, want %g", i, got[i], want)
			}
		}
		for _, tensor := range []*Tensor{inF32, h1, h2, h3, h4, outF32} {
			requireError(t, tensor.Close(), nil)
		}
	})

	var final = native.ResourceSnapshot()
	if final.LiveBuffers != initial.LiveBuffers || final.LiveScopes != initial.LiveScopes {
		t.Fatalf("native resource leak: buffers %d->%d scopes %d->%d",
			initial.LiveBuffers, final.LiveBuffers, initial.LiveScopes, final.LiveScopes)
	}
}

func Test_MetalFloat16VisionElementwise(t *testing.T) {
	var (
		dev     = requireMetalDevice(t)
		ctx     = context.Background()
		native  = dev.state.backend.(metalBackend).runtime
		initial = native.ResourceSnapshot()
		edges   = []uint16{
			0x0000, 0x8000, 0x0001, 0x8001, 0x0400, 0x8400,
			Float32ToFloat16(-10), Float32ToFloat16(-1.5), Float32ToFloat16(-0.5),
			Float32ToFloat16(0.5), Float32ToFloat16(2.5), Float32ToFloat16(6.0), Float32ToFloat16(7.5),
			Float32ToFloat16(40000), Float32ToFloat16(-40000),
			0x7bff, 0xfbff, 0x7c00, 0xfc00, 0x7e00,
		}
		shapes = [][]int64{
			{1}, {3}, {4}, {17}, {32}, {33}, {2, 64}, {3, 5, 17}, {2, 2, 4, 33}, {4096},
		}
	)

	for _, shape := range shapes {
		t.Run(fmt.Sprint(shape), func(t *testing.T) {
			var (
				a      = mustNewTypedTensor(t, dev, Float16, shape...)
				b      = mustNewTypedTensor(t, dev, Float16, shape...)
				dst    = mustNewTypedTensor(t, dev, Float16, shape...)
				count  = int(a.state.storage.count)
				rng    = rand.New(rand.NewPCG(0x4e4e37e, uint64(count)))
				inA    = make([]uint16, count)
				inB    = make([]uint16, count)
				got    = make([]uint16, count)
				want   = make([]uint16, count)
				alpha  = float32(0.125)
				minVal = float32(0)
				maxVal = float32(6)
			)
			defer func() {
				requireError(t, a.Close(), nil)
				requireError(t, b.Close(), nil)
				requireError(t, dst.Close(), nil)
			}()
			copy(inA, edges)
			copy(inB, edges)
			if count > 18 {
				inB[17] = 0xfc00 // +Inf + -Inf -> NaN
			}
			for i := len(edges); i < count; i++ {
				inA[i] = Float32ToFloat16(rng.Float32()*20 - 10)
				inB[i] = Float32ToFloat16(rng.Float32()*20 - 10)
			}
			requireError(t, a.UploadBits(inA), nil)
			requireError(t, b.UploadBits(inB), nil)

			// ReLU
			var scope = requireScope(t, dev)
			requireError(t, scope.ReLU(a, dst), nil)
			requireError(t, scope.Submit(ctx), nil)
			requireError(t, scope.Wait(ctx), nil)
			requireError(t, scope.Close(), nil)
			requireError(t, dst.DownloadBitsInto(got), nil)
			for i, bits := range inA {
				var x = float64(Float16ToFloat32(bits))
				if math.IsNaN(x) {
					want[i] = 0x7e00
				} else if x > 0 {
					want[i] = Float32ToFloat16(float32(x))
				} else {
					want[i] = 0x0000
				}
			}
			assertHalfBitsMatch(t, "relu_f16", got, want)

			// Clip (ReLU6)
			scope = requireScope(t, dev)
			requireError(t, scope.Clip(a, dst, minVal, maxVal), nil)
			requireError(t, scope.Submit(ctx), nil)
			requireError(t, scope.Wait(ctx), nil)
			requireError(t, scope.Close(), nil)
			requireError(t, dst.DownloadBitsInto(got), nil)
			for i, bits := range inA {
				var x = float64(Float16ToFloat32(bits))
				var ref = clipReferenceFP64(x, float64(minVal), float64(maxVal))
				if ref == 0 {
					ref = 0 // fmax(-0.0, +0.0) yields +0.0 in IEEE-754
				}
				want[i] = Float32ToFloat16(float32(ref))
			}
			assertHalfBitsMatch(t, "clip_f16", got, want)

			// LeakyReLU
			scope = requireScope(t, dev)
			requireError(t, scope.LeakyReLU(a, dst, alpha), nil)
			requireError(t, scope.Submit(ctx), nil)
			requireError(t, scope.Wait(ctx), nil)
			requireError(t, scope.Close(), nil)
			requireError(t, dst.DownloadBitsInto(got), nil)
			for i, bits := range inA {
				var x = float64(Float16ToFloat32(bits))
				var ref = leakyReLUReferenceFP64(x, float64(alpha))
				want[i] = Float32ToFloat16(float32(ref))
			}
			assertHalfBitsMatch(t, "leaky_relu_f16", got, want)

			// Add
			scope = requireScope(t, dev)
			requireError(t, scope.Add(a, b, dst), nil)
			requireError(t, scope.Submit(ctx), nil)
			requireError(t, scope.Wait(ctx), nil)
			requireError(t, scope.Close(), nil)
			requireError(t, dst.DownloadBitsInto(got), nil)
			for i := range count {
				var sum = float64(Float16ToFloat32(inA[i])) + float64(Float16ToFloat32(inB[i]))
				want[i] = Float32ToFloat16(float32(sum))
			}
			assertHalfBitsMatch(t, "add_f16", got, want)
		})
	}

	var final = native.ResourceSnapshot()
	if final.LiveBuffers != initial.LiveBuffers || final.LiveScopes != initial.LiveScopes {
		t.Fatalf("native resource leak: buffers %d->%d scopes %d->%d",
			initial.LiveBuffers, final.LiveBuffers, initial.LiveScopes, final.LiveScopes)
	}
}

func Test_MetalFloat16BatchNorm(t *testing.T) {
	var (
		dev     = requireMetalDevice(t)
		ctx     = context.Background()
		native  = dev.state.backend.(metalBackend).runtime
		initial = native.ResourceSnapshot()
		shapes  = [][]int64{
			{1, 4, 1, 1},
			{2, 3, 5, 7},    // scalar spatial=35
			{2, 8, 4, 4},    // vec4 spatial=16
			{4, 16, 14, 14}, // vec4 spatial=196
		}
		epsilons = []float32{0, 1e-5}
	)

	for _, shape := range shapes {
		for _, eps := range epsilons {
			t.Run(fmt.Sprintf("%v_eps%g", shape, eps), func(t *testing.T) {
				var (
					n       = int(shape[0])
					c       = int(shape[1])
					spatial = int(shape[2] * shape[3])
					count   = n * c * spatial
					input   = mustNewTypedTensor(t, dev, Float16, shape...)
					dst     = mustNewTypedTensor(t, dev, Float16, shape...)
					scaleT  = requireTensor(t, dev, int64(c))
					biasT   = requireTensor(t, dev, int64(c))
					meanT   = requireTensor(t, dev, int64(c))
					varT    = requireTensor(t, dev, int64(c))
					rng     = rand.New(rand.NewPCG(0x4e4e37b, uint64(count)))
					inBits  = make([]uint16, count)
					scaleV  = make([]float32, c)
					biasV   = make([]float32, c)
					meanV   = make([]float32, c)
					varV    = make([]float32, c)
					gotBits = make([]uint16, count)
					gotF32  = make([]float32, count)
					wantF64 = make([]float64, count)
					scope   = requireScope(t, dev)
				)
				for i := range count {
					inBits[i] = Float32ToFloat16(rng.Float32()*6 - 3)
				}
				if count > 2 {
					inBits[0] = 0x7e00 // NaN
					inBits[1] = 0x7c00 // +Inf
				}
				for ch := range c {
					scaleV[ch] = 0.5 + rng.Float32()*1.5
					biasV[ch] = rng.Float32()*2 - 1
					meanV[ch] = rng.Float32()*2 - 1
					varV[ch] = 0.25 + rng.Float32()*2.0
				}
				requireError(t, input.UploadBits(inBits), nil)
				requireError(t, scaleT.Upload(scaleV), nil)
				requireError(t, biasT.Upload(biasV), nil)
				requireError(t, meanT.Upload(meanV), nil)
				requireError(t, varT.Upload(varV), nil)

				requireError(t, scope.BatchNorm(input, scaleT, biasT, meanT, varT, dst, eps), nil)
				requireError(t, scope.Submit(ctx), nil)
				requireError(t, scope.Wait(ctx), nil)
				requireError(t, scope.Close(), nil)
				requireError(t, dst.DownloadBitsInto(gotBits), nil)

				for bi := range n {
					for ch := range c {
						var denom = math.Sqrt(float64(varV[ch]) + float64(eps))
						for s := range spatial {
							var idx = (bi*c+ch)*spatial + s
							var x = float64(Float16ToFloat32(inBits[idx]))
							var ref = float64(scaleV[ch])*(x-float64(meanV[ch]))/denom + float64(biasV[ch])
							gotF32[idx] = Float16ToFloat32(gotBits[idx])
							wantF64[idx] = float64(Float16ToFloat32(Float32ToFloat16(float32(ref))))
						}
					}
				}
				// Allow 1 FP16 ULP tolerance (~1e-3 relative) for FP32 sqrt/div rounding before half cast.
				checkAgainstFP64(t, "batchnorm_f16", gotF32, wantF64, 2e-3)

				for _, tensor := range []*Tensor{input, dst, scaleT, biasT, meanT, varT} {
					requireError(t, tensor.Close(), nil)
				}
			})
		}
	}

	var final = native.ResourceSnapshot()
	if final.LiveBuffers != initial.LiveBuffers || final.LiveScopes != initial.LiveScopes {
		t.Fatalf("native resource leak: buffers %d->%d scopes %d->%d",
			initial.LiveBuffers, final.LiveBuffers, initial.LiveScopes, final.LiveScopes)
	}
}

func Test_MetalFloat16Pool2D(t *testing.T) {
	var (
		dev     = requireMetalDevice(t)
		ctx     = context.Background()
		native  = dev.state.backend.(metalBackend).runtime
		initial = native.ResourceSnapshot()
		cases   = []struct {
			name   string
			shape  []int64
			config Pool2DConfig
		}{
			{
				name:  "resnet_3x3_s2_p1",
				shape: []int64{2, 4, 9, 9},
				config: Pool2DConfig{
					Kernel: [2]int64{3, 3}, Strides: [2]int64{2, 2},
					Pads: [4]int64{1, 1, 1, 1}, Dilations: [2]int64{1, 1},
				},
			},
			{
				name:  "avg_include_pad",
				shape: []int64{2, 3, 5, 7},
				config: Pool2DConfig{
					Kernel: [2]int64{3, 3}, Strides: [2]int64{2, 2},
					Pads: [4]int64{1, 1, 1, 1}, Dilations: [2]int64{1, 1},
					CountIncludePad: true,
				},
			},
			{
				name:  "dilated_odd",
				shape: []int64{1, 3, 7, 7},
				config: Pool2DConfig{
					Kernel: [2]int64{2, 2}, Strides: [2]int64{1, 1},
					Pads: [4]int64{0, 0, 0, 0}, Dilations: [2]int64{2, 2},
				},
			},
			{
				name:  "all_padded_window",
				shape: []int64{1, 1, 2, 2},
				config: Pool2DConfig{
					Kernel: [2]int64{2, 2}, Strides: [2]int64{2, 2},
					Pads: [4]int64{2, 2, 2, 2}, Dilations: [2]int64{1, 1},
				},
			},
		}
	)

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var (
				outShape, err = Pool2DShape(tc.shape, tc.config)
			)
			requireError(t, err, nil)
			var (
				inCount  = int(tc.shape[0] * tc.shape[1] * tc.shape[2] * tc.shape[3])
				outCount = int(outShape[0] * outShape[1] * outShape[2] * outShape[3])
				input    = mustNewTypedTensor(t, dev, Float16, tc.shape...)
				dstMax   = mustNewTypedTensor(t, dev, Float16, outShape...)
				dstAvg   = mustNewTypedTensor(t, dev, Float16, outShape...)
				rng      = rand.New(rand.NewPCG(0x4e4e37a, uint64(inCount)))
				inBits   = make([]uint16, inCount)
				gotMax   = make([]uint16, outCount)
				gotAvg   = make([]uint16, outCount)
				wantMax  = make([]uint16, outCount)
				wantAvg  = make([]uint16, outCount)
				scope    = requireScope(t, dev)
			)
			for i := range inCount {
				inBits[i] = Float32ToFloat16(rng.Float32()*10 - 5)
			}
			if inCount > 5 {
				inBits[0] = 0x7e00 // NaN propagation
				inBits[inCount-1] = 0x7c00
			}
			requireError(t, input.UploadBits(inBits), nil)
			requireError(t, scope.MaxPool2D(input, dstMax, tc.config), nil)
			requireError(t, scope.AvgPool2D(input, dstAvg, tc.config), nil)
			requireError(t, scope.Submit(ctx), nil)
			requireError(t, scope.Wait(ctx), nil)
			requireError(t, scope.Close(), nil)
			requireError(t, dstMax.DownloadBitsInto(gotMax), nil)
			requireError(t, dstAvg.DownloadBitsInto(gotAvg), nil)

			var (
				nc   = int(tc.shape[0] * tc.shape[1])
				inH  = int(tc.shape[2])
				inW  = int(tc.shape[3])
				outH = int(outShape[2])
				outW = int(outShape[3])
				kH   = int(tc.config.Kernel[0])
				kW   = int(tc.config.Kernel[1])
				sH   = int(tc.config.Strides[0])
				sW   = int(tc.config.Strides[1])
				pT   = int(tc.config.Pads[0])
				pL   = int(tc.config.Pads[1])
				dH   = int(tc.config.Dilations[0])
				dW   = int(tc.config.Dilations[1])
			)
			for ch := range nc {
				for oh := range outH {
					for ow := range outW {
						var (
							best  = math.Inf(-1)
							sum   = 0.0
							valid = 0
						)
						for kh := range kH {
							var ih = oh*sH - pT + kh*dH
							if ih < 0 || ih >= inH {
								continue
							}
							for kw := range kW {
								var iw = ow*sW - pL + kw*dW
								if iw < 0 || iw >= inW {
									continue
								}
								var sample = float64(Float16ToFloat32(inBits[(ch*inH+ih)*inW+iw]))
								if sample > best || math.IsNaN(sample) {
									best = sample
								}
								sum += sample
								valid++
							}
						}
						var divisor = float64(valid)
						if tc.config.CountIncludePad {
							divisor = float64(kH * kW)
						}
						var outIdx = (ch*outH+oh)*outW + ow
						wantMax[outIdx] = Float32ToFloat16(float32(best))
						wantAvg[outIdx] = Float32ToFloat16(float32(sum / divisor))
					}
				}
			}
			assertHalfBitsMatch(t, tc.name+"/maxpool_f16", gotMax, wantMax)
			assertHalfBitsMatch(t, tc.name+"/avgpool_f16", gotAvg, wantAvg)

			requireError(t, input.Close(), nil)
			requireError(t, dstMax.Close(), nil)
			requireError(t, dstAvg.Close(), nil)
		})
	}

	// Verify AvgPool2D accumulates in FP32 (sum of 4x 30000 = 120000 > FP16 max 65504,
	// yet average 30000 fits cleanly in FP16 without overflowing to +Inf).
	t.Run("avgpool_fp32_accumulation_no_overflow", func(t *testing.T) {
		var (
			input = mustNewTypedTensor(t, dev, Float16, 1, 1, 2, 2)
			dst   = mustNewTypedTensor(t, dev, Float16, 1, 1, 1, 1)
			v     = Float32ToFloat16(30000)
			got   = make([]uint16, 1)
			scope = requireScope(t, dev)
			cfg   = Pool2DConfig{Kernel: [2]int64{2, 2}, Strides: [2]int64{2, 2}, Dilations: [2]int64{1, 1}}
		)
		requireError(t, input.UploadBits([]uint16{v, v, v, v}), nil)
		requireError(t, scope.AvgPool2D(input, dst, cfg), nil)
		requireError(t, scope.Submit(ctx), nil)
		requireError(t, scope.Wait(ctx), nil)
		requireError(t, scope.Close(), nil)
		requireError(t, dst.DownloadBitsInto(got), nil)
		if got[0] != v {
			t.Fatalf("AvgPool2D FP32 accumulation failed: got 0x%04x (%g), want 0x%04x (30000)",
				got[0], Float16ToFloat32(got[0]), v)
		}
		requireError(t, input.Close(), nil)
		requireError(t, dst.Close(), nil)
	})

	var final = native.ResourceSnapshot()
	if final.LiveBuffers != initial.LiveBuffers || final.LiveScopes != initial.LiveScopes {
		t.Fatalf("native resource leak: buffers %d->%d scopes %d->%d",
			initial.LiveBuffers, final.LiveBuffers, initial.LiveScopes, final.LiveScopes)
	}
}

func Test_MetalFloat16ViewAliasAndConcurrency(t *testing.T) {
	var (
		dev     = requireMetalDevice(t)
		ctx     = context.Background()
		native  = dev.state.backend.(metalBackend).runtime
		initial = native.ResourceSnapshot()
	)

	t.Run("view_alias_rejection", func(t *testing.T) {
		var (
			base, err = dev.NewTensorWithDType([]int64{1, 2, 4, 4}, Float16)
			view      *Tensor
			bnScale   = requireTensor(t, dev, 2)
			bnBias    = requireTensor(t, dev, 2)
			bnMean    = requireTensor(t, dev, 2)
			bnVar     = requireTensor(t, dev, 2)
			poolCfg   = Pool2DConfig{Kernel: [2]int64{1, 1}, Strides: [2]int64{1, 1}, Dilations: [2]int64{1, 1}}
		)
		requireError(t, err, nil)
		view, err = base.View([]int64{1, 2, 4, 4})
		requireError(t, err, nil)
		requireError(t, base.UploadBits(make([]uint16, 32)), nil)
		requireError(t, bnScale.Upload([]float32{1, 1}), nil)
		requireError(t, bnBias.Upload([]float32{0, 0}), nil)
		requireError(t, bnMean.Upload([]float32{0, 0}), nil)
		requireError(t, bnVar.Upload([]float32{1, 1}), nil)

		var checks = []struct {
			name string
			run  func(s *Scope) error
		}{
			{name: "cast", run: func(s *Scope) error { return s.Cast(base, view) }},
			{name: "relu", run: func(s *Scope) error { return s.ReLU(base, view) }},
			{name: "clip", run: func(s *Scope) error { return s.Clip(base, view, 0, 6) }},
			{name: "leaky_relu", run: func(s *Scope) error { return s.LeakyReLU(base, view, 0.1) }},
			{name: "add", run: func(s *Scope) error { return s.Add(base, base, view) }},
			{name: "batchnorm", run: func(s *Scope) error { return s.BatchNorm(base, bnScale, bnBias, bnMean, bnVar, view, 1e-5) }},
			{name: "maxpool", run: func(s *Scope) error { return s.MaxPool2D(base, view, poolCfg) }},
			{name: "avgpool", run: func(s *Scope) error { return s.AvgPool2D(base, view, poolCfg) }},
		}
		for _, tc := range checks {
			var scope = requireScope(t, dev)
			if err = tc.run(scope); !errors.Is(err, ErrInvalid) {
				t.Fatalf("%s view alias err = %v, want %v", tc.name, err, ErrInvalid)
			}
			requireError(t, scope.Close(), nil)
		}
		for _, tensor := range []*Tensor{view, base, bnScale, bnBias, bnMean, bnVar} {
			requireError(t, tensor.Close(), nil)
		}
	})

	t.Run("concurrent_8_workers_multi_op_chain", func(t *testing.T) {
		const (
			workers = 8
			iters   = 8
		)
		var (
			bnScale = requireTensor(t, dev, 4)
			bnBias  = requireTensor(t, dev, 4)
			bnMean  = requireTensor(t, dev, 4)
			bnVar   = requireTensor(t, dev, 4)
			poolCfg = Pool2DConfig{Kernel: [2]int64{2, 2}, Strides: [2]int64{2, 2}, Dilations: [2]int64{1, 1}}
			wg      sync.WaitGroup
			errCh   = make(chan error, workers)
		)
		requireError(t, bnScale.Upload([]float32{1, 1, 1, 1}), nil)
		requireError(t, bnBias.Upload([]float32{0, 0, 0, 0}), nil)
		requireError(t, bnMean.Upload([]float32{0, 0, 0, 0}), nil)
		requireError(t, bnVar.Upload([]float32{1, 1, 1, 1}), nil)

		for w := range workers {
			wg.Add(1)
			go func(workerID int) {
				defer wg.Done()
				var (
					inF32  = requireTensor(t, dev, 1, 4, 8, 8)
					h0     = mustNewTypedTensor(t, dev, Float16, 1, 4, 8, 8)
					h1     = mustNewTypedTensor(t, dev, Float16, 1, 4, 8, 8)
					h2     = mustNewTypedTensor(t, dev, Float16, 1, 4, 8, 8)
					h3     = mustNewTypedTensor(t, dev, Float16, 1, 4, 8, 8)
					hPool  = mustNewTypedTensor(t, dev, Float16, 1, 4, 4, 4)
					hCopy  = mustNewTypedTensor(t, dev, Float16, 1, 4, 4, 4)
					outF32 = requireTensor(t, dev, 1, 4, 4, 4)
					vals   = make([]float32, 256)
					got    = make([]float32, 64)
				)
				defer func() {
					for _, tensor := range []*Tensor{inF32, h0, h1, h2, h3, hPool, hCopy, outF32} {
						_ = tensor.Close()
					}
				}()
				for i := range vals {
					vals[i] = float32((i+workerID)%13-4) * 0.5
				}
				if err := inF32.Upload(vals); err != nil {
					errCh <- err
					return
				}
				for range iters {
					var scope, err = dev.NewScope()
					if err != nil {
						errCh <- err
						return
					}
					if err = scope.Cast(inF32, h0); err == nil {
						err = scope.BatchNorm(h0, bnScale, bnBias, bnMean, bnVar, h1, 1e-5)
					}
					if err == nil {
						err = scope.LeakyReLU(h1, h2, 0.25)
					}
					if err == nil {
						err = scope.Clip(h2, h3, -2, 6)
					}
					if err == nil {
						err = scope.Add(h2, h3, h1)
					}
					if err == nil {
						err = scope.ReLU(h1, h2)
					}
					if err == nil {
						err = scope.MaxPool2D(h2, hPool, poolCfg)
					}
					if err == nil {
						err = scope.Cast(hPool, hCopy) // matching-dtype blit
					}
					if err == nil {
						err = scope.Cast(hCopy, outF32)
					}
					if err == nil {
						err = scope.Submit(ctx)
					}
					if err == nil {
						err = scope.Wait(ctx)
					}
					var closeErr = scope.Close()
					if err != nil {
						errCh <- err
						return
					}
					if closeErr != nil {
						errCh <- closeErr
						return
					}
					if err = outF32.DownloadInto(got); err != nil {
						errCh <- err
						return
					}
				}
			}(w)
		}
		wg.Wait()
		close(errCh)
		for err := range errCh {
			t.Fatalf("concurrent worker failed: %v", err)
		}
		for _, tensor := range []*Tensor{bnScale, bnBias, bnMean, bnVar} {
			requireError(t, tensor.Close(), nil)
		}
	})

	var final = native.ResourceSnapshot()
	if final.LiveBuffers != initial.LiveBuffers || final.LiveScopes != initial.LiveScopes {
		t.Fatalf("native resource leak: buffers %d->%d scopes %d->%d",
			initial.LiveBuffers, final.LiveBuffers, initial.LiveScopes, final.LiveScopes)
	}
}
