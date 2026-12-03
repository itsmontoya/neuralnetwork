//go:build darwin && arm64 && cgo && metal && !purego

package gpu

import (
	"context"
	"errors"
	"fmt"
	"math"
	"sync"
	"testing"
)

func downloadFloat16AsFloat32(t testing.TB, tensor *Tensor) (out []float32) {
	t.Helper()
	var (
		bits = make([]uint16, tensor.Bytes()/2)
		err  error
	)
	err = tensor.DownloadBitsInto(bits)
	requireError(t, err, nil)
	out = make([]float32, len(bits))
	for i, b := range bits {
		out[i] = Float16ToFloat32(b)
	}
	return out
}

func fp16ULP(v float32) (ulp float64) {
	var (
		absV = math.Abs(float64(v))
		bits = Float32ToFloat16(float32(absV))
	)
	if math.IsNaN(absV) || math.IsInf(absV, 0) {
		return math.Inf(1)
	}
	if bits == 0x7bff {
		return 32.0
	}
	var (
		lo = Float16ToFloat32(bits)
		hi = Float16ToFloat32(bits + 1)
	)
	return math.Abs(float64(hi) - float64(lo))
}

func Test_Conv2D_Metal_Float16Activations_Parity(t *testing.T) {
	var (
		dev = requireMetalDevice(t)
		ctx = context.Background()
	)
	type testcase struct {
		name      string
		path      string
		inShape   []int64
		wShape    []int64
		cfg       Conv2DConfig
		biasDType DType
		hasBias   bool
	}
	var cases = []testcase{
		// 1x1 fast path
		{
			name:    "1x1_resnet_reduce_nobias",
			path:    "1x1",
			inShape: []int64{4, 256, 28, 28},
			wShape:  []int64{64, 256, 1, 1},
			cfg:     Conv2DConfig{Strides: [2]int64{1, 1}, Dilations: [2]int64{1, 1}, Groups: 1},
		},
		{
			name:      "1x1_resnet_expand_bias_f16",
			path:      "1x1",
			inShape:   []int64{4, 64, 28, 28},
			wShape:    []int64{256, 64, 1, 1},
			cfg:       Conv2DConfig{Strides: [2]int64{1, 1}, Dilations: [2]int64{1, 1}, Groups: 1},
			hasBias:   true,
			biasDType: Float16,
		},
		{
			name:      "1x1_resnet_expand_bias_f32",
			path:      "1x1",
			inShape:   []int64{2, 64, 14, 14},
			wShape:    []int64{128, 64, 1, 1},
			cfg:       Conv2DConfig{Strides: [2]int64{1, 1}, Dilations: [2]int64{1, 1}, Groups: 1},
			hasBias:   true,
			biasDType: Float32,
		},
		{
			name:      "1x1_odd_channels_spatial_bias_f16",
			path:      "1x1",
			inShape:   []int64{3, 35, 9, 7},
			wShape:    []int64{67, 35, 1, 1},
			cfg:       Conv2DConfig{Strides: [2]int64{1, 1}, Dilations: [2]int64{1, 1}, Groups: 1},
			hasBias:   true,
			biasDType: Float16,
		},
		{
			name:      "1x1_threshold_min_8x8x8_bias_f32",
			path:      "1x1",
			inShape:   []int64{1, 8, 2, 4},
			wShape:    []int64{8, 8, 1, 1},
			cfg:       Conv2DConfig{Strides: [2]int64{1, 1}, Dilations: [2]int64{1, 1}, Groups: 1},
			hasBias:   true,
			biasDType: Float32,
		},
		// Implicit-GEMM path
		{
			name:      "3x3_implicit_gemm_resnet_bias_f16",
			path:      "implicit_gemm",
			inShape:   []int64{2, 64, 14, 14},
			wShape:    []int64{64, 64, 3, 3},
			cfg:       Conv2DConfig{Strides: [2]int64{1, 1}, Pads: [4]int64{1, 1, 1, 1}, Dilations: [2]int64{1, 1}, Groups: 1},
			hasBias:   true,
			biasDType: Float16,
		},
		{
			name:      "3x3_implicit_gemm_odd_bias_f32",
			path:      "implicit_gemm",
			inShape:   []int64{3, 11, 9, 7},
			wShape:    []int64{15, 11, 3, 3},
			cfg:       Conv2DConfig{Strides: [2]int64{1, 1}, Pads: [4]int64{1, 1, 1, 1}, Dilations: [2]int64{1, 1}, Groups: 1},
			hasBias:   true,
			biasDType: Float32,
		},
		{
			name:      "5x5_strided_asymmetric_pad",
			path:      "implicit_gemm",
			inShape:   []int64{2, 12, 13, 15},
			wShape:    []int64{16, 12, 5, 5},
			cfg:       Conv2DConfig{Strides: [2]int64{2, 2}, Pads: [4]int64{2, 1, 1, 2}, Dilations: [2]int64{1, 1}, Groups: 1},
			hasBias:   true,
			biasDType: Float16,
		},
		{
			name:    "7x7_resnet_stem_nobias",
			path:    "implicit_gemm",
			inShape: []int64{2, 3, 28, 28},
			wShape:  []int64{16, 3, 7, 7},
			cfg:     Conv2DConfig{Strides: [2]int64{2, 2}, Pads: [4]int64{3, 3, 3, 3}, Dilations: [2]int64{1, 1}, Groups: 1},
		},
		{
			name:      "dilated_3x3_implicit_gemm",
			path:      "implicit_gemm",
			inShape:   []int64{2, 13, 11, 9},
			wShape:    []int64{17, 13, 3, 3},
			cfg:       Conv2DConfig{Strides: [2]int64{1, 1}, Pads: [4]int64{2, 2, 2, 2}, Dilations: [2]int64{2, 2}, Groups: 1},
			hasBias:   true,
			biasDType: Float16,
		},
		{
			name:      "grouped_g2_implicit_gemm",
			path:      "implicit_gemm",
			inShape:   []int64{2, 16, 8, 8},
			wShape:    []int64{16, 8, 3, 3},
			cfg:       Conv2DConfig{Strides: [2]int64{1, 1}, Pads: [4]int64{1, 1, 1, 1}, Dilations: [2]int64{1, 1}, Groups: 2},
			hasBias:   true,
			biasDType: Float32,
		},
		{
			name:      "strided_1x1_implicit_gemm_fallback",
			path:      "implicit_gemm",
			inShape:   []int64{2, 16, 8, 8},
			wShape:    []int64{16, 16, 1, 1},
			cfg:       Conv2DConfig{Strides: [2]int64{2, 2}, Dilations: [2]int64{1, 1}, Groups: 1},
			hasBias:   true,
			biasDType: Float16,
		},
		{
			name:      "padded_1x1_implicit_gemm_fallback",
			path:      "implicit_gemm",
			inShape:   []int64{2, 16, 6, 6},
			wShape:    []int64{16, 16, 1, 1},
			cfg:       Conv2DConfig{Strides: [2]int64{1, 1}, Pads: [4]int64{1, 1, 1, 1}, Dilations: [2]int64{1, 1}, Groups: 1},
			hasBias:   true,
			biasDType: Float16,
		},
		// Direct / depthwise fallback
		{
			name:      "1x1_direct_small_bias_f16",
			path:      "direct",
			inShape:   []int64{1, 3, 3, 5},
			wShape:    []int64{3, 3, 1, 1},
			cfg:       Conv2DConfig{Strides: [2]int64{1, 1}, Dilations: [2]int64{1, 1}, Groups: 1},
			hasBias:   true,
			biasDType: Float16,
		},
		{
			name:      "grouped_g4_direct_fallback",
			path:      "direct",
			inShape:   []int64{2, 8, 7, 7},
			wShape:    []int64{12, 2, 3, 3},
			cfg:       Conv2DConfig{Strides: [2]int64{1, 1}, Pads: [4]int64{1, 1, 1, 1}, Dilations: [2]int64{1, 1}, Groups: 4},
			hasBias:   true,
			biasDType: Float32,
		},
		{
			name:      "depthwise_3x3_direct_fallback",
			path:      "direct",
			inShape:   []int64{2, 16, 9, 9},
			wShape:    []int64{16, 1, 3, 3},
			cfg:       Conv2DConfig{Strides: [2]int64{1, 1}, Pads: [4]int64{1, 1, 1, 1}, Dilations: [2]int64{1, 1}, Groups: 16},
			hasBias:   true,
			biasDType: Float16,
		},
	}

	for idx, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var (
				outShape, shapeErr = Conv2DShape(tc.inShape, tc.wShape, tc.cfg)
				inCount            = tc.inShape[0] * tc.inShape[1] * tc.inShape[2] * tc.inShape[3]
				wCount             = tc.wShape[0] * tc.wShape[1] * tc.wShape[2] * tc.wShape[3]
				seed               = uint64(900 + idx*17)
				inRaw              = attentionValues(inCount, seed, 1)
				wRaw               = attentionValues(wCount, seed+1, 2)
				inRef              = roundToDType(inRaw, Float16)
				wRef               = roundToDType(wRaw, Float16)
				bRaw               []float32
				bRef               []float32
			)
			requireError(t, shapeErr, nil)
			if tc.hasBias {
				bRaw = attentionValues(tc.wShape[0], seed+2, 3)
				bRef = roundToDType(bRaw, tc.biasDType)
			}
			var ref64 = refConv2DFP64(inRef, tc.inShape, wRef, tc.wShape, bRef, tc.cfg)

			var (
				inT  = requireTensorWithDType(t, dev, Float16, tc.inShape...)
				wT   = requireTensorWithDType(t, dev, Float16, tc.wShape...)
				outT = requireTensorWithDType(t, dev, Float16, outShape...)
				bT   *Tensor
			)
			defer inT.Close()
			defer wT.Close()
			defer outT.Close()

			requireError(t, inT.UploadFloat32As(inRaw), nil)
			requireError(t, wT.UploadFloat32As(wRaw), nil)
			if tc.hasBias {
				bT = requireTensorWithDType(t, dev, tc.biasDType, tc.wShape[0])
				defer bT.Close()
				if tc.biasDType == Float32 {
					requireError(t, bT.Upload(bRaw), nil)
				} else {
					requireError(t, bT.UploadFloat32As(bRaw), nil)
				}
			}

			var scope, sErr = dev.NewScope()
			requireError(t, sErr, nil)
			defer scope.Close()
			requireError(t, scope.Conv2D(inT, wT, bT, outT, tc.cfg), nil)
			requireError(t, scope.Submit(ctx), nil)
			requireError(t, scope.Wait(ctx), nil)
			requireError(t, scope.Close(), nil)

			var (
				got                   = downloadFloat16AsFloat32(t, outT)
				p50, p95, p99, maxAbs = conv2DErrorStats(got, ref64)
				maxQuantDiff          float64
			)
			for i := range got {
				var (
					wantF16 = Float16ToFloat32(Float32ToFloat16(float32(ref64[i])))
					ulp     = fp16ULP(wantF16)
					diff    = math.Abs(float64(got[i]) - float64(wantF16))
					tol     = ulp + 5e-5
				)
				if diff > maxQuantDiff {
					maxQuantDiff = diff
				}
				// Allow 1 FP16 ULP + 5e-5 FP32 dot-product rounding floor (for near-zero cancellations).
				if diff > tol {
					t.Fatalf("%s[%d]: got=%g wantF16=%g ref64=%g diff=%g tol=%g (ulp=%g)",
						tc.name, i, got[i], wantF16, ref64[i], diff, tol, ulp)
				}
			}
			t.Logf("%s (%s): n=%d p50=%.3e p95=%.3e p99=%.3e maxAbs=%.3e maxQuantDiff=%.3e",
				tc.name, tc.path, len(got), p50, p95, p99, maxAbs, maxQuantDiff)
		})
	}
}

func Test_Conv2D_Metal_Float16Activations_SpecialValues(t *testing.T) {
	var (
		dev = requireMetalDevice(t)
		ctx = context.Background()
	)
	type specialCase struct {
		name    string
		inShape []int64
		wShape  []int64
		cfg     Conv2DConfig
	}
	var cases = []specialCase{
		{
			name:    "1x1_fast_path_odd_K_and_0xInf",
			inShape: []int64{2, 19, 5, 7},
			wShape:  []int64{11, 19, 1, 1},
			cfg:     Conv2DConfig{Strides: [2]int64{1, 1}, Dilations: [2]int64{1, 1}, Groups: 1},
		},
		{
			name:    "implicit_gemm_odd_K_padded",
			inShape: []int64{2, 9, 4, 4},
			wShape:  []int64{10, 9, 3, 3},
			cfg:     Conv2DConfig{Strides: [2]int64{1, 1}, Pads: [4]int64{1, 1, 1, 1}, Dilations: [2]int64{1, 1}, Groups: 1},
		},
		{
			name:    "direct_fallback_padded",
			inShape: []int64{1, 3, 4, 4},
			wShape:  []int64{4, 3, 3, 3},
			cfg:     Conv2DConfig{Strides: [2]int64{1, 1}, Pads: [4]int64{1, 1, 1, 1}, Dilations: [2]int64{1, 1}, Groups: 1},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var (
				outShape, shapeErr = Conv2DShape(tc.inShape, tc.wShape, tc.cfg)
				inCount            = tc.inShape[0] * tc.inShape[1] * tc.inShape[2] * tc.inShape[3]
				wCount             = tc.wShape[0] * tc.wShape[1] * tc.wShape[2] * tc.wShape[3]
				inData             = make([]float32, inCount)
				wData              = make([]float32, wCount)
				inSpatial          = int(tc.inShape[2] * tc.inShape[3])
				kSpatial           = int(tc.wShape[2] * tc.wShape[3])
			)
			requireError(t, shapeErr, nil)
			for i := range inData {
				inData[i] = 1.0
			}
			for i := range wData {
				wData[i] = 1.0
			}
			// Inject NaN, +Inf, -Inf, and 0*Inf into distinct channels/positions.
			inData[0] = float32(math.NaN())
			inData[1*inSpatial+1] = float32(math.Inf(1))
			inData[2*inSpatial+2] = float32(math.Inf(-1))
			// Channel 1, output channel 1: weight = 0 -> 0 * (+Inf) = NaN.
			wData[1*int(tc.wShape[1])*kSpatial+1*kSpatial] = 0.0

			var (
				inT  = requireTensorWithDType(t, dev, Float16, tc.inShape...)
				wT   = requireTensorWithDType(t, dev, Float16, tc.wShape...)
				outT = requireTensorWithDType(t, dev, Float16, outShape...)
			)
			defer inT.Close()
			defer wT.Close()
			defer outT.Close()

			requireError(t, inT.UploadFloat32As(inData), nil)
			requireError(t, wT.UploadFloat32As(wData), nil)

			var scope, sErr = dev.NewScope()
			requireError(t, sErr, nil)
			defer scope.Close()
			requireError(t, scope.Conv2D(inT, wT, nil, outT, tc.cfg), nil)
			requireError(t, scope.Submit(ctx), nil)
			requireError(t, scope.Wait(ctx), nil)
			requireError(t, scope.Close(), nil)

			var (
				got   = downloadFloat16AsFloat32(t, outT)
				ref64 = refConv2DFP64(roundToDType(inData, Float16), tc.inShape, roundToDType(wData, Float16), tc.wShape, nil, tc.cfg)
			)
			for i := range got {
				var want = Float16ToFloat32(Float32ToFloat16(float32(ref64[i])))
				if math.IsNaN(float64(want)) {
					if !math.IsNaN(float64(got[i])) {
						t.Fatalf("%s[%d]: got %v, want NaN", tc.name, i, got[i])
					}
					continue
				}
				if math.IsInf(float64(want), 0) {
					if !math.IsInf(float64(got[i]), int(math.Copysign(1, float64(want)))) {
						t.Fatalf("%s[%d]: got %v, want %v", tc.name, i, got[i], want)
					}
					continue
				}
				if math.Abs(float64(got[i])-float64(want)) > fp16ULP(want) {
					t.Fatalf("%s[%d]: got %v, want %v", tc.name, i, got[i], want)
				}
			}
		})
	}

	// Prove FP32 accumulation (no intermediate FP16 overflow when partial sum > 65504).
	t.Run("fp32_accumulation_no_intermediate_overflow", func(t *testing.T) {
		type accCase struct {
			name    string
			inShape []int64
			wShape  []int64
			cfg     Conv2DConfig
		}
		var accCases = []accCase{
			{
				name:    "1x1_fast_path",
				inShape: []int64{1, 8, 2, 4},
				wShape:  []int64{8, 8, 1, 1},
				cfg:     Conv2DConfig{Strides: [2]int64{1, 1}, Dilations: [2]int64{1, 1}, Groups: 1},
			},
			{
				name:    "implicit_gemm",
				inShape: []int64{1, 8, 3, 3},
				wShape:  []int64{8, 8, 3, 3},
				cfg:     Conv2DConfig{Strides: [2]int64{1, 1}, Pads: [4]int64{1, 1, 1, 1}, Dilations: [2]int64{1, 1}, Groups: 1},
			},
			{
				name:    "direct_fallback",
				inShape: []int64{1, 8, 2, 2},
				wShape:  []int64{4, 8, 1, 1},
				cfg:     Conv2DConfig{Strides: [2]int64{1, 1}, Dilations: [2]int64{1, 1}, Groups: 1},
			},
		}
		for _, tc := range accCases {
			t.Run(tc.name, func(t *testing.T) {
				var (
					outShape, shapeErr = Conv2DShape(tc.inShape, tc.wShape, tc.cfg)
					inSpatial          = int(tc.inShape[2] * tc.inShape[3])
					kSpatial           = int(tc.wShape[2] * tc.wShape[3])
					inData             = make([]float32, tc.inShape[0]*tc.inShape[1]*tc.inShape[2]*tc.inShape[3])
					wData              = make([]float32, tc.wShape[0]*tc.wShape[1]*tc.wShape[2]*tc.wShape[3])
				)
				requireError(t, shapeErr, nil)
				// First 4 input channels = +20000 (sum = +80000 > 65504 FP16 max),
				// next 4 input channels = -20000 -> FP32 sum cancels cleanly to 0.
				for c := range 8 {
					var val float32 = 20000.0
					if c >= 4 {
						val = -20000.0
					}
					for s := range inSpatial {
						inData[c*inSpatial+s] = val
					}
				}
				for i := range wData {
					wData[i] = 1.0
				}
				// Add a small bias of 7.5 to verify non-zero exact result after cancellation.
				var bData = make([]float32, tc.wShape[0])
				for i := range bData {
					bData[i] = 7.5
				}
				_ = kSpatial

				var (
					inT  = requireTensorWithDType(t, dev, Float16, tc.inShape...)
					wT   = requireTensorWithDType(t, dev, Float16, tc.wShape...)
					bT   = requireTensorWithDType(t, dev, Float16, tc.wShape[0])
					outT = requireTensorWithDType(t, dev, Float16, outShape...)
				)
				defer inT.Close()
				defer wT.Close()
				defer bT.Close()
				defer outT.Close()

				requireError(t, inT.UploadFloat32As(inData), nil)
				requireError(t, wT.UploadFloat32As(wData), nil)
				requireError(t, bT.UploadFloat32As(bData), nil)

				var scope, sErr = dev.NewScope()
				requireError(t, sErr, nil)
				defer scope.Close()
				requireError(t, scope.Conv2D(inT, wT, bT, outT, tc.cfg), nil)
				requireError(t, scope.Submit(ctx), nil)
				requireError(t, scope.Wait(ctx), nil)
				requireError(t, scope.Close(), nil)

				var got = downloadFloat16AsFloat32(t, outT)
				for i, v := range got {
					if v != 7.5 {
						t.Fatalf("%s[%d]: got %v, want 7.5 (FP32 accumulation)", tc.name, i, v)
					}
				}
			})
		}
	})
}

func Test_Conv2D_Metal_Float16Activations_ResNetBottleneck_1Scope(t *testing.T) {
	var (
		dev  = requireMetalDevice(t)
		ctx  = context.Background()
		n    = int64(2)
		cIn  = int64(32)
		cMid = int64(16)
		h, w = int64(14), int64(14)
		eps  = float32(1e-5)
		cfg1 = Conv2DConfig{Strides: [2]int64{1, 1}, Dilations: [2]int64{1, 1}, Groups: 1}
		cfg3 = Conv2DConfig{Strides: [2]int64{1, 1}, Pads: [4]int64{1, 1, 1, 1}, Dilations: [2]int64{1, 1}, Groups: 1}
		pCfg = Pool2DConfig{Kernel: [2]int64{3, 3}, Strides: [2]int64{2, 2}, Pads: [4]int64{1, 1, 1, 1}, Dilations: [2]int64{1, 1}}
	)
	// Scale inputs/weights slightly so stacked 3-conv bottleneck outputs stay in O(1..10) range.
	var (
		inDat = attentionValues(n*cIn*h*w, 1201, 1)
		w1Dat = attentionValues(cMid*cIn*1*1, 1213, 2)
		w2Dat = attentionValues(cMid*cMid*3*3, 1217, 3)
		w3Dat = attentionValues(cIn*cMid*1*1, 1223, 4)
	)
	for i := range w1Dat {
		w1Dat[i] *= 0.1
	}
	for i := range w2Dat {
		w2Dat[i] *= 0.1
	}
	for i := range w3Dat {
		w3Dat[i] *= 0.1
	}
	makeBN := func(ch int64, seed uint64) (sc, bi, mn, va []float32) {
		sc = attentionValues(ch, seed, 1)
		bi = attentionValues(ch, seed+1, 2)
		mn = attentionValues(ch, seed+2, 3)
		va = make([]float32, ch)
		for i := range va {
			va[i] = 0.5 + float32(i%5)*0.1
		}
		return sc, bi, mn, va
	}
	var (
		sc1, bi1, mn1, va1 = makeBN(cMid, 1301)
		sc2, bi2, mn2, va2 = makeBN(cMid, 1311)
		sc3, bi3, mn3, va3 = makeBN(cIn, 1321)
	)

	// Run FP32 reference in 1 Scope (FP16 weights, FP32 activations).
	runFP32 := func() (out []float32) {
		var (
			inT    = requireTensor(t, dev, n, cIn, h, w)
			w1T    = requireTensorWithDType(t, dev, Float16, cMid, cIn, 1, 1)
			w2T    = requireTensorWithDType(t, dev, Float16, cMid, cMid, 3, 3)
			w3T    = requireTensorWithDType(t, dev, Float16, cIn, cMid, 1, 1)
			sc1T   = requireTensor(t, dev, cMid)
			bi1T   = requireTensor(t, dev, cMid)
			mn1T   = requireTensor(t, dev, cMid)
			va1T   = requireTensor(t, dev, cMid)
			sc2T   = requireTensor(t, dev, cMid)
			bi2T   = requireTensor(t, dev, cMid)
			mn2T   = requireTensor(t, dev, cMid)
			va2T   = requireTensor(t, dev, cMid)
			sc3T   = requireTensor(t, dev, cIn)
			bi3T   = requireTensor(t, dev, cIn)
			mn3T   = requireTensor(t, dev, cIn)
			va3T   = requireTensor(t, dev, cIn)
			c1Out  = requireTensor(t, dev, n, cMid, h, w)
			bn1Out = requireTensor(t, dev, n, cMid, h, w)
			r1Out  = requireTensor(t, dev, n, cMid, h, w)
			c2Out  = requireTensor(t, dev, n, cMid, h, w)
			bn2Out = requireTensor(t, dev, n, cMid, h, w)
			r2Out  = requireTensor(t, dev, n, cMid, h, w)
			c3Out  = requireTensor(t, dev, n, cIn, h, w)
			bn3Out = requireTensor(t, dev, n, cIn, h, w)
			addOut = requireTensor(t, dev, n, cIn, h, w)
			r3Out  = requireTensor(t, dev, n, cIn, h, w)
			pOut   = requireTensor(t, dev, n, cIn, h/2, w/2)
		)
		defer inT.Close()
		defer w1T.Close()
		defer w2T.Close()
		defer w3T.Close()
		defer sc1T.Close()
		defer bi1T.Close()
		defer mn1T.Close()
		defer va1T.Close()
		defer sc2T.Close()
		defer bi2T.Close()
		defer mn2T.Close()
		defer va2T.Close()
		defer sc3T.Close()
		defer bi3T.Close()
		defer mn3T.Close()
		defer va3T.Close()
		defer c1Out.Close()
		defer bn1Out.Close()
		defer r1Out.Close()
		defer c2Out.Close()
		defer bn2Out.Close()
		defer r2Out.Close()
		defer c3Out.Close()
		defer bn3Out.Close()
		defer addOut.Close()
		defer r3Out.Close()
		defer pOut.Close()

		requireError(t, inT.Upload(roundToDType(inDat, Float16)), nil)
		requireError(t, w1T.UploadFloat32As(w1Dat), nil)
		requireError(t, w2T.UploadFloat32As(w2Dat), nil)
		requireError(t, w3T.UploadFloat32As(w3Dat), nil)
		requireError(t, sc1T.Upload(sc1), nil)
		requireError(t, bi1T.Upload(bi1), nil)
		requireError(t, mn1T.Upload(mn1), nil)
		requireError(t, va1T.Upload(va1), nil)
		requireError(t, sc2T.Upload(sc2), nil)
		requireError(t, bi2T.Upload(bi2), nil)
		requireError(t, mn2T.Upload(mn2), nil)
		requireError(t, va2T.Upload(va2), nil)
		requireError(t, sc3T.Upload(sc3), nil)
		requireError(t, bi3T.Upload(bi3), nil)
		requireError(t, mn3T.Upload(mn3), nil)
		requireError(t, va3T.Upload(va3), nil)

		var scope, err = dev.NewScope()
		requireError(t, err, nil)
		defer scope.Close()
		requireError(t, scope.Conv2D(inT, w1T, nil, c1Out, cfg1), nil)
		requireError(t, scope.BatchNorm(c1Out, sc1T, bi1T, mn1T, va1T, bn1Out, eps), nil)
		requireError(t, scope.ReLU(bn1Out, r1Out), nil)
		requireError(t, scope.Conv2D(r1Out, w2T, nil, c2Out, cfg3), nil)
		requireError(t, scope.BatchNorm(c2Out, sc2T, bi2T, mn2T, va2T, bn2Out, eps), nil)
		requireError(t, scope.ReLU(bn2Out, r2Out), nil)
		requireError(t, scope.Conv2D(r2Out, w3T, nil, c3Out, cfg1), nil)
		requireError(t, scope.BatchNorm(c3Out, sc3T, bi3T, mn3T, va3T, bn3Out, eps), nil)
		requireError(t, scope.Add(bn3Out, inT, addOut), nil)
		requireError(t, scope.ReLU(addOut, r3Out), nil)
		requireError(t, scope.MaxPool2D(r3Out, pOut, pCfg), nil)
		requireError(t, scope.Submit(ctx), nil)
		requireError(t, scope.Wait(ctx), nil)
		requireError(t, scope.Close(), nil)

		out = make([]float32, n*cIn*(h/2)*(w/2))
		requireError(t, pOut.DownloadInto(out), nil)
		return out
	}

	// Run Cast(FP32->FP16) -> 11-op FP16 bottleneck -> Cast(FP16->FP32) in 1 Scope.
	runFP16WithCast := func() (out []float32) {
		var (
			inF32  = requireTensor(t, dev, n, cIn, h, w)
			inF16  = requireTensorWithDType(t, dev, Float16, n, cIn, h, w)
			w1T    = requireTensorWithDType(t, dev, Float16, cMid, cIn, 1, 1)
			w2T    = requireTensorWithDType(t, dev, Float16, cMid, cMid, 3, 3)
			w3T    = requireTensorWithDType(t, dev, Float16, cIn, cMid, 1, 1)
			sc1T   = requireTensor(t, dev, cMid)
			bi1T   = requireTensor(t, dev, cMid)
			mn1T   = requireTensor(t, dev, cMid)
			va1T   = requireTensor(t, dev, cMid)
			sc2T   = requireTensor(t, dev, cMid)
			bi2T   = requireTensor(t, dev, cMid)
			mn2T   = requireTensor(t, dev, cMid)
			va2T   = requireTensor(t, dev, cMid)
			sc3T   = requireTensor(t, dev, cIn)
			bi3T   = requireTensor(t, dev, cIn)
			mn3T   = requireTensor(t, dev, cIn)
			va3T   = requireTensor(t, dev, cIn)
			c1Out  = requireTensorWithDType(t, dev, Float16, n, cMid, h, w)
			bn1Out = requireTensorWithDType(t, dev, Float16, n, cMid, h, w)
			r1Out  = requireTensorWithDType(t, dev, Float16, n, cMid, h, w)
			c2Out  = requireTensorWithDType(t, dev, Float16, n, cMid, h, w)
			bn2Out = requireTensorWithDType(t, dev, Float16, n, cMid, h, w)
			r2Out  = requireTensorWithDType(t, dev, Float16, n, cMid, h, w)
			c3Out  = requireTensorWithDType(t, dev, Float16, n, cIn, h, w)
			bn3Out = requireTensorWithDType(t, dev, Float16, n, cIn, h, w)
			addOut = requireTensorWithDType(t, dev, Float16, n, cIn, h, w)
			r3Out  = requireTensorWithDType(t, dev, Float16, n, cIn, h, w)
			pF16   = requireTensorWithDType(t, dev, Float16, n, cIn, h/2, w/2)
			pOut   = requireTensor(t, dev, n, cIn, h/2, w/2)
		)
		defer inF32.Close()
		defer inF16.Close()
		defer w1T.Close()
		defer w2T.Close()
		defer w3T.Close()
		defer sc1T.Close()
		defer bi1T.Close()
		defer mn1T.Close()
		defer va1T.Close()
		defer sc2T.Close()
		defer bi2T.Close()
		defer mn2T.Close()
		defer va2T.Close()
		defer sc3T.Close()
		defer bi3T.Close()
		defer mn3T.Close()
		defer va3T.Close()
		defer c1Out.Close()
		defer bn1Out.Close()
		defer r1Out.Close()
		defer c2Out.Close()
		defer bn2Out.Close()
		defer r2Out.Close()
		defer c3Out.Close()
		defer bn3Out.Close()
		defer addOut.Close()
		defer r3Out.Close()
		defer pF16.Close()
		defer pOut.Close()

		requireError(t, inF32.Upload(inDat), nil)
		requireError(t, w1T.UploadFloat32As(w1Dat), nil)
		requireError(t, w2T.UploadFloat32As(w2Dat), nil)
		requireError(t, w3T.UploadFloat32As(w3Dat), nil)
		requireError(t, sc1T.Upload(sc1), nil)
		requireError(t, bi1T.Upload(bi1), nil)
		requireError(t, mn1T.Upload(mn1), nil)
		requireError(t, va1T.Upload(va1), nil)
		requireError(t, sc2T.Upload(sc2), nil)
		requireError(t, bi2T.Upload(bi2), nil)
		requireError(t, mn2T.Upload(mn2), nil)
		requireError(t, va2T.Upload(va2), nil)
		requireError(t, sc3T.Upload(sc3), nil)
		requireError(t, bi3T.Upload(bi3), nil)
		requireError(t, mn3T.Upload(mn3), nil)
		requireError(t, va3T.Upload(va3), nil)

		var scope, err = dev.NewScope()
		requireError(t, err, nil)
		defer scope.Close()
		requireError(t, scope.Cast(inF32, inF16), nil)
		requireError(t, scope.Conv2D(inF16, w1T, nil, c1Out, cfg1), nil)
		requireError(t, scope.BatchNorm(c1Out, sc1T, bi1T, mn1T, va1T, bn1Out, eps), nil)
		requireError(t, scope.ReLU(bn1Out, r1Out), nil)
		requireError(t, scope.Conv2D(r1Out, w2T, nil, c2Out, cfg3), nil)
		requireError(t, scope.BatchNorm(c2Out, sc2T, bi2T, mn2T, va2T, bn2Out, eps), nil)
		requireError(t, scope.ReLU(bn2Out, r2Out), nil)
		requireError(t, scope.Conv2D(r2Out, w3T, nil, c3Out, cfg1), nil)
		requireError(t, scope.BatchNorm(c3Out, sc3T, bi3T, mn3T, va3T, bn3Out, eps), nil)
		requireError(t, scope.Add(bn3Out, inF16, addOut), nil)
		requireError(t, scope.ReLU(addOut, r3Out), nil)
		requireError(t, scope.MaxPool2D(r3Out, pF16, pCfg), nil)
		requireError(t, scope.Cast(pF16, pOut), nil)
		requireError(t, scope.Submit(ctx), nil)
		requireError(t, scope.Wait(ctx), nil)
		requireError(t, scope.Close(), nil)

		out = make([]float32, n*cIn*(h/2)*(w/2))
		requireError(t, pOut.DownloadInto(out), nil)
		return out
	}

	var (
		ref    = runFP32()
		got    = runFP16WithCast()
		maxAbs float64
		maxRef float64
	)
	for i := range ref {
		var (
			a = math.Abs(float64(ref[i]))
			d = math.Abs(float64(got[i]) - float64(ref[i]))
		)
		if a > maxRef {
			maxRef = a
		}
		if d > maxAbs {
			maxAbs = d
		}
	}
	var maxRel = maxAbs / math.Max(maxRef, 1.0)
	t.Logf("1-Scope ResNet-50 bottleneck FP16 vs FP32: n=%d maxRef=%.3f maxAbs=%.3e maxRel=%.3e", len(ref), maxRef, maxAbs, maxRel)
	if maxRel > 5e-3 {
		t.Fatalf("1-Scope ResNet-50 bottleneck FP16 vs FP32 maxRel=%.3e (maxAbs=%.3e, maxRef=%.3f) exceeds 5e-3", maxRel, maxAbs, maxRef)
	}
}

func Test_Conv2D_Metal_Float16Activations_ConcurrentStress(t *testing.T) {
	var (
		dev = requireMetalDevice(t)
		ctx = context.Background()
	)
	type job struct {
		name    string
		inShape []int64
		wShape  []int64
		cfg     Conv2DConfig
	}
	var jobs = []job{
		{
			name:    "1x1",
			inShape: []int64{2, 32, 8, 8},
			wShape:  []int64{32, 32, 1, 1},
			cfg:     Conv2DConfig{Strides: [2]int64{1, 1}, Dilations: [2]int64{1, 1}, Groups: 1},
		},
		{
			name:    "implicit_gemm",
			inShape: []int64{2, 16, 8, 8},
			wShape:  []int64{16, 16, 3, 3},
			cfg:     Conv2DConfig{Strides: [2]int64{1, 1}, Pads: [4]int64{1, 1, 1, 1}, Dilations: [2]int64{1, 1}, Groups: 1},
		},
		{
			name:    "direct",
			inShape: []int64{1, 4, 5, 5},
			wShape:  []int64{4, 1, 3, 3},
			cfg:     Conv2DConfig{Strides: [2]int64{1, 1}, Pads: [4]int64{1, 1, 1, 1}, Dilations: [2]int64{1, 1}, Groups: 4},
		},
	}

	const (
		workers = 8
		iters   = 16
	)
	for jIdx, jb := range jobs {
		t.Run(jb.name, func(t *testing.T) {
			var (
				outShape, shapeErr = Conv2DShape(jb.inShape, jb.wShape, jb.cfg)
				inCount            = jb.inShape[0] * jb.inShape[1] * jb.inShape[2] * jb.inShape[3]
				wCount             = jb.wShape[0] * jb.wShape[1] * jb.wShape[2] * jb.wShape[3]
				inData             = attentionValues(inCount, uint64(1400+jIdx*11), 1)
				wData              = attentionValues(wCount, uint64(1401+jIdx*11), 2)
				bData              = attentionValues(jb.wShape[0], uint64(1402+jIdx*11), 3)
				inT                = requireTensorWithDType(t, dev, Float16, jb.inShape...)
				wT                 = requireTensorWithDType(t, dev, Float16, jb.wShape...)
				bT                 = requireTensorWithDType(t, dev, Float16, jb.wShape[0])
			)
			requireError(t, shapeErr, nil)
			defer inT.Close()
			defer wT.Close()
			defer bT.Close()
			requireError(t, inT.UploadFloat32As(inData), nil)
			requireError(t, wT.UploadFloat32As(wData), nil)
			requireError(t, bT.UploadFloat32As(bData), nil)

			// Capture baseline output.
			var baseline []uint16
			{
				var (
					outT       = requireTensorWithDType(t, dev, Float16, outShape...)
					scope, err = dev.NewScope()
				)
				requireError(t, err, nil)
				requireError(t, scope.Conv2D(inT, wT, bT, outT, jb.cfg), nil)
				requireError(t, scope.Submit(ctx), nil)
				requireError(t, scope.Wait(ctx), nil)
				requireError(t, scope.Close(), nil)
				baseline = make([]uint16, outT.Bytes()/2)
				requireError(t, outT.DownloadBitsInto(baseline), nil)
				requireError(t, outT.Close(), nil)
			}

			var (
				wg   sync.WaitGroup
				errs = make(chan error, workers)
			)
			for wID := range workers {
				wg.Add(1)
				go func(worker int) {
					defer wg.Done()
					var outT, err = dev.NewTensorWithDType(outShape, Float16)
					if err != nil {
						errs <- fmt.Errorf("worker %d alloc: %w", worker, err)
						return
					}
					defer outT.Close()
					var got = make([]uint16, outT.Bytes()/2)
					for iter := range iters {
						var scope *Scope
						if scope, err = dev.NewScope(); err != nil {
							errs <- fmt.Errorf("worker %d iter %d scope: %w", worker, iter, err)
							return
						}
						if err = scope.Conv2D(inT, wT, bT, outT, jb.cfg); err != nil {
							_ = scope.Close()
							errs <- fmt.Errorf("worker %d iter %d conv2d: %w", worker, iter, err)
							return
						}
						if err = scope.Submit(ctx); err != nil {
							_ = scope.Close()
							errs <- fmt.Errorf("worker %d iter %d submit: %w", worker, iter, err)
							return
						}
						if err = scope.Wait(ctx); err != nil {
							_ = scope.Close()
							errs <- fmt.Errorf("worker %d iter %d wait: %w", worker, iter, err)
							return
						}
						if err = scope.Close(); err != nil {
							errs <- fmt.Errorf("worker %d iter %d close: %w", worker, iter, err)
							return
						}
						if err = outT.DownloadBitsInto(got); err != nil {
							errs <- fmt.Errorf("worker %d iter %d download: %w", worker, iter, err)
							return
						}
						for i := range baseline {
							if got[i] != baseline[i] {
								errs <- fmt.Errorf("worker %d iter %d mismatch at index %d: got %04x want %04x", worker, iter, i, got[i], baseline[i])
								return
							}
						}
					}
				}(wID)
			}
			wg.Wait()
			close(errs)
			for err := range errs {
				t.Fatal(err)
			}
		})
	}
}

func Test_Conv2D_Metal_Float16Activations_ViewAliasAndLeaks(t *testing.T) {
	var (
		dev     = requireMetalDevice(t)
		ctx     = context.Background()
		native  = dev.state.backend.(metalBackend).runtime
		initial = native.ResourceSnapshot()
	)

	t.Run("view_alias_rejection_and_disjoint_views", func(t *testing.T) {
		var (
			cfg       = Conv2DConfig{Strides: [2]int64{1, 1}, Pads: [4]int64{1, 1, 1, 1}, Dilations: [2]int64{1, 1}, Groups: 1}
			cfg1x1    = Conv2DConfig{Strides: [2]int64{1, 1}, Dilations: [2]int64{1, 1}, Groups: 1}
			inBase    = requireTensorWithDType(t, dev, Float16, 1, 8, 2, 4)
			wBase     = requireTensorWithDType(t, dev, Float16, 8, 8, 1, 1)
			bBase     = requireTensorWithDType(t, dev, Float16, 8)
			outBase   = requireTensorWithDType(t, dev, Float16, 1, 8, 2, 4)
			inView, _ = inBase.View([]int64{1, 8, 2, 4})
			wView, _  = wBase.View([]int64{1, 8, 2, 4})
			bView, _  = bBase.View([]int64{1, 8, 1, 1})
			bIn       = requireTensorWithDType(t, dev, Float16, 1, 8, 1, 1)
			outView   *Tensor
			viewErr   error
		)
		outView, viewErr = outBase.View([]int64{1, 8, 2, 4})
		requireError(t, viewErr, nil)
		defer func() {
			for _, tensor := range []*Tensor{outView, bView, wView, inView, outBase, bIn, bBase, wBase, inBase} {
				requireError(t, tensor.Close(), nil)
			}
		}()

		var (
			inData = attentionValues(64, 1501, 1)
			wData  = attentionValues(64, 1502, 2)
			bData  = attentionValues(8, 1503, 3)
		)
		requireError(t, inBase.UploadFloat32As(inData), nil)
		requireError(t, wBase.UploadFloat32As(wData), nil)
		requireError(t, bBase.UploadFloat32As(bData), nil)
		requireError(t, bIn.UploadFloat32As(bData), nil)

		var aliasChecks = []struct {
			name string
			run  func(s *Scope) error
		}{
			{name: "input_view_alias", run: func(s *Scope) error { return s.Conv2D(inBase, wBase, bBase, inView, cfg1x1) }},
			{name: "weights_view_alias", run: func(s *Scope) error { return s.Conv2D(inBase, wBase, nil, wView, cfg1x1) }},
			{name: "bias_view_alias", run: func(s *Scope) error { return s.Conv2D(bIn, wBase, bBase, bView, cfg1x1) }},
			{name: "mixed_f32_dest_rejected", run: func(s *Scope) error {
				var dst32 = requireTensor(t, dev, 1, 8, 2, 4)
				defer dst32.Close()
				return s.Conv2D(inBase, wBase, bBase, dst32, cfg)
			}},
		}
		for _, tc := range aliasChecks {
			var scope, sErr = dev.NewScope()
			requireError(t, sErr, nil)
			if err := tc.run(scope); !errors.Is(err, ErrInvalid) {
				_ = scope.Close()
				t.Fatalf("%s err = %v, want %v", tc.name, err, ErrInvalid)
			}
			requireError(t, scope.Close(), nil)
		}

		// Disjoint Tensor.View input & destination execute cleanly and match FP64.
		var scope, sErr = dev.NewScope()
		requireError(t, sErr, nil)
		requireError(t, scope.Conv2D(inView, wBase, bBase, outView, cfg1x1), nil)
		requireError(t, scope.Submit(ctx), nil)
		requireError(t, scope.Wait(ctx), nil)
		requireError(t, scope.Close(), nil)

		var (
			got   = downloadFloat16AsFloat32(t, outView)
			ref64 = refConv2DFP64(roundToDType(inData, Float16), []int64{1, 8, 2, 4}, roundToDType(wData, Float16), []int64{8, 8, 1, 1}, roundToDType(bData, Float16), cfg1x1)
		)
		for i := range got {
			var (
				want = Float16ToFloat32(Float32ToFloat16(float32(ref64[i])))
				tol  = fp16ULP(want) + 5e-5
			)
			if diff := math.Abs(float64(got[i]) - float64(want)); diff > tol {
				t.Fatalf("view Conv2D[%d]: got=%g want=%g diff=%g tol=%g", i, got[i], want, diff, tol)
			}
		}
	})

	var final = native.ResourceSnapshot()
	if final.LiveBuffers != initial.LiveBuffers || final.LiveScopes != initial.LiveScopes {
		t.Fatalf("native resource leak: buffers %d->%d scopes %d->%d",
			initial.LiveBuffers, final.LiveBuffers, initial.LiveScopes, final.LiveScopes)
	}
}
