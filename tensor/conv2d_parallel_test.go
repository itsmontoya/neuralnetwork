package tensor

import (
	"math"
	"slices"
	"sync"
	"testing"
)

func conv2DReferenceFP64(input, weights, bias *Tensor, config Conv2DConfig) (out []float64) {
	var (
		shape, err  = Conv2DShape(input.shape, weights.shape, config)
		batches     = int(shape[0])
		outChannels = int(shape[1])
		outH        = int(shape[2])
		outW        = int(shape[3])
		inChannels  = int(input.shape[1])
		inH         = int(input.shape[2])
		inW         = int(input.shape[3])
		groupInCh   = int(weights.shape[1])
		groupOutCh  = outChannels / int(config.Groups)
		kernelH     = int(weights.shape[2])
		kernelW     = int(weights.shape[3])
		inPlane     = inH * inW
		outPlane    = outH * outW
		kernelPlane = kernelH * kernelW
		strideH     = int(config.Strides[0])
		strideW     = int(config.Strides[1])
		dilationH   = int(config.Dilations[0])
		dilationW   = int(config.Dilations[1])
		padTop      = int(config.Pads[0])
		padLeft     = int(config.Pads[1])
	)
	if err != nil {
		panic(err)
	}
	out = make([]float64, batches*outChannels*outPlane)
	for batch := 0; batch < batches; batch++ {
		for oc := 0; oc < outChannels; oc++ {
			var (
				groupIndex = oc / groupOutCh
				inBase     = (batch*inChannels + groupIndex*groupInCh) * inPlane
				wBase      = oc * groupInCh * kernelPlane
				outBase    = (batch*outChannels + oc) * outPlane
			)
			for oh := 0; oh < outH; oh++ {
				for ow := 0; ow < outW; ow++ {
					var sum float64
					for ic := 0; ic < groupInCh; ic++ {
						for kh := 0; kh < kernelH; kh++ {
							var ih = oh*strideH - padTop + kh*dilationH
							if ih < 0 || ih >= inH {
								continue
							}
							for kw := 0; kw < kernelW; kw++ {
								var iw = ow*strideW - padLeft + kw*dilationW
								if iw < 0 || iw >= inW {
									continue
								}
								var (
									inIdx = inBase + ic*inPlane + ih*inW + iw
									wIdx  = wBase + ic*kernelPlane + kh*kernelW + kw
								)
								sum += float64(input.floats[inIdx]) * float64(weights.floats[wIdx])
							}
						}
					}
					if bias != nil {
						sum += float64(bias.floats[oc])
					}
					out[outBase+oh*outW+ow] = sum
				}
			}
		}
	}
	return out
}

func Test_Conv2D_PointwiseAndParallel_FP64Parity(t *testing.T) {
	type testcase struct {
		name                           string
		batch, channels, height, width int64
		filters, groups                int64
		kernelH, kernelW               int64
		strides, dilations             [2]int64
		pads                           [4]int64
		bias                           bool
		maxAbsTol                      float64
	}

	var tests = []testcase{
		{
			name: "1x1_resnet_reduce_B16_bias", batch: 16, channels: 256, height: 14, width: 14,
			filters: 64, groups: 1, kernelH: 1, kernelW: 1,
			strides: [2]int64{1, 1}, dilations: [2]int64{1, 1}, bias: true, maxAbsTol: 2e-5,
		},
		{
			name: "1x1_resnet_expand_B16_nobias", batch: 16, channels: 64, height: 14, width: 14,
			filters: 256, groups: 1, kernelH: 1, kernelW: 1,
			strides: [2]int64{1, 1}, dilations: [2]int64{1, 1}, bias: false, maxAbsTol: 1e-5,
		},
		{
			name: "1x1_resnet_reduce_B1_bias", batch: 1, channels: 256, height: 28, width: 28,
			filters: 64, groups: 1, kernelH: 1, kernelW: 1,
			strides: [2]int64{1, 1}, dilations: [2]int64{1, 1}, bias: true, maxAbsTol: 2e-5,
		},
		{
			name: "1x1_odd_B3_bias", batch: 3, channels: 35, height: 19, width: 17,
			filters: 67, groups: 1, kernelH: 1, kernelW: 1,
			strides: [2]int64{1, 1}, dilations: [2]int64{1, 1}, bias: true, maxAbsTol: 5e-6,
		},
		{
			name: "1x1_batch_below_maxcpu_B2", batch: 2, channels: 64, height: 16, width: 16,
			filters: 64, groups: 1, kernelH: 1, kernelW: 1,
			strides: [2]int64{1, 1}, dilations: [2]int64{1, 1}, bias: true, maxAbsTol: 1e-5,
		},
		{
			name: "3x3_resnet_B16_bias", batch: 16, channels: 64, height: 14, width: 14,
			filters: 64, groups: 1, kernelH: 3, kernelW: 3,
			strides: [2]int64{1, 1}, dilations: [2]int64{1, 1}, pads: [4]int64{1, 1, 1, 1}, bias: true, maxAbsTol: 5e-5,
		},
		{
			name: "3x3_resnet_B1_nobias", batch: 1, channels: 64, height: 28, width: 28,
			filters: 64, groups: 1, kernelH: 3, kernelW: 3,
			strides: [2]int64{1, 1}, dilations: [2]int64{1, 1}, pads: [4]int64{1, 1, 1, 1}, bias: false, maxAbsTol: 5e-5,
		},
		{
			name: "3x3_odd_B3_bias", batch: 3, channels: 33, height: 19, width: 17,
			filters: 37, groups: 1, kernelH: 3, kernelW: 3,
			strides: [2]int64{1, 1}, dilations: [2]int64{1, 1}, pads: [4]int64{1, 1, 1, 1}, bias: true, maxAbsTol: 2e-5,
		},
		{
			name: "5x5_strided_padded_B3", batch: 3, channels: 16, height: 23, width: 21,
			filters: 24, groups: 1, kernelH: 5, kernelW: 5,
			strides: [2]int64{2, 2}, dilations: [2]int64{1, 1}, pads: [4]int64{2, 2, 2, 2}, bias: true, maxAbsTol: 5e-5,
		},
		{
			name: "7x7_strided_padded_B2", batch: 2, channels: 8, height: 25, width: 23,
			filters: 19, groups: 1, kernelH: 7, kernelW: 7,
			strides: [2]int64{2, 2}, dilations: [2]int64{1, 1}, pads: [4]int64{3, 3, 3, 3}, bias: true, maxAbsTol: 2e-5,
		},
		{
			name: "3x3_dilated_B2", batch: 2, channels: 16, height: 21, width: 19,
			filters: 24, groups: 1, kernelH: 3, kernelW: 3,
			strides: [2]int64{1, 1}, dilations: [2]int64{2, 2}, pads: [4]int64{2, 2, 2, 2}, bias: true, maxAbsTol: 2e-5,
		},
		{
			name: "3x3_grouped4_B4", batch: 4, channels: 32, height: 16, width: 16,
			filters: 48, groups: 4, kernelH: 3, kernelW: 3,
			strides: [2]int64{1, 1}, dilations: [2]int64{1, 1}, pads: [4]int64{1, 1, 1, 1}, bias: true, maxAbsTol: 2e-5,
		},
		{
			name: "3x3_depthwise_scalar_parallel_B4", batch: 4, channels: 32, height: 24, width: 24,
			filters: 32, groups: 32, kernelH: 3, kernelW: 3,
			strides: [2]int64{1, 1}, dilations: [2]int64{1, 1}, pads: [4]int64{1, 1, 1, 1}, bias: true, maxAbsTol: 1e-5,
		},
		{
			name: "3x3_filters3_scalar_parallel_B4", batch: 4, channels: 32, height: 28, width: 28,
			filters: 3, groups: 1, kernelH: 3, kernelW: 3,
			strides: [2]int64{1, 1}, dilations: [2]int64{1, 1}, pads: [4]int64{1, 1, 1, 1}, bias: true, maxAbsTol: 2e-5,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var (
				input, weights, bias, output *Tensor
				shape                        []int64
				config                       = Conv2DConfig{
					Strides:   tt.strides,
					Dilations: tt.dilations,
					Pads:      tt.pads,
					Groups:    tt.groups,
				}
				err error
			)
			if input, err = New(Float32, []int64{tt.batch, tt.channels, tt.height, tt.width}); err != nil {
				t.Fatal(err)
			}
			if weights, err = New(Float32, []int64{tt.filters, tt.channels / tt.groups, tt.kernelH, tt.kernelW}); err != nil {
				t.Fatal(err)
			}
			for i := range input.floats {
				input.floats[i] = float32((i*37+13)%199-99) / 131.0
			}
			for i := range weights.floats {
				weights.floats[i] = float32((i*53+7)%197-98) / 137.0
			}
			if tt.bias {
				if bias, err = New(Float32, []int64{tt.filters}); err != nil {
					t.Fatal(err)
				}
				for i := range bias.floats {
					bias.floats[i] = float32((i*29+5)%101-50) / 113.0
				}
			}
			if shape, err = Conv2DShape(input.shape, weights.shape, config); err != nil {
				t.Fatal(err)
			}
			if output, err = New(Float32, shape); err != nil {
				t.Fatal(err)
			}
			for i := range output.floats {
				output.floats[i] = float32(math.NaN())
			}

			if err = Conv2DInto(input, weights, bias, output, config); err != nil {
				t.Fatal(err)
			}

			var (
				ref  = conv2DReferenceFP64(input, weights, bias, config)
				errs = make([]float64, len(ref))
			)
			for i, want := range ref {
				var got = float64(output.floats[i])
				if math.IsNaN(got) || math.IsInf(got, 0) {
					t.Fatalf("non-finite output[%d] = %v, want %v", i, got, want)
				}
				errs[i] = math.Abs(got - want)
			}
			slices.Sort(errs)
			var (
				n      = len(errs)
				p50    = errs[n/2]
				p95    = errs[(n*95)/100]
				p99    = errs[(n*99)/100]
				maxErr = errs[n-1]
			)
			t.Logf("%s: elems=%d p50=%.3e p95=%.3e p99=%.3e max=%.3e", tt.name, n, p50, p95, p99, maxErr)
			if maxErr > tt.maxAbsTol {
				t.Fatalf("max abs err %.3e > tol %.3e", maxErr, tt.maxAbsTol)
			}
		})
	}
}

func Test_Conv2D_PointwiseAndParallel_SpecialValues(t *testing.T) {
	type testcase struct {
		name                           string
		batch, channels, height, width int64
		filters, groups                int64
		kernelH, kernelW               int64
		pads                           [4]int64
		bias                           bool
	}

	var tests = []testcase{
		{name: "1x1_B1_gemm", batch: 1, channels: 33, height: 17, width: 19, filters: 35, groups: 1, kernelH: 1, kernelW: 1, bias: true},
		{name: "1x1_B4_parallel_gemm", batch: 4, channels: 64, height: 14, width: 14, filters: 32, groups: 1, kernelH: 1, kernelW: 1, bias: true},
		{name: "3x3_B4_parallel_channel_blocks", batch: 4, channels: 32, height: 14, width: 14, filters: 19, groups: 1, kernelH: 3, kernelW: 3, pads: [4]int64{1, 1, 1, 1}, bias: true},
		{name: "3x3_B4_parallel_scalar", batch: 4, channels: 32, height: 24, width: 24, filters: 3, groups: 1, kernelH: 3, kernelW: 3, pads: [4]int64{1, 1, 1, 1}, bias: true},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var (
				input, weights, bias, output *Tensor
				shape                        []int64
				config                       = Conv2DConfig{
					Strides:   [2]int64{1, 1},
					Dilations: [2]int64{1, 1},
					Pads:      tt.pads,
					Groups:    tt.groups,
				}
				err error
			)
			if input, err = New(Float32, []int64{tt.batch, tt.channels, tt.height, tt.width}); err != nil {
				t.Fatal(err)
			}
			if weights, err = New(Float32, []int64{tt.filters, tt.channels / tt.groups, tt.kernelH, tt.kernelW}); err != nil {
				t.Fatal(err)
			}
			if bias, err = New(Float32, []int64{tt.filters}); err != nil {
				t.Fatal(err)
			}
			for i := range input.floats {
				input.floats[i] = float32(i%5-2) * 0.5
			}
			for i := range weights.floats {
				weights.floats[i] = float32(i%7-3) * 0.25
			}
			for i := range bias.floats {
				bias.floats[i] = float32(i%3-1) * 0.5
			}
			// Inject special IEEE-754 values: NaN, +Inf, -Inf, 0*Inf, -0.0, subnormal.
			input.floats[0] = float32(math.NaN())
			input.floats[1] = float32(math.Inf(1))
			input.floats[2] = float32(math.Inf(-1))
			input.floats[3] = 0
			input.floats[4] = math.Float32frombits(0x80000000)
			input.floats[5] = math.Float32frombits(0x00000001)
			weights.floats[0] = 1
			weights.floats[1] = 0 // 0 * +Inf = NaN
			weights.floats[2] = 2

			if shape, err = Conv2DShape(input.shape, weights.shape, config); err != nil {
				t.Fatal(err)
			}
			if output, err = New(Float32, shape); err != nil {
				t.Fatal(err)
			}
			if err = Conv2DInto(input, weights, bias, output, config); err != nil {
				t.Fatal(err)
			}

			var offset int
			for batch := 0; batch < int(shape[0]); batch++ {
				for oc := 0; oc < int(shape[1]); oc++ {
					for row := 0; row < int(shape[2]); row++ {
						for col := 0; col < int(shape[3]); col++ {
							var (
								want = conv2DValue(input, weights, batch, oc, row, col, config)
								got  = output.floats[offset]
							)
							if bias != nil {
								want += bias.floats[oc]
							}
							if math.IsNaN(float64(want)) {
								if !math.IsNaN(float64(got)) {
									t.Fatalf("output[%d] = %v, want NaN", offset, got)
								}
							} else if math.IsInf(float64(want), 0) {
								if math.Float32bits(got) != math.Float32bits(want) {
									t.Fatalf("output[%d] = %v, want %v", offset, got, want)
								}
							} else if math.Abs(float64(got)-float64(want)) > 1e-4 {
								t.Fatalf("output[%d] = %v, want %v", offset, got, want)
							}
							offset++
						}
					}
				}
			}
		})
	}
}

func Test_Conv2D_ConcurrentCallers(t *testing.T) {
	type testcase struct {
		name                           string
		batch, channels, height, width int64
		filters, groups                int64
		kernelH, kernelW               int64
		pads                           [4]int64
	}

	var tests = []testcase{
		{name: "1x1_B1", batch: 1, channels: 64, height: 16, width: 16, filters: 32, groups: 1, kernelH: 1, kernelW: 1},
		{name: "1x1_B4", batch: 4, channels: 64, height: 14, width: 14, filters: 32, groups: 1, kernelH: 1, kernelW: 1},
		{name: "3x3_B4_channel_blocks", batch: 4, channels: 32, height: 14, width: 14, filters: 16, groups: 1, kernelH: 3, kernelW: 3, pads: [4]int64{1, 1, 1, 1}},
		{name: "3x3_B4_scalar", batch: 4, channels: 32, height: 24, width: 24, filters: 3, groups: 1, kernelH: 3, kernelW: 3, pads: [4]int64{1, 1, 1, 1}},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var (
				input, weights, bias, expected *Tensor
				shape                          []int64
				config                         = Conv2DConfig{
					Strides:   [2]int64{1, 1},
					Dilations: [2]int64{1, 1},
					Pads:      tt.pads,
					Groups:    tt.groups,
				}
				err error
			)
			if input, err = New(Float32, []int64{tt.batch, tt.channels, tt.height, tt.width}); err != nil {
				t.Fatal(err)
			}
			if weights, err = New(Float32, []int64{tt.filters, tt.channels / tt.groups, tt.kernelH, tt.kernelW}); err != nil {
				t.Fatal(err)
			}
			if bias, err = New(Float32, []int64{tt.filters}); err != nil {
				t.Fatal(err)
			}
			for i := range input.floats {
				input.floats[i] = float32(i%17-8) * 0.125
			}
			for i := range weights.floats {
				weights.floats[i] = float32(i%13-6) * 0.125
			}
			for i := range bias.floats {
				bias.floats[i] = float32(i%7-3) * 0.125
			}
			if shape, err = Conv2DShape(input.shape, weights.shape, config); err != nil {
				t.Fatal(err)
			}
			if expected, err = New(Float32, shape); err != nil {
				t.Fatal(err)
			}
			if err = Conv2DInto(input, weights, bias, expected, config); err != nil {
				t.Fatal(err)
			}

			const workers = 8
			var (
				group sync.WaitGroup
				errs  = make(chan error, workers)
			)
			group.Add(workers)
			for range workers {
				go func() {
					defer group.Done()
					var (
						out   *Tensor
						local error
					)
					if out, local = New(Float32, shape); local != nil {
						errs <- local
						return
					}
					for range 4 {
						if local = Conv2DInto(input, weights, bias, out, config); local != nil {
							errs <- local
							return
						}
						for i, want := range expected.floats {
							if math.Float32bits(out.floats[i]) != math.Float32bits(want) {
								errs <- local
								t.Errorf("concurrent mismatch at %d: got %08x, want %08x", i, math.Float32bits(out.floats[i]), math.Float32bits(want))
								return
							}
						}
					}
				}()
			}
			group.Wait()
			close(errs)
			for err = range errs {
				if err != nil {
					t.Fatal(err)
				}
			}
		})
	}
}
