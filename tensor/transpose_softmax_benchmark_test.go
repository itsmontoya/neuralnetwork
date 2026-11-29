package tensor_test

import (
	"testing"

	"github.com/itsmontoya/neuralnetwork/tensor"
)

func Benchmark_TransposeInto(b *testing.B) {
	var tests = []struct {
		name        string
		inputShape  []int64
		permutation []int64
	}{
		{
			name:        "AttnKT_4x8x32x64_0132",
			inputShape:  []int64{4, 8, 32, 64},
			permutation: []int64{0, 1, 3, 2},
		},
		{
			name:        "AttnToHeads_4x32x8x64_0213",
			inputShape:  []int64{4, 32, 8, 64},
			permutation: []int64{0, 2, 1, 3},
		},
		{
			name:        "AttnFromHeads_4x8x32x64_0213",
			inputShape:  []int64{4, 8, 32, 64},
			permutation: []int64{0, 2, 1, 3},
		},
		{
			name:        "Mat2D_512x2048_10",
			inputShape:  []int64{512, 2048},
			permutation: []int64{1, 0},
		},
		{
			name:        "Identity_4x8x32x64_0123",
			inputShape:  []int64{4, 8, 32, 64},
			permutation: []int64{0, 1, 2, 3},
		},
	}

	for _, tt := range tests {
		b.Run(tt.name, func(b *testing.B) {
			var (
				input, output *tensor.Tensor
				outputShape   []int64
				err           error
			)

			if outputShape, err = tensor.TransposeShape(tt.inputShape, tt.permutation); err != nil {
				b.Fatal(err)
			}
			if input, err = tensor.FromFloat32(tt.inputShape, matrixProductBenchmarkValues(matrixProductElementCount(tt.inputShape))); err != nil {
				b.Fatal(err)
			}
			if output, err = tensor.New(tensor.Float32, outputShape); err != nil {
				b.Fatal(err)
			}

			b.ReportAllocs()
			b.ResetTimer()
			for b.Loop() {
				if err = tensor.TransposeInto(input, output, tt.permutation); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func Benchmark_SoftmaxInto(b *testing.B) {
	var tests = []struct {
		name  string
		shape []int64
		axis  int64
	}{
		{
			name:  "AttnScores_4x8x32x32_axisM1",
			shape: []int64{4, 8, 32, 32},
			axis:  -1,
		},
		{
			name:  "Batch_32x512_axisM1",
			shape: []int64{32, 512},
			axis:  -1,
		},
		{
			name:  "Strided_4x32x8x64_axis2",
			shape: []int64{4, 32, 8, 64},
			axis:  2,
		},
	}

	for _, tt := range tests {
		b.Run(tt.name, func(b *testing.B) {
			var (
				input, output *tensor.Tensor
				err           error
			)

			if input, err = tensor.FromFloat32(tt.shape, matrixProductBenchmarkValues(matrixProductElementCount(tt.shape))); err != nil {
				b.Fatal(err)
			}
			if output, err = tensor.New(tensor.Float32, tt.shape); err != nil {
				b.Fatal(err)
			}

			b.ReportAllocs()
			b.ResetTimer()
			for b.Loop() {
				if err = tensor.SoftmaxInto(input, output, tt.axis); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
