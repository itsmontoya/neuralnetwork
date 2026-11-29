package tensor_test

import (
	"math"
	"runtime"
	"testing"

	"github.com/itsmontoya/neuralnetwork/tensor"
)

func TestMatMulIntoStandardFP64(t *testing.T) {
	type testcase struct {
		name        string
		leftShape   []int64
		rightShape  []int64
		outputShape []int64
	}

	var tests = []testcase{
		{
			name:        "2D_M1_1024x512",
			leftShape:   []int64{1, 1024},
			rightShape:  []int64{1024, 512},
			outputShape: []int64{1, 512},
		},
		{
			name:        "2D_M32_512x512",
			leftShape:   []int64{32, 512},
			rightShape:  []int64{512, 512},
			outputShape: []int64{32, 512},
		},
		{
			name:        "2D_odd_17x65x257",
			leftShape:   []int64{17, 65},
			rightShape:  []int64{65, 257},
			outputShape: []int64{17, 257},
		},
		{
			name:        "3D_batched_3x17x65x33",
			leftShape:   []int64{3, 17, 65},
			rightShape:  []int64{3, 65, 33},
			outputShape: []int64{3, 17, 33},
		},
		{
			name:        "4D_AttnQK_4x8x32x64x32",
			leftShape:   []int64{4, 8, 32, 64},
			rightShape:  []int64{4, 8, 64, 32},
			outputShape: []int64{4, 8, 32, 32},
		},
		{
			name:        "4D_AttnSV_4x8x32x32x64",
			leftShape:   []int64{4, 8, 32, 32},
			rightShape:  []int64{4, 8, 32, 64},
			outputShape: []int64{4, 8, 32, 64},
		},
		{
			name:        "4D_broadcast_batch",
			leftShape:   []int64{2, 1, 17, 33},
			rightShape:  []int64{1, 3, 33, 19},
			outputShape: []int64{2, 3, 17, 19},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var (
				leftVals  = deterministicFloat32(shapeCount(tt.leftShape), 7, 29, 13)
				rightVals = deterministicFloat32(shapeCount(tt.rightShape), 11, 31, 17)
				left      *tensor.Tensor
				right     *tensor.Tensor
				output    *tensor.Tensor
				got       []float32
				want      []float64
				err       error
				inner     = int(tt.leftShape[len(tt.leftShape)-1])
				tol       = float64(max(1, inner)) * 1e-6
			)
			if left, err = tensor.FromFloat32(tt.leftShape, leftVals); err != nil {
				t.Fatal(err)
			}
			if right, err = tensor.FromFloat32(tt.rightShape, rightVals); err != nil {
				t.Fatal(err)
			}
			if output, err = tensor.New(tensor.Float32, tt.outputShape); err != nil {
				t.Fatal(err)
			}
			if err = tensor.MatMulInto(left, right, output); err != nil {
				t.Fatal(err)
			}
			if got, err = output.Float32Values(); err != nil {
				t.Fatal(err)
			}

			want = referenceMatMulFP64(leftVals, rightVals, tt.leftShape, tt.rightShape, tt.outputShape)
			for i := range want {
				diff := math.Abs(float64(got[i]) - want[i])
				limit := tol * max(1.0, math.Abs(want[i]))
				if math.IsNaN(float64(got[i])) || diff > limit {
					t.Fatalf("elem %d: got %g, want %g (diff %g > %g)", i, got[i], want[i], diff, limit)
				}
			}
		})
	}
}

func TestGemmIntoStandardFP64(t *testing.T) {
	type testcase struct {
		name              string
		rows, inner, cols int
		alpha, beta       float32
		withBias          bool
	}

	var tests = []testcase{
		{name: "1x128x64_no_bias", rows: 1, inner: 128, cols: 64, alpha: 1, beta: 0, withBias: false},
		{name: "17x65x257_with_bias", rows: 17, inner: 65, cols: 257, alpha: 0.75, beta: 1.25, withBias: true},
		{name: "32x128x512_with_bias", rows: 32, inner: 128, cols: 512, alpha: 1, beta: 1, withBias: true},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var (
				leftVals  = deterministicFloat32(tt.rows*tt.inner, 5, 23, 11)
				rightVals = deterministicFloat32(tt.inner*tt.cols, 13, 29, 17)
				biasVals  = deterministicFloat32(tt.cols, 3, 19, 7)
				left      *tensor.Tensor
				right     *tensor.Tensor
				bias      *tensor.Tensor
				output    *tensor.Tensor
				got       []float32
				config    = tensor.GemmConfig{TransposeA: false, TransposeB: false, Alpha: tt.alpha, Beta: tt.beta}
				err       error
			)
			if left, err = tensor.FromFloat32([]int64{int64(tt.rows), int64(tt.inner)}, leftVals); err != nil {
				t.Fatal(err)
			}
			if right, err = tensor.FromFloat32([]int64{int64(tt.inner), int64(tt.cols)}, rightVals); err != nil {
				t.Fatal(err)
			}
			if tt.withBias {
				if bias, err = tensor.FromFloat32([]int64{int64(tt.cols)}, biasVals); err != nil {
					t.Fatal(err)
				}
			}
			if output, err = tensor.New(tensor.Float32, []int64{int64(tt.rows), int64(tt.cols)}); err != nil {
				t.Fatal(err)
			}
			if err = tensor.GemmInto(left, right, bias, output, config); err != nil {
				t.Fatal(err)
			}
			if got, err = output.Float32Values(); err != nil {
				t.Fatal(err)
			}

			var tol = float64(max(1, tt.inner)) * 1e-6
			for r := 0; r < tt.rows; r++ {
				for c := 0; c < tt.cols; c++ {
					var sum float64
					for k := 0; k < tt.inner; k++ {
						sum += float64(leftVals[r*tt.inner+k]) * float64(rightVals[k*tt.cols+c])
					}
					expected := float64(tt.alpha) * sum
					if tt.withBias {
						expected += float64(tt.beta) * float64(biasVals[c])
					}
					diff := math.Abs(float64(got[r*tt.cols+c]) - expected)
					limit := tol * max(1.0, math.Abs(expected))
					if math.IsNaN(float64(got[r*tt.cols+c])) || diff > limit {
						t.Fatalf("elem [%d,%d]: got %g, want %g (diff %g > %g)", r, c, got[r*tt.cols+c], expected, diff, limit)
					}
				}
			}
		})
	}
}

func TestMatMulIntoStandardConcurrent(t *testing.T) {
	var (
		previous   = runtime.GOMAXPROCS(4)
		leftShape  = []int64{4, 8, 32, 64}
		rightShape = []int64{4, 8, 64, 32}
		outShape   = []int64{4, 8, 32, 32}
		leftVals   = deterministicFloat32(shapeCount(leftShape), 7, 29, 13)
		rightVals  = deterministicFloat32(shapeCount(rightShape), 11, 31, 17)
		want       = referenceMatMulFP64(leftVals, rightVals, leftShape, rightShape, outShape)
		left       *tensor.Tensor
		right      *tensor.Tensor
		err        error
	)
	t.Cleanup(func() { runtime.GOMAXPROCS(previous) })

	if left, err = tensor.FromFloat32(leftShape, leftVals); err != nil {
		t.Fatal(err)
	}
	if right, err = tensor.FromFloat32(rightShape, rightVals); err != nil {
		t.Fatal(err)
	}

	for worker := 0; worker < 4; worker++ {
		t.Run("worker", func(t *testing.T) {
			t.Parallel()
			var (
				output *tensor.Tensor
				got    []float32
				wErr   error
			)
			if output, wErr = tensor.New(tensor.Float32, outShape); wErr != nil {
				t.Fatal(wErr)
			}
			for range 3 {
				if wErr = tensor.MatMulInto(left, right, output); wErr != nil {
					t.Fatal(wErr)
				}
				if got, wErr = output.Float32Values(); wErr != nil {
					t.Fatal(wErr)
				}
				for i := range want {
					diff := math.Abs(float64(got[i]) - want[i])
					if diff > 1e-4*max(1.0, math.Abs(want[i])) {
						t.Fatalf("elem %d: got %g, want %g", i, got[i], want[i])
					}
				}
			}
		})
	}
}

func deterministicFloat32(count, mul, mod, div int) (values []float32) {
	values = make([]float32, count)
	for i := range values {
		values[i] = float32((i*mul+3)%mod-mod/2) / float32(div)
	}
	return values
}

func shapeCount(shape []int64) (count int) {
	count = 1
	for _, dim := range shape {
		count *= int(dim)
	}
	return count
}

func referenceMatMulFP64(left, right []float32, leftShape, rightShape, outShape []int64) (out []float64) {
	var (
		rows       = int(leftShape[len(leftShape)-2])
		inner      = int(leftShape[len(leftShape)-1])
		cols       = int(rightShape[len(rightShape)-1])
		batchShape = outShape[:len(outShape)-2]
		leftBatch  = leftShape[:len(leftShape)-2]
		rightBatch = rightShape[:len(rightShape)-2]
		batchCount = shapeCount(batchShape)
		outStrides = make([]int, len(batchShape))
		lStrides   = make([]int, len(batchShape))
		rStrides   = make([]int, len(batchShape))
	)
	out = make([]float64, batchCount*rows*cols)

	var stride = 1
	for i := len(batchShape) - 1; i >= 0; i-- {
		outStrides[i] = stride
		stride *= int(batchShape[i])
	}
	stride = 1
	for i := len(leftBatch) - 1; i >= 0; i-- {
		if leftBatch[i] > 1 {
			lStrides[len(batchShape)-len(leftBatch)+i] = stride
		}
		stride *= int(leftBatch[i])
	}
	stride = 1
	for i := len(rightBatch) - 1; i >= 0; i-- {
		if rightBatch[i] > 1 {
			rStrides[len(batchShape)-len(rightBatch)+i] = stride
		}
		stride *= int(rightBatch[i])
	}

	for b := 0; b < batchCount; b++ {
		var lOff, rOff int
		for axis := range batchShape {
			coord := (b / outStrides[axis]) % int(batchShape[axis])
			lOff += coord * lStrides[axis]
			rOff += coord * rStrides[axis]
		}
		lBase := lOff * rows * inner
		rBase := rOff * inner * cols
		oBase := b * rows * cols
		for r := 0; r < rows; r++ {
			for c := 0; c < cols; c++ {
				var sum float64
				for k := 0; k < inner; k++ {
					sum += float64(left[lBase+r*inner+k]) * float64(right[rBase+k*cols+c])
				}
				out[oBase+r*cols+c] = sum
			}
		}
	}
	return out
}
