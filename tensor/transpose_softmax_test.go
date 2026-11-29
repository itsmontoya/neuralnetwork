package tensor_test

import (
	"fmt"
	"math"
	"slices"
	"sync"
	"testing"

	"github.com/itsmontoya/neuralnetwork/tensor"
)

func Test_TransposeInto_FastPathsBitExact(t *testing.T) {
	type testcase struct {
		name        string
		shape       []int64
		permutation []int64
	}
	var tests = []testcase{
		{name: "scalar", shape: nil, permutation: nil},
		{name: "rank1_identity", shape: []int64{19}, permutation: []int64{0}},
		{name: "rank2_identity", shape: []int64{17, 19}, permutation: []int64{0, 1}},
		{name: "rank2_odd_transpose", shape: []int64{17, 19}, permutation: []int64{1, 0}},
		{name: "rank2_tile_exact", shape: []int64{32, 48}, permutation: []int64{1, 0}},
		{name: "rank2_tile_tail", shape: []int64{33, 31}, permutation: []int64{1, 0}},
		{name: "rank2_tall_skinny", shape: []int64{65, 5}, permutation: []int64{1, 0}},
		{name: "rank2_short_wide", shape: []int64{5, 65}, permutation: []int64{1, 0}},
		{name: "rank3_batched_last2", shape: []int64{3, 17, 19}, permutation: []int64{0, 2, 1}},
		{name: "rank3_suffix_chunked", shape: []int64{5, 7, 13}, permutation: []int64{1, 0, 2}},
		{name: "rank3_reverse_general", shape: []int64{3, 5, 7}, permutation: []int64{2, 1, 0}},
		{name: "rank4_attn_kt", shape: []int64{2, 3, 17, 19}, permutation: []int64{0, 1, 3, 2}},
		{name: "rank4_attn_to_heads", shape: []int64{2, 17, 3, 19}, permutation: []int64{0, 2, 1, 3}},
		{name: "rank4_attn_negative_axes", shape: []int64{2, 17, 3, 19}, permutation: []int64{-4, -2, -3, -1}},
		{name: "rank4_unit_dims_effective_identity", shape: []int64{1, 5, 1, 7}, permutation: []int64{2, 1, 0, 3}},
		{name: "rank4_coalesce_pairs", shape: []int64{2, 3, 4, 5}, permutation: []int64{2, 3, 0, 1}},
		{name: "rank5_suffix_odometer", shape: []int64{2, 3, 4, 5, 7}, permutation: []int64{2, 0, 1, 3, 4}},
		{name: "rank5_general_odometer", shape: []int64{2, 3, 2, 3, 5}, permutation: []int64{4, 2, 0, 3, 1}},
		{name: "rank6_suffix_odometer", shape: []int64{2, 3, 2, 2, 3, 5}, permutation: []int64{3, 1, 2, 0, 4, 5}},
		{name: "rank6_general_odometer", shape: []int64{2, 2, 3, 2, 2, 3}, permutation: []int64{5, 3, 1, 4, 2, 0}},
		{name: "rank9_heap_fallback", shape: []int64{2, 1, 2, 1, 2, 1, 2, 1, 2}, permutation: []int64{8, 7, 6, 5, 4, 3, 2, 1, 0}},
		{name: "empty_leading", shape: []int64{0, 4, 8}, permutation: []int64{0, 2, 1}},
		{name: "empty_middle", shape: []int64{4, 0, 8}, permutation: []int64{2, 1, 0}},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			verifyTransposeFloat32BitExact(t, tt.shape, tt.permutation)
			verifyTransposeInt64Exact(t, tt.shape, tt.permutation)
		})
	}
}

func Test_TransposeInto_AllRank4Permutations(t *testing.T) {
	var (
		shape        = []int64{2, 3, 4, 5}
		permutations = allPermutations(4)
		perm         []int64
	)

	for _, perm = range permutations {
		t.Run(fmt.Sprint(perm), func(t *testing.T) {
			verifyTransposeFloat32BitExact(t, shape, perm)
			verifyTransposeInt64Exact(t, shape, perm)
		})
	}
}

func Test_TransposeInto_Concurrent(t *testing.T) {
	var (
		shape       = []int64{4, 8, 32, 64}
		permutation = []int64{0, 1, 3, 2}
		outShape    []int64
		input       *tensor.Tensor
		want        []uint32
		workers     sync.WaitGroup
		results     = make(chan error, 8)
		worker      int
		err         error
	)

	if outShape, err = tensor.TransposeShape(shape, permutation); err != nil {
		t.Fatal(err)
	}
	inputBits := specialFloat32Bits(matrixProductElementCount(shape))
	if input, err = tensor.FromFloat32(shape, valuesFromBits(inputBits)); err != nil {
		t.Fatal(err)
	}
	want = referenceTransposeBits(inputBits, shape, permutation)

	for worker = 0; worker < 8; worker++ {
		workers.Add(1)
		go func() {
			var (
				output    *tensor.Tensor
				values    []float32
				index     int
				workerErr error
			)
			defer workers.Done()
			if output, workerErr = tensor.New(tensor.Float32, outShape); workerErr != nil {
				results <- workerErr
				return
			}
			for repeat := 0; repeat < 4; repeat++ {
				if workerErr = tensor.TransposeInto(input, output, permutation); workerErr != nil {
					results <- workerErr
					return
				}
			}
			if values, workerErr = output.Float32Values(); workerErr != nil {
				results <- workerErr
				return
			}
			for index = range values {
				if math.Float32bits(values[index]) != want[index] {
					results <- fmt.Errorf("mismatch at %d: got %08x, want %08x", index, math.Float32bits(values[index]), want[index])
					return
				}
			}
			results <- nil
		}()
	}
	workers.Wait()
	close(results)
	for err = range results {
		if err != nil {
			t.Fatal(err)
		}
	}
}

func Test_SoftmaxInto_FP64Parity(t *testing.T) {
	type testcase struct {
		name  string
		shape []int64
		axis  int64
		scale float32
		bias  float32
	}
	var tests = []testcase{
		{name: "1d_width1", shape: []int64{1}, axis: 0, scale: 1},
		{name: "1d_width3", shape: []int64{3}, axis: 0, scale: 2},
		{name: "1d_width17", shape: []int64{17}, axis: -1, scale: 5},
		{name: "2d_odd_31x33_last", shape: []int64{31, 33}, axis: -1, scale: 4},
		{name: "2d_odd_31x33_first", shape: []int64{31, 33}, axis: 0, scale: 4},
		{name: "2d_batch_32x512_last", shape: []int64{32, 512}, axis: -1, scale: 3},
		{name: "3d_strided_chunk_boundary_63", shape: []int64{2, 7, 63}, axis: 1, scale: 2},
		{name: "3d_strided_chunk_boundary_64", shape: []int64{2, 7, 64}, axis: 1, scale: 2},
		{name: "3d_strided_chunk_boundary_65", shape: []int64{2, 7, 65}, axis: 1, scale: 2},
		{name: "3d_strided_multi_chunk_130", shape: []int64{2, 5, 130}, axis: 1, scale: 2},
		{name: "4d_attn_scores_last", shape: []int64{4, 8, 32, 32}, axis: -1, scale: 6},
		{name: "4d_strided_axis2", shape: []int64{4, 32, 8, 64}, axis: 2, scale: 6},
		{name: "large_positive_offset", shape: []int64{4, 65}, axis: -1, scale: 2, bias: 1e6},
		{name: "large_negative_offset", shape: []int64{4, 65}, axis: -1, scale: 2, bias: -1e6},
		{name: "underflow_boundary", shape: []int64{4, 128}, axis: -1, scale: 120},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var (
				count         = matrixProductElementCount(tt.shape)
				inputValues   = make([]float32, count)
				input, output *tensor.Tensor
				got           []float32
				want          []float64
				index         int
				absErr        float64
				maxAbsErr     float64
				err           error
			)

			for index = range inputValues {
				inputValues[index] = float32((index*37)%199-99)/99.0*tt.scale + tt.bias
			}
			if input, err = tensor.FromFloat32(tt.shape, inputValues); err != nil {
				t.Fatal(err)
			}
			if output, err = tensor.New(tensor.Float32, tt.shape); err != nil {
				t.Fatal(err)
			}
			if err = tensor.SoftmaxInto(input, output, tt.axis); err != nil {
				t.Fatal(err)
			}
			if got, err = output.Float32Values(); err != nil {
				t.Fatal(err)
			}
			want = referenceSoftmaxFP64(inputValues, tt.shape, tt.axis)
			for index = range got {
				if math.IsNaN(float64(got[index])) || math.IsInf(float64(got[index]), 0) {
					t.Fatalf("unexpected non-finite at %d: got %g, want %g", index, got[index], want[index])
				}
				absErr = math.Abs(float64(got[index]) - want[index])
				if absErr > maxAbsErr {
					maxAbsErr = absErr
				}
				if absErr > 1e-6+1e-6*math.Abs(want[index]) {
					t.Fatalf("mismatch at %d: got %.9g, want %.9g (absErr=%g)", index, got[index], want[index], absErr)
				}
			}
			t.Logf("%s: maxAbsErr=%.3e", tt.name, maxAbsErr)
		})
	}
}

func Test_SoftmaxInto_SpecialValues(t *testing.T) {
	type testcase struct {
		name   string
		shape  []int64
		axis   int64
		values []float32
		check  func(t *testing.T, got []float32)
	}
	var (
		nanVal = float32(math.NaN())
		posInf = float32(math.Inf(1))
		negInf = float32(math.Inf(-1))
		tests  = []testcase{
			{
				name:   "contiguous_nan_first",
				shape:  []int64{2, 4},
				axis:   -1,
				values: []float32{nanVal, 1, 2, 3, 1, 2, 3, 4},
				check: func(t *testing.T, got []float32) {
					for i := 0; i < 4; i++ {
						if !math.IsNaN(float64(got[i])) {
							t.Fatalf("row 0[%d]=%g, want NaN", i, got[i])
						}
					}
					for i := 4; i < 8; i++ {
						if math.IsNaN(float64(got[i])) || got[i] <= 0 {
							t.Fatalf("row 1[%d]=%g, want finite positive", i, got[i])
						}
					}
				},
			},
			{
				name:   "contiguous_nan_middle",
				shape:  []int64{1, 4},
				axis:   -1,
				values: []float32{1, nanVal, 2, 3},
				check: func(t *testing.T, got []float32) {
					for i := range got {
						if !math.IsNaN(float64(got[i])) {
							t.Fatalf("got[%d]=%g, want NaN", i, got[i])
						}
					}
				},
			},
			{
				name:   "contiguous_pos_inf",
				shape:  []int64{1, 3},
				axis:   -1,
				values: []float32{1, posInf, 2},
				check: func(t *testing.T, got []float32) {
					for i := range got {
						if !math.IsNaN(float64(got[i])) {
							t.Fatalf("got[%d]=%g, want NaN", i, got[i])
						}
					}
				},
			},
			{
				name:   "contiguous_all_neg_inf",
				shape:  []int64{1, 3},
				axis:   -1,
				values: []float32{negInf, negInf, negInf},
				check: func(t *testing.T, got []float32) {
					for i := range got {
						if !math.IsNaN(float64(got[i])) {
							t.Fatalf("got[%d]=%g, want NaN", i, got[i])
						}
					}
				},
			},
			{
				name:   "contiguous_mixed_neg_inf_and_finite",
				shape:  []int64{1, 3},
				axis:   -1,
				values: []float32{negInf, 0, negInf},
				check: func(t *testing.T, got []float32) {
					if math.Float32bits(got[0]) != 0 || got[1] != 1 || math.Float32bits(got[2]) != 0 {
						t.Fatalf("got=%v (bits %08x,%08x,%08x), want [0 1 0]", got, math.Float32bits(got[0]), math.Float32bits(got[1]), math.Float32bits(got[2]))
					}
				},
			},
			{
				name:  "strided_special_columns",
				shape: []int64{3, 4},
				axis:  0,
				values: []float32{
					nanVal, posInf, negInf, negInf,
					1, 0, negInf, 0,
					2, -1, negInf, negInf,
				},
				check: func(t *testing.T, got []float32) {
					for r := 0; r < 3; r++ {
						if !math.IsNaN(float64(got[r*4+0])) {
							t.Fatalf("col 0 row %d=%g, want NaN", r, got[r*4+0])
						}
						if !math.IsNaN(float64(got[r*4+1])) {
							t.Fatalf("col 1 row %d=%g, want NaN", r, got[r*4+1])
						}
						if !math.IsNaN(float64(got[r*4+2])) {
							t.Fatalf("col 2 row %d=%g, want NaN", r, got[r*4+2])
						}
					}
					if math.Float32bits(got[3]) != 0 || got[7] != 1 || math.Float32bits(got[11]) != 0 {
						t.Fatalf("col 3 = [%g %g %g], want [0 1 0]", got[3], got[7], got[11])
					}
				},
			},
			{
				name:   "empty_tensor",
				shape:  []int64{2, 0, 4},
				axis:   1,
				values: nil,
				check: func(t *testing.T, got []float32) {
					if len(got) != 0 {
						t.Fatalf("len=%d, want 0", len(got))
					}
				},
			},
		}
	)

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var (
				input, output *tensor.Tensor
				got           []float32
				err           error
			)

			if input, err = tensor.FromFloat32(tt.shape, tt.values); err != nil {
				t.Fatal(err)
			}
			if output, err = tensor.New(tensor.Float32, tt.shape); err != nil {
				t.Fatal(err)
			}
			if err = tensor.SoftmaxInto(input, output, tt.axis); err != nil {
				t.Fatal(err)
			}
			if got, err = output.Float32Values(); err != nil {
				t.Fatal(err)
			}
			tt.check(t, got)
		})
	}
}

func verifyTransposeFloat32BitExact(t *testing.T, shape, permutation []int64) {
	var (
		outShape      []int64
		count         int
		inputBits     []uint32
		wantBits      []uint32
		input, output *tensor.Tensor
		got           []float32
		err           error
	)

	t.Helper()
	if outShape, err = tensor.TransposeShape(shape, permutation); err != nil {
		t.Fatal(err)
	}
	count = matrixProductElementCount(shape)
	inputBits = specialFloat32Bits(count)
	if input, err = tensor.FromFloat32(shape, valuesFromBits(inputBits)); err != nil {
		t.Fatal(err)
	}
	if output, err = tensor.New(tensor.Float32, outShape); err != nil {
		t.Fatal(err)
	}
	if err = tensor.TransposeInto(input, output, permutation); err != nil {
		t.Fatal(err)
	}
	if got, err = output.Float32Values(); err != nil {
		t.Fatal(err)
	}
	wantBits = referenceTransposeBits(inputBits, shape, permutation)
	checkFloat32Bits(t, got, wantBits)
}

func verifyTransposeInt64Exact(t *testing.T, shape, permutation []int64) {
	var (
		outShape      []int64
		count         int
		inputVals     []int64
		wantVals      []int64
		input, output *tensor.Tensor
		got           []int64
		index         int
		err           error
	)

	t.Helper()
	if outShape, err = tensor.TransposeShape(shape, permutation); err != nil {
		t.Fatal(err)
	}
	count = matrixProductElementCount(shape)
	inputVals = make([]int64, count)
	for index = range inputVals {
		switch index % 7 {
		case 0:
			inputVals[index] = math.MinInt64 + int64(index)
		case 1:
			inputVals[index] = math.MaxInt64 - int64(index)
		default:
			inputVals[index] = int64(index*13 - 500)
		}
	}
	if input, err = tensor.FromInt64(shape, inputVals); err != nil {
		t.Fatal(err)
	}
	if output, err = tensor.New(tensor.Int64, outShape); err != nil {
		t.Fatal(err)
	}
	if err = tensor.TransposeInto(input, output, permutation); err != nil {
		t.Fatal(err)
	}
	if got, err = output.Int64Values(); err != nil {
		t.Fatal(err)
	}
	wantVals = referenceTransposeInt64(inputVals, shape, permutation)
	if !slices.Equal(got, wantVals) {
		t.Fatalf("int64 transpose mismatch for shape=%v perm=%v", shape, permutation)
	}
}

func specialFloat32Bits(count int) (bits []uint32) {
	var (
		specials = []uint32{
			0x00000000, // +0.0
			0x80000000, // -0.0
			0x00000001, // +min subnormal
			0x80000001, // -min subnormal
			0x7f800000, // +Inf
			0xff800000, // -Inf
			0x7fc12345, // +qNaN payload
			0xffc54321, // -qNaN payload
			0x7f800001, // +sNaN payload
			0xff800002, // -sNaN payload
		}
		index int
	)

	bits = make([]uint32, count)
	for index = range bits {
		if index < len(specials) {
			bits[index] = specials[index]
			continue
		}
		bits[index] = math.Float32bits(float32(index)*0.25 - 10.5)
	}
	return bits
}

func referenceTransposeBits(src []uint32, shape, perm []int64) (dst []uint32) {
	var (
		rank       = len(shape)
		norm       = make([]int, rank)
		outShape   = make([]int64, rank)
		inStrides  = make([]int64, rank)
		outStrides = make([]int64, rank)
		axis       int
		stride     int64
		index      int
		offset     int64
		coord      int64
	)

	dst = make([]uint32, len(src))
	if len(src) == 0 {
		return dst
	}
	if rank == 0 {
		dst[0] = src[0]
		return dst
	}
	for axis = 0; axis < rank; axis++ {
		p := int(perm[axis])
		if p < 0 {
			p += rank
		}
		norm[axis] = p
		outShape[axis] = shape[p]
	}
	stride = 1
	for axis = rank - 1; axis >= 0; axis-- {
		inStrides[axis] = stride
		stride *= shape[axis]
	}
	stride = 1
	for axis = rank - 1; axis >= 0; axis-- {
		outStrides[axis] = stride
		stride *= outShape[axis]
	}
	for index = range dst {
		offset = 0
		for axis = 0; axis < rank; axis++ {
			coord = int64(index) / outStrides[axis] % outShape[axis]
			offset += coord * inStrides[norm[axis]]
		}
		dst[index] = src[int(offset)]
	}
	return dst
}

func referenceTransposeInt64(src []int64, shape, perm []int64) (dst []int64) {
	var (
		rank       = len(shape)
		norm       = make([]int, rank)
		outShape   = make([]int64, rank)
		inStrides  = make([]int64, rank)
		outStrides = make([]int64, rank)
		axis       int
		stride     int64
		index      int
		offset     int64
		coord      int64
	)

	dst = make([]int64, len(src))
	if len(src) == 0 {
		return dst
	}
	if rank == 0 {
		dst[0] = src[0]
		return dst
	}
	for axis = 0; axis < rank; axis++ {
		p := int(perm[axis])
		if p < 0 {
			p += rank
		}
		norm[axis] = p
		outShape[axis] = shape[p]
	}
	stride = 1
	for axis = rank - 1; axis >= 0; axis-- {
		inStrides[axis] = stride
		stride *= shape[axis]
	}
	stride = 1
	for axis = rank - 1; axis >= 0; axis-- {
		outStrides[axis] = stride
		stride *= outShape[axis]
	}
	for index = range dst {
		offset = 0
		for axis = 0; axis < rank; axis++ {
			coord = int64(index) / outStrides[axis] % outShape[axis]
			offset += coord * inStrides[norm[axis]]
		}
		dst[index] = src[int(offset)]
	}
	return dst
}

func referenceSoftmaxFP64(input []float32, shape []int64, axis int64) (out []float64) {
	var (
		norm                 int
		outerSize, innerSize int
		axisSize, span       int
		outer, inner, a      int
		base, offset         int
		maximum, sum         float64
		index                int
	)

	out = make([]float64, len(input))
	norm = int(axis)
	if norm < 0 {
		norm += len(shape)
	}
	outerSize = 1
	for index = 0; index < norm; index++ {
		outerSize *= int(shape[index])
	}
	axisSize = int(shape[norm])
	innerSize = 1
	for index = norm + 1; index < len(shape); index++ {
		innerSize *= int(shape[index])
	}
	span = axisSize * innerSize
	for outer = 0; outer < outerSize; outer++ {
		base = outer * span
		for inner = 0; inner < innerSize; inner++ {
			maximum = float64(input[base+inner])
			for a = 1; a < axisSize; a++ {
				offset = base + a*innerSize + inner
				if float64(input[offset]) > maximum {
					maximum = float64(input[offset])
				}
			}
			sum = 0
			for a = 0; a < axisSize; a++ {
				offset = base + a*innerSize + inner
				out[offset] = math.Exp(float64(input[offset]) - maximum)
				sum += out[offset]
			}
			for a = 0; a < axisSize; a++ {
				offset = base + a*innerSize + inner
				out[offset] /= sum
			}
		}
	}
	return out
}

func allPermutations(n int) (result [][]int64) {
	var (
		current = make([]int64, n)
		used    = make([]bool, n)
		walk    func(depth int)
	)

	walk = func(depth int) {
		if depth == n {
			result = append(result, slices.Clone(current))
			return
		}
		for i := 0; i < n; i++ {
			if used[i] {
				continue
			}
			used[i] = true
			current[depth] = int64(i)
			walk(depth + 1)
			used[i] = false
		}
	}
	walk(0)
	return result
}
