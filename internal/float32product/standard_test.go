package float32product

import (
	"math"
	"runtime"
	"slices"
	"testing"
)

func TestStandardShapesFP64(t *testing.T) {
	type testcase struct {
		name              string
		rows, inner, cols int
	}

	var (
		dims  = []int{0, 1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 31, 32, 33, 64, 65}
		tests = []testcase{
			{name: "large_square_128", rows: 128, inner: 128, cols: 128},
			{name: "prime_257x65x257", rows: 17, inner: 65, cols: 257},
			{name: "panel_packed_32x128x512", rows: 32, inner: 128, cols: 512},
			{name: "panel_packed_9x65x257", rows: 9, inner: 65, cols: 257},
			{name: "single_row_wide_1x1024x512", rows: 1, inner: 1024, cols: 512},
			{name: "tall_row_parallel_256x128x32", rows: 256, inner: 128, cols: 32},
			{name: "col_parallel_32x257x512", rows: 32, inner: 257, cols: 512},
			{name: "attn_qk_32x64x32", rows: 32, inner: 64, cols: 32},
			{name: "attn_sv_32x32x64", rows: 32, inner: 32, cols: 64},
			{name: "wide_512x65x512", rows: 8, inner: 65, cols: 512},
		}
	)

	// Cover every required dimension across rows, inner, and cols.
	for _, d := range dims {
		tests = append(tests,
			testcase{name: "row_dim", rows: d, inner: 17, cols: 33},
			testcase{name: "inner_dim", rows: 5, inner: d, cols: 29},
			testcase{name: "col_dim", rows: 5, inner: 17, cols: d},
		)
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var (
				left          = make([]float32, tt.rows*tt.inner)
				right         = make([]float32, tt.inner*tt.cols)
				output        = make([]float32, tt.rows*tt.cols)
				originalLeft  []float32
				originalRight []float32
			)
			for i := range left {
				left[i] = float32((i*7+3)%29-14) / 13
			}
			for i := range right {
				right[i] = float32((i*11+5)%31-15) / 17
			}
			for i := range output {
				output[i] = float32(math.NaN())
			}
			originalLeft = slices.Clone(left)
			originalRight = slices.Clone(right)

			Standard(left, right, output, tt.rows, tt.inner, tt.cols)

			if !slices.Equal(left, originalLeft) || !slices.Equal(right, originalRight) {
				t.Fatal("Standard modified read-only inputs")
			}

			var tol = float64(max(1, tt.inner)) * 1e-6
			for row := 0; row < tt.rows; row++ {
				for col := 0; col < tt.cols; col++ {
					var expected float64
					for k := 0; k < tt.inner; k++ {
						expected += float64(left[row*tt.inner+k]) * float64(right[k*tt.cols+col])
					}
					got := float64(output[row*tt.cols+col])
					diff := math.Abs(got - expected)
					limit := tol * max(1.0, math.Abs(expected))
					if math.IsNaN(got) || diff > limit {
						t.Fatalf("shape [%d,%d]x[%d,%d] elem [%d,%d]: got %g, want %g (diff %g > %g)",
							tt.rows, tt.inner, tt.inner, tt.cols, row, col, got, expected, diff, limit)
					}
				}
			}
		})
	}
}

func TestStandardSpecialValues(t *testing.T) {
	var (
		negZero   = math.Float32frombits(0x80000000)
		subnormal = float32(math.SmallestNonzeroFloat32)
		posInf    = float32(math.Inf(1))
		negInf    = float32(math.Inf(-1))
		nan       = float32(math.NaN())
		shapes    = []struct {
			name              string
			rows, inner, cols int
		}{
			{name: "1x2x7", rows: 1, inner: 2, cols: 7},
			{name: "2x3x8", rows: 2, inner: 3, cols: 8},
			{name: "3x5x15", rows: 3, inner: 5, cols: 15},
			{name: "4x4x16", rows: 4, inner: 4, cols: 16},
			{name: "5x65x33", rows: 5, inner: 65, cols: 33},
			{name: "9x65x257", rows: 9, inner: 65, cols: 257},
		}
	)

	for _, tt := range shapes {
		t.Run(tt.name, func(t *testing.T) {
			var (
				left   = make([]float32, tt.rows*tt.inner)
				right  = make([]float32, tt.inner*tt.cols)
				output = make([]float32, tt.rows*tt.cols)
				want   = make([]float32, tt.rows*tt.cols)
			)

			// Populate special IEEE-754 edge cases across columns and rows.
			for r := 0; r < tt.rows; r++ {
				for k := 0; k < tt.inner; k++ {
					switch k % 6 {
					case 0:
						left[r*tt.inner+k] = 1
					case 1:
						left[r*tt.inner+k] = 0
					case 2:
						left[r*tt.inner+k] = negZero
					case 3:
						left[r*tt.inner+k] = subnormal
					case 4:
						left[r*tt.inner+k] = -1
					case 5:
						left[r*tt.inner+k] = 2
					}
				}
			}
			for k := 0; k < tt.inner; k++ {
				for c := 0; c < tt.cols; c++ {
					switch (c + k) % 8 {
					case 0:
						right[k*tt.cols+c] = negZero
					case 1:
						right[k*tt.cols+c] = posInf
					case 2:
						right[k*tt.cols+c] = negInf
					case 3:
						right[k*tt.cols+c] = nan
					case 4:
						right[k*tt.cols+c] = subnormal
					case 5:
						right[k*tt.cols+c] = 0
					case 6:
						right[k*tt.cols+c] = 1.5
					case 7:
						right[k*tt.cols+c] = -0.5
					}
				}
			}

			for i := range output {
				output[i] = nan
			}

			// Scalar reference in ascending K order.
			for r := 0; r < tt.rows; r++ {
				for c := 0; c < tt.cols; c++ {
					var sum float32
					for k := 0; k < tt.inner; k++ {
						sum += left[r*tt.inner+k] * right[k*tt.cols+c]
					}
					want[r*tt.cols+c] = sum
				}
			}

			Standard(left, right, output, tt.rows, tt.inner, tt.cols)

			for i := range want {
				got := output[i]
				exp := want[i]
				if math.IsNaN(float64(exp)) {
					if !math.IsNaN(float64(got)) {
						t.Fatalf("elem %d: got %g, want NaN", i, got)
					}
					continue
				}
				if math.IsInf(float64(exp), 0) {
					if got != exp {
						t.Fatalf("elem %d: got %g, want %g", i, got, exp)
					}
					continue
				}
				if math.Float32bits(got) != math.Float32bits(exp) {
					// On non-FMA architectures (e.g., amd64 without FMA), allow 1 ULP for finite values.
					diff := math.Abs(float64(got) - float64(exp))
					if diff > 1e-6*max(1.0, math.Abs(float64(exp))) {
						t.Fatalf("elem %d: got %g (0x%08x), want %g (0x%08x)",
							i, got, math.Float32bits(got), exp, math.Float32bits(exp))
					}
				}
			}
		})
	}
}

func TestStandardConcurrent(t *testing.T) {
	var (
		previous = runtime.GOMAXPROCS(4)
		tests    = []struct {
			name              string
			rows, inner, cols int
		}{
			{name: "single_row_col_parallel", rows: 1, inner: 1024, cols: 512},
			{name: "multi_row_col_parallel", rows: 17, inner: 129, cols: 513},
			{name: "tall_row_parallel", rows: 260, inner: 129, cols: 33},
			{name: "attention_tile", rows: 32, inner: 64, cols: 32},
		}
	)
	t.Cleanup(func() { runtime.GOMAXPROCS(previous) })

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			var (
				left   = make([]float32, tt.rows*tt.inner)
				right  = make([]float32, tt.inner*tt.cols)
				output = make([]float32, tt.rows*tt.cols)
			)
			for r := 0; r < tt.rows; r++ {
				for k := 0; k < tt.inner; k++ {
					left[r*tt.inner+k] = float32(r + 1)
				}
			}
			for c := 0; c < tt.cols; c++ {
				// Ascending K cancellation: 1<<25 + 1 - 1<<25 == 0 in float32.
				right[0*tt.cols+c] = 1 << 25
				right[1*tt.cols+c] = 1
				right[2*tt.cols+c] = -(1 << 25)
				right[(tt.inner-1)*tt.cols+c] = -float32(c + 1)
			}

			for range 3 {
				Standard(left, right, output, tt.rows, tt.inner, tt.cols)
				for r := 0; r < tt.rows; r++ {
					for c := 0; c < tt.cols; c++ {
						got := output[r*tt.cols+c]
						want := -float32((r + 1) * (c + 1))
						if math.Float32bits(got) != math.Float32bits(want) {
							t.Fatalf("elem [%d,%d]: got %g, want %g", r, c, got, want)
						}
					}
				}
			}
		})
	}
}

func TestStandardSerial(t *testing.T) {
	var tests = []struct {
		name              string
		rows, inner, cols int
	}{
		{name: "empty_rows", rows: 0, inner: 8, cols: 8},
		{name: "empty_inner", rows: 4, inner: 0, cols: 8},
		{name: "empty_cols", rows: 4, inner: 8, cols: 0},
		{name: "odd_small", rows: 7, inner: 19, cols: 13},
		{name: "large_packed", rows: 32, inner: 65, cols: 260},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var (
				left       = make([]float32, tt.rows*tt.inner)
				right      = make([]float32, tt.inner*tt.cols)
				wantOutput = make([]float32, tt.rows*tt.cols)
				gotOutput  = make([]float32, tt.rows*tt.cols)
			)
			for i := range left {
				left[i] = float32(i%19-9) * 0.125
			}
			for i := range right {
				right[i] = float32(i%23-11) * 0.125
			}
			for i := range gotOutput {
				gotOutput[i] = float32(math.NaN())
				wantOutput[i] = float32(math.NaN())
			}

			Standard(left, right, wantOutput, tt.rows, tt.inner, tt.cols)
			StandardSerial(left, right, gotOutput, tt.rows, tt.inner, tt.cols)
			for i := range gotOutput {
				if math.Float32bits(gotOutput[i]) != math.Float32bits(wantOutput[i]) {
					t.Fatalf("index %d: got %08x (%g), want %08x (%g)", i, math.Float32bits(gotOutput[i]), gotOutput[i], math.Float32bits(wantOutput[i]), wantOutput[i])
				}
			}
		})
	}
}

func BenchmarkStandard(b *testing.B) {
	var tests = []struct {
		name              string
		rows, inner, cols int
	}{
		{name: "M1_1024x4096", rows: 1, inner: 1024, cols: 4096},
		{name: "M32_1024x4096", rows: 32, inner: 1024, cols: 4096},
		{name: "M32_512x512", rows: 32, inner: 512, cols: 512},
		{name: "AttnQK_32x64x32", rows: 32, inner: 64, cols: 32},
		{name: "AttnSV_32x32x64", rows: 32, inner: 32, cols: 64},
	}

	for _, tt := range tests {
		b.Run(tt.name, func(b *testing.B) {
			var (
				left   = make([]float32, tt.rows*tt.inner)
				right  = make([]float32, tt.inner*tt.cols)
				output = make([]float32, tt.rows*tt.cols)
			)
			for i := range left {
				left[i] = float32(i%127-63) / 127
			}
			for i := range right {
				right[i] = float32(i%131-65) / 131
			}

			b.ReportAllocs()
			b.ResetTimer()
			for b.Loop() {
				Standard(left, right, output, tt.rows, tt.inner, tt.cols)
			}
		})
	}
}
