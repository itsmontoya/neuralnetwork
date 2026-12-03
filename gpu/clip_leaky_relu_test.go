package gpu

import (
	"context"
	"errors"
	"math"
	"testing"
)

func Test_Scope_ClipAndLeakyReLU(t *testing.T) {
	t.Run("valid_shapes_and_parameters", func(t *testing.T) {
		var (
			backend = &fakeBackend{}
			dev     = newDevice(backend, ^uint64(0))
			ctx     = context.Background()
			shapes  = [][]int64{{8}, {2, 8}, {2, 3, 8}, {2, 2, 3, 8}}
			inf     = float32(math.Inf(1))
			negZero = float32(math.Copysign(0, -1))
		)
		var clipBounds = [][2]float32{
			{0, 6},
			{-inf, 6},
			{0, inf},
			{-inf, inf},
			{2.5, 2.5},
			{-5, -1},
			{negZero, 0},
		}
		var alphas = []float32{0, negZero, 0.01, -0.25, 1.5}

		for _, shape := range shapes {
			var (
				input = mustNewTensor(t, dev, shape...)
				dst   = mustNewTensor(t, dev, shape...)
			)
			requireError(t, input.Upload(make([]float32, input.state.storage.count)), nil)
			for _, bounds := range clipBounds {
				var scope, err = dev.NewScope()
				requireError(t, err, nil)
				requireError(t, scope.Clip(input, dst, bounds[0], bounds[1]), nil)
				requireError(t, scope.Submit(ctx), nil)
				requireError(t, scope.Wait(ctx), nil)
				requireError(t, scope.Close(), nil)
			}
			for _, alpha := range alphas {
				var scope, err = dev.NewScope()
				requireError(t, err, nil)
				requireError(t, scope.LeakyReLU(input, dst, alpha), nil)
				requireError(t, scope.Submit(ctx), nil)
				requireError(t, scope.Wait(ctx), nil)
				requireError(t, scope.Close(), nil)
			}
			requireError(t, input.Close(), nil)
			requireError(t, dst.Close(), nil)
		}
		if got := backend.clips.Load(); got != int32(len(shapes)*len(clipBounds)) {
			t.Fatalf("expected %d clip dispatches, got %d", len(shapes)*len(clipBounds), got)
		}
		if got := backend.leakyReLUs.Load(); got != int32(len(shapes)*len(alphas)) {
			t.Fatalf("expected %d leaky relu dispatches, got %d", len(shapes)*len(alphas), got)
		}
		requireError(t, dev.Close(), nil)
	})

	t.Run("validation_errors", func(t *testing.T) {
		var (
			dev       = newDevice(&fakeBackend{}, ^uint64(0))
			otherDev  = newDevice(&fakeBackend{}, ^uint64(0))
			input     = mustNewTensor(t, dev, 2, 16)
			dst       = mustNewTensor(t, dev, 2, 16)
			wrongDst  = mustNewTensor(t, dev, 2, 8)
			f16In     = mustNewTensorWithDType(t, dev, Float16, 2, 16)
			f16Dst    = mustNewTensorWithDType(t, dev, Float16, 2, 16)
			q8In      = mustNewTensorWithDType(t, dev, Q8_0, 2, 32)
			dst32     = mustNewTensor(t, dev, 2, 32)
			uninitIn  = mustNewTensor(t, dev, 2, 16)
			otherIn   = mustNewTensor(t, otherDev, 2, 16)
			closedIn  = mustNewTensor(t, dev, 2, 16)
			closedDst = mustNewTensor(t, dev, 2, 16)
			largeIn   = mustNewTensor(t, dev, 1<<17, 1<<16)
			largeDst  = mustNewTensor(t, dev, 1<<17, 1<<16)
			alias     = *input
			nan       = float32(math.NaN())
			inf       = float32(math.Inf(1))
			inputView *Tensor
			err       error
		)
		defer func() {
			for _, tensor := range []*Tensor{
				input, dst, wrongDst, f16In, f16Dst, q8In, dst32, uninitIn, otherIn, largeIn, largeDst, inputView,
			} {
				if tensor != nil {
					_ = tensor.Close()
				}
			}
			_ = dev.Close()
			_ = otherDev.Close()
		}()
		requireError(t, input.Upload(make([]float32, 32)), nil)
		requireError(t, f16In.UploadFloat32As(make([]float32, 32)), nil)
		requireError(t, q8In.UploadBytes(make([]byte, 2*QuantBlockBytesQ8_0)), nil)
		requireError(t, otherIn.Upload(make([]float32, 32)), nil)
		requireError(t, closedIn.Upload(make([]float32, 32)), nil)
		requireError(t, closedIn.Close(), nil)
		requireError(t, closedDst.Close(), nil)
		inputView, err = input.View([]int64{2, 16})
		requireError(t, err, nil)

		type testcase struct {
			name string
			run  func(scope *Scope) error
			want error
		}
		var tests = []testcase{
			// Clip parameter errors.
			{name: "clip/nan_min", run: func(s *Scope) error { return s.Clip(input, dst, nan, 6) }, want: ErrInvalid},
			{name: "clip/nan_max", run: func(s *Scope) error { return s.Clip(input, dst, 0, nan) }, want: ErrInvalid},
			{name: "clip/min_gt_max", run: func(s *Scope) error { return s.Clip(input, dst, 6, 0) }, want: ErrInvalid},
			{name: "clip/pos_inf_min", run: func(s *Scope) error { return s.Clip(input, dst, inf, 0) }, want: ErrInvalid},
			{name: "clip/neg_inf_max", run: func(s *Scope) error { return s.Clip(input, dst, 0, -inf) }, want: ErrInvalid},
			// Clip tensor errors.
			{name: "clip/nil_input", run: func(s *Scope) error { return s.Clip(nil, dst, 0, 6) }, want: ErrInvalid},
			{name: "clip/zero_input", run: func(s *Scope) error { return s.Clip(&Tensor{}, dst, 0, 6) }, want: ErrInvalid},
			{name: "clip/nil_destination", run: func(s *Scope) error { return s.Clip(input, nil, 0, 6) }, want: ErrInvalid},
			{name: "clip/zero_destination", run: func(s *Scope) error { return s.Clip(input, &Tensor{}, 0, 6) }, want: ErrInvalid},
			{name: "clip/shape_mismatch", run: func(s *Scope) error { return s.Clip(input, wrongDst, 0, 6) }, want: ErrInvalid},
			{name: "clip/non_float32_input", run: func(s *Scope) error { return s.Clip(f16In, dst, 0, 6) }, want: ErrInvalid},
			{name: "clip/quantized_input", run: func(s *Scope) error { return s.Clip(q8In, dst32, 0, 6) }, want: ErrInvalid},
			{name: "clip/non_float32_dst", run: func(s *Scope) error { return s.Clip(input, f16Dst, 0, 6) }, want: ErrInvalid},
			{name: "clip/direct_alias", run: func(s *Scope) error { return s.Clip(input, input, 0, 6) }, want: ErrInvalid},
			{name: "clip/handle_alias", run: func(s *Scope) error { return s.Clip(input, &alias, 0, 6) }, want: ErrInvalid},
			{name: "clip/view_alias", run: func(s *Scope) error { return s.Clip(input, inputView, 0, 6) }, want: ErrInvalid},
			{name: "clip/other_device", run: func(s *Scope) error { return s.Clip(otherIn, dst, 0, 6) }, want: ErrInvalid},
			{name: "clip/uninitialized_input", run: func(s *Scope) error { return s.Clip(uninitIn, dst, 0, 6) }, want: ErrUninitialized},
			{name: "clip/closed_input", run: func(s *Scope) error { return s.Clip(closedIn, dst, 0, 6) }, want: ErrClosed},
			{name: "clip/closed_destination", run: func(s *Scope) error { return s.Clip(input, closedDst, 0, 6) }, want: ErrClosed},
			{name: "clip/exceeds_uint32", run: func(s *Scope) error { return s.Clip(largeIn, largeDst, 0, 6) }, want: ErrInvalid},
			// LeakyReLU parameter errors.
			{name: "leaky_relu/nan_alpha", run: func(s *Scope) error { return s.LeakyReLU(input, dst, nan) }, want: ErrInvalid},
			{name: "leaky_relu/pos_inf_alpha", run: func(s *Scope) error { return s.LeakyReLU(input, dst, inf) }, want: ErrInvalid},
			{name: "leaky_relu/neg_inf_alpha", run: func(s *Scope) error { return s.LeakyReLU(input, dst, -inf) }, want: ErrInvalid},
			// LeakyReLU tensor errors.
			{name: "leaky_relu/nil_input", run: func(s *Scope) error { return s.LeakyReLU(nil, dst, 0.01) }, want: ErrInvalid},
			{name: "leaky_relu/zero_input", run: func(s *Scope) error { return s.LeakyReLU(&Tensor{}, dst, 0.01) }, want: ErrInvalid},
			{name: "leaky_relu/nil_destination", run: func(s *Scope) error { return s.LeakyReLU(input, nil, 0.01) }, want: ErrInvalid},
			{name: "leaky_relu/zero_destination", run: func(s *Scope) error { return s.LeakyReLU(input, &Tensor{}, 0.01) }, want: ErrInvalid},
			{name: "leaky_relu/shape_mismatch", run: func(s *Scope) error { return s.LeakyReLU(input, wrongDst, 0.01) }, want: ErrInvalid},
			{name: "leaky_relu/non_float32_input", run: func(s *Scope) error { return s.LeakyReLU(f16In, dst, 0.01) }, want: ErrInvalid},
			{name: "leaky_relu/quantized_input", run: func(s *Scope) error { return s.LeakyReLU(q8In, dst32, 0.01) }, want: ErrInvalid},
			{name: "leaky_relu/non_float32_dst", run: func(s *Scope) error { return s.LeakyReLU(input, f16Dst, 0.01) }, want: ErrInvalid},
			{name: "leaky_relu/direct_alias", run: func(s *Scope) error { return s.LeakyReLU(input, input, 0.01) }, want: ErrInvalid},
			{name: "leaky_relu/handle_alias", run: func(s *Scope) error { return s.LeakyReLU(input, &alias, 0.01) }, want: ErrInvalid},
			{name: "leaky_relu/view_alias", run: func(s *Scope) error { return s.LeakyReLU(input, inputView, 0.01) }, want: ErrInvalid},
			{name: "leaky_relu/other_device", run: func(s *Scope) error { return s.LeakyReLU(otherIn, dst, 0.01) }, want: ErrInvalid},
			{name: "leaky_relu/uninitialized_input", run: func(s *Scope) error { return s.LeakyReLU(uninitIn, dst, 0.01) }, want: ErrUninitialized},
			{name: "leaky_relu/closed_input", run: func(s *Scope) error { return s.LeakyReLU(closedIn, dst, 0.01) }, want: ErrClosed},
			{name: "leaky_relu/closed_destination", run: func(s *Scope) error { return s.LeakyReLU(input, closedDst, 0.01) }, want: ErrClosed},
			{name: "leaky_relu/exceeds_uint32", run: func(s *Scope) error { return s.LeakyReLU(largeIn, largeDst, 0.01) }, want: ErrInvalid},
		}

		for _, tc := range tests {
			t.Run(tc.name, func(t *testing.T) {
				var scope, scopeErr = dev.NewScope()
				requireError(t, scopeErr, nil)
				defer scope.Close()
				requireError(t, tc.run(scope), tc.want)
			})
		}

		if largeIn.state.storage.count <= math.MaxUint32 {
			t.Fatalf("expected largeIn count > MaxUint32")
		}
	})

	t.Run("backend_encode_error_poisons_scope", func(t *testing.T) {
		var (
			encodeErr = errors.New("boom")
			backend   = &fakeBackend{}
			dev       = newDevice(backend, ^uint64(0))
			input     = mustNewTensor(t, dev, 4)
			dst       = mustNewTensor(t, dev, 4)
		)
		defer func() {
			_ = input.Close()
			_ = dst.Close()
			_ = dev.Close()
		}()
		requireError(t, input.Upload([]float32{1, 2, 3, 4}), nil)

		for _, name := range []string{"clip", "leaky_relu"} {
			t.Run(name, func(t *testing.T) {
				var scope, err = dev.NewScope()
				requireError(t, err, nil)
				defer scope.Close()
				scope.state.commands.(*fakeCommandBuffer).encodeErr = encodeErr
				if name == "clip" {
					requireError(t, scope.Clip(input, dst, 0, 6), encodeErr)
				} else {
					requireError(t, scope.LeakyReLU(input, dst, 0.1), encodeErr)
				}
				requireError(t, scope.Clip(input, dst, 0, 6), ErrInvalid)
			})
		}
	})
}
