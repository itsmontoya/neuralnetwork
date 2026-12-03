package gpu

import (
	"errors"
	"testing"
)

func Test_ScopeCastValidation(t *testing.T) {
	var (
		backend = &fakeBackend{}
		dev     = newDevice(backend, ^uint64(0))
	)
	defer func() {
		requireError(t, dev.Close(), nil)
		if backend.liveBuffers.Load() != 0 || backend.liveScopes.Load() != 0 {
			t.Fatalf("leaked resources: buffers=%d scopes=%d", backend.liveBuffers.Load(), backend.liveScopes.Load())
		}
	}()

	var validDTypes = []DType{Float32, Float16, BFloat16}
	for _, srcDType := range validDTypes {
		for _, dstDType := range validDTypes {
			t.Run(srcDType.String()+"_to_"+dstDType.String(), func(t *testing.T) {
				var (
					src        = mustNewTypedTensor(t, dev, srcDType, 2, 4)
					dst        = mustNewTypedTensor(t, dev, dstDType, 2, 4)
					scope      = requireScope(t, dev)
					beforeCopy = backend.copies.Load()
					beforeCast = backend.casts.Load()
				)
				initFakeTensor(t, src)
				requireError(t, scope.Cast(src, dst), nil)
				if srcDType == dstDType {
					if backend.copies.Load() != beforeCopy+1 || backend.casts.Load() != beforeCast {
						t.Fatalf("matching dtype cast should use blit copy: copies=%d->%d casts=%d->%d",
							beforeCopy, backend.copies.Load(), beforeCast, backend.casts.Load())
					}
				} else {
					if backend.casts.Load() != beforeCast+1 || backend.copies.Load() != beforeCopy {
						t.Fatalf("cross dtype cast should use compute cast: copies=%d->%d casts=%d->%d",
							beforeCopy, backend.copies.Load(), beforeCast, backend.casts.Load())
					}
				}
				requireError(t, scope.Close(), nil)
				requireError(t, src.Close(), nil)
				requireError(t, dst.Close(), nil)
			})
		}
	}

	t.Run("rejects_invalid_cases", func(t *testing.T) {
		var (
			f32      = mustNewTypedTensor(t, dev, Float32, 2, 32)
			f16      = mustNewTypedTensor(t, dev, Float16, 2, 32)
			f16Wrong = mustNewTypedTensor(t, dev, Float16, 4, 16)
			q8       = mustNewTypedTensor(t, dev, Q8_0, 2, 32)
			q4       = mustNewTypedTensor(t, dev, Q4_0, 2, 32)
			q41      = mustNewTypedTensor(t, dev, Q4_1, 2, 32)
			uninit   = mustNewTypedTensor(t, dev, Float32, 2, 32)
			otherDev = newDevice(&fakeBackend{}, ^uint64(0))
			otherT   = mustNewTypedTensor(t, otherDev, Float16, 2, 32)
			f32View  *Tensor
			err      error
		)
		defer func() {
			requireError(t, otherT.Close(), nil)
			requireError(t, otherDev.Close(), nil)
			requireError(t, f32.Close(), nil)
			requireError(t, f16.Close(), nil)
			requireError(t, f16Wrong.Close(), nil)
			requireError(t, q8.Close(), nil)
			requireError(t, q4.Close(), nil)
			requireError(t, q41.Close(), nil)
			requireError(t, uninit.Close(), nil)
		}()
		initFakeTensor(t, f32)
		initFakeTensor(t, f16)
		initFakeTensor(t, q8)
		initFakeTensor(t, q4)
		initFakeTensor(t, q41)

		if f32View, err = f32.View([]int64{2, 32}); err != nil {
			t.Fatalf("f32.View failed: %v", err)
		}
		defer func() { requireError(t, f32View.Close(), nil) }()

		var cases = []struct {
			name    string
			src     *Tensor
			dst     *Tensor
			wantErr error
		}{
			{name: "nil_src", src: nil, dst: f16, wantErr: ErrInvalid},
			{name: "nil_dst", src: f32, dst: nil, wantErr: ErrInvalid},
			{name: "quant_q8_src", src: q8, dst: f32, wantErr: ErrInvalid},
			{name: "quant_q8_dst", src: f32, dst: q8, wantErr: ErrInvalid},
			{name: "quant_q4_src", src: q4, dst: f16, wantErr: ErrInvalid},
			{name: "quant_q41_dst", src: f16, dst: q41, wantErr: ErrInvalid},
			{name: "shape_mismatch", src: f32, dst: f16Wrong, wantErr: ErrInvalid},
			{name: "self_alias", src: f32, dst: f32, wantErr: ErrInvalid},
			{name: "view_alias", src: f32, dst: f32View, wantErr: ErrInvalid},
			{name: "uninitialized_src", src: uninit, dst: f16, wantErr: ErrUninitialized},
			{name: "wrong_device", src: f32, dst: otherT, wantErr: ErrInvalid},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				var scope = requireScope(t, dev)
				err = scope.Cast(tc.src, tc.dst)
				if !errors.Is(err, tc.wantErr) {
					t.Fatalf("Cast(%s) err = %v, want %v", tc.name, err, tc.wantErr)
				}
				requireError(t, scope.Close(), nil)
			})
		}
	})
}

func Test_ScopeFloat16VisionOpsValidation(t *testing.T) {
	var (
		backend = &fakeBackend{}
		dev     = newDevice(backend, ^uint64(0))
	)
	defer func() {
		requireError(t, dev.Close(), nil)
		if backend.liveBuffers.Load() != 0 || backend.liveScopes.Load() != 0 {
			t.Fatalf("leaked resources: buffers=%d scopes=%d", backend.liveBuffers.Load(), backend.liveScopes.Load())
		}
	}()

	var (
		f16A     = mustNewTypedTensor(t, dev, Float16, 1, 2, 4, 4)
		f16B     = mustNewTypedTensor(t, dev, Float16, 1, 2, 4, 4)
		f16Dst   = mustNewTypedTensor(t, dev, Float16, 1, 2, 4, 4)
		f16Pool  = mustNewTypedTensor(t, dev, Float16, 1, 2, 2, 2)
		f32A     = mustNewTypedTensor(t, dev, Float32, 1, 2, 4, 4)
		f32Dst   = mustNewTypedTensor(t, dev, Float32, 1, 2, 4, 4)
		f32Pool  = mustNewTypedTensor(t, dev, Float32, 1, 2, 2, 2)
		bf16A    = mustNewTypedTensor(t, dev, BFloat16, 1, 2, 4, 4)
		bf16Dst  = mustNewTypedTensor(t, dev, BFloat16, 1, 2, 4, 4)
		bf16Pool = mustNewTypedTensor(t, dev, BFloat16, 1, 2, 2, 2)
		bnScale  = mustNewTypedTensor(t, dev, Float32, 2)
		bnBias   = mustNewTypedTensor(t, dev, Float32, 2)
		bnMean   = mustNewTypedTensor(t, dev, Float32, 2)
		bnVar    = mustNewTypedTensor(t, dev, Float32, 2)
		bnF16    = mustNewTypedTensor(t, dev, Float16, 2)
		poolCfg  = Pool2DConfig{Kernel: [2]int64{2, 2}, Strides: [2]int64{2, 2}, Dilations: [2]int64{1, 1}}
	)
	for _, tensor := range []*Tensor{f16A, f16B, f32A, bf16A, bnScale, bnBias, bnMean, bnVar, bnF16} {
		initFakeTensor(t, tensor)
	}
	defer func() {
		for _, tensor := range []*Tensor{f16A, f16B, f16Dst, f16Pool, f32A, f32Dst, f32Pool, bf16A, bf16Dst, bf16Pool, bnScale, bnBias, bnMean, bnVar, bnF16} {
			requireError(t, tensor.Close(), nil)
		}
	}()

	t.Run("accepts_matching_float16", func(t *testing.T) {
		var scope = requireScope(t, dev)
		requireError(t, scope.ReLU(f16A, f16Dst), nil)
		requireError(t, scope.Clip(f16A, f16Dst, 0, 6), nil)
		requireError(t, scope.LeakyReLU(f16A, f16Dst, 0.1), nil)
		requireError(t, scope.Add(f16A, f16B, f16Dst), nil)
		requireError(t, scope.BatchNorm(f16A, bnScale, bnBias, bnMean, bnVar, f16Dst, 1e-5), nil)
		requireError(t, scope.MaxPool2D(f16A, f16Pool, poolCfg), nil)
		requireError(t, scope.AvgPool2D(f16A, f16Pool, poolCfg), nil)
		requireError(t, scope.Close(), nil)
	})

	t.Run("rejects_mixed_and_unsupported_dtypes", func(t *testing.T) {
		var cases = []struct {
			name string
			run  func(s *Scope) error
		}{
			{name: "relu_mixed_f16_f32", run: func(s *Scope) error { return s.ReLU(f16A, f32Dst) }},
			{name: "relu_mixed_f32_f16", run: func(s *Scope) error { return s.ReLU(f32A, f16Dst) }},
			{name: "relu_bf16", run: func(s *Scope) error { return s.ReLU(bf16A, bf16Dst) }},
			{name: "clip_mixed_f16_f32", run: func(s *Scope) error { return s.Clip(f16A, f32Dst, 0, 6) }},
			{name: "clip_mixed_f32_f16", run: func(s *Scope) error { return s.Clip(f32A, f16Dst, 0, 6) }},
			{name: "clip_bf16", run: func(s *Scope) error { return s.Clip(bf16A, bf16Dst, 0, 6) }},
			{name: "leaky_relu_mixed", run: func(s *Scope) error { return s.LeakyReLU(f16A, f32Dst, 0.1) }},
			{name: "leaky_relu_bf16", run: func(s *Scope) error { return s.LeakyReLU(bf16A, bf16Dst, 0.1) }},
			{name: "add_mixed_left", run: func(s *Scope) error { return s.Add(f32A, f16B, f16Dst) }},
			{name: "add_mixed_right", run: func(s *Scope) error { return s.Add(f16A, f32A, f16Dst) }},
			{name: "add_mixed_dst", run: func(s *Scope) error { return s.Add(f16A, f16B, f32Dst) }},
			{name: "add_bf16", run: func(s *Scope) error { return s.Add(bf16A, bf16A, bf16Dst) }},
			{name: "batchnorm_mixed_dst", run: func(s *Scope) error { return s.BatchNorm(f16A, bnScale, bnBias, bnMean, bnVar, f32Dst, 1e-5) }},
			{name: "batchnorm_bf16", run: func(s *Scope) error { return s.BatchNorm(bf16A, bnScale, bnBias, bnMean, bnVar, bf16Dst, 1e-5) }},
			{name: "batchnorm_f16_scale", run: func(s *Scope) error { return s.BatchNorm(f16A, bnF16, bnBias, bnMean, bnVar, f16Dst, 1e-5) }},
			{name: "maxpool_mixed", run: func(s *Scope) error { return s.MaxPool2D(f16A, f32Pool, poolCfg) }},
			{name: "maxpool_bf16", run: func(s *Scope) error { return s.MaxPool2D(bf16A, bf16Pool, poolCfg) }},
			{name: "avgpool_mixed", run: func(s *Scope) error { return s.AvgPool2D(f32A, f16Pool, poolCfg) }},
			{name: "avgpool_bf16", run: func(s *Scope) error { return s.AvgPool2D(bf16A, bf16Pool, poolCfg) }},
			{name: "mul_still_rejects_f16", run: func(s *Scope) error { return s.Mul(f16A, f16B, f16Dst) }},
			{name: "sub_still_rejects_f16", run: func(s *Scope) error { return s.Sub(f16A, f16B, f16Dst) }},
			{name: "div_still_rejects_f16", run: func(s *Scope) error { return s.Div(f16A, f16B, f16Dst) }},
			{name: "silu_still_rejects_f16", run: func(s *Scope) error { return s.SiLU(f16A, f16Dst) }},
			{name: "sigmoid_still_rejects_f16", run: func(s *Scope) error { return s.Sigmoid(f16A, f16Dst) }},
			{name: "tanh_still_rejects_f16", run: func(s *Scope) error { return s.Tanh(f16A, f16Dst) }},
			{name: "gelu_still_rejects_f16", run: func(s *Scope) error { return s.GELU(f16A, f16Dst) }},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				var scope = requireScope(t, dev)
				var err = tc.run(scope)
				if !errors.Is(err, ErrInvalid) {
					t.Fatalf("%s err = %v, want %v", tc.name, err, ErrInvalid)
				}
				requireError(t, scope.Close(), nil)
			})
		}
	})
}

func mustNewTypedTensor(t testing.TB, dev *Device, dtype DType, shape ...int64) (tensor *Tensor) {
	t.Helper()
	var err error
	if tensor, err = dev.NewTensorWithDType(shape, dtype); err != nil {
		t.Fatalf("NewTensorWithDType(%s, %v) failed: %v", dtype, shape, err)
	}
	return tensor
}

func initFakeTensor(t *testing.T, tensor *Tensor) {
	t.Helper()
	var (
		storage = tensor.state.storage
		dtype   = storage.dtype
	)
	switch {
	case dtype == Float32:
		requireError(t, tensor.Upload(make([]float32, storage.count)), nil)
	case dtype.is16Bit():
		requireError(t, tensor.UploadBits(make([]uint16, storage.count)), nil)
	default:
		requireError(t, tensor.UploadBytes(make([]byte, storage.bytes)), nil)
	}
}
