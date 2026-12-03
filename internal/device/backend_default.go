//go:build !darwin || !cgo || !metal || purego

package device

type unavailableBackend struct{}

func newPlatformBackend() (runtimeBackend backend) {
	runtimeBackend = unavailableBackend{}
	return runtimeBackend
}

func (unavailableBackend) available() (available bool, err error) {
	return false, nil
}

func (unavailableBackend) maxBufferLength() (bytes uint64) {
	return 0
}

func (unavailableBackend) newBuffer(uint64) (handle any, err error) {
	return nil, ErrUnavailable
}

func (unavailableBackend) upload(any, []float32) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) download(any, []float32) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) uploadBytes(any, []byte) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) downloadBytes(any, []byte) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) uploadUint16(any, []uint16) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) downloadUint16(any, []uint16) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) releaseBuffer(any) {}

func (unavailableBackend) newScope() (handle any, err error) {
	return nil, ErrUnavailable
}

func (unavailableBackend) encodeCopy(any, any, any, uint64) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeGatherRows(any, any, any, uint64, []int64) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeFill(any, any, float32, uint64) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeElementwise(any, any, any, any, uint32, ElementwiseOperation) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeElementwiseFloat16(any, any, any, any, uint32, ElementwiseOperation) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeTensorCast(any, any, any, uint32, uint32, uint32) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeTensorClip(any, any, any, float32, float32, uint32) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeTensorClipFloat16(any, any, any, float32, float32, uint32) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeTensorLeakyReLU(any, any, any, float32, uint32) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeTensorLeakyReLUFloat16(any, any, any, float32, uint32) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeTensorScale(any, any, any, float32, uint32) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeTensorBroadcast(any, any, any, any, BroadcastOperation, BroadcastSpec) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeTensorSoftmax(any, any, any, uint32, uint32, uint32) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeTensorLayerNorm(any, any, any, any, any, uint32, uint32, float32, uint32, uint32) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeTensorBatchNorm(any, any, any, any, any, any, any, uint32, uint32, uint32, float32) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeTensorBatchNormFloat16(any, any, any, any, any, any, any, uint32, uint32, uint32, float32) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeTensorPool2D(any, any, any, Pool2DSpec) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeTensorConv2D(any, any, any, any, any, Conv2DSpec) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeTensorTranspose(any, any, any, TransposeSpec) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeTensorConcat(any, []any, any, ConcatSpec) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeTensorMatMulLeftTranspose(any, any, any, any, uint32, uint32, uint32, uint32) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeTensorBatchedMatMul(any, any, any, any, BatchedMatMulSpec) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeAddRowVector(any, any, any, uint32, uint32) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeAddScaled(any, any, any, any, float32, uint32) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeReLU(any, any, any, uint32) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeReLUBackward(any, any, any, any, uint32) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeSoftmaxRows(any, any, any, uint32, uint32) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeSoftmaxRowsBackward(any, any, any, any, uint32, uint32) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeColumnSums(any, any, any, uint32, uint32, bool) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeCategoricalCrossEntropy(
	any,
	any,
	any,
	any,
	uint32,
	uint32,
	float32,
) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeCategoricalCrossEntropyGradient(
	any,
	any,
	any,
	any,
	uint32,
	uint32,
	float32,
) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeMatMul(
	any,
	any,
	any,
	any,
	matMulDimensions,
	Operation,
) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) commit(any) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) completed(any) (complete bool, err error) {
	return false, ErrUnavailable
}

func (unavailableBackend) wait(any) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) releaseScope(any) (err error) {
	return nil
}

func (unavailableBackend) resourceSnapshot() (snapshot ResourceSnapshot) {
	return snapshot
}

func (unavailableBackend) resetResourcePeaks() (err error) {
	return nil
}
