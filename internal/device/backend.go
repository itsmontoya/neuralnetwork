package device

type backend interface {
	available() (available bool, err error)
	maxBufferLength() (bytes uint64)
	newBuffer(bytes uint64) (handle any, err error)
	upload(handle any, values []float32) (err error)
	download(handle any, values []float32) (err error)
	uploadBytes(handle any, values []byte) (err error)
	downloadBytes(handle any, values []byte) (err error)
	uploadUint16(handle any, values []uint16) (err error)
	downloadUint16(handle any, values []uint16) (err error)
	releaseBuffer(handle any)
	newScope() (handle any, err error)
	encodeCopy(scope, source, destination any, bytes uint64) (err error)
	encodeGatherRows(scope, source, destination any, rowBytes uint64, rows []int64) (err error)
	encodeFill(scope, buffer any, value float32, count uint64) (err error)
	encodeElementwise(scope, left, right, result any, count uint32, operation ElementwiseOperation) (err error)
	encodeElementwiseFloat16(scope, left, right, result any, count uint32, operation ElementwiseOperation) (err error)
	encodeTensorCast(scope, input, result any, count, srcDType, dstDType uint32) (err error)
	encodeTensorClip(scope, input, result any, minVal, maxVal float32, count uint32) (err error)
	encodeTensorClipFloat16(scope, input, result any, minVal, maxVal float32, count uint32) (err error)
	encodeTensorLeakyReLU(scope, input, result any, alpha float32, count uint32) (err error)
	encodeTensorLeakyReLUFloat16(scope, input, result any, alpha float32, count uint32) (err error)
	encodeTensorScale(scope, input, result any, scale float32, count uint32) (err error)
	encodeTensorBroadcast(scope, left, right, result any, operation BroadcastOperation, spec BroadcastSpec) (err error)
	encodeTensorSoftmax(scope, input, result any, outer, axisSize, inner uint32) (err error)
	encodeTensorLayerNorm(scope, input, weight, bias, result any, rows, width uint32, epsilon float32, weightDType, biasDType uint32) (err error)
	encodeTensorBatchNorm(scope, input, scale, bias, mean, variance, result any, batch, channels, spatial uint32, epsilon float32) (err error)
	encodeTensorBatchNormFloat16(scope, input, scale, bias, mean, variance, result any, batch, channels, spatial uint32, epsilon float32) (err error)
	encodeTensorPool2D(scope, input, result any, spec Pool2DSpec) (err error)
	encodeTensorConv2D(scope, input, weights, bias, result any, spec Conv2DSpec) (err error)
	encodeTensorTranspose(scope, input, result any, spec TransposeSpec) (err error)
	encodeTensorConcat(scope any, inputs []any, result any, spec ConcatSpec) (err error)
	encodeTensorMatMulLeftTranspose(scope, left, right, result any, m, n, k, rightDType uint32) (err error)
	encodeTensorBatchedMatMul(scope, left, right, result any, spec BatchedMatMulSpec) (err error)
	encodeAddRowVector(scope, values, rowVector any, rows, cols uint32) (err error)
	encodeAddScaled(scope, left, right, result any, scale float32, count uint32) (err error)
	encodeReLU(scope, input, result any, count uint32) (err error)
	encodeReLUBackward(scope, input, outputGradient, result any, count uint32) (err error)
	encodeSoftmaxRows(scope, input, result any, rows, cols uint32) (err error)
	encodeSoftmaxRowsBackward(scope, input, outputGradient, result any, rows, cols uint32) (err error)
	encodeColumnSums(scope, input, result any, rows, cols uint32, accumulate bool) (err error)
	encodeCategoricalCrossEntropy(
		scope,
		predictions,
		targets,
		result any,
		rows,
		cols uint32,
		epsilon float32,
	) (err error)
	encodeCategoricalCrossEntropyGradient(
		scope,
		predictions,
		targets,
		result any,
		rows,
		cols uint32,
		epsilon float32,
	) (err error)
	encodeMatMul(scope, left, right, result any, dimensions matMulDimensions, operation Operation) (err error)
	commit(scope any) (err error)
	completed(scope any) (complete bool, err error)
	wait(scope any) (err error)
	releaseScope(scope any) (err error)
	resourceSnapshot() (snapshot ResourceSnapshot)
	resetResourcePeaks() (err error)
}

type attentionBackend interface {
	encodeKVAppend(scope, keys, values, target any, plane, prefix uint32) (err error)
	encodeKVAppendFloat16(scope, keys, values, target any, plane, prefix uint32) (err error)
	encodeGatherRowsMixed(scope, source, destination any, columns uint64, rows []int64, sourceDType uint32) (err error)
	encodeAttentionMath(scope any, operation AttentionMathOperation, buffers [4]any, params [6]uint32, threads uint32) (err error)
}
