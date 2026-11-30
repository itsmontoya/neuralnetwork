package device

import (
	"encoding/binary"
	"errors"
	"math"
	"sync"
)

type testBuffer struct {
	values   []float32
	raw      []byte
	released bool
}

type testCommand func()

type testScope struct {
	commands  []testCommand
	committed bool
	completed bool
	released  bool
}

type testBackend struct {
	mutex         sync.Mutex
	availableFlag bool
	availableErr  error
	newBufferErr  error
	newScopeErr   error
	uploadErr     error
	downloadErr   error
	encodeErr     error
	commitErr     error
	completedErr  error
	waitErr       error
	releaseErr    error
	resources     ResourceSnapshot
}

func newTestBackend() (out *testBackend) {
	var value testBackend
	value.availableFlag = true
	return &value
}

func (b *testBackend) available() (available bool, err error) {
	return b.availableFlag, b.availableErr
}

func (b *testBackend) maxBufferLength() (bytes uint64) {
	return ^uint64(0)
}

func (b *testBackend) newBuffer(bytes uint64) (handle any, err error) {
	var value testBuffer

	if b.newBufferErr != nil {
		return nil, b.newBufferErr
	}

	value.values = make([]float32, bytes/4)
	value.raw = make([]byte, bytes)
	b.mutex.Lock()
	b.resources.LiveBuffers++
	b.resources.LiveBufferBytes += bytes
	b.resources.CreatedBuffers++
	if b.resources.LiveBuffers > b.resources.PeakBuffers {
		b.resources.PeakBuffers = b.resources.LiveBuffers
	}
	if b.resources.LiveBufferBytes > b.resources.PeakBufferBytes {
		b.resources.PeakBufferBytes = b.resources.LiveBufferBytes
	}
	b.mutex.Unlock()
	return &value, nil
}

func (b *testBackend) upload(handle any, values []float32) (err error) {
	var buffer *testBuffer

	if b.uploadErr != nil {
		return b.uploadErr
	}
	if buffer = testBufferHandle(handle); buffer == nil || buffer.released {
		return ErrReleased
	}
	copy(buffer.values, values)
	return nil
}

func (b *testBackend) download(handle any, values []float32) (err error) {
	var buffer *testBuffer

	if b.downloadErr != nil {
		return b.downloadErr
	}
	if buffer = testBufferHandle(handle); buffer == nil || buffer.released {
		return ErrReleased
	}
	copy(values, buffer.values)
	return nil
}

func (b *testBackend) uploadBytes(handle any, values []byte) (err error) {
	var buffer *testBuffer

	if b.uploadErr != nil {
		return b.uploadErr
	}
	if buffer = testBufferHandle(handle); buffer == nil || buffer.released {
		return ErrReleased
	}
	copy(buffer.raw, values)
	return nil
}

func (b *testBackend) downloadBytes(handle any, values []byte) (err error) {
	var buffer *testBuffer

	if b.downloadErr != nil {
		return b.downloadErr
	}
	if buffer = testBufferHandle(handle); buffer == nil || buffer.released {
		return ErrReleased
	}
	copy(values, buffer.raw)
	return nil
}

func (b *testBackend) uploadUint16(handle any, values []uint16) (err error) {
	var buffer *testBuffer

	if b.uploadErr != nil {
		return b.uploadErr
	}
	if buffer = testBufferHandle(handle); buffer == nil || buffer.released {
		return ErrReleased
	}
	for index, value := range values {
		binary.LittleEndian.PutUint16(buffer.raw[index*2:index*2+2], value)
	}
	return nil
}

func (b *testBackend) downloadUint16(handle any, values []uint16) (err error) {
	var buffer *testBuffer

	if b.downloadErr != nil {
		return b.downloadErr
	}
	if buffer = testBufferHandle(handle); buffer == nil || buffer.released {
		return ErrReleased
	}
	for index := range values {
		values[index] = binary.LittleEndian.Uint16(buffer.raw[index*2 : index*2+2])
	}
	return nil
}

func (b *testBackend) releaseBuffer(handle any) {
	var buffer *testBuffer

	if buffer = testBufferHandle(handle); buffer == nil || buffer.released {
		return
	}
	buffer.released = true
	b.mutex.Lock()
	b.resources.LiveBuffers--
	b.resources.LiveBufferBytes -= uint64(len(buffer.raw))
	b.resources.ReleasedBuffers++
	b.mutex.Unlock()
}

func (b *testBackend) newScope() (handle any, err error) {
	var value testScope

	if b.newScopeErr != nil {
		return nil, b.newScopeErr
	}

	b.mutex.Lock()
	b.resources.LiveScopes++
	b.resources.CreatedScopes++
	if b.resources.LiveScopes > b.resources.PeakScopes {
		b.resources.PeakScopes = b.resources.LiveScopes
	}
	b.mutex.Unlock()
	return &value, nil
}

func (b *testBackend) encodeCopy(scope, source, destination any, _ uint64) (err error) {
	var (
		commandScope      *testScope
		sourceBuffer      *testBuffer
		destinationBuffer *testBuffer
	)

	if b.encodeErr != nil {
		return b.encodeErr
	}
	commandScope = testScopeHandle(scope)
	sourceBuffer = testBufferHandle(source)
	destinationBuffer = testBufferHandle(destination)
	if commandScope == nil || sourceBuffer == nil || destinationBuffer == nil {
		return errors.New("test backend: nil copy handle")
	}
	commandScope.commands = append(commandScope.commands, func() {
		copy(destinationBuffer.values, sourceBuffer.values)
		copy(destinationBuffer.raw, sourceBuffer.raw)
	})
	return nil
}

func (b *testBackend) encodeGatherRows(any, any, any, uint64, []int64) (err error) {
	return ErrUnavailable
}

func (b *testBackend) encodeFill(scope, handle any, value float32, _ uint64) (err error) {
	var (
		commandScope *testScope
		buffer       *testBuffer
	)

	if b.encodeErr != nil {
		return b.encodeErr
	}
	commandScope = testScopeHandle(scope)
	buffer = testBufferHandle(handle)
	if commandScope == nil || buffer == nil {
		return errors.New("test backend: nil fill handle")
	}
	commandScope.commands = append(commandScope.commands, func() {
		var index int
		for index = range buffer.values {
			buffer.values[index] = value
		}
	})
	return nil
}

func (b *testBackend) encodeAddRowVector(
	scope,
	values,
	rowVector any,
	rows,
	cols uint32,
) (err error) {
	var (
		commandScope    *testScope
		valuesBuffer    *testBuffer
		rowVectorBuffer *testBuffer
	)

	if b.encodeErr != nil {
		return b.encodeErr
	}
	commandScope = testScopeHandle(scope)
	valuesBuffer = testBufferHandle(values)
	rowVectorBuffer = testBufferHandle(rowVector)
	if commandScope == nil || valuesBuffer == nil || rowVectorBuffer == nil {
		return errors.New("test backend: nil row-vector addition handle")
	}
	commandScope.commands = append(commandScope.commands, func() {
		var (
			row    uint32
			col    uint32
			offset uint32
		)
		for row = 0; row < rows; row++ {
			offset = row * cols
			for col = 0; col < cols; col++ {
				valuesBuffer.values[offset+col] += rowVectorBuffer.values[col]
			}
		}
	})
	return nil
}

func (b *testBackend) encodeAddScaled(
	scope,
	left,
	right,
	result any,
	scale float32,
	_ uint32,
) (err error) {
	var (
		commandScope *testScope
		leftBuffer   *testBuffer
		rightBuffer  *testBuffer
		resultBuffer *testBuffer
	)

	if b.encodeErr != nil {
		return b.encodeErr
	}
	commandScope = testScopeHandle(scope)
	leftBuffer = testBufferHandle(left)
	rightBuffer = testBufferHandle(right)
	resultBuffer = testBufferHandle(result)
	if commandScope == nil || leftBuffer == nil || rightBuffer == nil || resultBuffer == nil {
		return errors.New("test backend: nil scaled addition handle")
	}
	commandScope.commands = append(commandScope.commands, func() {
		var index int
		for index = range resultBuffer.values {
			resultBuffer.values[index] = leftBuffer.values[index] + scale*rightBuffer.values[index]
		}
	})
	return nil
}

func (b *testBackend) encodeReLU(scope, input, result any, _ uint32) (err error) {
	var (
		commandScope *testScope
		inputBuffer  *testBuffer
		resultBuffer *testBuffer
	)

	if b.encodeErr != nil {
		return b.encodeErr
	}
	commandScope = testScopeHandle(scope)
	inputBuffer = testBufferHandle(input)
	resultBuffer = testBufferHandle(result)
	if commandScope == nil || inputBuffer == nil || resultBuffer == nil {
		return errors.New("test backend: nil ReLU handle")
	}
	commandScope.commands = append(commandScope.commands, func() {
		var (
			index int
			value float32
		)
		for index, value = range inputBuffer.values {
			if value > 0 {
				resultBuffer.values[index] = value
			} else {
				resultBuffer.values[index] = 0
			}
		}
	})
	return nil
}

func (b *testBackend) encodeReLUBackward(
	scope,
	input,
	outputGradient,
	result any,
	_ uint32,
) (err error) {
	var (
		commandScope         *testScope
		inputBuffer          *testBuffer
		outputGradientBuffer *testBuffer
		resultBuffer         *testBuffer
	)

	if b.encodeErr != nil {
		return b.encodeErr
	}
	commandScope = testScopeHandle(scope)
	inputBuffer = testBufferHandle(input)
	outputGradientBuffer = testBufferHandle(outputGradient)
	resultBuffer = testBufferHandle(result)
	if commandScope == nil || inputBuffer == nil ||
		outputGradientBuffer == nil || resultBuffer == nil {
		return errors.New("test backend: nil ReLU backward handle")
	}
	commandScope.commands = append(commandScope.commands, func() {
		var (
			index      int
			derivative float32
		)
		for index = range resultBuffer.values {
			derivative = 0
			if inputBuffer.values[index] > 0 {
				derivative = 1
			}
			resultBuffer.values[index] = derivative * outputGradientBuffer.values[index]
		}
	})
	return nil
}

func (b *testBackend) encodeSoftmaxRows(
	scope,
	input,
	result any,
	rows,
	cols uint32,
) (err error) {
	var (
		commandScope *testScope
		inputBuffer  *testBuffer
		resultBuffer *testBuffer
	)

	if b.encodeErr != nil {
		return b.encodeErr
	}
	commandScope = testScopeHandle(scope)
	inputBuffer = testBufferHandle(input)
	resultBuffer = testBufferHandle(result)
	if commandScope == nil || inputBuffer == nil || resultBuffer == nil {
		return errors.New("test backend: nil Softmax handle")
	}
	commandScope.commands = append(commandScope.commands, func() {
		var (
			row      uint32
			col      uint32
			offset   uint32
			maxValue float32
			value    float32
			sum      float32
		)
		for row = 0; row < rows; row++ {
			offset = row * cols
			maxValue = inputBuffer.values[offset]
			for col = 1; col < cols; col++ {
				value = inputBuffer.values[offset+col]
				if value > maxValue {
					maxValue = value
				}
			}
			sum = 0
			for col = 0; col < cols; col++ {
				value = float32(math.Exp(float64(inputBuffer.values[offset+col] - maxValue)))
				resultBuffer.values[offset+col] = value
				sum += value
			}
			for col = 0; col < cols; col++ {
				resultBuffer.values[offset+col] /= sum
			}
		}
	})
	return nil
}

func (b *testBackend) encodeSoftmaxRowsBackward(
	scope,
	input,
	outputGradient,
	result any,
	rows,
	cols uint32,
) (err error) {
	var (
		commandScope         *testScope
		inputBuffer          *testBuffer
		outputGradientBuffer *testBuffer
		resultBuffer         *testBuffer
	)

	if b.encodeErr != nil {
		return b.encodeErr
	}
	commandScope = testScopeHandle(scope)
	inputBuffer = testBufferHandle(input)
	outputGradientBuffer = testBufferHandle(outputGradient)
	resultBuffer = testBufferHandle(result)
	if commandScope == nil || inputBuffer == nil ||
		outputGradientBuffer == nil || resultBuffer == nil {
		return errors.New("test backend: nil Softmax backward handle")
	}
	commandScope.commands = append(commandScope.commands, func() {
		var (
			row      uint32
			col      uint32
			offset   uint32
			maxValue float32
			value    float32
			sum      float32
			dot      float32
		)
		for row = 0; row < rows; row++ {
			offset = row * cols
			maxValue = inputBuffer.values[offset]
			for col = 1; col < cols; col++ {
				value = inputBuffer.values[offset+col]
				if value > maxValue {
					maxValue = value
				}
			}
			sum = 0
			for col = 0; col < cols; col++ {
				value = float32(math.Exp(float64(inputBuffer.values[offset+col] - maxValue)))
				resultBuffer.values[offset+col] = value
				sum += value
			}
			dot = 0
			for col = 0; col < cols; col++ {
				resultBuffer.values[offset+col] /= sum
				dot += outputGradientBuffer.values[offset+col] * resultBuffer.values[offset+col]
			}
			for col = 0; col < cols; col++ {
				resultBuffer.values[offset+col] *= outputGradientBuffer.values[offset+col] - dot
			}
		}
	})
	return nil
}

func (b *testBackend) encodeColumnSums(
	scope,
	input,
	result any,
	rows,
	cols uint32,
	accumulate bool,
) (err error) {
	var (
		commandScope *testScope
		inputBuffer  *testBuffer
		resultBuffer *testBuffer
	)

	if b.encodeErr != nil {
		return b.encodeErr
	}
	commandScope = testScopeHandle(scope)
	inputBuffer = testBufferHandle(input)
	resultBuffer = testBufferHandle(result)
	if commandScope == nil || inputBuffer == nil || resultBuffer == nil {
		return errors.New("test backend: nil column sums handle")
	}
	commandScope.commands = append(commandScope.commands, func() {
		var (
			row uint32
			col uint32
			sum float32
		)
		for col = 0; col < cols; col++ {
			sum = 0
			for row = 0; row < rows; row++ {
				sum += inputBuffer.values[row*cols+col]
			}
			if accumulate {
				resultBuffer.values[col] += sum
			} else {
				resultBuffer.values[col] = sum
			}
		}
	})
	return nil
}

func (b *testBackend) encodeCategoricalCrossEntropy(
	scope,
	predictions,
	targets,
	result any,
	rows,
	cols uint32,
	epsilon float32,
) (err error) {
	var (
		commandScope     *testScope
		predictionBuffer *testBuffer
		targetBuffer     *testBuffer
		resultBuffer     *testBuffer
	)

	if b.encodeErr != nil {
		return b.encodeErr
	}
	commandScope = testScopeHandle(scope)
	predictionBuffer = testBufferHandle(predictions)
	targetBuffer = testBufferHandle(targets)
	resultBuffer = testBufferHandle(result)
	if commandScope == nil || predictionBuffer == nil || targetBuffer == nil || resultBuffer == nil {
		return errors.New("test backend: nil categorical cross entropy handle")
	}
	commandScope.commands = append(commandScope.commands, func() {
		var (
			row        uint32
			col        uint32
			offset     uint32
			ones       uint32
			prediction float32
			target     float32
			value      float32
		)

		clear(resultBuffer.values)
		for row = 0; row < rows; row++ {
			offset = row * cols
			ones = 0
			for col = 0; col < cols; col++ {
				target = targetBuffer.values[offset+col]
				if target == 1 {
					ones++
					prediction = predictionBuffer.values[offset+col]
					if prediction < epsilon {
						prediction = epsilon
					} else if prediction > 1-epsilon {
						prediction = 1 - epsilon
					}
					value -= float32(math.Log(float64(prediction)))
					continue
				}
				if target != 0 {
					resultBuffer.values[1] = math.Float32frombits(1)
					resultBuffer.values[2] = math.Float32frombits(row)
					resultBuffer.values[3] = math.Float32frombits(col)
					resultBuffer.values[4] = target
					return
				}
			}
			if ones != 1 {
				resultBuffer.values[1] = math.Float32frombits(2)
				resultBuffer.values[2] = math.Float32frombits(row)
				resultBuffer.values[3] = math.Float32frombits(ones)
				return
			}
		}
		resultBuffer.values[0] = value / float32(rows)
	})
	return nil
}

func (b *testBackend) encodeCategoricalCrossEntropyGradient(
	scope,
	predictions,
	targets,
	result any,
	rows,
	cols uint32,
	epsilon float32,
) (err error) {
	var (
		commandScope     *testScope
		predictionBuffer *testBuffer
		targetBuffer     *testBuffer
		resultBuffer     *testBuffer
	)

	if b.encodeErr != nil {
		return b.encodeErr
	}
	commandScope = testScopeHandle(scope)
	predictionBuffer = testBufferHandle(predictions)
	targetBuffer = testBufferHandle(targets)
	resultBuffer = testBufferHandle(result)
	if commandScope == nil || predictionBuffer == nil || targetBuffer == nil || resultBuffer == nil {
		return errors.New("test backend: nil categorical cross entropy gradient handle")
	}
	commandScope.commands = append(commandScope.commands, func() {
		var (
			index      int
			prediction float32
			target     float32
		)

		for index = range resultBuffer.values {
			target = targetBuffer.values[index]
			if target == 0 {
				resultBuffer.values[index] = 0
				continue
			}
			prediction = predictionBuffer.values[index]
			if prediction < epsilon {
				prediction = epsilon
			} else if prediction > 1-epsilon {
				prediction = 1 - epsilon
			}
			resultBuffer.values[index] = -target / prediction / float32(rows)
		}
	})
	return nil
}

func (b *testBackend) encodeElementwise(_, _, _, _ any, _ uint32, _ ElementwiseOperation) (err error) {
	return b.encodeErr
}

func (b *testBackend) encodeElementwiseFloat16(_, _, _, _ any, _ uint32, _ ElementwiseOperation) (err error) {
	return b.encodeErr
}

func (b *testBackend) encodeTensorCast(_, _, _ any, _, _, _ uint32) (err error) {
	return b.encodeErr
}

func (b *testBackend) encodeTensorClip(_, _, _ any, _, _ float32, _ uint32) (err error) {
	return b.encodeErr
}

func (b *testBackend) encodeTensorClipFloat16(_, _, _ any, _, _ float32, _ uint32) (err error) {
	return b.encodeErr
}

func (b *testBackend) encodeTensorLeakyReLU(_, _, _ any, _ float32, _ uint32) (err error) {
	return b.encodeErr
}

func (b *testBackend) encodeTensorLeakyReLUFloat16(_, _, _ any, _ float32, _ uint32) (err error) {
	return b.encodeErr
}

func (b *testBackend) encodeTensorScale(_, _, _ any, _ float32, _ uint32) (err error) {
	return b.encodeErr
}

func (b *testBackend) encodeTensorBroadcast(_, _, _, _ any, _ BroadcastOperation, _ BroadcastSpec) (err error) {
	return b.encodeErr
}

func (b *testBackend) encodeTensorSoftmax(_, _, _ any, _, _, _ uint32) (err error) {
	return b.encodeErr
}

func (b *testBackend) encodeTensorLayerNorm(_, _, _, _, _ any, _, _ uint32, _ float32, _, _ uint32) (err error) {
	return b.encodeErr
}

func (b *testBackend) encodeTensorBatchNorm(_, _, _, _, _, _, _ any, _, _, _ uint32, _ float32) (err error) {
	return b.encodeErr
}

func (b *testBackend) encodeTensorBatchNormFloat16(_, _, _, _, _, _, _ any, _, _, _ uint32, _ float32) (err error) {
	return b.encodeErr
}

func (b *testBackend) encodeTensorPool2D(_, _, _ any, _ Pool2DSpec) (err error) {
	return b.encodeErr
}

func (b *testBackend) encodeTensorConv2D(_, _, _, _, _ any, _ Conv2DSpec) (err error) {
	return b.encodeErr
}

func (b *testBackend) encodeTensorTranspose(_, _, _ any, _ TransposeSpec) (err error) {
	return b.encodeErr
}

func (b *testBackend) encodeTensorConcat(_ any, _ []any, _ any, _ ConcatSpec) (err error) {
	return b.encodeErr
}

func (b *testBackend) encodeTensorMatMulLeftTranspose(_, _, _, _ any, _, _, _, _ uint32) (err error) {
	return b.encodeErr
}

func (b *testBackend) encodeTensorBatchedMatMul(_, _, _, _ any, _ BatchedMatMulSpec) (err error) {
	return b.encodeErr
}

func (b *testBackend) encodeMatMul(
	any,
	any,
	any,
	any,
	matMulDimensions,
	Operation,
) (err error) {
	return b.encodeErr
}

func (b *testBackend) commit(handle any) (err error) {
	var scope *testScope

	if b.commitErr != nil {
		return b.commitErr
	}
	if scope = testScopeHandle(handle); scope == nil {
		return errors.New("test backend: nil commit handle")
	}
	scope.committed = true
	b.mutex.Lock()
	b.resources.SubmittedCommands++
	b.mutex.Unlock()
	return nil
}

func (b *testBackend) completed(handle any) (complete bool, err error) {
	var scope *testScope

	if b.completedErr != nil {
		return false, b.completedErr
	}
	if scope = testScopeHandle(handle); scope == nil {
		return false, errors.New("test backend: nil completion handle")
	}
	return scope.completed, nil
}

func (b *testBackend) wait(handle any) (err error) {
	var (
		scope   *testScope
		command testCommand
	)

	if b.waitErr != nil {
		return b.waitErr
	}
	if scope = testScopeHandle(handle); scope == nil {
		return errors.New("test backend: nil wait handle")
	}
	if !scope.completed {
		for _, command = range scope.commands {
			command()
		}
		scope.completed = true
		b.mutex.Lock()
		b.resources.CompletedCommands++
		b.mutex.Unlock()
	}
	return nil
}

func (b *testBackend) releaseScope(handle any) (err error) {
	var scope *testScope

	if scope = testScopeHandle(handle); scope == nil || scope.released {
		return nil
	}
	scope.released = true
	b.mutex.Lock()
	b.resources.LiveScopes--
	b.resources.ReleasedScopes++
	b.mutex.Unlock()
	if b.releaseErr != nil {
		return b.releaseErr
	}
	return nil
}

func (b *testBackend) resourceSnapshot() (snapshot ResourceSnapshot) {
	b.mutex.Lock()
	snapshot = b.resources
	b.mutex.Unlock()
	return snapshot
}

func (b *testBackend) resetResourcePeaks() (err error) {
	b.mutex.Lock()
	defer b.mutex.Unlock()
	if b.resources.LiveBuffers != 0 || b.resources.LiveScopes != 0 {
		return errors.New("test backend: live resources")
	}
	b.resources = ResourceSnapshot{}
	return nil
}

func testBufferHandle(handle any) (buffer *testBuffer) {
	buffer, _ = handle.(*testBuffer)
	return buffer
}

func testScopeHandle(handle any) (scope *testScope) {
	scope, _ = handle.(*testScope)
	return scope
}
