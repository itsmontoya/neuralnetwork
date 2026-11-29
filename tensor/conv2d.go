package tensor

import (
	"fmt"
	"runtime"
	"sync"
	"sync/atomic"

	"github.com/itsmontoya/neuralnetwork/internal/float32product"
)

const (
	conv2DPointwiseMinOps   = 1 << 14 // 16,384 MACs: avoids stack-panel overhead on tiny 1x1 shapes
	conv2DParallelMinOps    = 1 << 20 // 1,048,576 MACs: keeps tiny MNIST B=1 layers strictly serial
	conv2DParallelOpsPerCPU = 1 << 19 // 524,288 MACs per additional worker
	conv2DParallelMaxCPU    = 8
)

// Conv2DShape returns the checked float32 NCHW cross-correlation output shape.
// Weights are [M, C/Groups, kH, kW]. Nonpositive spatial outputs become zero;
// channels, filters, and kernel extents must be positive. No payload is allocated.
func Conv2DShape(input, weights []int64, config Conv2DConfig) (shape []int64, err error) {
	var height, width int64

	if len(input) != 4 || len(weights) != 4 {
		err = fmt.Errorf("tensor: Conv2D requires rank-four input and weights")
		return nil, err
	}
	if _, _, err = ValidateShape(input, Float32); err != nil {
		return nil, fmt.Errorf("tensor: Conv2D input shape is invalid: %w", err)
	}
	if _, _, err = ValidateShape(weights, Float32); err != nil {
		return nil, fmt.Errorf("tensor: Conv2D weights shape is invalid: %w", err)
	}
	if config.Groups <= 0 || input[1] == 0 || weights[0] == 0 || weights[2] == 0 || weights[3] == 0 {
		err = fmt.Errorf("tensor: Conv2D groups, channels, filters, and kernel extents must be positive")
		return nil, err
	}
	if input[1]%config.Groups != 0 || weights[0]%config.Groups != 0 || weights[1] != input[1]/config.Groups {
		err = fmt.Errorf("tensor: Conv2D channel/group mismatch: input=%d weights=%v groups=%d", input[1], weights, config.Groups)
		return nil, err
	}
	if height, err = spatialOutputDimension(input[2], weights[2], config.Strides[0], config.Dilations[0], config.Pads[0], config.Pads[2]); err != nil {
		return nil, fmt.Errorf("tensor: Conv2D height geometry is invalid: %w", err)
	}
	if width, err = spatialOutputDimension(input[3], weights[3], config.Strides[1], config.Dilations[1], config.Pads[1], config.Pads[3]); err != nil {
		return nil, fmt.Errorf("tensor: Conv2D width geometry is invalid: %w", err)
	}
	shape = []int64{input[0], weights[0], height, width}
	if _, _, err = ValidateShape(shape, Float32); err != nil {
		return nil, fmt.Errorf("tensor: Conv2D output shape is invalid: %w", err)
	}
	return shape, nil
}

// Conv2DInto writes float32 NCHW cross-correlation into a disjoint destination.
// Weights use [M, C/Groups, kH, kW]; optional bias has shape [M]. Accumulation
// is float32. Inputs and parameters are unchanged; all errors preserve destination.
// No training state, packed weights, or backward caches are constructed.
func Conv2DInto(input, weights, bias, destination *Tensor, config Conv2DConfig) (err error) {
	var shape []int64

	if err = validateTensorType("Conv2D input", input, Float32); err != nil {
		return err
	}
	if err = validateTensorType("Conv2D weights", weights, Float32); err != nil {
		return err
	}
	if shape, err = Conv2DShape(input.shape, weights.shape, config); err != nil {
		return err
	}
	if bias != nil {
		if err = validateTensorType("Conv2D bias", bias, Float32); err != nil {
			return err
		}
		if !shapesEqual(bias.shape, []int64{weights.shape[0]}) {
			err = fmt.Errorf("tensor: Conv2D bias shape is %v, want [%d]", bias.shape, weights.shape[0])
			return err
		}
	}
	if err = validateDestination(destination, Float32, shape, input, weights, bias); err != nil {
		return err
	}
	if len(destination.floats) == 0 {
		return nil
	}
	conv2DValuesInto(input, weights, bias, destination, config)
	return nil
}

func conv2DValuesInto(input, weights, bias, destination *Tensor, config Conv2DConfig) {
	if conv2DIsPointwiseUnit(weights, destination, config) {
		conv2DPointwiseInto(input, weights, bias, destination)
		return
	}

	// Joint tiles share input loads even when every column is interior. Keep
	// the original traversal where neither joint tiles nor edge blocks apply.
	if weights.shape[0]/config.Groups >= 4 &&
		(conv2DHasInteriorTile && config.Strides[1] == 1 && config.Dilations == [2]int64{1, 1} ||
			config.Dilations[1] != 1 || config.Pads[1] != 0 || config.Pads[3] != 0 || destination.shape[3]%4 != 0) {
		if conv2DChannelBlocksParallelInto(input, weights, bias, destination, config) {
			return
		}
		conv2DChannelBlocksInto(input, weights, bias, destination, config)
		return
	}

	conv2DScalarInto(input, weights, bias, destination, config)
}

func conv2DIsPointwiseUnit(weights, destination *Tensor, config Conv2DConfig) (ok bool) {
	return weights.shape[2] == 1 && weights.shape[3] == 1 &&
		config.Strides == [2]int64{1, 1} &&
		config.Pads == [4]int64{0, 0, 0, 0} &&
		config.Groups == 1 &&
		conv2DTotalOps(weights, destination) >= conv2DPointwiseMinOps
}

func conv2DTotalOps(weights, destination *Tensor) (ops int64) {
	return destination.shape[0] * destination.shape[1] *
		destination.shape[2] * destination.shape[3] *
		weights.shape[1] * weights.shape[2] * weights.shape[3]
}

func conv2DWorkerCount(ops int64, units int) (workers int) {
	if units < 2 || ops < conv2DParallelMinOps {
		return 1
	}
	workers = min(conv2DParallelMaxCPU, units, int(ops/conv2DParallelOpsPerCPU))
	if workers < 2 {
		return 1
	}
	return min(workers, runtime.GOMAXPROCS(0))
}

// conv2DPointwiseInto computes 1x1 stride-1 pad-0 groups-1 convolution per batch
// as W[M, C] * X_n[C, H*W] (+ bias) using float32product.Standard.
func conv2DPointwiseInto(input, weights, bias, destination *Tensor) {
	var (
		batches     = int(destination.shape[0])
		outChannels = int(destination.shape[1])
		inChannels  = int(weights.shape[1])
		spatial     = int(destination.shape[2] * destination.shape[3])
		inStride    = inChannels * spatial
		outStride   = outChannels * spatial
		perBatchOps = int64(outChannels) * int64(inChannels) * int64(spatial)
		totalOps    = int64(batches) * perBatchOps
		maxCPU      = min(conv2DParallelMaxCPU, runtime.GOMAXPROCS(0))
	)

	if batches == 1 || (batches < maxCPU && perBatchOps >= conv2DParallelMinOps) {
		for batch := 0; batch < batches; batch++ {
			var (
				inSlice  = input.floats[batch*inStride : (batch+1)*inStride]
				outSlice = destination.floats[batch*outStride : (batch+1)*outStride]
			)
			float32product.Standard(weights.floats, inSlice, outSlice, outChannels, inChannels, spatial)
			if bias != nil {
				conv2DAddChannelBias(outSlice, bias.floats, outChannels, spatial)
			}
		}
		return
	}

	var workers = conv2DWorkerCount(totalOps, batches)
	if workers <= 1 {
		conv2DPointwiseBatchRange(input, weights, bias, destination, 0, batches, outChannels, inChannels, spatial)
		return
	}

	var (
		next  atomic.Int64
		group sync.WaitGroup
	)
	group.Add(workers - 1)
	for worker := 0; worker < workers-1; worker++ {
		go conv2DPointwiseWorker(input, weights, bias, destination, batches, outChannels, inChannels, spatial, &next, &group)
	}
	conv2DPointwiseSteal(input, weights, bias, destination, batches, outChannels, inChannels, spatial, &next)
	group.Wait()
}

func conv2DPointwiseWorker(input, weights, bias, destination *Tensor, batches, outChannels, inChannels, spatial int, next *atomic.Int64, group *sync.WaitGroup) {
	conv2DPointwiseSteal(input, weights, bias, destination, batches, outChannels, inChannels, spatial, next)
	group.Done()
}

func conv2DPointwiseSteal(input, weights, bias, destination *Tensor, batches, outChannels, inChannels, spatial int, next *atomic.Int64) {
	var (
		inStride  = inChannels * spatial
		outStride = outChannels * spatial
	)
	for {
		var batch = int(next.Add(1) - 1)
		if batch >= batches {
			return
		}
		var (
			inSlice  = input.floats[batch*inStride : (batch+1)*inStride]
			outSlice = destination.floats[batch*outStride : (batch+1)*outStride]
		)
		float32product.StandardSerial(weights.floats, inSlice, outSlice, outChannels, inChannels, spatial)
		if bias != nil {
			conv2DAddChannelBias(outSlice, bias.floats, outChannels, spatial)
		}
	}
}

func conv2DPointwiseBatchRange(input, weights, bias, destination *Tensor, batchStart, batchEnd, outChannels, inChannels, spatial int) {
	var (
		inStride  = inChannels * spatial
		outStride = outChannels * spatial
		batch     int
	)
	for batch = batchStart; batch < batchEnd; batch++ {
		var (
			inSlice  = input.floats[batch*inStride : (batch+1)*inStride]
			outSlice = destination.floats[batch*outStride : (batch+1)*outStride]
		)
		float32product.StandardSerial(weights.floats, inSlice, outSlice, outChannels, inChannels, spatial)
		if bias != nil {
			conv2DAddChannelBias(outSlice, bias.floats, outChannels, spatial)
		}
	}
}

func conv2DAddChannelBias(output, bias []float32, channels, plane int) {
	for channel := 0; channel < channels; channel++ {
		var (
			biasValue = bias[channel]
			row       = output[channel*plane : (channel+1)*plane]
		)
		for index := range row {
			row[index] += biasValue
		}
	}
}

func conv2DScalarInto(input, weights, bias, destination *Tensor, config Conv2DConfig) {
	var (
		batches  = int(destination.shape[0])
		channels = int(destination.shape[1])
		total    = batches * channels
		workers  = conv2DWorkerCount(conv2DTotalOps(weights, destination), total)
	)

	if workers <= 1 {
		conv2DScalarTaskRange(input, weights, bias, destination, config, 0, total)
		return
	}

	var (
		perWorker = total / workers
		extra     = total % workers
		start     int
		group     sync.WaitGroup
	)
	group.Add(workers - 1)
	for worker := 0; worker < workers-1; worker++ {
		var end = start + perWorker
		if worker < extra {
			end++
		}
		go conv2DScalarWorker(input, weights, bias, destination, config, start, end, &group)
		start = end
	}
	conv2DScalarTaskRange(input, weights, bias, destination, config, start, total)
	group.Wait()
}

func conv2DScalarWorker(input, weights, bias, destination *Tensor, config Conv2DConfig, taskStart, taskEnd int, group *sync.WaitGroup) {
	conv2DScalarTaskRange(input, weights, bias, destination, config, taskStart, taskEnd)
	group.Done()
}

func conv2DScalarTaskRange(input, weights, bias, destination *Tensor, config Conv2DConfig, taskStart, taskEnd int) {
	var (
		channels = int(destination.shape[1])
		height   = int(destination.shape[2])
		width    = int(destination.shape[3])
		plane    = height * width
		task     int
		row, col int
		value    float32
	)

	for task = taskStart; task < taskEnd; task++ {
		var (
			batch   = task / channels
			channel = task % channels
			offset  = task * plane
		)
		for row = 0; row < height; row++ {
			for col = 0; col < width; col++ {
				var start = col*int(config.Strides[1]) - int(config.Pads[1])

				if config.Dilations[1] == 1 && col+3 < width && start >= 0 &&
					start+3*int(config.Strides[1])+(int(weights.shape[3])-1) < int(input.shape[3]) {
					var (
						first, second, third, fourth = conv2DFourValues(input, weights, batch, channel, row, start, config)
						values                       = destination.floats[offset : offset+4]
					)

					if bias != nil {
						first += bias.floats[channel]
						second += bias.floats[channel]
						third += bias.floats[channel]
						fourth += bias.floats[channel]
					}

					values[0], values[1], values[2], values[3] = first, second, third, fourth
					col += 3
					offset += 4
					continue
				}

				value = conv2DValue(input, weights, batch, channel, row, col, config)
				if bias != nil {
					value += bias.floats[channel]
				}
				destination.floats[offset] = value
				offset++
			}
		}
	}
}

func conv2DValue(input, weights *Tensor, batch, channel, row, col int, config Conv2DConfig) (value float32) {
	var (
		inputChannel, kernelRow, kernelCol int
		inputRow                           int
		inputOffset, weightOffset          int
		channels                           = int(weights.shape[1])
		kernelH                            = int(weights.shape[2])
		kernelW                            = int(weights.shape[3])
		first                              = channel / int(weights.shape[0]/config.Groups) * channels
		inputH                             = int(input.shape[2])
		inputW                             = int(input.shape[3])
		inputPlane                         = inputH * inputW
		kernelPlane                        = kernelH * kernelW
		inputBase                          = (batch*int(input.shape[1]) + first) * inputPlane
		weightBase                         = channel * channels * kernelPlane
		rowStart                           = row*int(config.Strides[0]) - int(config.Pads[0])
		colStart                           = col*int(config.Strides[1]) - int(config.Pads[1])
		dilationW                          = int(config.Dilations[1])
		kernelStart                        int
		kernelEnd                          = kernelW
	)

	if inputH == 0 || inputW == 0 || colStart >= inputW {
		return 0
	}

	if colStart < 0 {
		kernelStart = (-colStart-1)/dilationW + 1
	}

	if kernelStart >= kernelW {
		return 0
	}

	colStart += kernelStart * dilationW
	if colStart >= inputW {
		return 0
	}

	kernelEnd = min(kernelEnd, kernelStart+(inputW-1-colStart)/dilationW+1)
	for inputChannel = 0; inputChannel < channels; inputChannel++ {
		for kernelRow = 0; kernelRow < kernelH; kernelRow++ {
			// The planner checks maximum padded coordinates before subtraction;
			// valid spatial indices then bound every payload offset below.
			inputRow = rowStart + kernelRow*int(config.Dilations[0])
			if inputRow < 0 || inputRow >= inputH {
				continue
			}

			inputOffset = inputBase + inputChannel*inputPlane + inputRow*inputW + colStart
			weightOffset = weightBase + inputChannel*kernelPlane + kernelRow*kernelW + kernelStart
			for kernelCol = kernelStart; kernelCol < kernelEnd; kernelCol++ {
				value += input.floats[inputOffset] * weights.floats[weightOffset]
				inputOffset += dilationW
				weightOffset++
			}
		}
	}
	return value
}

// conv2DFourValues preserves each output's accumulation order while sharing
// weights and geometry across four interior columns with unit width dilation.
func conv2DFourValues(input, weights *Tensor, batch, channel, row, start int, config Conv2DConfig) (first, second, third, fourth float32) {
	var (
		inputChannel, kernelRow, kernelCol  int
		inputRow, inputOffset, weightOffset int
		inputValues, weightValues           []float32
		weight                              float32
		channels                            = int(weights.shape[1])
		kernelH                             = int(weights.shape[2])
		kernelW                             = int(weights.shape[3])
		inputH                              = int(input.shape[2])
		inputW                              = int(input.shape[3])
		inputPlane                          = inputH * inputW
		kernelPlane                         = kernelH * kernelW
		groupStart                          = channel / int(weights.shape[0]/config.Groups) * channels
		inputBase                           = (batch*int(input.shape[1]) + groupStart) * inputPlane
		weightBase                          = channel * channels * kernelPlane
		rowStart                            = row*int(config.Strides[0]) - int(config.Pads[0])
		stride                              = int(config.Strides[1])
	)

	for inputChannel = 0; inputChannel < channels; inputChannel++ {
		for kernelRow = 0; kernelRow < kernelH; kernelRow++ {
			inputRow = rowStart + kernelRow*int(config.Dilations[0])
			if inputRow < 0 || inputRow >= inputH {
				continue
			}

			inputOffset = inputBase + inputChannel*inputPlane + inputRow*inputW + start
			weightOffset = weightBase + inputChannel*kernelPlane + kernelRow*kernelW
			inputValues = input.floats[inputOffset : inputOffset+3*stride+kernelW]
			weightValues = weights.floats[weightOffset : weightOffset+kernelW]
			for kernelCol, weight = range weightValues {
				first += inputValues[kernelCol] * weight
				second += inputValues[kernelCol+stride] * weight
				third += inputValues[kernelCol+2*stride] * weight
				fourth += inputValues[kernelCol+3*stride] * weight
			}
		}
	}
	return first, second, third, fourth
}

// conv2DFourChannels shares samples and clipped geometry across four filters.
// Each accumulator retains the scalar kernel's channel/row/column order.
func conv2DFourChannels(input, weights *Tensor, batch, channel, row, col int, config Conv2DConfig) (first, second, third, fourth float32) {
	var (
		inputChannel, kernelRow, kernelCol  int
		inputRow, inputOffset, weightOffset int
		channels                            = int(weights.shape[1])
		kernelH                             = int(weights.shape[2])
		kernelW                             = int(weights.shape[3])
		inputH                              = int(input.shape[2])
		inputW                              = int(input.shape[3])
		inputPlane                          = inputH * inputW
		kernelPlane                         = kernelH * kernelW
		filterSize                          = channels * kernelPlane
		groupStart                          = channel / int(weights.shape[0]/config.Groups) * channels
		inputBase                           = (batch*int(input.shape[1]) + groupStart) * inputPlane
		weightBase                          = channel * filterSize
		rowStart                            = row*int(config.Strides[0]) - int(config.Pads[0])
		colStart                            = col*int(config.Strides[1]) - int(config.Pads[1])
		dilationW                           = int(config.Dilations[1])
		kernelStart                         int
		kernelEnd                           = kernelW
	)

	if inputH == 0 || inputW == 0 || colStart >= inputW {
		return 0, 0, 0, 0
	}

	if colStart < 0 {
		kernelStart = (-colStart-1)/dilationW + 1
	}

	if kernelStart >= kernelW {
		return 0, 0, 0, 0
	}

	colStart += kernelStart * dilationW
	if colStart >= inputW {
		return 0, 0, 0, 0
	}

	kernelEnd = min(kernelEnd, kernelStart+(inputW-1-colStart)/dilationW+1)
	for inputChannel = 0; inputChannel < channels; inputChannel++ {
		for kernelRow = 0; kernelRow < kernelH; kernelRow++ {
			inputRow = rowStart + kernelRow*int(config.Dilations[0])
			if inputRow < 0 || inputRow >= inputH {
				continue
			}

			inputOffset = inputBase + inputChannel*inputPlane + inputRow*inputW + colStart
			weightOffset = weightBase + inputChannel*kernelPlane + kernelRow*kernelW + kernelStart

			for kernelCol = kernelStart; kernelCol < kernelEnd; kernelCol++ {
				sample := input.floats[inputOffset]
				first += sample * weights.floats[weightOffset]
				second += sample * weights.floats[weightOffset+filterSize]
				third += sample * weights.floats[weightOffset+2*filterSize]
				fourth += sample * weights.floats[weightOffset+3*filterSize]
				inputOffset += dilationW
				weightOffset++
			}
		}
	}
	return first, second, third, fourth
}

func conv2DChannelBlocksParallelInto(input, weights, bias, destination *Tensor, config Conv2DConfig) (handled bool) {
	var ops = conv2DTotalOps(weights, destination)
	if ops < conv2DParallelMinOps {
		return false
	}

	var (
		batches       = int(destination.shape[0])
		groups        = int(config.Groups)
		filters       = int(weights.shape[0] / config.Groups)
		tileSize      = 4
		tilesPerGroup int
		totalTasks    int
		workers       int
	)
	if filters >= 8 {
		tileSize = 8
	}
	tilesPerGroup = (filters + tileSize - 1) / tileSize
	totalTasks = batches * groups * tilesPerGroup
	workers = conv2DWorkerCount(ops, totalTasks)
	if workers <= 1 {
		return false
	}

	var (
		next  atomic.Int64
		group sync.WaitGroup
	)
	group.Add(workers - 1)
	for worker := 0; worker < workers-1; worker++ {
		go conv2DChannelBlocksWorker(input, weights, bias, destination, config, totalTasks, tileSize, tilesPerGroup, &next, &group)
	}
	conv2DChannelBlocksSteal(input, weights, bias, destination, config, totalTasks, tileSize, tilesPerGroup, &next)
	group.Wait()
	return true
}

func conv2DChannelBlocksInto(input, weights, bias, destination *Tensor, config Conv2DConfig) {
	var (
		batch, channel, row, col, lane int
		filters                        = int(weights.shape[0] / config.Groups)
		height                         = int(destination.shape[2])
		width                          = int(destination.shape[3])
		plane                          = height * width
		// Empty inputs and single-product reductions keep the cheaper scalar path.
		residual = conv2DHasInteriorTile && config.Strides[1] == 1 && config.Dilations == [2]int64{1, 1} &&
			input.shape[2] != 0 && input.shape[3] != 0 && weights.shape[1]*weights.shape[2]*weights.shape[3] > 1
	)

	for batch = 0; batch < int(destination.shape[0]); batch++ {
		for channel = 0; channel < int(destination.shape[1]); {
			if conv2DHasEightFilterTile && residual && channel%filters+8 <= filters &&
				conv2DEightFilterRows(input, weights, bias, destination, batch, channel, config) {
				channel += 8
				continue
			}

			var lanes = 1

			// Channel blocks must stay within a group so all four filters
			// read the same input channels.
			if channel%filters+4 <= filters {
				lanes = 4
			}

			for row = 0; row < height; row++ {
				for col = 0; col < width; col++ {
					var (
						start  = col*int(config.Strides[1]) - int(config.Pads[1])
						offset = (batch*int(destination.shape[1])+channel)*plane + row*width + col
					)

					if config.Dilations[1] == 1 && col+3 < width && start >= 0 &&
						start+3*int(config.Strides[1])+(int(weights.shape[3])-1) < int(input.shape[3]) {
						if lanes == 4 && config.Strides[1] == 1 && config.Dilations[0] == 1 &&
							conv2DFourByFour(input, weights, bias, destination, batch, channel, row, start, offset, config) {
							col += 3
							continue
						}
						for lane = 0; lane < lanes; lane++ {
							var (
								first, second, third, fourth = conv2DFourValues(input, weights, batch, channel+lane, row, start, config)
								values                       = destination.floats[offset+lane*plane : offset+lane*plane+4]
							)

							if bias != nil {
								first += bias.floats[channel+lane]
								second += bias.floats[channel+lane]
								third += bias.floats[channel+lane]
								fourth += bias.floats[channel+lane]
							}

							values[0], values[1], values[2], values[3] = first, second, third, fourth
						}
						col += 3
						continue
					}

					if lanes == 4 {
						if residual {
							var columns = min(4, width-col)

							// Keep the released interior partition and its NaN priority.
							if start < 0 {
								columns = min(columns, -start)
							}
							if columns > 1 && conv2DResidualTile(input, weights, bias, destination, batch, channel, row, start, offset, columns, config) {
								col += columns - 1
								continue
							}
						}
						if residual && conv2DResidualChannels(input, weights, bias, destination, batch, channel, row, start, offset, config) {
							continue
						}

						var first, second, third, fourth = conv2DFourChannels(input, weights, batch, channel, row, col, config)

						if bias != nil {
							first += bias.floats[channel]
							second += bias.floats[channel+1]
							third += bias.floats[channel+2]
							fourth += bias.floats[channel+3]
						}

						destination.floats[offset] = first
						destination.floats[offset+plane] = second
						destination.floats[offset+2*plane] = third
						destination.floats[offset+3*plane] = fourth
						continue
					}

					var value = conv2DValue(input, weights, batch, channel, row, col, config)

					if bias != nil {
						value += bias.floats[channel]
					}
					destination.floats[offset] = value
				}
			}
			channel += lanes
		}
	}
}

func conv2DChannelBlocksWorker(input, weights, bias, destination *Tensor, config Conv2DConfig, totalTasks, tileSize, tilesPerGroup int, next *atomic.Int64, group *sync.WaitGroup) {
	conv2DChannelBlocksSteal(input, weights, bias, destination, config, totalTasks, tileSize, tilesPerGroup, next)
	group.Done()
}

func conv2DChannelBlocksSteal(input, weights, bias, destination *Tensor, config Conv2DConfig, totalTasks, tileSize, tilesPerGroup int, next *atomic.Int64) {
	for {
		var task = int(next.Add(1) - 1)
		if task >= totalTasks {
			return
		}
		conv2DChannelBlocksTaskRange(input, weights, bias, destination, config, task, task+1, tileSize, tilesPerGroup)
	}
}

func conv2DChannelBlocksTaskRange(input, weights, bias, destination *Tensor, config Conv2DConfig, taskStart, taskEnd, tileSize, tilesPerGroup int) {
	var (
		task, channel, row, col, lane int
		groups                        = int(config.Groups)
		filters                       = int(weights.shape[0] / config.Groups)
		tasksPerBatch                 = groups * tilesPerGroup
		height                        = int(destination.shape[2])
		width                         = int(destination.shape[3])
		plane                         = height * width
		// Empty inputs and single-product reductions keep the cheaper scalar path.
		residual = conv2DHasInteriorTile && config.Strides[1] == 1 && config.Dilations == [2]int64{1, 1} &&
			input.shape[2] != 0 && input.shape[3] != 0 && weights.shape[1]*weights.shape[2]*weights.shape[3] > 1
	)

	for task = taskStart; task < taskEnd; task++ {
		var (
			batch        = task / tasksPerBatch
			rem          = task % tasksPerBatch
			groupIndex   = rem / tilesPerGroup
			tileIndex    = rem % tilesPerGroup
			groupBase    = groupIndex * filters
			channelStart = groupBase + tileIndex*tileSize
			channelEnd   = min(groupBase+filters, channelStart+tileSize)
		)
		for channel = channelStart; channel < channelEnd; {
			if conv2DHasEightFilterTile && residual && channel+8 <= channelEnd &&
				conv2DEightFilterRows(input, weights, bias, destination, batch, channel, config) {
				channel += 8
				continue
			}

			var lanes = 1

			// Channel blocks must stay within a group so all four filters
			// read the same input channels.
			if channel+4 <= channelEnd {
				lanes = 4
			}

			for row = 0; row < height; row++ {
				for col = 0; col < width; col++ {
					var (
						start  = col*int(config.Strides[1]) - int(config.Pads[1])
						offset = (batch*int(destination.shape[1])+channel)*plane + row*width + col
					)

					if config.Dilations[1] == 1 && col+3 < width && start >= 0 &&
						start+3*int(config.Strides[1])+(int(weights.shape[3])-1) < int(input.shape[3]) {
						if lanes == 4 && config.Strides[1] == 1 && config.Dilations[0] == 1 &&
							conv2DFourByFour(input, weights, bias, destination, batch, channel, row, start, offset, config) {
							col += 3
							continue
						}
						for lane = 0; lane < lanes; lane++ {
							var (
								first, second, third, fourth = conv2DFourValues(input, weights, batch, channel+lane, row, start, config)
								values                       = destination.floats[offset+lane*plane : offset+lane*plane+4]
							)

							if bias != nil {
								first += bias.floats[channel+lane]
								second += bias.floats[channel+lane]
								third += bias.floats[channel+lane]
								fourth += bias.floats[channel+lane]
							}

							values[0], values[1], values[2], values[3] = first, second, third, fourth
						}
						col += 3
						continue
					}

					if lanes == 4 {
						if residual {
							var columns = min(4, width-col)

							// Keep the released interior partition and its NaN priority.
							if start < 0 {
								columns = min(columns, -start)
							}
							if columns > 1 && conv2DResidualTile(input, weights, bias, destination, batch, channel, row, start, offset, columns, config) {
								col += columns - 1
								continue
							}
						}
						if residual && conv2DResidualChannels(input, weights, bias, destination, batch, channel, row, start, offset, config) {
							continue
						}

						var first, second, third, fourth = conv2DFourChannels(input, weights, batch, channel, row, col, config)

						if bias != nil {
							first += bias.floats[channel]
							second += bias.floats[channel+1]
							third += bias.floats[channel+2]
							fourth += bias.floats[channel+3]
						}

						destination.floats[offset] = first
						destination.floats[offset+plane] = second
						destination.floats[offset+2*plane] = third
						destination.floats[offset+3*plane] = fourth
						continue
					}

					var value = conv2DValue(input, weights, batch, channel, row, col, config)

					if bias != nil {
						value += bias.floats[channel]
					}
					destination.floats[offset] = value
				}
			}
			channel += lanes
		}
	}
}
