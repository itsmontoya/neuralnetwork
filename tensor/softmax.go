package tensor

import (
	"math"

	"github.com/itsmontoya/neuralnetwork/internal/f32"
)

const (
	softmaxStridedChunk = 64
	softmaxExpMinFloat  = -104.0
	softmaxInvLn2       = 1.4426950408889634
	softmaxLn2          = 0.6931471805599453
)

// SoftmaxInto writes stable float32 normalized exponentials along axis.
// Negative axes are normalized; scalars have no axis. Empty values succeed
// after validation. A slice containing NaN, positive infinity, or only negative
// infinities produces NaNs. All errors preserve the disjoint destination.
func SoftmaxInto(input, destination *Tensor, axis int64) (err error) {
	var (
		normalized                 int
		outerSize, innerSize, span int64
	)

	if err = validateTensorType("input", input, Float32); err != nil {
		return err
	}
	if normalized, err = NormalizeAxis(axis, len(input.shape)); err != nil {
		return err
	}
	if err = validateDestination(destination, Float32, input.shape, input); err != nil {
		return err
	}
	if len(input.floats) == 0 {
		return nil
	}
	if outerSize, err = checkedProduct(input.shape[:normalized]); err != nil {
		return err
	}
	if innerSize, err = checkedProduct(input.shape[normalized+1:]); err != nil {
		return err
	}
	if span, err = checkedMultiply(input.shape[normalized], innerSize); err != nil {
		return err
	}
	if innerSize == 1 {
		softmaxContiguousFloat32Into(input.floats, destination.floats, int(outerSize), int(input.shape[normalized]))
		return nil
	}
	softmaxStridedFloat32Into(input.floats, destination.floats, int(outerSize), int(input.shape[normalized]), int(innerSize), int(span))
	return nil
}

func softmaxContiguousFloat32Into(input, destination []float32, outerSize, axisSize int) {
	var (
		outer, axis, base int
		srcRow, dstRow    []float32
		maximum           float32
		sum, invSum       float32
	)

	for outer = 0; outer < outerSize; outer++ {
		// Checked geometry bounds every row slice by input length.
		base = outer * axisSize
		srcRow = input[base : base+axisSize]
		dstRow = destination[base : base+axisSize]
		maximum = srcRow[0]
		for axis = 1; axis < axisSize; axis++ {
			if srcRow[axis] > maximum {
				maximum = srcRow[axis]
			}
		}
		sum = softmaxExpRowFloat32(srcRow, dstRow, maximum)
		invSum = 1 / sum
		for axis = 0; axis < axisSize; axis++ {
			dstRow[axis] *= invSum
		}
	}
}

func softmaxStridedFloat32Into(input, destination []float32, outerSize, axisSize, innerSize, span int) {
	var (
		maxBuf, sumBuf      [softmaxStridedChunk]float32
		outer, base         int
		innerStart, chunk   int
		axis, index, offset int
		srcRow, dstRow      []float32
		maxSlice, sumSlice  []float32
		invSum              float32
	)

	for outer = 0; outer < outerSize; outer++ {
		base = outer * span
		for innerStart = 0; innerStart < innerSize; innerStart += softmaxStridedChunk {
			chunk = innerSize - innerStart
			if chunk > softmaxStridedChunk {
				chunk = softmaxStridedChunk
			}
			maxSlice = maxBuf[:chunk]
			sumSlice = sumBuf[:chunk]
			copy(maxSlice, input[base+innerStart:base+innerStart+chunk])
			for axis = 1; axis < axisSize; axis++ {
				offset = base + axis*innerSize + innerStart
				srcRow = input[offset : offset+chunk]
				for index = 0; index < chunk; index++ {
					if srcRow[index] > maxSlice[index] {
						maxSlice[index] = srcRow[index]
					}
				}
			}
			clear(sumSlice)
			for axis = 0; axis < axisSize; axis++ {
				offset = base + axis*innerSize + innerStart
				srcRow = input[offset : offset+chunk]
				dstRow = destination[offset : offset+chunk]
				softmaxExpChunkFloat32(srcRow, dstRow, maxSlice, sumSlice)
			}
			for index = 0; index < chunk; index++ {
				invSum = 1 / sumSlice[index]
				sumSlice[index] = invSum
			}
			for axis = 0; axis < axisSize; axis++ {
				offset = base + axis*innerSize + innerStart
				dstRow = destination[offset : offset+chunk]
				for index = 0; index < chunk; index++ {
					dstRow[index] *= sumSlice[index]
				}
			}
		}
	}
}

// softmaxExpRowFloat32 writes exp(srcRow[i] - maximum) into dstRow[i] and
// returns the float32 sum using float64 range reduction and a degree-7 Estrin
// polynomial (< 1 ULP of float32).
func softmaxExpRowFloat32(srcRow, dstRow []float32, maximum float32) (sum float32) {
	var (
		index                     int
		diff, value               float32
		x, r, r2, r4, poly, scale float64
		k                         int64
	)

	_ = dstRow[len(srcRow)-1]
	for index = range srcRow {
		diff = srcRow[index] - maximum
		if diff <= softmaxExpMinFloat {
			dstRow[index] = 0
			continue
		}
		if !(diff <= 0) {
			value = f32.Exp(diff)
			dstRow[index] = value
			sum += value
			continue
		}
		x = float64(diff)
		k = int64(x*softmaxInvLn2 - 0.5)
		r = x - float64(k)*softmaxLn2
		r2 = r * r
		r4 = r2 * r2
		poly = (1.0 + r) + r2*(0.5+r*(1.0/6.0)) + r4*((1.0/24.0+r*(1.0/120.0))+r2*(1.0/720.0+r*(1.0/5040.0)))
		scale = math.Float64frombits(uint64(k+1023) << 52)
		value = float32(poly * scale)
		dstRow[index] = value
		sum += value
	}
	return sum
}

func softmaxExpChunkFloat32(srcRow, dstRow, maxSlice, sumSlice []float32) {
	var (
		index                     int
		diff, value               float32
		x, r, r2, r4, poly, scale float64
		k                         int64
	)

	_ = dstRow[len(srcRow)-1]
	_ = maxSlice[len(srcRow)-1]
	_ = sumSlice[len(srcRow)-1]
	for index = range srcRow {
		diff = srcRow[index] - maxSlice[index]
		if diff <= softmaxExpMinFloat {
			dstRow[index] = 0
			continue
		}
		if !(diff <= 0) {
			value = f32.Exp(diff)
			dstRow[index] = value
			sumSlice[index] += value
			continue
		}
		x = float64(diff)
		k = int64(x*softmaxInvLn2 - 0.5)
		r = x - float64(k)*softmaxLn2
		r2 = r * r
		r4 = r2 * r2
		poly = (1.0 + r) + r2*(0.5+r*(1.0/6.0)) + r4*((1.0/24.0+r*(1.0/120.0))+r2*(1.0/720.0+r*(1.0/5040.0)))
		scale = math.Float64frombits(uint64(k+1023) << 52)
		value = float32(poly * scale)
		dstRow[index] = value
		sumSlice[index] += value
	}
}
