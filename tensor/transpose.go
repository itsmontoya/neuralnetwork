package tensor

import "fmt"

const (
	transposeStackRank = 8
	transposeTileSize  = 16
)

// TransposeShape returns an owned shape for an explicit full permutation.
// Negative axes normalize against input rank. Duplicates and missing axes fail;
// only a scalar accepts an empty permutation. Both types' sizes are checked.
func TransposeShape(input, permutation []int64) (shape []int64, err error) {
	var (
		normalized []int
		index      int
		axis       int
	)

	if _, _, err = ValidateShape(input, Int64); err != nil {
		return nil, err
	}
	if len(permutation) != len(input) {
		err = fmt.Errorf("tensor: permutation length differs from rank: permutation=%d rank=%d", len(permutation), len(input))
		return nil, err
	}
	if normalized, err = normalizeAxes(permutation, len(input)); err != nil {
		return nil, err
	}
	shape = make([]int64, len(input))
	for index, axis = range normalized {
		shape[index] = input[axis]
	}
	if _, _, err = ValidateShape(shape, Int64); err != nil {
		return nil, err
	}
	return shape, nil
}

// TransposeInto materializes an explicit permutation into a disjoint destination.
// Float32 bits and int64 values are copied without conversion. All validation
// and stride planning precede writes, and errors preserve destination.
func TransposeInto(input, destination *Tensor, permutation []int64) (err error) {
	var (
		shapeBuf   [transposeStackRank]int64
		normBuf    [transposeStackRank]int
		seenBuf    [transposeStackRank]bool
		shape      []int64
		normalized []int
		elements   int
	)

	if err = validateTransformInput(input); err != nil {
		return err
	}
	if shape, normalized, err = planTransposeInto(input.shape, permutation, shapeBuf[:], normBuf[:], seenBuf[:]); err != nil {
		return err
	}
	if err = validateDestination(destination, input.dataType, shape, input); err != nil {
		return err
	}
	elements = int(input.Len())
	if elements == 0 {
		return nil
	}
	if elements == 1 {
		if input.dataType == Float32 {
			destination.floats[0] = input.floats[0]
		} else {
			destination.integers[0] = input.integers[0]
		}
		return nil
	}
	if input.dataType == Float32 {
		transposeSlice(input.floats, destination.floats, input.shape, normalized)
	} else {
		transposeSlice(input.integers, destination.integers, input.shape, normalized)
	}
	return nil
}

func planTransposeInto(
	inputShape, permutation []int64,
	shapeBuf []int64,
	normBuf []int,
	seenBuf []bool,
) (shape []int64, normalized []int, err error) {
	var (
		rank  int
		seen  []bool
		index int
		axis  int64
		norm  int
	)

	if _, _, err = ValidateShape(inputShape, Int64); err != nil {
		return nil, nil, err
	}
	rank = len(inputShape)
	if len(permutation) != rank {
		err = fmt.Errorf("tensor: permutation length differs from rank: permutation=%d rank=%d", len(permutation), rank)
		return nil, nil, err
	}
	if rank <= len(shapeBuf) {
		shape = shapeBuf[:rank]
		normalized = normBuf[:rank]
		seen = seenBuf[:rank]
	} else {
		shape = make([]int64, rank)
		normalized = make([]int, rank)
		seen = make([]bool, rank)
	}
	for index, axis = range permutation {
		if norm, err = NormalizeAxis(axis, rank); err != nil {
			return nil, nil, err
		}
		if seen[norm] {
			err = fmt.Errorf("tensor: duplicate normalized axis: %d", norm)
			return nil, nil, err
		}
		seen[norm] = true
		normalized[index] = norm
		shape[index] = inputShape[norm]
	}
	if _, _, err = ValidateShape(shape, Int64); err != nil {
		return nil, nil, err
	}
	return shape, normalized, nil
}

func transposeSlice[T float32 | int64](src, dst []T, inputShape []int64, normalized []int) {
	var (
		reducedShapeBuf [transposeStackRank]int
		reducedPermBuf  [transposeStackRank]int
		reducedShape    []int
		reducedPerm     []int
		reducedRank     int
		suffixLen       int
	)

	reducedShape, reducedPerm = reduceTransposePlan(inputShape, normalized, reducedShapeBuf[:], reducedPermBuf[:])
	reducedRank = len(reducedShape)
	if reducedRank <= 1 {
		copy(dst, src)
		return
	}
	if reducedRank == 2 {
		transposeBatched2D(src, dst, 1, reducedShape[0], reducedShape[1])
		return
	}
	if reducedRank == 3 && reducedPerm[0] == 0 && reducedPerm[1] == 2 && reducedPerm[2] == 1 {
		transposeBatched2D(src, dst, reducedShape[0], reducedShape[1], reducedShape[2])
		return
	}
	if reducedPerm[reducedRank-1] == reducedRank-1 {
		suffixLen = reducedShape[reducedRank-1]
		if reducedRank == 3 && reducedPerm[0] == 1 && reducedPerm[1] == 0 {
			transposeBatched2DChunked(src, dst, 1, reducedShape[0], reducedShape[1], suffixLen)
			return
		}
		if reducedRank == 4 && reducedPerm[0] == 0 && reducedPerm[1] == 2 && reducedPerm[2] == 1 {
			transposeBatched2DChunked(src, dst, reducedShape[0], reducedShape[1], reducedShape[2], suffixLen)
			return
		}
		transposeOdometerChunked(src, dst, reducedShape[:reducedRank-1], reducedPerm[:reducedRank-1], suffixLen)
		return
	}
	transposeOdometer(src, dst, reducedShape, reducedPerm)
}

// reduceTransposePlan removes unit dimensions and coalesces adjacent axes that
// remain consecutive and ordered in the permutation.
func reduceTransposePlan(
	inputShape []int64,
	normalized []int,
	reducedShapeBuf []int,
	reducedPermBuf []int,
) (reducedShape, reducedPerm []int) {
	var (
		squeezedShapeBuf [transposeStackRank]int
		squeezedPermBuf  [transposeStackRank]int
		mapBuf           [transposeStackRank]int
		mergedBuf        [transposeStackRank]bool
		squeezedShape    []int
		squeezedPerm     []int
		axisMap          []int
		merged           []bool
		rank             = len(inputShape)
		squeezedRank     int
		index, axis, r   int
	)

	if rank <= transposeStackRank {
		squeezedShape = squeezedShapeBuf[:0]
		squeezedPerm = squeezedPermBuf[:0]
		axisMap = mapBuf[:rank]
		merged = mergedBuf[:rank]
		reducedShape = reducedShapeBuf[:0]
		reducedPerm = reducedPermBuf[:0]
	} else {
		squeezedShape = make([]int, 0, rank)
		squeezedPerm = make([]int, 0, rank)
		axisMap = make([]int, rank)
		merged = make([]bool, rank)
		reducedShape = make([]int, 0, rank)
		reducedPerm = make([]int, 0, rank)
	}

	for axis = 0; axis < rank; axis++ {
		if inputShape[axis] > 1 {
			axisMap[axis] = squeezedRank
			squeezedShape = append(squeezedShape, int(inputShape[axis]))
			squeezedRank++
		}
	}
	if squeezedRank <= 1 {
		return reducedShape[:0], reducedPerm[:0]
	}
	for _, axis = range normalized {
		if inputShape[axis] > 1 {
			squeezedPerm = append(squeezedPerm, axisMap[axis])
		}
	}
	for index = 0; index < squeezedRank-1; index++ {
		if squeezedPerm[index]+1 == squeezedPerm[index+1] {
			merged[squeezedPerm[index+1]] = true
		}
	}
	r = -1
	for axis = 0; axis < squeezedRank; axis++ {
		if !merged[axis] {
			r++
			reducedShape = append(reducedShape, squeezedShape[axis])
			axisMap[axis] = r
		} else {
			reducedShape[r] *= squeezedShape[axis]
		}
	}
	for _, axis = range squeezedPerm {
		if !merged[axis] {
			reducedPerm = append(reducedPerm, axisMap[axis])
		}
	}
	return reducedShape, reducedPerm
}

// transposeBatched2D transposes [outer, rows, cols] -> [outer, cols, rows]
// using a cache-friendly 16x16 tiled loop with zero div/mod.
func transposeBatched2D[T float32 | int64](src, dst []T, outer, rows, cols int) {
	var (
		plane                       = rows * cols
		o, base, r0, c0, rEnd, cEnd int
		r, c, dstCol                int
		srcRow                      []T
		srcOffset                   int
	)

	for o = 0; o < outer; o++ {
		base = o * plane
		for r0 = 0; r0 < rows; r0 += transposeTileSize {
			rEnd = r0 + transposeTileSize
			if rEnd > rows {
				rEnd = rows
			}
			for c0 = 0; c0 < cols; c0 += transposeTileSize {
				cEnd = c0 + transposeTileSize
				if cEnd > cols {
					cEnd = cols
				}
				for r = r0; r < rEnd; r++ {
					srcOffset = base + r*cols
					srcRow = src[srcOffset : srcOffset+cEnd]
					dstCol = base + c0*rows + r
					for c = c0; c < cEnd; c++ {
						dst[dstCol] = srcRow[c]
						dstCol += rows
					}
				}
			}
		}
	}
}

// transposeBatched2DChunked transposes [outer, rows, cols, chunk] ->
// [outer, cols, rows, chunk] by copying contiguous suffix chunks.
func transposeBatched2DChunked[T float32 | int64](src, dst []T, outer, rows, cols, chunk int) {
	var (
		srcRowStride = cols * chunk
		dstColStride = rows * chunk
		plane        = rows * srcRowStride
		o, r, c      int
		base         int
		srcOffset    int
		dstOffset    int
	)

	for o = 0; o < outer; o++ {
		base = o * plane
		for r = 0; r < rows; r++ {
			srcOffset = base + r*srcRowStride
			dstOffset = base + r*chunk
			for c = 0; c < cols; c++ {
				copy(dst[dstOffset:dstOffset+chunk], src[srcOffset:srcOffset+chunk])
				srcOffset += chunk
				dstOffset += dstColStride
			}
		}
	}
}

// transposeOdometerChunked handles arbitrary permutations with a trailing
// contiguous suffix using an incremental coordinate odometer (zero div/mod).
func transposeOdometerChunked[T float32 | int64](src, dst []T, prefixShape, prefixPerm []int, chunk int) {
	var (
		inStridesBuf  [transposeStackRank]int
		permStrideBuf [transposeStackRank]int
		outShapeBuf   [transposeStackRank]int
		coordBuf      [transposeStackRank]int
		inStrides     []int
		permStrides   []int
		outShape      []int
		coord         []int
		rank          = len(prefixShape)
		axis, stride  int
		srcOffset     int
		dstOffset     int
		innerDim      int
		innerStride   int
		i             int
	)

	if rank <= transposeStackRank {
		inStrides = inStridesBuf[:rank]
		permStrides = permStrideBuf[:rank]
		outShape = outShapeBuf[:rank]
		coord = coordBuf[:rank]
	} else {
		inStrides = make([]int, rank)
		permStrides = make([]int, rank)
		outShape = make([]int, rank)
		coord = make([]int, rank)
	}

	stride = chunk
	for axis = rank - 1; axis >= 0; axis-- {
		inStrides[axis] = stride
		stride *= prefixShape[axis]
	}
	for axis = 0; axis < rank; axis++ {
		outShape[axis] = prefixShape[prefixPerm[axis]]
		permStrides[axis] = inStrides[prefixPerm[axis]]
	}

	innerDim = outShape[rank-1]
	innerStride = permStrides[rank-1]
	for {
		for i = 0; i < innerDim; i++ {
			copy(dst[dstOffset:dstOffset+chunk], src[srcOffset+i*innerStride:srcOffset+i*innerStride+chunk])
			dstOffset += chunk
		}
		for axis = rank - 2; axis >= 0; axis-- {
			coord[axis]++
			srcOffset += permStrides[axis]
			if coord[axis] < outShape[axis] {
				break
			}
			srcOffset -= coord[axis] * permStrides[axis]
			coord[axis] = 0
		}
		if axis < 0 {
			return
		}
	}
}

// transposeOdometer handles arbitrary permutations without a trailing
// contiguous suffix using an incremental coordinate odometer (zero div/mod).
func transposeOdometer[T float32 | int64](src, dst []T, inputShape, perm []int) {
	var (
		inStridesBuf  [transposeStackRank]int
		permStrideBuf [transposeStackRank]int
		outShapeBuf   [transposeStackRank]int
		coordBuf      [transposeStackRank]int
		inStrides     []int
		permStrides   []int
		outShape      []int
		coord         []int
		rank          = len(inputShape)
		axis, stride  int
		srcOffset     int
		dstOffset     int
		innerDim      int
		innerStride   int
		i             int
		dstRow        []T
	)

	if rank <= transposeStackRank {
		inStrides = inStridesBuf[:rank]
		permStrides = permStrideBuf[:rank]
		outShape = outShapeBuf[:rank]
		coord = coordBuf[:rank]
	} else {
		inStrides = make([]int, rank)
		permStrides = make([]int, rank)
		outShape = make([]int, rank)
		coord = make([]int, rank)
	}

	stride = 1
	for axis = rank - 1; axis >= 0; axis-- {
		inStrides[axis] = stride
		stride *= inputShape[axis]
	}
	for axis = 0; axis < rank; axis++ {
		outShape[axis] = inputShape[perm[axis]]
		permStrides[axis] = inStrides[perm[axis]]
	}

	innerDim = outShape[rank-1]
	innerStride = permStrides[rank-1]
	for {
		dstRow = dst[dstOffset : dstOffset+innerDim]
		for i = 0; i < innerDim; i++ {
			dstRow[i] = src[srcOffset+i*innerStride]
		}
		dstOffset += innerDim
		for axis = rank - 2; axis >= 0; axis-- {
			coord[axis]++
			srcOffset += permStrides[axis]
			if coord[axis] < outShape[axis] {
				break
			}
			srcOffset -= coord[axis] * permStrides[axis]
			coord[axis] = 0
		}
		if axis < 0 {
			return
		}
	}
}
