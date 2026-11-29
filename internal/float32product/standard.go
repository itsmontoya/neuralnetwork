package float32product

import (
	"runtime"
	"sync"
)

const (
	standardBlockK            = 64
	standardRowTile           = 4
	standardColTile16         = 16
	standardColTile8          = 8
	standardColTile4          = 4
	standardParallelColAlign  = 32 // 128 bytes: one Apple Silicon cache line
	standardParallelMinOps    = 1 << 19
	standardParallelOpsPerCPU = 1 << 19
	standardParallelMaxCPU    = 8
	standardPackMinRows       = 8
	standardPackMinCols       = 256
)

func dispatchStandard(left, right, output []float32, rows, inner, cols int) {
	if len(output) == 0 || rows == 0 || cols == 0 {
		return
	}
	if inner == 0 {
		clear(output)
		return
	}

	var (
		colWorkers int
		rowWorkers int
	)
	colWorkers = standardColumnWorkerCount(rows, inner, cols)
	if colWorkers > 1 {
		standardColumnsParallel(left, right, output, rows, inner, cols, colWorkers)
		return
	}

	rowWorkers = standardRowWorkerCount(rows, inner, cols)
	if rowWorkers > 1 {
		standardRowsParallel(left, right, output, rows, inner, cols, rowWorkers)
		return
	}

	standardBlockRange(left, right, output, rows, inner, cols, 0, cols)
}

func dispatchStandardSerial(left, right, output []float32, rows, inner, cols int) {
	if len(output) == 0 || rows == 0 || cols == 0 {
		return
	}
	if inner == 0 {
		clear(output)
		return
	}
	standardBlockRange(left, right, output, rows, inner, cols, 0, cols)
}

func standardColumnWorkerCount(rows, inner, cols int) (workers int) {
	var (
		chunks = cols / standardParallelColAlign
		ops    int64
	)
	if chunks < 2 {
		return 1
	}
	ops = int64(rows) * int64(inner) * int64(cols)
	if ops < standardParallelMinOps {
		return 1
	}
	workers = min(standardParallelMaxCPU, chunks, int(ops/standardParallelOpsPerCPU))
	if workers < 2 {
		return 1
	}
	return min(workers, runtime.GOMAXPROCS(0))
}

func standardRowWorkerCount(rows, inner, cols int) (workers int) {
	var (
		chunks = rows / standardRowTile
		ops    int64
	)
	if chunks < 2 {
		return 1
	}
	ops = int64(rows) * int64(inner) * int64(cols)
	if ops < standardParallelMinOps {
		return 1
	}
	workers = min(standardParallelMaxCPU, chunks, int(ops/standardParallelOpsPerCPU))
	if workers < 2 {
		return 1
	}
	return min(workers, runtime.GOMAXPROCS(0))
}

func standardColumnsParallel(left, right, output []float32, rows, inner, cols, workers int) {
	var (
		chunks          = cols / standardParallelColAlign
		chunksPerWorker = chunks / workers
		extraChunks     = chunks % workers
		start           int
		group           sync.WaitGroup
	)
	group.Add(workers - 1)
	for worker := 0; worker < workers-1; worker++ {
		var end = start + chunksPerWorker*standardParallelColAlign
		if worker < extraChunks {
			end += standardParallelColAlign
		}
		go standardColumnsWorker(left, right, output, rows, inner, cols, start, end, &group)
		start = end
	}

	// The caller computes the final column range including any tail.
	standardBlockRange(left, right, output, rows, inner, cols, start, cols)
	group.Wait()
}

func standardColumnsWorker(left, right, output []float32, rows, inner, cols, colStart, colEnd int, group *sync.WaitGroup) {
	standardBlockRange(left, right, output, rows, inner, cols, colStart, colEnd)
	group.Done()
}

func standardRowsParallel(left, right, output []float32, rows, inner, cols, workers int) {
	var (
		chunks          = rows / standardRowTile
		chunksPerWorker = chunks / workers
		extraChunks     = chunks % workers
		start           int
		group           sync.WaitGroup
	)
	group.Add(workers - 1)
	for worker := 0; worker < workers-1; worker++ {
		var end = start + chunksPerWorker*standardRowTile
		if worker < extraChunks {
			end += standardRowTile
		}
		go standardRowsWorker(left[start*inner:], right, output[start*cols:], end-start, inner, cols, &group)
		start = end
	}

	// The caller computes the final row range including any tail.
	standardBlockRange(left[start*inner:], right, output[start*cols:], rows-start, inner, cols, 0, cols)
	group.Wait()
}

func standardRowsWorker(left, right, output []float32, rows, inner, cols int, group *sync.WaitGroup) {
	standardBlockRange(left, right, output, rows, inner, cols, 0, cols)
	group.Done()
}

// standardBlockRange computes output[0:rows, colStart:colEnd] in ascending K order.
// For large multi-row matrices with wide right strides, each kc x 16 right panel
// is copied into a stack-resident contiguous buffer to avoid L1D set conflicts.
func standardBlockRange(left, right, output []float32, rows, inner, cols, colStart, colEnd int) {
	var (
		usePanel = rows >= standardPackMinRows && cols >= standardPackMinCols
		panel    [standardBlockK * standardColTile16]float32
	)

	for k0 := 0; k0 < inner; k0 += standardBlockK {
		var (
			kc         = min(standardBlockK, inner-k0)
			accumulate = k0 > 0
			col        = colStart
		)

		for ; col+standardColTile16 <= colEnd; col += standardColTile16 {
			var (
				rightTile   = right[k0*cols+col:]
				rightStride = cols
			)
			if usePanel {
				packStandardPanel16(rightTile, panel[:], cols, kc)
				rightTile = panel[:]
				rightStride = standardColTile16
			}

			var row int
			for ; row+standardRowTile <= rows; row += standardRowTile {
				standardTile16(left[row*inner+k0:], rightTile, output[row*cols+col:], inner, rightStride, cols, kc, standardRowTile, accumulate)
			}
			if row < rows {
				standardTile16(left[row*inner+k0:], rightTile, output[row*cols+col:], inner, rightStride, cols, kc, rows-row, accumulate)
			}
		}

		if col+standardColTile8 <= colEnd {
			var (
				rightTile = right[k0*cols+col:]
				row       int
			)
			for ; row+standardRowTile <= rows; row += standardRowTile {
				standardTile8(left[row*inner+k0:], rightTile, output[row*cols+col:], inner, cols, cols, kc, standardRowTile, accumulate)
			}
			if row < rows {
				standardTile8(left[row*inner+k0:], rightTile, output[row*cols+col:], inner, cols, cols, kc, rows-row, accumulate)
			}
			col += standardColTile8
		}

		if col+standardColTile4 <= colEnd {
			var (
				rightTile = right[k0*cols+col:]
				row       int
			)
			for ; row+standardRowTile <= rows; row += standardRowTile {
				standardTile4(left[row*inner+k0:], rightTile, output[row*cols+col:], inner, cols, cols, kc, standardRowTile, accumulate)
			}
			if row < rows {
				standardTile4(left[row*inner+k0:], rightTile, output[row*cols+col:], inner, cols, cols, kc, rows-row, accumulate)
			}
			col += standardColTile4
		}

		if col < colEnd {
			standardScalarTail(left, right, output, rows, inner, cols, k0, kc, col, colEnd, accumulate)
		}
	}
}

func packStandardPanel16(right, panel []float32, rightStride, kc int) {
	for k := 0; k < kc; k++ {
		copy(panel[k*standardColTile16:][:standardColTile16], right[k*rightStride:][:standardColTile16])
	}
}

func standardScalarTail(left, right, output []float32, rows, inner, cols, k0, kc, colStart, colEnd int, accumulate bool) {
	var (
		width = colEnd - colStart
		row   int
	)
	for row = 0; row < rows; row++ {
		var (
			leftRow = left[row*inner+k0:][:kc]
			outRow  = output[row*cols+colStart:][:width]
		)
		if !accumulate {
			clear(outRow)
		}
		for k, leftValue := range leftRow {
			rightRow := right[(k0+k)*cols+colStart:][:width]
			for c, rightValue := range rightRow {
				outRow[c] += leftValue * rightValue
			}
		}
	}
}
