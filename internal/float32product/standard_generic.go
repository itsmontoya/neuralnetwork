//go:build !arm64 || purego || race

package float32product

func standardTile16(left, right, output []float32, leftStride, rightStride, outputStride, kc, rows int, accumulate bool) {
	standardTileGo(left, right, output, leftStride, rightStride, outputStride, kc, rows, standardColTile16, accumulate)
}

func standardTile8(left, right, output []float32, leftStride, rightStride, outputStride, kc, rows int, accumulate bool) {
	standardTileGo(left, right, output, leftStride, rightStride, outputStride, kc, rows, standardColTile8, accumulate)
}

func standardTile4(left, right, output []float32, leftStride, rightStride, outputStride, kc, rows int, accumulate bool) {
	standardTileGo(left, right, output, leftStride, rightStride, outputStride, kc, rows, standardColTile4, accumulate)
}

func standardTileGo(left, right, output []float32, leftStride, rightStride, outputStride, kc, rows, width int, accumulate bool) {
	for row := 0; row < rows; row++ {
		var (
			leftRow = left[row*leftStride:][:kc]
			outRow  = output[row*outputStride:][:width]
		)
		if !accumulate {
			clear(outRow)
		}
		for k, leftValue := range leftRow {
			rightRow := right[k*rightStride:][:width]
			for c, rightValue := range rightRow {
				outRow[c] += leftValue * rightValue
			}
		}
	}
}
