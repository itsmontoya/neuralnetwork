//go:build arm64 && !purego && !race

package float32product

func standardTile16(left, right, output []float32, leftStride, rightStride, outputStride, kc, rows int, accumulate bool) {
	var acc int
	if accumulate {
		acc = 1
	}
	standardTile16ARM64(&left[0], &right[0], &output[0], leftStride, rightStride, outputStride, kc, rows, acc)
}

func standardTile8(left, right, output []float32, leftStride, rightStride, outputStride, kc, rows int, accumulate bool) {
	var acc int
	if accumulate {
		acc = 1
	}
	standardTile8ARM64(&left[0], &right[0], &output[0], leftStride, rightStride, outputStride, kc, rows, acc)
}

func standardTile4(left, right, output []float32, leftStride, rightStride, outputStride, kc, rows int, accumulate bool) {
	var acc int
	if accumulate {
		acc = 1
	}
	standardTile4ARM64(&left[0], &right[0], &output[0], leftStride, rightStride, outputStride, kc, rows, acc)
}

// standardTile16ARM64 multiplies 1..4 rows by 16 contiguous right columns over
// kc contraction steps in ascending K order.
//
//go:noescape
func standardTile16ARM64(left, right, output *float32, leftStride, rightStride, outputStride, kc, rows, accumulate int)

// standardTile8ARM64 multiplies 1..4 rows by 8 contiguous right columns over
// kc contraction steps in ascending K order.
//
//go:noescape
func standardTile8ARM64(left, right, output *float32, leftStride, rightStride, outputStride, kc, rows, accumulate int)

// standardTile4ARM64 multiplies 1..4 rows by 4 contiguous right columns over
// kc contraction steps in ascending K order.
//
//go:noescape
func standardTile4ARM64(left, right, output *float32, leftStride, rightStride, outputStride, kc, rows, accumulate int)
