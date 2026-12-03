//go:build darwin && cgo && metal && !purego

#include "metal_backend.h"
#include "attention_metal_source.h"
#include "batched_matmul_metal_source.h"
#include "batchnorm_metal_source.h"
#include "broadcast_metal_source.h"
#include "cast_metal_source.h"
#include "concat_metal_source.h"
#include "conv2d_metal_source.h"
#include "elementwise_metal_source.h"
#include "layernorm_metal_source.h"
#include "matmul_f32_metal_source.h"
#include "matmul_mixed_metal_source.h"
#include "matmul_quant_metal_source.h"
#include "pool2d_metal_source.h"
#include "softmax_metal_source.h"
#include "transpose_metal_source.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
	id<MTLBuffer> value;
	uint64_t bytes;
} NNMetalBufferRecord;

typedef struct {
	id<MTLCommandBuffer> commandBuffer;
	id<MTLComputeCommandEncoder> computeEncoder;
	NSMutableArray *retainedResources;
	int committed;
	int completionRecorded;
	int forcedFailure;
} NNMetalScopeRecord;

static const char *nnMetalShaderHeader =
	"#include <metal_stdlib>\n"
	"using namespace metal;\n";

typedef enum {
	NNMetalTensorAdd,
	NNMetalTensorMul,
	NNMetalTensorSiLU,
	NNMetalTensorSwiGLU,
	NNMetalTensorReLU,
	NNMetalTensorSigmoid,
	NNMetalTensorTanh,
	NNMetalTensorSub,
	NNMetalTensorDiv,
	NNMetalTensorGELU,
	NNMetalTensorGELUTanh,
	NNMetalTensorClip,
	NNMetalTensorLeakyReLU,
	NNMetalTensorAddF16,
	NNMetalTensorAddF16Vec4,
	NNMetalTensorReLUF16,
	NNMetalTensorReLUF16Vec4,
	NNMetalTensorClipF16,
	NNMetalTensorClipF16Vec4,
	NNMetalTensorLeakyReLUF16,
	NNMetalTensorLeakyReLUF16Vec4,
	NNMetalTensorElementwiseCount,
} NNMetalTensorElementwiseOperation;

static int nn_metal_tensor_elementwise_is_unary(uint32_t operation) {
	return operation == NNMetalTensorSiLU ||
		operation == NNMetalTensorReLU ||
		operation == NNMetalTensorSigmoid ||
		operation == NNMetalTensorTanh ||
		operation == NNMetalTensorGELU ||
		operation == NNMetalTensorGELUTanh;
}

static const char *nnMetalMatMulDimensionsSource =
	"struct NNMetalMatMulDimensions {\n"
	"    uint leftRows;\n"
	"    uint leftCols;\n"
	"    uint rightRows;\n"
	"    uint rightCols;\n"
	"    uint resultRows;\n"
	"    uint resultCols;\n"
	"    uint variant;\n"
	"};\n";

static const char *nnMetalShaderSource =
	"kernel void nn_fill(\n"
	"    device float *values [[buffer(0)]],\n"
	"    constant float &value [[buffer(1)]],\n"
	"    constant uint &count [[buffer(2)]],\n"
	"    uint index [[thread_position_in_grid]]\n"
	") {\n"
	"    if (index < count) {\n"
	"        values[index] = value;\n"
	"    }\n"
	"}\n"
	"kernel void nn_add_row_vector(\n"
	"    device float *values [[buffer(0)]],\n"
	"    const device float *rowVector [[buffer(1)]],\n"
	"    constant uint &count [[buffer(2)]],\n"
	"    constant uint &cols [[buffer(3)]],\n"
	"    uint index [[thread_position_in_grid]]\n"
	") {\n"
	"    if (index < count) {\n"
	"        values[index] += rowVector[index % cols];\n"
	"    }\n"
	"}\n"
	"kernel void nn_add_scaled(\n"
	"    const device float *left [[buffer(0)]],\n"
	"    const device float *right [[buffer(1)]],\n"
	"    device float *result [[buffer(2)]],\n"
	"    constant float &scale [[buffer(3)]],\n"
	"    constant uint &count [[buffer(4)]],\n"
	"    uint index [[thread_position_in_grid]]\n"
	") {\n"
	"    if (index < count) {\n"
	"        result[index] = left[index] + scale * right[index];\n"
	"    }\n"
	"}\n"
	"kernel void nn_relu(\n"
	"    const device float *input [[buffer(0)]],\n"
	"    device float *result [[buffer(1)]],\n"
	"    constant uint &count [[buffer(2)]],\n"
	"    uint index [[thread_position_in_grid]]\n"
	") {\n"
	"    if (index < count) {\n"
	"        float value = input[index];\n"
	"        result[index] = value > 0.0f ? value : 0.0f;\n"
	"    }\n"
	"}\n"
	"kernel void nn_relu_backward(\n"
	"    const device float *input [[buffer(0)]],\n"
	"    const device float *outputGradient [[buffer(1)]],\n"
	"    device float *result [[buffer(2)]],\n"
	"    constant uint &count [[buffer(3)]],\n"
	"    uint index [[thread_position_in_grid]]\n"
	") {\n"
	"    if (index < count) {\n"
	"        float derivative = input[index] > 0.0f ? 1.0f : 0.0f;\n"
	"        result[index] = derivative * outputGradient[index];\n"
	"    }\n"
	"}\n"
	"kernel void nn_softmax_rows(\n"
	"    const device float *input [[buffer(0)]],\n"
	"    device float *result [[buffer(1)]],\n"
	"    constant uint &rows [[buffer(2)]],\n"
	"    constant uint &cols [[buffer(3)]],\n"
	"    uint row [[thread_position_in_grid]]\n"
	") {\n"
	"    if (row >= rows) {\n"
	"        return;\n"
	"    }\n"
	"    uint offset = row * cols;\n"
	"    float maxValue = input[offset];\n"
	"    for (uint col = 1; col < cols; col++) {\n"
	"        float value = input[offset + col];\n"
	"        if (value > maxValue) {\n"
	"            maxValue = value;\n"
	"        }\n"
	"    }\n"
	"    float sum = 0.0f;\n"
	"    for (uint col = 0; col < cols; col++) {\n"
	"        float value = exp(input[offset + col] - maxValue);\n"
	"        result[offset + col] = value;\n"
	"        sum += value;\n"
	"    }\n"
	"    for (uint col = 0; col < cols; col++) {\n"
	"        result[offset + col] /= sum;\n"
	"    }\n"
	"}\n"
	"kernel void nn_softmax_rows_backward(\n"
	"    const device float *input [[buffer(0)]],\n"
	"    const device float *outputGradient [[buffer(1)]],\n"
	"    device float *result [[buffer(2)]],\n"
	"    constant uint &rows [[buffer(3)]],\n"
	"    constant uint &cols [[buffer(4)]],\n"
	"    uint row [[thread_position_in_grid]]\n"
	") {\n"
	"    if (row >= rows) {\n"
	"        return;\n"
	"    }\n"
	"    uint offset = row * cols;\n"
	"    float maxValue = input[offset];\n"
	"    for (uint col = 1; col < cols; col++) {\n"
	"        float value = input[offset + col];\n"
	"        if (value > maxValue) {\n"
	"            maxValue = value;\n"
	"        }\n"
	"    }\n"
	"    float sum = 0.0f;\n"
	"    for (uint col = 0; col < cols; col++) {\n"
	"        float probability = exp(input[offset + col] - maxValue);\n"
	"        result[offset + col] = probability;\n"
	"        sum += probability;\n"
	"    }\n"
	"    float dot = 0.0f;\n"
	"    for (uint col = 0; col < cols; col++) {\n"
	"        float probability = result[offset + col] / sum;\n"
	"        result[offset + col] = probability;\n"
	"        dot += outputGradient[offset + col] * probability;\n"
	"    }\n"
	"    for (uint col = 0; col < cols; col++) {\n"
	"        result[offset + col] *= outputGradient[offset + col] - dot;\n"
	"    }\n"
	"}\n"
	"kernel void nn_column_sums(\n"
	"    const device float *input [[buffer(0)]],\n"
	"    device float *result [[buffer(1)]],\n"
	"    constant uint &rows [[buffer(2)]],\n"
	"    constant uint &cols [[buffer(3)]],\n"
	"    constant uint &accumulate [[buffer(4)]],\n"
	"    uint col [[thread_position_in_grid]]\n"
	") {\n"
	"    if (col >= cols) {\n"
	"        return;\n"
	"    }\n"
	"    float sum = 0.0f;\n"
	"    for (uint row = 0; row < rows; row++) {\n"
	"        sum += input[row * cols + col];\n"
	"    }\n"
	"    result[col] = accumulate != 0 ? result[col] + sum : sum;\n"
	"}\n"
	"kernel void nn_categorical_cross_entropy(\n"
	"    const device float *predictions [[buffer(0)]],\n"
	"    const device float *targets [[buffer(1)]],\n"
	"    device float *result [[buffer(2)]],\n"
	"    constant uint &rows [[buffer(3)]],\n"
	"    constant uint &cols [[buffer(4)]],\n"
	"    constant float &epsilon [[buffer(5)]],\n"
	"    uint index [[thread_position_in_grid]]\n"
	") {\n"
	"    if (index != 0) {\n"
	"        return;\n"
	"    }\n"
	"    result[0] = 0.0f;\n"
	"    result[1] = as_type<float>(0u);\n"
	"    result[2] = as_type<float>(0u);\n"
	"    result[3] = as_type<float>(0u);\n"
	"    result[4] = 0.0f;\n"
	"    float loss = 0.0f;\n"
	"    for (uint row = 0; row < rows; row++) {\n"
	"        uint offset = row * cols;\n"
	"        uint ones = 0;\n"
	"        for (uint col = 0; col < cols; col++) {\n"
	"            float target = targets[offset + col];\n"
	"            if (target == 1.0f) {\n"
	"                ones++;\n"
	"                float prediction = predictions[offset + col];\n"
	"                if (prediction < epsilon) {\n"
	"                    prediction = epsilon;\n"
	"                } else if (prediction > 1.0f - epsilon) {\n"
	"                    prediction = 1.0f - epsilon;\n"
	"                }\n"
	"                loss -= log(prediction);\n"
	"            } else if (target != 0.0f) {\n"
	"                result[1] = as_type<float>(1u);\n"
	"                result[2] = as_type<float>(row);\n"
	"                result[3] = as_type<float>(col);\n"
	"                result[4] = target;\n"
	"                return;\n"
	"            }\n"
	"        }\n"
	"        if (ones != 1) {\n"
	"            result[1] = as_type<float>(2u);\n"
	"            result[2] = as_type<float>(row);\n"
	"            result[3] = as_type<float>(ones);\n"
	"            return;\n"
	"        }\n"
	"    }\n"
	"    result[0] = loss / float(rows);\n"
	"}\n"
	"kernel void nn_categorical_cross_entropy_gradient(\n"
	"    const device float *predictions [[buffer(0)]],\n"
	"    const device float *targets [[buffer(1)]],\n"
	"    device float *result [[buffer(2)]],\n"
	"    constant uint &count [[buffer(3)]],\n"
	"    constant uint &rows [[buffer(4)]],\n"
	"    constant float &epsilon [[buffer(5)]],\n"
	"    uint index [[thread_position_in_grid]]\n"
	") {\n"
	"    if (index >= count) {\n"
	"        return;\n"
	"    }\n"
	"    float target = targets[index];\n"
	"    if (target == 0.0f) {\n"
	"        result[index] = 0.0f;\n"
	"        return;\n"
	"    }\n"
	"    float prediction = predictions[index];\n"
	"    if (prediction < epsilon) {\n"
	"        prediction = epsilon;\n"
	"    } else if (prediction > 1.0f - epsilon) {\n"
	"        prediction = 1.0f - epsilon;\n"
	"    }\n"
	"    result[index] = -target / prediction / float(rows);\n"
	"}\n";

static const char *nnMetalMatMulSource =
	"kernel void nn_matmul(\n"
	"    const device float *left [[buffer(0)]],\n"
	"    const device float *right [[buffer(1)]],\n"
	"    device float *result [[buffer(2)]],\n"
	"    constant NNMetalMatMulDimensions &params [[buffer(3)]],\n"
	"    uint2 gid [[thread_position_in_grid]]\n"
	") {\n"
	"    uint col = gid.x;\n"
	"    uint row = gid.y;\n"
	"    if (row >= params.resultRows || col >= params.resultCols) {\n"
	"        return;\n"
	"    }\n"
	"    float sum = 0.0;\n"
	"    if (params.variant == 0) {\n"
	"        for (uint inner = 0; inner < params.leftCols; inner++) {\n"
	"            sum += left[row * params.leftCols + inner] * right[inner * params.rightCols + col];\n"
	"        }\n"
	"    } else if (params.variant == 1) {\n"
	"        for (uint inner = 0; inner < params.leftRows; inner++) {\n"
	"            sum += left[inner * params.leftCols + row] * right[inner * params.rightCols + col];\n"
	"        }\n"
	"    } else {\n"
	"        for (uint inner = 0; inner < params.leftCols; inner++) {\n"
	"            sum += left[row * params.leftCols + inner] * right[col * params.rightCols + inner];\n"
	"        }\n"
	"    }\n"
	"    result[row * params.resultCols + col] = sum;\n"
	"}\n";

enum {
	NNMetalRuntimeUninitialized = 0,
	NNMetalRuntimeReady = 1,
	NNMetalRuntimeUnavailable = 2,
	NNMetalRuntimeFailed = 3,
};

static pthread_mutex_t nnMetalRuntimeMutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t nnMetalResourceMutex = PTHREAD_MUTEX_INITIALIZER;
static int nnMetalRuntimeState = NNMetalRuntimeUninitialized;
static char nnMetalRuntimeError[1024];
static _Thread_local char nnMetalLastError[1024];
static id<MTLDevice> nnMetalDevice = nil;
static id<MTLCommandQueue> nnMetalCommandQueue = nil;
static id<MTLLibrary> nnMetalLibrary = nil;
static id<MTLComputePipelineState> nnMetalFillPipeline = nil;
static id<MTLComputePipelineState> nnMetalAddRowVectorPipeline = nil;
static id<MTLComputePipelineState> nnMetalAddScaledPipeline = nil;
static id<MTLComputePipelineState> nnMetalReLUPipeline = nil;
static id<MTLComputePipelineState> nnMetalReLUBackwardPipeline = nil;
static id<MTLComputePipelineState> nnMetalSoftmaxRowsPipeline = nil;
static id<MTLComputePipelineState> nnMetalSoftmaxRowsBackwardPipeline = nil;
static id<MTLComputePipelineState> nnMetalColumnSumsPipeline = nil;
static id<MTLComputePipelineState> nnMetalCategoricalCrossEntropyPipeline = nil;
static id<MTLComputePipelineState> nnMetalCategoricalCrossEntropyGradientPipeline = nil;
static id<MTLComputePipelineState> nnMetalMatMulPipeline = nil;
typedef enum {
	NNMetalMatMulF32Fallback,
	NNMetalMatMulF32RowRT,
	NNMetalMatMulF32TiledNN,
	NNMetalMatMulF32TiledNT,
	NNMetalMatMulF32Count,
} NNMetalMatMulF32Pipeline;
static pthread_once_t nnMetalTensorMatMulOnce = PTHREAD_ONCE_INIT;
static id<MTLComputePipelineState> nnMetalTensorMatMulPipelines[NNMetalMatMulF32Count];
static char nnMetalTensorMatMulError[1024];
typedef enum {
	NNMetalMatMulMixedF16,
	NNMetalMatMulMixedF16RowRT,
	NNMetalMatMulMixedF16TiledNN,
	NNMetalMatMulMixedF16TiledNT,
	NNMetalMatMulMixedBF16,
	NNMetalMatMulMixedBF16RowRT,
	NNMetalMatMulMixedBF16TiledNN,
	NNMetalMatMulMixedBF16TiledNT,
	NNMetalMatMulMixedCount,
} NNMetalMatMulMixedPipeline;
static pthread_once_t nnMetalTensorMatMulMixedOnce = PTHREAD_ONCE_INIT;
static id<MTLComputePipelineState> nnMetalTensorMatMulMixedPipelines[NNMetalMatMulMixedCount];
static char nnMetalTensorMatMulMixedError[1024];
typedef enum {
	NNMetalMatMulQuantQ8_0,
	NNMetalMatMulQuantQ8_0RowRT,
	NNMetalMatMulQuantQ8_0Tiled,
	NNMetalMatMulQuantQ4_0,
	NNMetalMatMulQuantQ4_0RowRT,
	NNMetalMatMulQuantQ4_0Tiled,
	NNMetalMatMulQuantQ4_1,
	NNMetalMatMulQuantQ4_1RowRT,
	NNMetalMatMulQuantQ4_1Tiled,
	NNMetalMatMulQuantCount,
} NNMetalMatMulQuantPipeline;
static pthread_once_t nnMetalTensorMatMulQuantOnce = PTHREAD_ONCE_INIT;
static id<MTLComputePipelineState> nnMetalTensorMatMulQuantPipelines[NNMetalMatMulQuantCount];
static char nnMetalTensorMatMulQuantError[1024];
static pthread_once_t nnMetalTensorElementwiseOnce = PTHREAD_ONCE_INIT;
static id<MTLComputePipelineState> nnMetalTensorElementwisePipelines[NNMetalTensorElementwiseCount];
static char nnMetalTensorElementwiseError[1024];
typedef enum {
	NNMetalTensorSoftmaxLastAxis,
	NNMetalTensorSoftmaxStrided,
	NNMetalTensorSoftmaxCount,
} NNMetalTensorSoftmaxPipeline;
static pthread_once_t nnMetalTensorSoftmaxOnce = PTHREAD_ONCE_INIT;
static id<MTLComputePipelineState> nnMetalTensorSoftmaxPipelines[NNMetalTensorSoftmaxCount];
static char nnMetalTensorSoftmaxError[1024];
static pthread_once_t nnMetalTensorLayerNormOnce = PTHREAD_ONCE_INIT;
static id<MTLComputePipelineState> nnMetalTensorLayerNormPipeline = nil;
static char nnMetalTensorLayerNormError[1024];
typedef enum {
	NNMetalTensorBatchNorm,
	NNMetalTensorBatchNormVec4,
	NNMetalTensorBatchNormF16,
	NNMetalTensorBatchNormF16Vec4,
	NNMetalTensorBatchNormCount,
} NNMetalTensorBatchNormPipeline;
static pthread_once_t nnMetalTensorBatchNormOnce = PTHREAD_ONCE_INIT;
static id<MTLComputePipelineState> nnMetalTensorBatchNormPipelines[NNMetalTensorBatchNormCount];
static char nnMetalTensorBatchNormError[1024];
typedef enum {
	NNMetalTensorMaxPool2D,
	NNMetalTensorAvgPool2D,
	NNMetalTensorMaxPool2DF16,
	NNMetalTensorAvgPool2DF16,
	NNMetalTensorPool2DCount,
} NNMetalTensorPool2DPipeline;
static pthread_once_t nnMetalTensorPool2DOnce = PTHREAD_ONCE_INIT;
static id<MTLComputePipelineState> nnMetalTensorPool2DPipelines[NNMetalTensorPool2DCount];
static char nnMetalTensorPool2DError[1024];
typedef enum {
	NNMetalTensorCastF32ToF16,
	NNMetalTensorCastF32ToF16Vec4,
	NNMetalTensorCastF16ToF32,
	NNMetalTensorCastF16ToF32Vec4,
	NNMetalTensorCastF32ToBF16,
	NNMetalTensorCastF32ToBF16Vec4,
	NNMetalTensorCastBF16ToF32,
	NNMetalTensorCastBF16ToF32Vec4,
	NNMetalTensorCastF16ToBF16,
	NNMetalTensorCastF16ToBF16Vec4,
	NNMetalTensorCastBF16ToF16,
	NNMetalTensorCastBF16ToF16Vec4,
	NNMetalTensorCastCount,
} NNMetalTensorCastPipeline;
static pthread_once_t nnMetalTensorCastOnce = PTHREAD_ONCE_INIT;
static id<MTLComputePipelineState> nnMetalTensorCastPipelines[NNMetalTensorCastCount];
static char nnMetalTensorCastError[1024];
typedef enum {
	NNMetalTensorConv2DDirectF32,
	NNMetalTensorConv2DDirectF16,
	NNMetalTensorConv2DDirectBF16,
	NNMetalTensorConv2DImplicitGEMMF32,
	NNMetalTensorConv2DImplicitGEMMF16,
	NNMetalTensorConv2DImplicitGEMMBF16,
	NNMetalTensorConv2D1x1F32,
	NNMetalTensorConv2D1x1F16,
	NNMetalTensorConv2D1x1BF16,
	NNMetalTensorConv2DDirectIOF16,
	NNMetalTensorConv2DImplicitGEMMIOF16,
	NNMetalTensorConv2D1x1IOF16,
	NNMetalTensorConv2DCount,
} NNMetalTensorConv2DPipeline;
static pthread_once_t nnMetalTensorConv2DOnce = PTHREAD_ONCE_INIT;
static id<MTLComputePipelineState> nnMetalTensorConv2DPipelines[NNMetalTensorConv2DCount];
static char nnMetalTensorConv2DError[1024];
typedef enum {
	NNMetalTensorTranspose2DU32,
	NNMetalTensorTranspose2DU16,
	NNMetalTensorTransposeGeneralU32,
	NNMetalTensorTransposeGeneralU16,
	NNMetalTensorTransposeCount,
} NNMetalTensorTransposePipeline;
static pthread_once_t nnMetalTensorTransposeOnce = PTHREAD_ONCE_INIT;
static id<MTLComputePipelineState> nnMetalTensorTransposePipelines[NNMetalTensorTransposeCount];
static char nnMetalTensorTransposeError[1024];
typedef enum {
	NNMetalTensorConcatU32,
	NNMetalTensorConcatU16,
	NNMetalTensorConcatCount,
} NNMetalTensorConcatPipeline;
static pthread_once_t nnMetalTensorConcatOnce = PTHREAD_ONCE_INIT;
static id<MTLComputePipelineState> nnMetalTensorConcatPipelines[NNMetalTensorConcatCount];
static char nnMetalTensorConcatError[1024];
typedef enum {
	NNMetalMatMulLeftTransposeF32,
	NNMetalMatMulLeftTransposeF16,
	NNMetalMatMulLeftTransposeBF16,
	NNMetalMatMulLeftTransposeF32Tiled,
	NNMetalMatMulLeftTransposeF16Tiled,
	NNMetalMatMulLeftTransposeBF16Tiled,
	NNMetalBatchedMatMulF32,
	NNMetalBatchedMatMulF16,
	NNMetalBatchedMatMulBF16,
	NNMetalBatchedMatMulF32TiledNN,
	NNMetalBatchedMatMulF32TiledNT,
	NNMetalBatchedMatMulF16TiledNN,
	NNMetalBatchedMatMulF16TiledNT,
	NNMetalBatchedMatMulBF16TiledNN,
	NNMetalBatchedMatMulBF16TiledNT,
	NNMetalBatchedMatMulCount,
} NNMetalBatchedMatMulPipeline;
static pthread_once_t nnMetalBatchedMatMulOnce = PTHREAD_ONCE_INIT;
static id<MTLComputePipelineState> nnMetalBatchedMatMulPipelines[NNMetalBatchedMatMulCount];
static char nnMetalBatchedMatMulError[1024];
typedef enum {
	NNMetalTensorScale,
	NNMetalTensorBroadcastScalar,
	NNMetalTensorBroadcastLastAxis,
	NNMetalTensorBroadcastGeneral,
	NNMetalTensorBroadcastCount,
} NNMetalTensorBroadcastPipeline;
static pthread_once_t nnMetalTensorBroadcastOnce = PTHREAD_ONCE_INIT;
static id<MTLComputePipelineState> nnMetalTensorBroadcastPipelines[NNMetalTensorBroadcastCount];
static char nnMetalTensorBroadcastError[1024];
typedef enum {
	NNMetalTensorRMSNorm,
	NNMetalTensorRMSNormFloat16,
	NNMetalTensorRMSNormBFloat16,
	NNMetalTensorRotatePairs,
	NNMetalTensorCausalAttention,
	NNMetalTensorCausalAttentionFloat16,
	NNMetalTensorGatherRowsFloat16ToFloat32,
	NNMetalTensorGatherRowsBFloat16ToFloat32,
	NNMetalTensorGatherRowsQ8_0ToFloat32,
	NNMetalTensorGatherRowsQ4_0ToFloat32,
	NNMetalTensorGatherRowsQ4_1ToFloat32,
	NNMetalTensorKVAppendFloat16,
	NNMetalAttentionMathCount,
} NNMetalAttentionMathOperation;

static pthread_once_t nnMetalAttentionMathOnce = PTHREAD_ONCE_INIT;
static id<MTLComputePipelineState> nnMetalAttentionMathPipelines[NNMetalAttentionMathCount];
static char nnMetalAttentionMathError[1024];
static NNMetalResourceSnapshot nnMetalResources;

static void nn_metal_set_error(const char *message) {
	if (message == NULL || message[0] == '\0') {
		message = "metal: unknown error";
	}

	strncpy(nnMetalLastError, message, sizeof(nnMetalLastError) - 1);
	nnMetalLastError[sizeof(nnMetalLastError) - 1] = '\0';
}

static void nn_metal_set_error_ns(NSString *message) {
	const char *text = NULL;

	if (message != nil) {
		text = [message UTF8String];
	}

	nn_metal_set_error(text);
}

static void nn_metal_cache_runtime_error(void) {
	strncpy(nnMetalRuntimeError, nnMetalLastError, sizeof(nnMetalRuntimeError) - 1);
	nnMetalRuntimeError[sizeof(nnMetalRuntimeError) - 1] = '\0';
}

static void nn_metal_release_runtime_resources(void) {
	[nnMetalMatMulPipeline release];
	[nnMetalCategoricalCrossEntropyGradientPipeline release];
	[nnMetalCategoricalCrossEntropyPipeline release];
	[nnMetalColumnSumsPipeline release];
	[nnMetalSoftmaxRowsBackwardPipeline release];
	[nnMetalSoftmaxRowsPipeline release];
	[nnMetalReLUBackwardPipeline release];
	[nnMetalReLUPipeline release];
	[nnMetalAddScaledPipeline release];
	[nnMetalAddRowVectorPipeline release];
	[nnMetalFillPipeline release];
	[nnMetalLibrary release];
	[nnMetalCommandQueue release];
	[nnMetalDevice release];
	nnMetalMatMulPipeline = nil;
	nnMetalCategoricalCrossEntropyGradientPipeline = nil;
	nnMetalCategoricalCrossEntropyPipeline = nil;
	nnMetalColumnSumsPipeline = nil;
	nnMetalSoftmaxRowsBackwardPipeline = nil;
	nnMetalSoftmaxRowsPipeline = nil;
	nnMetalReLUBackwardPipeline = nil;
	nnMetalReLUPipeline = nil;
	nnMetalAddScaledPipeline = nil;
	nnMetalAddRowVectorPipeline = nil;
	nnMetalFillPipeline = nil;
	nnMetalLibrary = nil;
	nnMetalCommandQueue = nil;
	nnMetalDevice = nil;
}

static id<MTLComputePipelineState> nn_metal_new_pipeline(id<MTLLibrary> library, NSString *name) {
	NSError *error = nil;
	id<MTLFunction> function = nil;
	id<MTLComputePipelineState> pipeline = nil;

	function = [library newFunctionWithName:name];
	if (function == nil) {
		nn_metal_set_error_ns([NSString stringWithFormat:@"metal: kernel %@ not found", name]);
		return nil;
	}

	pipeline = [nnMetalDevice newComputePipelineStateWithFunction:function error:&error];
	[function release];
	if (pipeline == nil) {
		nn_metal_set_error_ns([NSString stringWithFormat:@"metal: compile pipeline %@: %@", name, [error localizedDescription]]);
		return nil;
	}

	return pipeline;
}

// This pipeline shares the runtime owner and is compiled only on first tensor matmul.
static void nn_metal_initialize_tensor_matmul(void) {
	@autoreleasepool {
		NSError *error = nil;
		NSString *source = [NSString stringWithFormat:@"%s%s%s%s",
			nnMetalShaderHeader, nnMetalMatMulDimensionsSource, nnMetalMatMulSource, nnMetalMatMulF32Source];
		MTLCompileOptions *options = [[MTLCompileOptions alloc] init];
		[options setFastMathEnabled:NO];
		id<MTLLibrary> library = [nnMetalDevice newLibraryWithSource:source options:options error:&error];
		[options release];
		if (library == nil) {
			nn_metal_set_error_ns([NSString stringWithFormat:@"metal: compile tensor matmul library: %@", [error localizedDescription]]);
			strlcpy(nnMetalTensorMatMulError, nnMetalLastError, sizeof(nnMetalTensorMatMulError));
			return;
		}

		NSString *names[NNMetalMatMulF32Count] = {
			[NNMetalMatMulF32Fallback] = @"nn_matmul",
			[NNMetalMatMulF32RowRT] = @"nn_matmul_f32_row_right_transpose",
			[NNMetalMatMulF32TiledNN] = @"nn_matmul_f32_tiled_nn",
			[NNMetalMatMulF32TiledNT] = @"nn_matmul_f32_tiled_nt",
		};
		for (NSUInteger i = 0; i < NNMetalMatMulF32Count; i++) {
			nnMetalTensorMatMulPipelines[i] = nn_metal_new_pipeline(library, names[i]);
			if (nnMetalTensorMatMulPipelines[i] == nil) {
				strlcpy(nnMetalTensorMatMulError, nnMetalLastError, sizeof(nnMetalTensorMatMulError));
				for (NSUInteger j = 0; j < i; j++) {
					[nnMetalTensorMatMulPipelines[j] release];
					nnMetalTensorMatMulPipelines[j] = nil;
				}
				break;
			}
		}
		[library release];
	}
}

// Mixed-precision FP16/BF16 matmul pipelines compile lazily with fastMathEnabled = NO.
static void nn_metal_initialize_tensor_matmul_mixed(void) {
	@autoreleasepool {
		NSError *error = nil;
		NSString *source = [NSString stringWithFormat:@"%s%s%s",
			nnMetalShaderHeader, nnMetalMatMulDimensionsSource, nnMetalMatMulMixedSource];
		MTLCompileOptions *options = [[MTLCompileOptions alloc] init];
		[options setFastMathEnabled:NO];
		id<MTLLibrary> library = [nnMetalDevice newLibraryWithSource:source options:options error:&error];
		[options release];
		if (library == nil) {
			nn_metal_set_error_ns([NSString stringWithFormat:@"metal: compile mixed matmul library: %@", [error localizedDescription]]);
			strlcpy(nnMetalTensorMatMulMixedError, nnMetalLastError, sizeof(nnMetalTensorMatMulMixedError));
			return;
		}

		NSString *names[NNMetalMatMulMixedCount] = {
			[NNMetalMatMulMixedF16] = @"nn_matmul_f16",
			[NNMetalMatMulMixedF16RowRT] = @"nn_matmul_f16_row_right_transpose",
			[NNMetalMatMulMixedF16TiledNN] = @"nn_matmul_f16_tiled_nn",
			[NNMetalMatMulMixedF16TiledNT] = @"nn_matmul_f16_tiled_nt",
			[NNMetalMatMulMixedBF16] = @"nn_matmul_bf16",
			[NNMetalMatMulMixedBF16RowRT] = @"nn_matmul_bf16_row_right_transpose",
			[NNMetalMatMulMixedBF16TiledNN] = @"nn_matmul_bf16_tiled_nn",
			[NNMetalMatMulMixedBF16TiledNT] = @"nn_matmul_bf16_tiled_nt",
		};
		for (NSUInteger i = 0; i < NNMetalMatMulMixedCount; i++) {
			nnMetalTensorMatMulMixedPipelines[i] = nn_metal_new_pipeline(library, names[i]);
			if (nnMetalTensorMatMulMixedPipelines[i] == nil) {
				strlcpy(nnMetalTensorMatMulMixedError, nnMetalLastError, sizeof(nnMetalTensorMatMulMixedError));
				for (NSUInteger j = 0; j < i; j++) {
					[nnMetalTensorMatMulMixedPipelines[j] release];
					nnMetalTensorMatMulMixedPipelines[j] = nil;
				}
				break;
			}
		}
		[library release];
	}
}

// Block-quantized Q8_0/Q4_0/Q4_1 matmul pipelines compile lazily with fastMathEnabled = NO.
static void nn_metal_initialize_tensor_matmul_quant(void) {
	@autoreleasepool {
		NSError *error = nil;
		NSString *source = [NSString stringWithFormat:@"%s%s%s",
			nnMetalShaderHeader, nnMetalMatMulDimensionsSource, nnMetalMatMulQuantSource];
		MTLCompileOptions *options = [[MTLCompileOptions alloc] init];
		[options setFastMathEnabled:NO];
		id<MTLLibrary> library = [nnMetalDevice newLibraryWithSource:source options:options error:&error];
		[options release];
		if (library == nil) {
			nn_metal_set_error_ns([NSString stringWithFormat:@"metal: compile quantized matmul library: %@", [error localizedDescription]]);
			strlcpy(nnMetalTensorMatMulQuantError, nnMetalLastError, sizeof(nnMetalTensorMatMulQuantError));
			return;
		}

		NSString *names[NNMetalMatMulQuantCount] = {
			[NNMetalMatMulQuantQ8_0] = @"nn_matmul_q8_0",
			[NNMetalMatMulQuantQ8_0RowRT] = @"nn_matmul_q8_0_row_right_transpose",
			[NNMetalMatMulQuantQ8_0Tiled] = @"nn_matmul_q8_0_tiled",
			[NNMetalMatMulQuantQ4_0] = @"nn_matmul_q4_0",
			[NNMetalMatMulQuantQ4_0RowRT] = @"nn_matmul_q4_0_row_right_transpose",
			[NNMetalMatMulQuantQ4_0Tiled] = @"nn_matmul_q4_0_tiled",
			[NNMetalMatMulQuantQ4_1] = @"nn_matmul_q4_1",
			[NNMetalMatMulQuantQ4_1RowRT] = @"nn_matmul_q4_1_row_right_transpose",
			[NNMetalMatMulQuantQ4_1Tiled] = @"nn_matmul_q4_1_tiled",
		};
		for (NSUInteger i = 0; i < NNMetalMatMulQuantCount; i++) {
			nnMetalTensorMatMulQuantPipelines[i] = nn_metal_new_pipeline(library, names[i]);
			if (nnMetalTensorMatMulQuantPipelines[i] == nil) {
				strlcpy(nnMetalTensorMatMulQuantError, nnMetalLastError, sizeof(nnMetalTensorMatMulQuantError));
				for (NSUInteger j = 0; j < i; j++) {
					[nnMetalTensorMatMulQuantPipelines[j] release];
					nnMetalTensorMatMulQuantPipelines[j] = nil;
				}
				break;
			}
		}
		[library release];
	}
}

// Tensor elementwise pipelines share the device and compile only on first use.
static void nn_metal_initialize_tensor_elementwise(void) {
	@autoreleasepool {
		NSError *error = nil;
		NSString *source = [NSString stringWithFormat:@"%s%s", nnMetalShaderHeader, nnMetalTensorElementwiseSource];
		MTLCompileOptions *options = [[MTLCompileOptions alloc] init];
		[options setFastMathEnabled:NO];
		id<MTLLibrary> library = [nnMetalDevice newLibraryWithSource:source options:options error:&error];
		[options release];
		if (library == nil) {
			nn_metal_set_error_ns([NSString stringWithFormat:@"metal: compile tensor elementwise library: %@", [error localizedDescription]]);
			strlcpy(nnMetalTensorElementwiseError, nnMetalLastError, sizeof(nnMetalTensorElementwiseError));
			return;
		}

		NSString *names[NNMetalTensorElementwiseCount] = {
			[NNMetalTensorAdd] = @"nn_tensor_add",
			[NNMetalTensorMul] = @"nn_tensor_mul",
			[NNMetalTensorSiLU] = @"nn_tensor_silu",
			[NNMetalTensorSwiGLU] = @"nn_tensor_swiglu",
			[NNMetalTensorReLU] = @"nn_tensor_relu",
			[NNMetalTensorSigmoid] = @"nn_tensor_sigmoid",
			[NNMetalTensorTanh] = @"nn_tensor_tanh",
			[NNMetalTensorSub] = @"nn_tensor_sub",
			[NNMetalTensorDiv] = @"nn_tensor_div",
			[NNMetalTensorGELU] = @"nn_tensor_gelu",
			[NNMetalTensorGELUTanh] = @"nn_tensor_gelu_tanh",
			[NNMetalTensorClip] = @"nn_tensor_clip",
			[NNMetalTensorLeakyReLU] = @"nn_tensor_leaky_relu",
			[NNMetalTensorAddF16] = @"nn_tensor_add_f16",
			[NNMetalTensorAddF16Vec4] = @"nn_tensor_add_f16_vec4",
			[NNMetalTensorReLUF16] = @"nn_tensor_relu_f16",
			[NNMetalTensorReLUF16Vec4] = @"nn_tensor_relu_f16_vec4",
			[NNMetalTensorClipF16] = @"nn_tensor_clip_f16",
			[NNMetalTensorClipF16Vec4] = @"nn_tensor_clip_f16_vec4",
			[NNMetalTensorLeakyReLUF16] = @"nn_tensor_leaky_relu_f16",
			[NNMetalTensorLeakyReLUF16Vec4] = @"nn_tensor_leaky_relu_f16_vec4",
		};
		for (NSUInteger i = 0; i < NNMetalTensorElementwiseCount; i++) {
			nnMetalTensorElementwisePipelines[i] = nn_metal_new_pipeline(library, names[i]);
			if (nnMetalTensorElementwisePipelines[i] == nil) {
				strlcpy(nnMetalTensorElementwiseError, nnMetalLastError, sizeof(nnMetalTensorElementwiseError));
				for (NSUInteger j = 0; j < i; j++) {
					[nnMetalTensorElementwisePipelines[j] release];
					nnMetalTensorElementwisePipelines[j] = nil;
				}
				break;
			}
		}
		[library release];
	}
}

// Tensor scale and broadcast pipelines compile lazily with fastMathEnabled = NO.
static void nn_metal_initialize_tensor_broadcast(void) {
	@autoreleasepool {
		NSError *error = nil;
		NSString *source = [NSString stringWithFormat:@"%s%s", nnMetalShaderHeader, nnMetalTensorBroadcastSource];
		MTLCompileOptions *options = [[MTLCompileOptions alloc] init];
		[options setFastMathEnabled:NO];
		id<MTLLibrary> library = [nnMetalDevice newLibraryWithSource:source options:options error:&error];
		[options release];
		if (library == nil) {
			nn_metal_set_error_ns([NSString stringWithFormat:@"metal: compile tensor broadcast library: %@", [error localizedDescription]]);
			strlcpy(nnMetalTensorBroadcastError, nnMetalLastError, sizeof(nnMetalTensorBroadcastError));
			return;
		}

		NSString *names[NNMetalTensorBroadcastCount] = {
			[NNMetalTensorScale] = @"nn_tensor_scale",
			[NNMetalTensorBroadcastScalar] = @"nn_tensor_broadcast_scalar",
			[NNMetalTensorBroadcastLastAxis] = @"nn_tensor_broadcast_last_axis",
			[NNMetalTensorBroadcastGeneral] = @"nn_tensor_broadcast_general",
		};
		for (NSUInteger i = 0; i < NNMetalTensorBroadcastCount; i++) {
			nnMetalTensorBroadcastPipelines[i] = nn_metal_new_pipeline(library, names[i]);
			if (nnMetalTensorBroadcastPipelines[i] == nil) {
				strlcpy(nnMetalTensorBroadcastError, nnMetalLastError, sizeof(nnMetalTensorBroadcastError));
				for (NSUInteger j = 0; j < i; j++) {
					[nnMetalTensorBroadcastPipelines[j] release];
					nnMetalTensorBroadcastPipelines[j] = nil;
				}
				break;
			}
		}
		[library release];
	}
}

// Tensor softmax pipelines compile lazily with fastMathEnabled = NO.
static void nn_metal_initialize_tensor_softmax(void) {
	@autoreleasepool {
		NSError *error = nil;
		NSString *source = [NSString stringWithFormat:@"%s%s", nnMetalShaderHeader, nnMetalTensorSoftmaxSource];
		MTLCompileOptions *options = [[MTLCompileOptions alloc] init];
		[options setFastMathEnabled:NO];
		id<MTLLibrary> library = [nnMetalDevice newLibraryWithSource:source options:options error:&error];
		[options release];
		if (library == nil) {
			nn_metal_set_error_ns([NSString stringWithFormat:@"metal: compile tensor softmax library: %@", [error localizedDescription]]);
			strlcpy(nnMetalTensorSoftmaxError, nnMetalLastError, sizeof(nnMetalTensorSoftmaxError));
			return;
		}

		NSString *names[NNMetalTensorSoftmaxCount] = {
			[NNMetalTensorSoftmaxLastAxis] = @"nn_tensor_softmax_last_axis",
			[NNMetalTensorSoftmaxStrided] = @"nn_tensor_softmax_strided",
		};
		for (NSUInteger i = 0; i < NNMetalTensorSoftmaxCount; i++) {
			nnMetalTensorSoftmaxPipelines[i] = nn_metal_new_pipeline(library, names[i]);
			if (nnMetalTensorSoftmaxPipelines[i] == nil) {
				strlcpy(nnMetalTensorSoftmaxError, nnMetalLastError, sizeof(nnMetalTensorSoftmaxError));
				for (NSUInteger j = 0; j < i; j++) {
					[nnMetalTensorSoftmaxPipelines[j] release];
					nnMetalTensorSoftmaxPipelines[j] = nil;
				}
				break;
			}
		}
		[library release];
	}
}

// Tensor LayerNorm pipeline compiles lazily with fastMathEnabled = NO.
static void nn_metal_initialize_tensor_layernorm(void) {
	@autoreleasepool {
		NSError *error = nil;
		NSString *source = [NSString stringWithFormat:@"%s%s", nnMetalShaderHeader, nnMetalTensorLayerNormSource];
		MTLCompileOptions *options = [[MTLCompileOptions alloc] init];
		[options setFastMathEnabled:NO];
		id<MTLLibrary> library = [nnMetalDevice newLibraryWithSource:source options:options error:&error];
		[options release];
		if (library == nil) {
			nn_metal_set_error_ns([NSString stringWithFormat:@"metal: compile tensor LayerNorm library: %@", [error localizedDescription]]);
			strlcpy(nnMetalTensorLayerNormError, nnMetalLastError, sizeof(nnMetalTensorLayerNormError));
			return;
		}
		nnMetalTensorLayerNormPipeline = nn_metal_new_pipeline(library, @"nn_tensor_layer_norm");
		if (nnMetalTensorLayerNormPipeline == nil) {
			strlcpy(nnMetalTensorLayerNormError, nnMetalLastError, sizeof(nnMetalTensorLayerNormError));
		}
		[library release];
	}
}

// Tensor BatchNorm pipelines compile lazily with fastMathEnabled = NO.
static void nn_metal_initialize_tensor_batchnorm(void) {
	@autoreleasepool {
		NSError *error = nil;
		NSString *source = [NSString stringWithFormat:@"%s%s", nnMetalShaderHeader, nnMetalTensorBatchNormSource];
		MTLCompileOptions *options = [[MTLCompileOptions alloc] init];
		[options setFastMathEnabled:NO];
		id<MTLLibrary> library = [nnMetalDevice newLibraryWithSource:source options:options error:&error];
		[options release];
		if (library == nil) {
			nn_metal_set_error_ns([NSString stringWithFormat:@"metal: compile tensor BatchNorm library: %@", [error localizedDescription]]);
			strlcpy(nnMetalTensorBatchNormError, nnMetalLastError, sizeof(nnMetalTensorBatchNormError));
			return;
		}
		NSString *names[NNMetalTensorBatchNormCount] = {
			[NNMetalTensorBatchNorm] = @"nn_tensor_batch_norm",
			[NNMetalTensorBatchNormVec4] = @"nn_tensor_batch_norm_vec4",
			[NNMetalTensorBatchNormF16] = @"nn_tensor_batch_norm_f16",
			[NNMetalTensorBatchNormF16Vec4] = @"nn_tensor_batch_norm_f16_vec4",
		};
		for (NSUInteger i = 0; i < NNMetalTensorBatchNormCount; i++) {
			nnMetalTensorBatchNormPipelines[i] = nn_metal_new_pipeline(library, names[i]);
			if (nnMetalTensorBatchNormPipelines[i] == nil) {
				strlcpy(nnMetalTensorBatchNormError, nnMetalLastError, sizeof(nnMetalTensorBatchNormError));
				for (NSUInteger j = 0; j < i; j++) {
					[nnMetalTensorBatchNormPipelines[j] release];
					nnMetalTensorBatchNormPipelines[j] = nil;
				}
				break;
			}
		}
		[library release];
	}
}

// Tensor Pool2D pipelines compile lazily with fastMathEnabled = NO.
static void nn_metal_initialize_tensor_pool2d(void) {
	@autoreleasepool {
		NSError *error = nil;
		NSString *source = [NSString stringWithFormat:@"%s%s", nnMetalShaderHeader, nnMetalTensorPool2DSource];
		MTLCompileOptions *options = [[MTLCompileOptions alloc] init];
		[options setFastMathEnabled:NO];
		id<MTLLibrary> library = [nnMetalDevice newLibraryWithSource:source options:options error:&error];
		[options release];
		if (library == nil) {
			nn_metal_set_error_ns([NSString stringWithFormat:@"metal: compile tensor Pool2D library: %@", [error localizedDescription]]);
			strlcpy(nnMetalTensorPool2DError, nnMetalLastError, sizeof(nnMetalTensorPool2DError));
			return;
		}
		NSString *names[NNMetalTensorPool2DCount] = {
			[NNMetalTensorMaxPool2D] = @"nn_tensor_max_pool2d",
			[NNMetalTensorAvgPool2D] = @"nn_tensor_avg_pool2d",
			[NNMetalTensorMaxPool2DF16] = @"nn_tensor_max_pool2d_f16",
			[NNMetalTensorAvgPool2DF16] = @"nn_tensor_avg_pool2d_f16",
		};
		for (NSUInteger i = 0; i < NNMetalTensorPool2DCount; i++) {
			nnMetalTensorPool2DPipelines[i] = nn_metal_new_pipeline(library, names[i]);
			if (nnMetalTensorPool2DPipelines[i] == nil) {
				strlcpy(nnMetalTensorPool2DError, nnMetalLastError, sizeof(nnMetalTensorPool2DError));
				for (NSUInteger j = 0; j < i; j++) {
					[nnMetalTensorPool2DPipelines[j] release];
					nnMetalTensorPool2DPipelines[j] = nil;
				}
				break;
			}
		}
		[library release];
	}
}

// Tensor Cast pipelines compile lazily with fastMathEnabled = NO.
static void nn_metal_initialize_tensor_cast(void) {
	@autoreleasepool {
		NSError *error = nil;
		NSString *source = [NSString stringWithFormat:@"%s%s", nnMetalShaderHeader, nnMetalTensorCastSource];
		MTLCompileOptions *options = [[MTLCompileOptions alloc] init];
		[options setFastMathEnabled:NO];
		id<MTLLibrary> library = [nnMetalDevice newLibraryWithSource:source options:options error:&error];
		[options release];
		if (library == nil) {
			nn_metal_set_error_ns([NSString stringWithFormat:@"metal: compile tensor Cast library: %@", [error localizedDescription]]);
			strlcpy(nnMetalTensorCastError, nnMetalLastError, sizeof(nnMetalTensorCastError));
			return;
		}
		NSString *names[NNMetalTensorCastCount] = {
			[NNMetalTensorCastF32ToF16] = @"nn_tensor_cast_f32_to_f16",
			[NNMetalTensorCastF32ToF16Vec4] = @"nn_tensor_cast_f32_to_f16_vec4",
			[NNMetalTensorCastF16ToF32] = @"nn_tensor_cast_f16_to_f32",
			[NNMetalTensorCastF16ToF32Vec4] = @"nn_tensor_cast_f16_to_f32_vec4",
			[NNMetalTensorCastF32ToBF16] = @"nn_tensor_cast_f32_to_bf16",
			[NNMetalTensorCastF32ToBF16Vec4] = @"nn_tensor_cast_f32_to_bf16_vec4",
			[NNMetalTensorCastBF16ToF32] = @"nn_tensor_cast_bf16_to_f32",
			[NNMetalTensorCastBF16ToF32Vec4] = @"nn_tensor_cast_bf16_to_f32_vec4",
			[NNMetalTensorCastF16ToBF16] = @"nn_tensor_cast_f16_to_bf16",
			[NNMetalTensorCastF16ToBF16Vec4] = @"nn_tensor_cast_f16_to_bf16_vec4",
			[NNMetalTensorCastBF16ToF16] = @"nn_tensor_cast_bf16_to_f16",
			[NNMetalTensorCastBF16ToF16Vec4] = @"nn_tensor_cast_bf16_to_f16_vec4",
		};
		for (NSUInteger i = 0; i < NNMetalTensorCastCount; i++) {
			nnMetalTensorCastPipelines[i] = nn_metal_new_pipeline(library, names[i]);
			if (nnMetalTensorCastPipelines[i] == nil) {
				strlcpy(nnMetalTensorCastError, nnMetalLastError, sizeof(nnMetalTensorCastError));
				for (NSUInteger j = 0; j < i; j++) {
					[nnMetalTensorCastPipelines[j] release];
					nnMetalTensorCastPipelines[j] = nil;
				}
				break;
			}
		}
		[library release];
	}
}

// Tensor Conv2D pipelines compile lazily with fastMathEnabled = NO.
static void nn_metal_initialize_tensor_conv2d(void) {
	@autoreleasepool {
		NSError *error = nil;
		NSString *source = [NSString stringWithFormat:@"%s%s", nnMetalShaderHeader, nnMetalTensorConv2DSource];
		MTLCompileOptions *options = [[MTLCompileOptions alloc] init];
		[options setFastMathEnabled:NO];
		id<MTLLibrary> library = [nnMetalDevice newLibraryWithSource:source options:options error:&error];
		[options release];
		if (library == nil) {
			nn_metal_set_error_ns([NSString stringWithFormat:@"metal: compile tensor Conv2D library: %@", [error localizedDescription]]);
			strlcpy(nnMetalTensorConv2DError, nnMetalLastError, sizeof(nnMetalTensorConv2DError));
			return;
		}
		NSString *names[NNMetalTensorConv2DCount] = {
			[NNMetalTensorConv2DDirectF32] = @"nn_conv2d_direct_f32",
			[NNMetalTensorConv2DDirectF16] = @"nn_conv2d_direct_f16",
			[NNMetalTensorConv2DDirectBF16] = @"nn_conv2d_direct_bf16",
			[NNMetalTensorConv2DImplicitGEMMF32] = @"nn_conv2d_implicit_gemm_f32",
			[NNMetalTensorConv2DImplicitGEMMF16] = @"nn_conv2d_implicit_gemm_f16",
			[NNMetalTensorConv2DImplicitGEMMBF16] = @"nn_conv2d_implicit_gemm_bf16",
			[NNMetalTensorConv2D1x1F32] = @"nn_conv2d_1x1_f32",
			[NNMetalTensorConv2D1x1F16] = @"nn_conv2d_1x1_f16",
			[NNMetalTensorConv2D1x1BF16] = @"nn_conv2d_1x1_bf16",
			[NNMetalTensorConv2DDirectIOF16] = @"nn_conv2d_direct_io_f16",
			[NNMetalTensorConv2DImplicitGEMMIOF16] = @"nn_conv2d_implicit_gemm_io_f16",
			[NNMetalTensorConv2D1x1IOF16] = @"nn_conv2d_1x1_io_f16",
		};
		for (NSUInteger i = 0; i < NNMetalTensorConv2DCount; i++) {
			nnMetalTensorConv2DPipelines[i] = nn_metal_new_pipeline(library, names[i]);
			if (nnMetalTensorConv2DPipelines[i] == nil) {
				strlcpy(nnMetalTensorConv2DError, nnMetalLastError, sizeof(nnMetalTensorConv2DError));
				for (NSUInteger j = 0; j < i; j++) {
					[nnMetalTensorConv2DPipelines[j] release];
					nnMetalTensorConv2DPipelines[j] = nil;
				}
				break;
			}
		}
		[library release];
	}
}

// Tensor transpose pipelines compile lazily with fastMathEnabled = NO.
static void nn_metal_initialize_tensor_transpose(void) {
	@autoreleasepool {
		NSError *error = nil;
		NSString *source = [NSString stringWithFormat:@"%s%s", nnMetalShaderHeader, nnMetalTensorTransposeSource];
		MTLCompileOptions *options = [[MTLCompileOptions alloc] init];
		[options setFastMathEnabled:NO];
		id<MTLLibrary> library = [nnMetalDevice newLibraryWithSource:source options:options error:&error];
		[options release];
		if (library == nil) {
			nn_metal_set_error_ns([NSString stringWithFormat:@"metal: compile tensor transpose library: %@", [error localizedDescription]]);
			strlcpy(nnMetalTensorTransposeError, nnMetalLastError, sizeof(nnMetalTensorTransposeError));
			return;
		}

		NSString *names[NNMetalTensorTransposeCount] = {
			[NNMetalTensorTranspose2DU32] = @"nn_tensor_transpose_2d_u32",
			[NNMetalTensorTranspose2DU16] = @"nn_tensor_transpose_2d_u16",
			[NNMetalTensorTransposeGeneralU32] = @"nn_tensor_transpose_general_u32",
			[NNMetalTensorTransposeGeneralU16] = @"nn_tensor_transpose_general_u16",
		};
		for (NSUInteger i = 0; i < NNMetalTensorTransposeCount; i++) {
			nnMetalTensorTransposePipelines[i] = nn_metal_new_pipeline(library, names[i]);
			if (nnMetalTensorTransposePipelines[i] == nil) {
				strlcpy(nnMetalTensorTransposeError, nnMetalLastError, sizeof(nnMetalTensorTransposeError));
				for (NSUInteger j = 0; j < i; j++) {
					[nnMetalTensorTransposePipelines[j] release];
					nnMetalTensorTransposePipelines[j] = nil;
				}
				break;
			}
		}
		[library release];
	}
}

// Tensor concat pipelines compile lazily with fastMathEnabled = NO.
static void nn_metal_initialize_tensor_concat(void) {
	@autoreleasepool {
		NSError *error = nil;
		NSString *source = [NSString stringWithFormat:@"%s%s", nnMetalShaderHeader, nnMetalTensorConcatSource];
		MTLCompileOptions *options = [[MTLCompileOptions alloc] init];
		[options setFastMathEnabled:NO];
		id<MTLLibrary> library = [nnMetalDevice newLibraryWithSource:source options:options error:&error];
		[options release];
		if (library == nil) {
			nn_metal_set_error_ns([NSString stringWithFormat:@"metal: compile tensor concat library: %@", [error localizedDescription]]);
			strlcpy(nnMetalTensorConcatError, nnMetalLastError, sizeof(nnMetalTensorConcatError));
			return;
		}

		NSString *names[NNMetalTensorConcatCount] = {
			[NNMetalTensorConcatU32] = @"nn_tensor_concat_u32",
			[NNMetalTensorConcatU16] = @"nn_tensor_concat_u16",
		};
		for (NSUInteger i = 0; i < NNMetalTensorConcatCount; i++) {
			nnMetalTensorConcatPipelines[i] = nn_metal_new_pipeline(library, names[i]);
			if (nnMetalTensorConcatPipelines[i] == nil) {
				strlcpy(nnMetalTensorConcatError, nnMetalLastError, sizeof(nnMetalTensorConcatError));
				for (NSUInteger j = 0; j < i; j++) {
					[nnMetalTensorConcatPipelines[j] release];
					nnMetalTensorConcatPipelines[j] = nil;
				}
				break;
			}
		}
		[library release];
	}
}

// MatMulLeftTranspose and batched MatMul pipelines compile lazily with fastMathEnabled = NO.
static void nn_metal_initialize_batched_matmul(void) {
	@autoreleasepool {
		NSError *error = nil;
		NSString *source = [NSString stringWithFormat:@"%s%s", nnMetalShaderHeader, nnMetalBatchedMatMulSource];
		MTLCompileOptions *options = [[MTLCompileOptions alloc] init];
		[options setFastMathEnabled:NO];
		id<MTLLibrary> library = [nnMetalDevice newLibraryWithSource:source options:options error:&error];
		[options release];
		if (library == nil) {
			nn_metal_set_error_ns([NSString stringWithFormat:@"metal: compile batched matmul library: %@", [error localizedDescription]]);
			strlcpy(nnMetalBatchedMatMulError, nnMetalLastError, sizeof(nnMetalBatchedMatMulError));
			return;
		}

		NSString *names[NNMetalBatchedMatMulCount] = {
			[NNMetalMatMulLeftTransposeF32] = @"nn_matmul_left_transpose_f32",
			[NNMetalMatMulLeftTransposeF16] = @"nn_matmul_left_transpose_f16",
			[NNMetalMatMulLeftTransposeBF16] = @"nn_matmul_left_transpose_bf16",
			[NNMetalMatMulLeftTransposeF32Tiled] = @"nn_matmul_left_transpose_f32_tiled",
			[NNMetalMatMulLeftTransposeF16Tiled] = @"nn_matmul_left_transpose_f16_tiled",
			[NNMetalMatMulLeftTransposeBF16Tiled] = @"nn_matmul_left_transpose_bf16_tiled",
			[NNMetalBatchedMatMulF32] = @"nn_batched_matmul_f32",
			[NNMetalBatchedMatMulF16] = @"nn_batched_matmul_f16",
			[NNMetalBatchedMatMulBF16] = @"nn_batched_matmul_bf16",
			[NNMetalBatchedMatMulF32TiledNN] = @"nn_batched_matmul_f32_tiled_nn",
			[NNMetalBatchedMatMulF32TiledNT] = @"nn_batched_matmul_f32_tiled_nt",
			[NNMetalBatchedMatMulF16TiledNN] = @"nn_batched_matmul_f16_tiled_nn",
			[NNMetalBatchedMatMulF16TiledNT] = @"nn_batched_matmul_f16_tiled_nt",
			[NNMetalBatchedMatMulBF16TiledNN] = @"nn_batched_matmul_bf16_tiled_nn",
			[NNMetalBatchedMatMulBF16TiledNT] = @"nn_batched_matmul_bf16_tiled_nt",
		};
		for (NSUInteger i = 0; i < NNMetalBatchedMatMulCount; i++) {
			nnMetalBatchedMatMulPipelines[i] = nn_metal_new_pipeline(library, names[i]);
			if (nnMetalBatchedMatMulPipelines[i] == nil) {
				strlcpy(nnMetalBatchedMatMulError, nnMetalLastError, sizeof(nnMetalBatchedMatMulError));
				for (NSUInteger j = 0; j < i; j++) {
					[nnMetalBatchedMatMulPipelines[j] release];
					nnMetalBatchedMatMulPipelines[j] = nil;
				}
				break;
			}
		}
		[library release];
	}
}

// These kernels compile lazily on the existing device, outside ANN startup.
static void nn_metal_initialize_attention_math(void) {
	@autoreleasepool {
		NSError *error = nil;
		NSString *source = [NSString stringWithFormat:@"%s%s", nnMetalShaderHeader, nnMetalAttentionMathSource];
		MTLCompileOptions *options = [[MTLCompileOptions alloc] init];
		[options setFastMathEnabled:NO];
		id<MTLLibrary> library = [nnMetalDevice newLibraryWithSource:source options:options error:&error];
		[options release];
		if (library == nil) {
			nn_metal_set_error_ns([NSString stringWithFormat:@"metal: compile attention math library: %@", [error localizedDescription]]);
			strlcpy(nnMetalAttentionMathError, nnMetalLastError, sizeof(nnMetalAttentionMathError));
			return;
		}

		NSString *names[NNMetalAttentionMathCount] = {
			[NNMetalTensorRMSNorm] = @"nn_tensor_rms_norm",
			[NNMetalTensorRMSNormFloat16] = @"nn_tensor_rms_norm_f16",
			[NNMetalTensorRMSNormBFloat16] = @"nn_tensor_rms_norm_bf16",
			[NNMetalTensorRotatePairs] = @"nn_tensor_rotate_pairs",
			[NNMetalTensorCausalAttention] = @"nn_tensor_causal_attention",
			[NNMetalTensorCausalAttentionFloat16] = @"nn_tensor_causal_attention_f16",
			[NNMetalTensorGatherRowsFloat16ToFloat32] = @"nn_tensor_gather_rows_f16_to_f32",
			[NNMetalTensorGatherRowsBFloat16ToFloat32] = @"nn_tensor_gather_rows_bf16_to_f32",
			[NNMetalTensorGatherRowsQ8_0ToFloat32] = @"nn_tensor_gather_rows_q8_0_to_f32",
			[NNMetalTensorGatherRowsQ4_0ToFloat32] = @"nn_tensor_gather_rows_q4_0_to_f32",
			[NNMetalTensorGatherRowsQ4_1ToFloat32] = @"nn_tensor_gather_rows_q4_1_to_f32",
			[NNMetalTensorKVAppendFloat16] = @"nn_tensor_kv_append_f16",
		};
		for (NSUInteger i = 0; i < NNMetalAttentionMathCount; i++) {
			nnMetalAttentionMathPipelines[i] = nn_metal_new_pipeline(library, names[i]);
			if (nnMetalAttentionMathPipelines[i] == nil) {
				strlcpy(nnMetalAttentionMathError, nnMetalLastError, sizeof(nnMetalAttentionMathError));
				for (NSUInteger j = 0; j < i; j++) {
					[nnMetalAttentionMathPipelines[j] release];
					nnMetalAttentionMathPipelines[j] = nil;
				}
				break;
			}
		}
		[library release];
	}
}

static int nn_metal_initialize(void) {
	int status = NNMetalStatusError;

	pthread_mutex_lock(&nnMetalRuntimeMutex);
	if (nnMetalRuntimeState != NNMetalRuntimeUninitialized) {
		if (nnMetalRuntimeState == NNMetalRuntimeReady) {
			status = NNMetalStatusSuccess;
		} else if (nnMetalRuntimeState == NNMetalRuntimeUnavailable) {
			nn_metal_set_error(nnMetalRuntimeError);
			status = NNMetalStatusUnavailable;
		} else {
			nn_metal_set_error(nnMetalRuntimeError);
			status = NNMetalStatusError;
		}
		pthread_mutex_unlock(&nnMetalRuntimeMutex);
		return status;
	}

	@autoreleasepool {
		NSError *error = nil;
		NSString *source = nil;

		nnMetalDevice = MTLCreateSystemDefaultDevice();
		if (nnMetalDevice == nil) {
			nn_metal_set_error("metal: no default device");
			nn_metal_cache_runtime_error();
			nnMetalRuntimeState = NNMetalRuntimeUnavailable;
			status = NNMetalStatusUnavailable;
		} else {
			nnMetalCommandQueue = [nnMetalDevice newCommandQueue];
			if (nnMetalCommandQueue == nil) {
				nn_metal_set_error("metal: create command queue: returned nil");
			}

			if (nnMetalCommandQueue != nil) {
				source = [NSString stringWithFormat:@"%s%s%s%s",
					nnMetalShaderHeader, nnMetalMatMulDimensionsSource, nnMetalShaderSource, nnMetalMatMulSource];
				nnMetalLibrary = [nnMetalDevice newLibraryWithSource:source options:nil error:&error];
				if (nnMetalLibrary == nil) {
					nn_metal_set_error_ns([NSString stringWithFormat:@"metal: compile shader library: %@", [error localizedDescription]]);
				}
			}

			if (nnMetalLibrary != nil) {
				nnMetalFillPipeline = nn_metal_new_pipeline(nnMetalLibrary, @"nn_fill");
			}
			if (nnMetalFillPipeline != nil) {
				nnMetalAddRowVectorPipeline = nn_metal_new_pipeline(nnMetalLibrary, @"nn_add_row_vector");
			}
			if (nnMetalAddRowVectorPipeline != nil) {
				nnMetalAddScaledPipeline = nn_metal_new_pipeline(nnMetalLibrary, @"nn_add_scaled");
			}
			if (nnMetalAddScaledPipeline != nil) {
				nnMetalReLUPipeline = nn_metal_new_pipeline(nnMetalLibrary, @"nn_relu");
			}
			if (nnMetalReLUPipeline != nil) {
				nnMetalReLUBackwardPipeline = nn_metal_new_pipeline(nnMetalLibrary, @"nn_relu_backward");
			}
			if (nnMetalReLUBackwardPipeline != nil) {
				nnMetalSoftmaxRowsPipeline = nn_metal_new_pipeline(nnMetalLibrary, @"nn_softmax_rows");
			}
			if (nnMetalSoftmaxRowsPipeline != nil) {
				nnMetalSoftmaxRowsBackwardPipeline = nn_metal_new_pipeline(nnMetalLibrary, @"nn_softmax_rows_backward");
			}
			if (nnMetalSoftmaxRowsBackwardPipeline != nil) {
				nnMetalColumnSumsPipeline = nn_metal_new_pipeline(nnMetalLibrary, @"nn_column_sums");
			}
			if (nnMetalColumnSumsPipeline != nil) {
				nnMetalCategoricalCrossEntropyPipeline = nn_metal_new_pipeline(nnMetalLibrary, @"nn_categorical_cross_entropy");
			}
			if (nnMetalCategoricalCrossEntropyPipeline != nil) {
				nnMetalCategoricalCrossEntropyGradientPipeline =
					nn_metal_new_pipeline(nnMetalLibrary, @"nn_categorical_cross_entropy_gradient");
			}
			if (nnMetalCategoricalCrossEntropyGradientPipeline != nil) {
				nnMetalMatMulPipeline = nn_metal_new_pipeline(nnMetalLibrary, @"nn_matmul");
			}

			if (nnMetalCommandQueue != nil && nnMetalLibrary != nil &&
				nnMetalFillPipeline != nil && nnMetalAddRowVectorPipeline != nil &&
				nnMetalAddScaledPipeline != nil && nnMetalReLUPipeline != nil &&
				nnMetalReLUBackwardPipeline != nil && nnMetalSoftmaxRowsPipeline != nil &&
				nnMetalSoftmaxRowsBackwardPipeline != nil && nnMetalColumnSumsPipeline != nil &&
				nnMetalCategoricalCrossEntropyPipeline != nil &&
				nnMetalCategoricalCrossEntropyGradientPipeline != nil &&
				nnMetalMatMulPipeline != nil) {
				nnMetalRuntimeState = NNMetalRuntimeReady;
				status = NNMetalStatusSuccess;
			} else {
				nn_metal_cache_runtime_error();
				nn_metal_release_runtime_resources();
				nnMetalRuntimeState = NNMetalRuntimeFailed;
				status = NNMetalStatusError;
			}
		}
	}

	pthread_mutex_unlock(&nnMetalRuntimeMutex);
	return status;
}

static NNMetalBufferRecord *nn_metal_buffer_record(NNMetalBuffer buffer) {
	return (NNMetalBufferRecord *)buffer;
}

static NNMetalScopeRecord *nn_metal_scope_record(NNMetalScope scope) {
	return (NNMetalScopeRecord *)scope;
}

static id<MTLComputeCommandEncoder> nn_metal_scope_compute_encoder(
	NNMetalScopeRecord *record,
	const char *context
) {
	if (record == NULL || record->commandBuffer == nil) {
		nn_metal_set_error_ns([NSString stringWithFormat:@"%s: nil command buffer", context]);
		return nil;
	}
	if (record->computeEncoder != nil) {
		return record->computeEncoder;
	}
	id<MTLComputeCommandEncoder> encoder = [record->commandBuffer computeCommandEncoder];
	if (encoder == nil) {
		nn_metal_set_error_ns([NSString stringWithFormat:@"%s: create compute encoder returned nil", context]);
		return nil;
	}
	record->computeEncoder = [encoder retain];
	return record->computeEncoder;
}

static void nn_metal_scope_end_compute_encoder(NNMetalScopeRecord *record) {
	if (record == NULL || record->computeEncoder == nil) {
		return;
	}
	[record->computeEncoder endEncoding];
	[record->computeEncoder release];
	record->computeEncoder = nil;
}

static void nn_metal_record_buffer_created(uint64_t bytes) {
	pthread_mutex_lock(&nnMetalResourceMutex);
	nnMetalResources.liveBuffers++;
	nnMetalResources.liveBufferBytes += bytes;
	nnMetalResources.createdBuffers++;
	if (nnMetalResources.liveBuffers > nnMetalResources.peakBuffers) {
		nnMetalResources.peakBuffers = nnMetalResources.liveBuffers;
	}
	if (nnMetalResources.liveBufferBytes > nnMetalResources.peakBufferBytes) {
		nnMetalResources.peakBufferBytes = nnMetalResources.liveBufferBytes;
	}
	pthread_mutex_unlock(&nnMetalResourceMutex);
}

static void nn_metal_record_buffer_released(uint64_t bytes) {
	pthread_mutex_lock(&nnMetalResourceMutex);
	if (nnMetalResources.liveBuffers > 0) {
		nnMetalResources.liveBuffers--;
	}
	if (nnMetalResources.liveBufferBytes >= bytes) {
		nnMetalResources.liveBufferBytes -= bytes;
	} else {
		nnMetalResources.liveBufferBytes = 0;
	}
	nnMetalResources.releasedBuffers++;
	pthread_mutex_unlock(&nnMetalResourceMutex);
}

static void nn_metal_record_scope_created(void) {
	pthread_mutex_lock(&nnMetalResourceMutex);
	nnMetalResources.liveScopes++;
	nnMetalResources.createdScopes++;
	if (nnMetalResources.liveScopes > nnMetalResources.peakScopes) {
		nnMetalResources.peakScopes = nnMetalResources.liveScopes;
	}
	pthread_mutex_unlock(&nnMetalResourceMutex);
}

static void nn_metal_record_scope_released(void) {
	pthread_mutex_lock(&nnMetalResourceMutex);
	if (nnMetalResources.liveScopes > 0) {
		nnMetalResources.liveScopes--;
	}
	nnMetalResources.releasedScopes++;
	pthread_mutex_unlock(&nnMetalResourceMutex);
}

static void nn_metal_record_command_submitted(void) {
	pthread_mutex_lock(&nnMetalResourceMutex);
	nnMetalResources.submittedCommands++;
	pthread_mutex_unlock(&nnMetalResourceMutex);
}

static void nn_metal_record_command_completed(NNMetalScopeRecord *record) {
	if (record->completionRecorded) {
		return;
	}

	record->completionRecorded = 1;
	pthread_mutex_lock(&nnMetalResourceMutex);
	nnMetalResources.completedCommands++;
	pthread_mutex_unlock(&nnMetalResourceMutex);
}

static int nn_metal_scope_completion_status(NNMetalScopeRecord *record, int wait) {
	NSError *error = nil;
	MTLCommandBufferStatus status;

	if (record == NULL || record->commandBuffer == nil) {
		nn_metal_set_error("metal: inspect command scope: nil handle");
		return NNMetalStatusError;
	}
	if (!record->committed) {
		nn_metal_set_error("metal: inspect command scope: command not committed");
		return NNMetalStatusError;
	}

	if (wait) {
		[record->commandBuffer waitUntilCompleted];
	}
	status = [record->commandBuffer status];
	if (status == MTLCommandBufferStatusCompleted) {
		nn_metal_record_command_completed(record);
		if (record->forcedFailure) {
			nn_metal_set_error("metal: execute command scope: injected failure");
			return NNMetalStatusError;
		}
		return NNMetalStatusSuccess;
	}
	if (!wait && (status == MTLCommandBufferStatusCommitted || status == MTLCommandBufferStatusScheduled)) {
		return NNMetalStatusUnavailable;
	}

	nn_metal_record_command_completed(record);
	error = [record->commandBuffer error];
	if (error != nil) {
		nn_metal_set_error_ns([NSString stringWithFormat:@"metal: execute command scope: %@", [error localizedDescription]]);
	} else {
		nn_metal_set_error("metal: execute command scope: command failed");
	}
	return NNMetalStatusError;
}

int nn_metal_runtime_available(void) {
	return nn_metal_initialize();
}

uint64_t nn_metal_max_buffer_length(void) {
	if (nn_metal_initialize() != NNMetalStatusSuccess) {
		return 0;
	}
	return (uint64_t)[nnMetalDevice maxBufferLength];
}

NNMetalBuffer nn_metal_buffer_new(uint64_t bytes) {
	NNMetalBufferRecord *record = NULL;
	id<MTLBuffer> buffer = nil;

	if (bytes == 0 || bytes > (uint64_t)NSUIntegerMax) {
		nn_metal_set_error("metal: allocate buffer: invalid byte length");
		return NULL;
	}
	if (nn_metal_initialize() != NNMetalStatusSuccess) {
		return NULL;
	}
	if (bytes > (uint64_t)[nnMetalDevice maxBufferLength]) {
		nn_metal_set_error("metal: allocate buffer: byte length exceeds device limit");
		return NULL;
	}

	@autoreleasepool {
		buffer = [nnMetalDevice newBufferWithLength:(NSUInteger)bytes options:MTLResourceStorageModeShared];
		if (buffer == nil) {
			nn_metal_set_error("metal: allocate buffer: returned nil");
			return NULL;
		}

		record = calloc(1, sizeof(*record));
		if (record == NULL) {
			[buffer release];
			nn_metal_set_error("metal: allocate buffer record: out of memory");
			return NULL;
		}
		record->value = buffer;
		record->bytes = bytes;
	}

	nn_metal_record_buffer_created(bytes);
	return (NNMetalBuffer)record;
}

int nn_metal_buffer_upload(NNMetalBuffer buffer, const float *values, uint64_t count) {
	NNMetalBufferRecord *record = nn_metal_buffer_record(buffer);
	uint64_t bytes = 0;

	if (record == NULL || record->value == nil || values == NULL) {
		nn_metal_set_error("metal: upload buffer: nil handle or values");
		return NNMetalStatusError;
	}
	if (count > UINT64_MAX / sizeof(float)) {
		nn_metal_set_error("metal: upload buffer: byte length overflow");
		return NNMetalStatusError;
	}
	bytes = count * sizeof(float);
	if (bytes != record->bytes) {
		nn_metal_set_error("metal: upload buffer: length mismatch");
		return NNMetalStatusError;
	}

	@autoreleasepool {
		memcpy([record->value contents], values, (size_t)bytes);
	}
	return NNMetalStatusSuccess;
}

int nn_metal_buffer_download(NNMetalBuffer buffer, float *values, uint64_t count) {
	NNMetalBufferRecord *record = nn_metal_buffer_record(buffer);
	uint64_t bytes = 0;

	if (record == NULL || record->value == nil || values == NULL) {
		nn_metal_set_error("metal: download buffer: nil handle or destination");
		return NNMetalStatusError;
	}
	if (count > UINT64_MAX / sizeof(float)) {
		nn_metal_set_error("metal: download buffer: byte length overflow");
		return NNMetalStatusError;
	}
	bytes = count * sizeof(float);
	if (bytes != record->bytes) {
		nn_metal_set_error("metal: download buffer: length mismatch");
		return NNMetalStatusError;
	}

	@autoreleasepool {
		memcpy(values, [record->value contents], (size_t)bytes);
	}
	return NNMetalStatusSuccess;
}

int nn_metal_buffer_upload_bytes(NNMetalBuffer buffer, const void *values, uint64_t bytes) {
	NNMetalBufferRecord *record = nn_metal_buffer_record(buffer);

	if (record == NULL || record->value == nil || values == NULL) {
		nn_metal_set_error("metal: upload buffer bytes: nil handle or values");
		return NNMetalStatusError;
	}
	if (bytes == 0 || bytes != record->bytes) {
		nn_metal_set_error("metal: upload buffer bytes: length mismatch");
		return NNMetalStatusError;
	}

	@autoreleasepool {
		memcpy([record->value contents], values, (size_t)bytes);
	}
	return NNMetalStatusSuccess;
}

int nn_metal_buffer_download_bytes(NNMetalBuffer buffer, void *values, uint64_t bytes) {
	NNMetalBufferRecord *record = nn_metal_buffer_record(buffer);

	if (record == NULL || record->value == nil || values == NULL) {
		nn_metal_set_error("metal: download buffer bytes: nil handle or destination");
		return NNMetalStatusError;
	}
	if (bytes == 0 || bytes != record->bytes) {
		nn_metal_set_error("metal: download buffer bytes: length mismatch");
		return NNMetalStatusError;
	}

	@autoreleasepool {
		memcpy(values, [record->value contents], (size_t)bytes);
	}
	return NNMetalStatusSuccess;
}

void nn_metal_buffer_release(NNMetalBuffer buffer) {
	NNMetalBufferRecord *record = nn_metal_buffer_record(buffer);

	if (record == NULL) {
		return;
	}

	@autoreleasepool {
		[record->value release];
		record->value = nil;
	}
	nn_metal_record_buffer_released(record->bytes);
	free(record);
}

NNMetalScope nn_metal_scope_new(void) {
	NNMetalScopeRecord *record = NULL;
	id<MTLCommandBuffer> commandBuffer = nil;

	if (nn_metal_initialize() != NNMetalStatusSuccess) {
		return NULL;
	}

	@autoreleasepool {
		commandBuffer = [nnMetalCommandQueue commandBuffer];
		if (commandBuffer == nil) {
			nn_metal_set_error("metal: create command scope: returned nil command buffer");
			return NULL;
		}

		record = calloc(1, sizeof(*record));
		if (record == NULL) {
			nn_metal_set_error("metal: allocate command scope record: out of memory");
			return NULL;
		}
		record->commandBuffer = [commandBuffer retain];
		record->retainedResources = [[NSMutableArray alloc] init];
		if (record->retainedResources == nil) {
			[record->commandBuffer release];
			free(record);
			nn_metal_set_error("metal: allocate command scope resources: returned nil");
			return NULL;
		}
	}

	nn_metal_record_scope_created();
	return (NNMetalScope)record;
}

int nn_metal_scope_encode_copy(
	NNMetalScope scope,
	NNMetalBuffer source,
	NNMetalBuffer destination,
	uint64_t bytes
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *sourceRecord = nn_metal_buffer_record(source);
	NNMetalBufferRecord *destinationRecord = nn_metal_buffer_record(destination);
	id<MTLBlitCommandEncoder> encoder = nil;

	if (scopeRecord == NULL || sourceRecord == NULL || destinationRecord == NULL) {
		nn_metal_set_error("metal: encode copy: nil handle");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || bytes == 0 || bytes > sourceRecord->bytes || bytes > destinationRecord->bytes) {
		nn_metal_set_error("metal: encode copy: invalid state or byte length");
		return NNMetalStatusError;
	}

	@autoreleasepool {
		nn_metal_scope_end_compute_encoder(scopeRecord);
		encoder = [scopeRecord->commandBuffer blitCommandEncoder];
		if (encoder == nil) {
			nn_metal_set_error("metal: encode copy: create blit encoder returned nil");
			return NNMetalStatusError;
		}
		[encoder copyFromBuffer:sourceRecord->value sourceOffset:0 toBuffer:destinationRecord->value destinationOffset:0 size:(NSUInteger)bytes];
		[encoder endEncoding];
		[scopeRecord->retainedResources addObject:sourceRecord->value];
		[scopeRecord->retainedResources addObject:destinationRecord->value];
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_gather_rows(
	NNMetalScope scope,
	NNMetalBuffer source,
	NNMetalBuffer destination,
	uint64_t rowBytes,
	const int64_t *rows,
	uint64_t count
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *sourceRecord = nn_metal_buffer_record(source);
	NNMetalBufferRecord *destinationRecord = nn_metal_buffer_record(destination);

	if (scopeRecord == NULL || sourceRecord == NULL || destinationRecord == NULL || rows == NULL) {
		nn_metal_set_error("metal: encode gather rows: nil handle or indices");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || sourceRecord == destinationRecord || rowBytes == 0 ||
		rowBytes % sizeof(uint16_t) != 0 || sourceRecord->bytes % rowBytes != 0 ||
		count == 0 || destinationRecord->bytes % rowBytes != 0 || destinationRecord->bytes / rowBytes != count) {
		nn_metal_set_error("metal: encode gather rows: invalid state or row size");
		return NNMetalStatusError;
	}
	uint64_t sourceRows = sourceRecord->bytes / rowBytes;
	for (uint64_t i = 0; i < count; i++) {
		if (rows[i] < 0 || (uint64_t)rows[i] >= sourceRows) {
			nn_metal_set_error("metal: encode gather rows: row index outside source");
			return NNMetalStatusError;
		}
	}

	@autoreleasepool {
		nn_metal_scope_end_compute_encoder(scopeRecord);
		id<MTLBlitCommandEncoder> encoder = [scopeRecord->commandBuffer blitCommandEncoder];
		if (encoder == nil) {
			nn_metal_set_error("metal: encode gather rows: create blit encoder returned nil");
			return NNMetalStatusError;
		}
		for (uint64_t i = 0; i < count; i++) {
			[encoder copyFromBuffer:sourceRecord->value sourceOffset:(NSUInteger)((uint64_t)rows[i] * rowBytes)
				toBuffer:destinationRecord->value destinationOffset:(NSUInteger)(i * rowBytes) size:(NSUInteger)rowBytes];
		}
		[encoder endEncoding];
		[scopeRecord->retainedResources addObject:sourceRecord->value];
		[scopeRecord->retainedResources addObject:destinationRecord->value];
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_gather_rows_mixed(
	NNMetalScope scope,
	NNMetalBuffer source,
	NNMetalBuffer destination,
	uint64_t columns,
	const int64_t *rows,
	uint64_t count,
	uint32_t sourceDType
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *sourceRecord = nn_metal_buffer_record(source);
	NNMetalBufferRecord *destinationRecord = nn_metal_buffer_record(destination);

	if (scopeRecord == NULL || sourceRecord == NULL || destinationRecord == NULL || rows == NULL) {
		nn_metal_set_error("metal: encode mixed gather rows: nil handle or indices");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || sourceRecord == destinationRecord ||
		columns == 0 || columns > UINT32_MAX || count == 0 ||
		(sourceDType != NNMetalWeightFloat16 && sourceDType != NNMetalWeightBFloat16 &&
		 sourceDType != NNMetalWeightQ8_0 && sourceDType != NNMetalWeightQ4_0 &&
		 sourceDType != NNMetalWeightQ4_1)) {
		nn_metal_set_error("metal: encode mixed gather rows: invalid state, dtype, or dimensions");
		return NNMetalStatusError;
	}
	uint64_t srcRowBytes = 0;
	NSUInteger pipelineIndex = 0;
	switch (sourceDType) {
	case NNMetalWeightFloat16:
		srcRowBytes = columns * sizeof(uint16_t);
		pipelineIndex = NNMetalTensorGatherRowsFloat16ToFloat32;
		break;
	case NNMetalWeightBFloat16:
		srcRowBytes = columns * sizeof(uint16_t);
		pipelineIndex = NNMetalTensorGatherRowsBFloat16ToFloat32;
		break;
	case NNMetalWeightQ8_0:
		if (columns % 32 != 0) {
			nn_metal_set_error("metal: encode mixed gather rows: Q8_0 columns must be a multiple of 32");
			return NNMetalStatusError;
		}
		srcRowBytes = (columns / 32) * 34;
		pipelineIndex = NNMetalTensorGatherRowsQ8_0ToFloat32;
		break;
	case NNMetalWeightQ4_0:
		if (columns % 32 != 0) {
			nn_metal_set_error("metal: encode mixed gather rows: Q4_0 columns must be a multiple of 32");
			return NNMetalStatusError;
		}
		srcRowBytes = (columns / 32) * 18;
		pipelineIndex = NNMetalTensorGatherRowsQ4_0ToFloat32;
		break;
	case NNMetalWeightQ4_1:
		if (columns % 32 != 0) {
			nn_metal_set_error("metal: encode mixed gather rows: Q4_1 columns must be a multiple of 32");
			return NNMetalStatusError;
		}
		srcRowBytes = (columns / 32) * 20;
		pipelineIndex = NNMetalTensorGatherRowsQ4_1ToFloat32;
		break;
	default:
		nn_metal_set_error("metal: encode mixed gather rows: unsupported dtype");
		return NNMetalStatusError;
	}
	uint64_t dstRowBytes = columns * sizeof(float);
	if (sourceRecord->bytes % srcRowBytes != 0 ||
		destinationRecord->bytes % dstRowBytes != 0 ||
		destinationRecord->bytes / dstRowBytes != count) {
		nn_metal_set_error("metal: encode mixed gather rows: buffer length mismatch");
		return NNMetalStatusError;
	}
	uint64_t sourceRows = sourceRecord->bytes / srcRowBytes;
	for (uint64_t i = 0; i < count; i++) {
		if (rows[i] < 0 || (uint64_t)rows[i] >= sourceRows) {
			nn_metal_set_error("metal: encode mixed gather rows: row index outside source");
			return NNMetalStatusError;
		}
	}

	pthread_once(&nnMetalAttentionMathOnce, nn_metal_initialize_attention_math);
	id<MTLComputePipelineState> pipeline = nnMetalAttentionMathPipelines[pipelineIndex];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalAttentionMathError);
		return NNMetalStatusError;
	}

	const uint64_t maxChunkRows = 512; // 512 * sizeof(uint64_t) == 4096 bytes (Metal setBytes limit).
	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode mixed gather rows");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:sourceRecord->value offset:0 atIndex:0];
		NSUInteger threadWidth = MIN((NSUInteger)256, [pipeline maxTotalThreadsPerThreadgroup]);
		if ((NSUInteger)columns < threadWidth) {
			threadWidth = (NSUInteger)columns;
		}
		for (uint64_t offset = 0; offset < count; offset += maxChunkRows) {
			uint64_t chunk = count - offset;
			if (chunk > maxChunkRows) {
				chunk = maxChunkRows;
			}
			uint32_t params[2] = { (uint32_t)columns, (uint32_t)chunk };
			[encoder setBuffer:destinationRecord->value offset:(NSUInteger)(offset * dstRowBytes) atIndex:1];
			[encoder setBytes:params length:sizeof(params) atIndex:2];
			[encoder setBytes:(rows + offset) length:(NSUInteger)(chunk * sizeof(uint64_t)) atIndex:3];
			[encoder dispatchThreads:MTLSizeMake((NSUInteger)columns, (NSUInteger)chunk, 1)
				threadsPerThreadgroup:MTLSizeMake(threadWidth, 1, 1)];
		}
		[scopeRecord->retainedResources addObject:sourceRecord->value];
		[scopeRecord->retainedResources addObject:destinationRecord->value];
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_fill(
	NNMetalScope scope,
	NNMetalBuffer buffer,
	float value,
	uint64_t count
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *bufferRecord = nn_metal_buffer_record(buffer);
	id<MTLComputeCommandEncoder> encoder = nil;
	NSUInteger threadWidth = 0;
	NSUInteger groupCount = 0;
	uint32_t shaderCount = 0;

	if (scopeRecord == NULL || bufferRecord == NULL) {
		nn_metal_set_error("metal: encode fill: nil handle");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || count == 0 || count > UINT32_MAX || count * sizeof(float) != bufferRecord->bytes) {
		nn_metal_set_error("metal: encode fill: invalid state or element count");
		return NNMetalStatusError;
	}

	@autoreleasepool {
		encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode fill");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		shaderCount = (uint32_t)count;
		threadWidth = MIN((NSUInteger)256, [nnMetalFillPipeline maxTotalThreadsPerThreadgroup]);
		groupCount = ((NSUInteger)count + threadWidth - 1) / threadWidth;
		[encoder setComputePipelineState:nnMetalFillPipeline];
		[encoder setBuffer:bufferRecord->value offset:0 atIndex:0];
		[encoder setBytes:&value length:sizeof(value) atIndex:1];
		[encoder setBytes:&shaderCount length:sizeof(shaderCount) atIndex:2];
		[encoder dispatchThreadgroups:MTLSizeMake(groupCount, 1, 1) threadsPerThreadgroup:MTLSizeMake(threadWidth, 1, 1)];
		[scopeRecord->retainedResources addObject:bufferRecord->value];
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_tensor_elementwise(
	NNMetalScope scope,
	NNMetalBuffer left,
	NNMetalBuffer right,
	NNMetalBuffer result,
	uint32_t count,
	uint32_t operation
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *leftRecord = nn_metal_buffer_record(left);
	NNMetalBufferRecord *rightRecord = nn_metal_buffer_record(right);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);
	uint64_t bytes = (uint64_t)count * sizeof(float);

	if (scopeRecord == NULL || leftRecord == NULL || resultRecord == NULL ||
		(rightRecord == NULL) != nn_metal_tensor_elementwise_is_unary(operation)) {
		nn_metal_set_error("metal: encode tensor elementwise operation: invalid handles");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || operation >= NNMetalTensorClip ||
		count == 0 || bytes != leftRecord->bytes || bytes != resultRecord->bytes ||
		(rightRecord != NULL && bytes != rightRecord->bytes) ||
		leftRecord == resultRecord || rightRecord == resultRecord) {
		nn_metal_set_error("metal: encode tensor elementwise operation: invalid state, operation or buffer length");
		return NNMetalStatusError;
	}

	pthread_once(&nnMetalTensorElementwiseOnce, nn_metal_initialize_tensor_elementwise);
	id<MTLComputePipelineState> pipeline = nnMetalTensorElementwisePipelines[operation];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalTensorElementwiseError);
		return NNMetalStatusError;
	}

	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode tensor elementwise operation");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:leftRecord->value offset:0 atIndex:0];
		if (rightRecord != NULL) {
			[encoder setBuffer:rightRecord->value offset:0 atIndex:1];
		}
		[encoder setBuffer:resultRecord->value offset:0 atIndex:2];
		NSUInteger threadWidth = MIN((NSUInteger)256, [pipeline maxTotalThreadsPerThreadgroup]);
		[encoder dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(threadWidth, 1, 1)];
		[scopeRecord->retainedResources addObject:leftRecord->value];
		if (rightRecord != NULL) {
			[scopeRecord->retainedResources addObject:rightRecord->value];
		}
		[scopeRecord->retainedResources addObject:resultRecord->value];
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_tensor_elementwise_f16(
	NNMetalScope scope,
	NNMetalBuffer left,
	NNMetalBuffer right,
	NNMetalBuffer result,
	uint32_t count,
	uint32_t operation
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *leftRecord = nn_metal_buffer_record(left);
	NNMetalBufferRecord *rightRecord = nn_metal_buffer_record(right);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);
	uint64_t bytes = (uint64_t)count * sizeof(uint16_t);
	int isUnary = (operation == NNMetalTensorReLU);

	if (scopeRecord == NULL || leftRecord == NULL || resultRecord == NULL ||
		(operation != NNMetalTensorAdd && operation != NNMetalTensorReLU) ||
		(rightRecord == NULL) != isUnary) {
		nn_metal_set_error("metal: encode tensor elementwise f16: invalid handles or operation");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || count == 0 ||
		bytes != leftRecord->bytes || bytes != resultRecord->bytes ||
		(rightRecord != NULL && bytes != rightRecord->bytes) ||
		leftRecord == resultRecord || rightRecord == resultRecord) {
		nn_metal_set_error("metal: encode tensor elementwise f16: invalid state, alias or buffer length");
		return NNMetalStatusError;
	}

	pthread_once(&nnMetalTensorElementwiseOnce, nn_metal_initialize_tensor_elementwise);
	int useVec4 = (count % 4u == 0u);
	NNMetalTensorElementwiseOperation pipelineIdx;
	if (operation == NNMetalTensorAdd) {
		pipelineIdx = useVec4 ? NNMetalTensorAddF16Vec4 : NNMetalTensorAddF16;
	} else {
		pipelineIdx = useVec4 ? NNMetalTensorReLUF16Vec4 : NNMetalTensorReLUF16;
	}
	id<MTLComputePipelineState> pipeline = nnMetalTensorElementwisePipelines[pipelineIdx];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalTensorElementwiseError);
		return NNMetalStatusError;
	}

	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode tensor elementwise f16");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		uint32_t threads = useVec4 ? (count / 4u) : count;
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:leftRecord->value offset:0 atIndex:0];
		if (rightRecord != NULL) {
			[encoder setBuffer:rightRecord->value offset:0 atIndex:1];
		}
		[encoder setBuffer:resultRecord->value offset:0 atIndex:2];
		NSUInteger threadWidth = MIN((NSUInteger)256, [pipeline maxTotalThreadsPerThreadgroup]);
		[encoder dispatchThreads:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(threadWidth, 1, 1)];
		[scopeRecord->retainedResources addObject:leftRecord->value];
		if (rightRecord != NULL) {
			[scopeRecord->retainedResources addObject:rightRecord->value];
		}
		[scopeRecord->retainedResources addObject:resultRecord->value];
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_tensor_cast(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer result,
	uint32_t count,
	uint32_t srcDType,
	uint32_t dstDType
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *inputRecord = nn_metal_buffer_record(input);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);

	if (scopeRecord == NULL || inputRecord == NULL || resultRecord == NULL) {
		nn_metal_set_error("metal: encode tensor cast: invalid handles");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || count == 0 || inputRecord == resultRecord ||
		srcDType > 2u || dstDType > 2u || srcDType == dstDType) {
		nn_metal_set_error("metal: encode tensor cast: invalid state, alias or dtype pair");
		return NNMetalStatusError;
	}
	uint64_t srcElemBytes = (srcDType == 0u) ? sizeof(float) : sizeof(uint16_t);
	uint64_t dstElemBytes = (dstDType == 0u) ? sizeof(float) : sizeof(uint16_t);
	if ((uint64_t)count * srcElemBytes != inputRecord->bytes ||
		(uint64_t)count * dstElemBytes != resultRecord->bytes) {
		nn_metal_set_error("metal: encode tensor cast: buffer length mismatch");
		return NNMetalStatusError;
	}

	pthread_once(&nnMetalTensorCastOnce, nn_metal_initialize_tensor_cast);
	int useVec4 = (count % 4u == 0u);
	NNMetalTensorCastPipeline pipelineIdx;
	if (srcDType == 0u && dstDType == 1u) {
		pipelineIdx = useVec4 ? NNMetalTensorCastF32ToF16Vec4 : NNMetalTensorCastF32ToF16;
	} else if (srcDType == 1u && dstDType == 0u) {
		pipelineIdx = useVec4 ? NNMetalTensorCastF16ToF32Vec4 : NNMetalTensorCastF16ToF32;
	} else if (srcDType == 0u && dstDType == 2u) {
		pipelineIdx = useVec4 ? NNMetalTensorCastF32ToBF16Vec4 : NNMetalTensorCastF32ToBF16;
	} else if (srcDType == 2u && dstDType == 0u) {
		pipelineIdx = useVec4 ? NNMetalTensorCastBF16ToF32Vec4 : NNMetalTensorCastBF16ToF32;
	} else if (srcDType == 1u && dstDType == 2u) {
		pipelineIdx = useVec4 ? NNMetalTensorCastF16ToBF16Vec4 : NNMetalTensorCastF16ToBF16;
	} else {
		pipelineIdx = useVec4 ? NNMetalTensorCastBF16ToF16Vec4 : NNMetalTensorCastBF16ToF16;
	}
	id<MTLComputePipelineState> pipeline = nnMetalTensorCastPipelines[pipelineIdx];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalTensorCastError);
		return NNMetalStatusError;
	}

	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode tensor cast");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		uint32_t threads = useVec4 ? (count / 4u) : count;
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:inputRecord->value offset:0 atIndex:0];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:1];
		NSUInteger threadWidth = MIN((NSUInteger)256, [pipeline maxTotalThreadsPerThreadgroup]);
		[encoder dispatchThreads:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(threadWidth, 1, 1)];
		[scopeRecord->retainedResources addObject:inputRecord->value];
		[scopeRecord->retainedResources addObject:resultRecord->value];
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_tensor_clip(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer result,
	float minVal,
	float maxVal,
	uint32_t count
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *inputRecord = nn_metal_buffer_record(input);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);
	uint64_t bytes = (uint64_t)count * sizeof(float);

	if (scopeRecord == NULL || inputRecord == NULL || resultRecord == NULL) {
		nn_metal_set_error("metal: encode tensor clip: invalid handles");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || count == 0 || inputRecord == resultRecord ||
		bytes != inputRecord->bytes || bytes != resultRecord->bytes ||
		isnan(minVal) || isnan(maxVal) || minVal > maxVal) {
		nn_metal_set_error("metal: encode tensor clip: invalid state, bounds, alias or buffer length");
		return NNMetalStatusError;
	}

	pthread_once(&nnMetalTensorElementwiseOnce, nn_metal_initialize_tensor_elementwise);
	id<MTLComputePipelineState> pipeline = nnMetalTensorElementwisePipelines[NNMetalTensorClip];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalTensorElementwiseError);
		return NNMetalStatusError;
	}

	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode tensor clip");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:inputRecord->value offset:0 atIndex:0];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:1];
		[encoder setBytes:&minVal length:sizeof(minVal) atIndex:2];
		[encoder setBytes:&maxVal length:sizeof(maxVal) atIndex:3];
		NSUInteger threadWidth = MIN((NSUInteger)256, [pipeline maxTotalThreadsPerThreadgroup]);
		[encoder dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(threadWidth, 1, 1)];
		[scopeRecord->retainedResources addObject:inputRecord->value];
		[scopeRecord->retainedResources addObject:resultRecord->value];
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_tensor_clip_f16(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer result,
	float minVal,
	float maxVal,
	uint32_t count
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *inputRecord = nn_metal_buffer_record(input);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);
	uint64_t bytes = (uint64_t)count * sizeof(uint16_t);

	if (scopeRecord == NULL || inputRecord == NULL || resultRecord == NULL) {
		nn_metal_set_error("metal: encode tensor clip f16: invalid handles");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || count == 0 || inputRecord == resultRecord ||
		bytes != inputRecord->bytes || bytes != resultRecord->bytes ||
		isnan(minVal) || isnan(maxVal) || minVal > maxVal) {
		nn_metal_set_error("metal: encode tensor clip f16: invalid state, bounds, alias or buffer length");
		return NNMetalStatusError;
	}

	pthread_once(&nnMetalTensorElementwiseOnce, nn_metal_initialize_tensor_elementwise);
	int useVec4 = (count % 4u == 0u);
	id<MTLComputePipelineState> pipeline = nnMetalTensorElementwisePipelines[useVec4 ? NNMetalTensorClipF16Vec4 : NNMetalTensorClipF16];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalTensorElementwiseError);
		return NNMetalStatusError;
	}

	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode tensor clip f16");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		uint32_t threads = useVec4 ? (count / 4u) : count;
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:inputRecord->value offset:0 atIndex:0];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:1];
		[encoder setBytes:&minVal length:sizeof(minVal) atIndex:2];
		[encoder setBytes:&maxVal length:sizeof(maxVal) atIndex:3];
		NSUInteger threadWidth = MIN((NSUInteger)256, [pipeline maxTotalThreadsPerThreadgroup]);
		[encoder dispatchThreads:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(threadWidth, 1, 1)];
		[scopeRecord->retainedResources addObject:inputRecord->value];
		[scopeRecord->retainedResources addObject:resultRecord->value];
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_tensor_leaky_relu(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer result,
	float alpha,
	uint32_t count
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *inputRecord = nn_metal_buffer_record(input);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);
	uint64_t bytes = (uint64_t)count * sizeof(float);

	if (scopeRecord == NULL || inputRecord == NULL || resultRecord == NULL) {
		nn_metal_set_error("metal: encode tensor leaky relu: invalid handles");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || count == 0 || inputRecord == resultRecord ||
		bytes != inputRecord->bytes || bytes != resultRecord->bytes ||
		!isfinite(alpha)) {
		nn_metal_set_error("metal: encode tensor leaky relu: invalid state, alpha, alias or buffer length");
		return NNMetalStatusError;
	}

	pthread_once(&nnMetalTensorElementwiseOnce, nn_metal_initialize_tensor_elementwise);
	id<MTLComputePipelineState> pipeline = nnMetalTensorElementwisePipelines[NNMetalTensorLeakyReLU];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalTensorElementwiseError);
		return NNMetalStatusError;
	}

	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode tensor leaky relu");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:inputRecord->value offset:0 atIndex:0];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:1];
		[encoder setBytes:&alpha length:sizeof(alpha) atIndex:2];
		NSUInteger threadWidth = MIN((NSUInteger)256, [pipeline maxTotalThreadsPerThreadgroup]);
		[encoder dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(threadWidth, 1, 1)];
		[scopeRecord->retainedResources addObject:inputRecord->value];
		[scopeRecord->retainedResources addObject:resultRecord->value];
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_tensor_leaky_relu_f16(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer result,
	float alpha,
	uint32_t count
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *inputRecord = nn_metal_buffer_record(input);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);
	uint64_t bytes = (uint64_t)count * sizeof(uint16_t);

	if (scopeRecord == NULL || inputRecord == NULL || resultRecord == NULL) {
		nn_metal_set_error("metal: encode tensor leaky relu f16: invalid handles");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || count == 0 || inputRecord == resultRecord ||
		bytes != inputRecord->bytes || bytes != resultRecord->bytes ||
		!isfinite(alpha)) {
		nn_metal_set_error("metal: encode tensor leaky relu f16: invalid state, alpha, alias or buffer length");
		return NNMetalStatusError;
	}

	pthread_once(&nnMetalTensorElementwiseOnce, nn_metal_initialize_tensor_elementwise);
	int useVec4 = (count % 4u == 0u);
	id<MTLComputePipelineState> pipeline = nnMetalTensorElementwisePipelines[useVec4 ? NNMetalTensorLeakyReLUF16Vec4 : NNMetalTensorLeakyReLUF16];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalTensorElementwiseError);
		return NNMetalStatusError;
	}

	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode tensor leaky relu f16");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		uint32_t threads = useVec4 ? (count / 4u) : count;
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:inputRecord->value offset:0 atIndex:0];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:1];
		[encoder setBytes:&alpha length:sizeof(alpha) atIndex:2];
		NSUInteger threadWidth = MIN((NSUInteger)256, [pipeline maxTotalThreadsPerThreadgroup]);
		[encoder dispatchThreads:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(threadWidth, 1, 1)];
		[scopeRecord->retainedResources addObject:inputRecord->value];
		[scopeRecord->retainedResources addObject:resultRecord->value];
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_tensor_scale(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer result,
	float scale,
	uint32_t count
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *inputRecord = nn_metal_buffer_record(input);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);
	uint64_t bytes = (uint64_t)count * sizeof(float);

	if (scopeRecord == NULL || inputRecord == NULL || resultRecord == NULL) {
		nn_metal_set_error("metal: encode tensor scale: invalid handles");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || count == 0 || inputRecord == resultRecord ||
		bytes != inputRecord->bytes || bytes != resultRecord->bytes) {
		nn_metal_set_error("metal: encode tensor scale: invalid state, alias or buffer length");
		return NNMetalStatusError;
	}

	pthread_once(&nnMetalTensorBroadcastOnce, nn_metal_initialize_tensor_broadcast);
	id<MTLComputePipelineState> pipeline = nnMetalTensorBroadcastPipelines[NNMetalTensorScale];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalTensorBroadcastError);
		return NNMetalStatusError;
	}

	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode tensor scale");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:inputRecord->value offset:0 atIndex:0];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:1];
		[encoder setBytes:&scale length:sizeof(scale) atIndex:2];
		NSUInteger threadWidth = MIN((NSUInteger)256, [pipeline maxTotalThreadsPerThreadgroup]);
		[encoder dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(threadWidth, 1, 1)];
		[scopeRecord->retainedResources addObject:inputRecord->value];
		[scopeRecord->retainedResources addObject:resultRecord->value];
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_tensor_broadcast(
	NNMetalScope scope,
	NNMetalBuffer left,
	NNMetalBuffer right,
	NNMetalBuffer result,
	NNMetalBroadcastParams params
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *leftRecord = nn_metal_buffer_record(left);
	NNMetalBufferRecord *rightRecord = nn_metal_buffer_record(right);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);

	if (scopeRecord == NULL || leftRecord == NULL || rightRecord == NULL || resultRecord == NULL) {
		nn_metal_set_error("metal: encode tensor broadcast: invalid handles");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || leftRecord == resultRecord || rightRecord == resultRecord ||
		params.op > 3u || params.rank == 0u || params.rank > 6u || params.count == 0u) {
		nn_metal_set_error("metal: encode tensor broadcast: invalid state, operation, alias or rank");
		return NNMetalStatusError;
	}
	uint64_t outBytes = (uint64_t)params.count * sizeof(float);
	if (outBytes != resultRecord->bytes ||
		leftRecord->bytes == 0 || (leftRecord->bytes % sizeof(float)) != 0 ||
		rightRecord->bytes == 0 || (rightRecord->bytes % sizeof(float)) != 0) {
		nn_metal_set_error("metal: encode tensor broadcast: buffer length mismatch");
		return NNMetalStatusError;
	}
	uint64_t leftCount = leftRecord->bytes / sizeof(float);
	uint64_t rightCount = rightRecord->bytes / sizeof(float);
	uint64_t product = 1;
	uint64_t maxLeft = 0;
	uint64_t maxRight = 0;
	for (uint32_t d = 0; d < params.rank; d++) {
		if (params.dims[d] == 0u) {
			nn_metal_set_error("metal: encode tensor broadcast: zero dimension");
			return NNMetalStatusError;
		}
		product *= (uint64_t)params.dims[d];
		if (product > UINT32_MAX) {
			nn_metal_set_error("metal: encode tensor broadcast: element count exceeds uint32");
			return NNMetalStatusError;
		}
		maxLeft += (uint64_t)(params.dims[d] - 1u) * (uint64_t)params.leftStrides[d];
		maxRight += (uint64_t)(params.dims[d] - 1u) * (uint64_t)params.rightStrides[d];
	}
	if (product != (uint64_t)params.count || maxLeft >= leftCount || maxRight >= rightCount) {
		nn_metal_set_error("metal: encode tensor broadcast: strides exceed input buffer length");
		return NNMetalStatusError;
	}

	pthread_once(&nnMetalTensorBroadcastOnce, nn_metal_initialize_tensor_broadcast);
	NSUInteger pipelineIndex = NNMetalTensorBroadcastGeneral;
	if (params.rank == 1u && (params.leftStrides[0] == 0u || params.rightStrides[0] == 0u)) {
		if (params.leftStrides[0] == 1u && params.rightStrides[0] == 0u) {
			params.mode = 0u;
			pipelineIndex = NNMetalTensorBroadcastScalar;
		} else if (params.leftStrides[0] == 0u && params.rightStrides[0] == 1u) {
			params.mode = 1u;
			pipelineIndex = NNMetalTensorBroadcastScalar;
		} else if (params.leftStrides[0] == 0u && params.rightStrides[0] == 0u) {
			params.mode = 2u;
			pipelineIndex = NNMetalTensorBroadcastScalar;
		}
	} else if (params.rank == 2u) {
		uint32_t cols = params.dims[1];
		if (params.leftStrides[0] == cols && params.leftStrides[1] == 1u &&
			params.rightStrides[0] == 0u && params.rightStrides[1] == 1u) {
			params.mode = 0u;
			pipelineIndex = NNMetalTensorBroadcastLastAxis;
		} else if (params.rightStrides[0] == cols && params.rightStrides[1] == 1u &&
			params.leftStrides[0] == 0u && params.leftStrides[1] == 1u) {
			params.mode = 1u;
			pipelineIndex = NNMetalTensorBroadcastLastAxis;
		}
	}

	id<MTLComputePipelineState> pipeline = nnMetalTensorBroadcastPipelines[pipelineIndex];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalTensorBroadcastError);
		return NNMetalStatusError;
	}

	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode tensor broadcast");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:leftRecord->value offset:0 atIndex:0];
		[encoder setBuffer:rightRecord->value offset:0 atIndex:1];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:2];
		[encoder setBytes:&params length:sizeof(params) atIndex:3];
		NSUInteger maxThreads = MIN((NSUInteger)256, [pipeline maxTotalThreadsPerThreadgroup]);
		if (pipelineIndex == NNMetalTensorBroadcastLastAxis) {
			NSUInteger rows = (NSUInteger)params.dims[0];
			NSUInteger cols = (NSUInteger)params.dims[1];
			NSUInteger tgX = MIN(cols, maxThreads);
			NSUInteger tgY = MIN(rows, MAX((NSUInteger)1, maxThreads / tgX));
			[encoder dispatchThreads:MTLSizeMake(cols, rows, 1) threadsPerThreadgroup:MTLSizeMake(tgX, tgY, 1)];
		} else {
			[encoder dispatchThreads:MTLSizeMake(params.count, 1, 1) threadsPerThreadgroup:MTLSizeMake(maxThreads, 1, 1)];
		}
		[scopeRecord->retainedResources addObject:leftRecord->value];
		[scopeRecord->retainedResources addObject:rightRecord->value];
		[scopeRecord->retainedResources addObject:resultRecord->value];
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_tensor_softmax(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer result,
	uint32_t outer,
	uint32_t axisSize,
	uint32_t inner
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *inputRecord = nn_metal_buffer_record(input);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);

	if (scopeRecord == NULL || inputRecord == NULL || resultRecord == NULL) {
		nn_metal_set_error("metal: encode tensor softmax: invalid handles");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || inputRecord == resultRecord ||
		outer == 0 || axisSize == 0 || inner == 0) {
		nn_metal_set_error("metal: encode tensor softmax: invalid state, alias or dimensions");
		return NNMetalStatusError;
	}
	uint64_t total = (uint64_t)outer * (uint64_t)axisSize;
	if (total > UINT32_MAX) {
		nn_metal_set_error("metal: encode tensor softmax: element count exceeds uint32");
		return NNMetalStatusError;
	}
	total *= (uint64_t)inner;
	if (total > UINT32_MAX) {
		nn_metal_set_error("metal: encode tensor softmax: element count exceeds uint32");
		return NNMetalStatusError;
	}
	uint64_t bytes = total * sizeof(float);
	if (bytes != inputRecord->bytes || bytes != resultRecord->bytes) {
		nn_metal_set_error("metal: encode tensor softmax: buffer length mismatch");
		return NNMetalStatusError;
	}

	pthread_once(&nnMetalTensorSoftmaxOnce, nn_metal_initialize_tensor_softmax);
	NSUInteger pipelineIndex = (inner == 1) ? NNMetalTensorSoftmaxLastAxis : NNMetalTensorSoftmaxStrided;
	id<MTLComputePipelineState> pipeline = nnMetalTensorSoftmaxPipelines[pipelineIndex];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalTensorSoftmaxError);
		return NNMetalStatusError;
	}

	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode tensor softmax");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:inputRecord->value offset:0 atIndex:0];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:1];
		if (inner == 1) {
			uint32_t params[1] = { axisSize };
			[encoder setBytes:params length:sizeof(params) atIndex:2];
			NSUInteger tgSize = 256;
			if (axisSize <= 32) {
				tgSize = 32;
			} else if (axisSize <= 64) {
				tgSize = 64;
			} else if (axisSize <= 128) {
				tgSize = 128;
			}
			tgSize = MIN(tgSize, [pipeline maxTotalThreadsPerThreadgroup]);
			[encoder dispatchThreadgroups:MTLSizeMake(outer, 1, 1) threadsPerThreadgroup:MTLSizeMake(tgSize, 1, 1)];
		} else {
			uint32_t params[3] = { outer, axisSize, inner };
			[encoder setBytes:params length:sizeof(params) atIndex:2];
			NSUInteger totalSlices = (NSUInteger)outer * (NSUInteger)inner;
			NSUInteger threadWidth = MIN((NSUInteger)256, [pipeline maxTotalThreadsPerThreadgroup]);
			[encoder dispatchThreads:MTLSizeMake(totalSlices, 1, 1) threadsPerThreadgroup:MTLSizeMake(threadWidth, 1, 1)];
		}
		[scopeRecord->retainedResources addObject:inputRecord->value];
		[scopeRecord->retainedResources addObject:resultRecord->value];
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_tensor_layernorm(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer weight,
	NNMetalBuffer bias,
	NNMetalBuffer result,
	uint32_t rows,
	uint32_t width,
	float epsilon,
	uint32_t weightDType,
	uint32_t biasDType
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *inputRecord = nn_metal_buffer_record(input);
	NNMetalBufferRecord *weightRecord = nn_metal_buffer_record(weight);
	NNMetalBufferRecord *biasRecord = nn_metal_buffer_record(bias);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);

	if (scopeRecord == NULL || inputRecord == NULL || weightRecord == NULL || resultRecord == NULL) {
		nn_metal_set_error("metal: encode tensor LayerNorm: invalid handles");
		return NNMetalStatusError;
	}
	if (bias != NULL && biasRecord == NULL) {
		nn_metal_set_error("metal: encode tensor LayerNorm: invalid bias handle");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || rows == 0 || width == 0 ||
		!(epsilon > 0.0f && epsilon <= FLT_MAX) ||
		weightDType > 2 || (biasRecord != NULL && biasDType > 2) ||
		inputRecord == resultRecord || weightRecord == resultRecord ||
		(biasRecord != NULL && biasRecord == resultRecord)) {
		nn_metal_set_error("metal: encode tensor LayerNorm: invalid state, alias, dimensions, epsilon or dtype");
		return NNMetalStatusError;
	}
	uint64_t total = (uint64_t)rows * (uint64_t)width;
	if (total > UINT32_MAX) {
		nn_metal_set_error("metal: encode tensor LayerNorm: element count exceeds uint32");
		return NNMetalStatusError;
	}
	uint64_t bytes = total * sizeof(float);
	if (bytes != inputRecord->bytes || bytes != resultRecord->bytes) {
		nn_metal_set_error("metal: encode tensor LayerNorm: input or destination buffer length mismatch");
		return NNMetalStatusError;
	}
	uint64_t weightElemBytes = (weightDType == 0) ? sizeof(float) : sizeof(uint16_t);
	if ((uint64_t)width * weightElemBytes != weightRecord->bytes) {
		nn_metal_set_error("metal: encode tensor LayerNorm: weight buffer length mismatch");
		return NNMetalStatusError;
	}
	if (biasRecord != NULL) {
		uint64_t biasElemBytes = (biasDType == 0) ? sizeof(float) : sizeof(uint16_t);
		if ((uint64_t)width * biasElemBytes != biasRecord->bytes) {
			nn_metal_set_error("metal: encode tensor LayerNorm: bias buffer length mismatch");
			return NNMetalStatusError;
		}
	}

	pthread_once(&nnMetalTensorLayerNormOnce, nn_metal_initialize_tensor_layernorm);
	id<MTLComputePipelineState> pipeline = nnMetalTensorLayerNormPipeline;
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalTensorLayerNormError);
		return NNMetalStatusError;
	}

	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode tensor LayerNorm");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		uint32_t epsilonBits = 0;
		memcpy(&epsilonBits, &epsilon, sizeof(epsilonBits));
		uint32_t hasBias = (biasRecord != NULL) ? 1u : 0u;
		uint32_t params[5] = { width, epsilonBits, weightDType, biasDType, hasBias };
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:inputRecord->value offset:0 atIndex:0];
		[encoder setBuffer:weightRecord->value offset:0 atIndex:1];
		[encoder setBuffer:(biasRecord != NULL ? biasRecord->value : weightRecord->value) offset:0 atIndex:2];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:3];
		[encoder setBytes:params length:sizeof(params) atIndex:4];
		NSUInteger tgSize = 256;
		if (width <= 32) {
			tgSize = 32;
		} else if (width <= 64) {
			tgSize = 64;
		} else if (width <= 128) {
			tgSize = 128;
		}
		tgSize = MIN(tgSize, [pipeline maxTotalThreadsPerThreadgroup]);
		[encoder dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(tgSize, 1, 1)];
		[scopeRecord->retainedResources addObject:inputRecord->value];
		[scopeRecord->retainedResources addObject:weightRecord->value];
		if (biasRecord != NULL) {
			[scopeRecord->retainedResources addObject:biasRecord->value];
		}
		[scopeRecord->retainedResources addObject:resultRecord->value];
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_tensor_batchnorm(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer scale,
	NNMetalBuffer bias,
	NNMetalBuffer mean,
	NNMetalBuffer variance,
	NNMetalBuffer result,
	uint32_t batch,
	uint32_t channels,
	uint32_t spatial,
	float epsilon
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *inputRecord = nn_metal_buffer_record(input);
	NNMetalBufferRecord *scaleRecord = nn_metal_buffer_record(scale);
	NNMetalBufferRecord *biasRecord = nn_metal_buffer_record(bias);
	NNMetalBufferRecord *meanRecord = nn_metal_buffer_record(mean);
	NNMetalBufferRecord *varianceRecord = nn_metal_buffer_record(variance);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);

	if (scopeRecord == NULL || inputRecord == NULL || scaleRecord == NULL ||
		biasRecord == NULL || meanRecord == NULL || varianceRecord == NULL || resultRecord == NULL) {
		nn_metal_set_error("metal: encode tensor BatchNorm: invalid handles");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || batch == 0 || channels == 0 || spatial == 0 ||
		!(epsilon >= 0.0f && epsilon <= FLT_MAX) ||
		inputRecord == resultRecord || scaleRecord == resultRecord || biasRecord == resultRecord ||
		meanRecord == resultRecord || varianceRecord == resultRecord) {
		nn_metal_set_error("metal: encode tensor BatchNorm: invalid state, alias, dimensions or epsilon");
		return NNMetalStatusError;
	}
	uint64_t total = (uint64_t)batch * (uint64_t)channels;
	if (total > UINT32_MAX) {
		nn_metal_set_error("metal: encode tensor BatchNorm: element count exceeds uint32");
		return NNMetalStatusError;
	}
	total *= (uint64_t)spatial;
	if (total > UINT32_MAX) {
		nn_metal_set_error("metal: encode tensor BatchNorm: element count exceeds uint32");
		return NNMetalStatusError;
	}
	uint64_t dataBytes = total * sizeof(float);
	uint64_t paramBytes = (uint64_t)channels * sizeof(float);
	if (dataBytes != inputRecord->bytes || dataBytes != resultRecord->bytes ||
		paramBytes != scaleRecord->bytes || paramBytes != biasRecord->bytes ||
		paramBytes != meanRecord->bytes || paramBytes != varianceRecord->bytes) {
		nn_metal_set_error("metal: encode tensor BatchNorm: buffer length mismatch");
		return NNMetalStatusError;
	}

	pthread_once(&nnMetalTensorBatchNormOnce, nn_metal_initialize_tensor_batchnorm);
	int useVec4 = (spatial % 4u == 0u);
	id<MTLComputePipelineState> pipeline = nnMetalTensorBatchNormPipelines[useVec4 ? NNMetalTensorBatchNormVec4 : NNMetalTensorBatchNorm];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalTensorBatchNormError);
		return NNMetalStatusError;
	}

	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode tensor BatchNorm");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		uint32_t epsilonBits = 0;
		memcpy(&epsilonBits, &epsilon, sizeof(epsilonBits));
		uint32_t gridX = useVec4 ? (spatial / 4u) : spatial;
		uint32_t params[3] = { channels, gridX, epsilonBits };
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:inputRecord->value offset:0 atIndex:0];
		[encoder setBuffer:scaleRecord->value offset:0 atIndex:1];
		[encoder setBuffer:biasRecord->value offset:0 atIndex:2];
		[encoder setBuffer:meanRecord->value offset:0 atIndex:3];
		[encoder setBuffer:varianceRecord->value offset:0 atIndex:4];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:5];
		[encoder setBytes:params length:sizeof(params) atIndex:6];

		MTLSize limits = [nnMetalDevice maxThreadsPerThreadgroup];
		NSUInteger maxTG = MIN((NSUInteger)256, [pipeline maxTotalThreadsPerThreadgroup]);
		NSUInteger tgX = MIN((NSUInteger)gridX, MIN(maxTG, limits.width));
		NSUInteger tgY = MIN((NSUInteger)channels, MIN(maxTG / tgX, limits.height));
		NSUInteger tgZ = MIN((NSUInteger)batch, MIN(maxTG / (tgX * tgY), limits.depth));
		[encoder dispatchThreads:MTLSizeMake(gridX, channels, batch)
			threadsPerThreadgroup:MTLSizeMake(tgX, tgY, tgZ)];
		[scopeRecord->retainedResources addObject:inputRecord->value];
		[scopeRecord->retainedResources addObject:scaleRecord->value];
		[scopeRecord->retainedResources addObject:biasRecord->value];
		[scopeRecord->retainedResources addObject:meanRecord->value];
		[scopeRecord->retainedResources addObject:varianceRecord->value];
		[scopeRecord->retainedResources addObject:resultRecord->value];
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_tensor_batchnorm_f16(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer scale,
	NNMetalBuffer bias,
	NNMetalBuffer mean,
	NNMetalBuffer variance,
	NNMetalBuffer result,
	uint32_t batch,
	uint32_t channels,
	uint32_t spatial,
	float epsilon
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *inputRecord = nn_metal_buffer_record(input);
	NNMetalBufferRecord *scaleRecord = nn_metal_buffer_record(scale);
	NNMetalBufferRecord *biasRecord = nn_metal_buffer_record(bias);
	NNMetalBufferRecord *meanRecord = nn_metal_buffer_record(mean);
	NNMetalBufferRecord *varianceRecord = nn_metal_buffer_record(variance);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);

	if (scopeRecord == NULL || inputRecord == NULL || scaleRecord == NULL ||
		biasRecord == NULL || meanRecord == NULL || varianceRecord == NULL || resultRecord == NULL) {
		nn_metal_set_error("metal: encode tensor BatchNorm f16: invalid handles");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || batch == 0 || channels == 0 || spatial == 0 ||
		!(epsilon >= 0.0f && epsilon <= FLT_MAX) ||
		inputRecord == resultRecord || scaleRecord == resultRecord || biasRecord == resultRecord ||
		meanRecord == resultRecord || varianceRecord == resultRecord) {
		nn_metal_set_error("metal: encode tensor BatchNorm f16: invalid state, alias, dimensions or epsilon");
		return NNMetalStatusError;
	}
	uint64_t total = (uint64_t)batch * (uint64_t)channels;
	if (total > UINT32_MAX) {
		nn_metal_set_error("metal: encode tensor BatchNorm f16: element count exceeds uint32");
		return NNMetalStatusError;
	}
	total *= (uint64_t)spatial;
	if (total > UINT32_MAX) {
		nn_metal_set_error("metal: encode tensor BatchNorm f16: element count exceeds uint32");
		return NNMetalStatusError;
	}
	uint64_t dataBytes = total * sizeof(uint16_t);
	uint64_t paramBytes = (uint64_t)channels * sizeof(float);
	if (dataBytes != inputRecord->bytes || dataBytes != resultRecord->bytes ||
		paramBytes != scaleRecord->bytes || paramBytes != biasRecord->bytes ||
		paramBytes != meanRecord->bytes || paramBytes != varianceRecord->bytes) {
		nn_metal_set_error("metal: encode tensor BatchNorm f16: buffer length mismatch");
		return NNMetalStatusError;
	}

	pthread_once(&nnMetalTensorBatchNormOnce, nn_metal_initialize_tensor_batchnorm);
	int useVec4 = (spatial % 4u == 0u);
	id<MTLComputePipelineState> pipeline = nnMetalTensorBatchNormPipelines[useVec4 ? NNMetalTensorBatchNormF16Vec4 : NNMetalTensorBatchNormF16];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalTensorBatchNormError);
		return NNMetalStatusError;
	}

	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode tensor BatchNorm f16");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		uint32_t epsilonBits = 0;
		memcpy(&epsilonBits, &epsilon, sizeof(epsilonBits));
		uint32_t gridX = useVec4 ? (spatial / 4u) : spatial;
		uint32_t params[3] = { channels, gridX, epsilonBits };
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:inputRecord->value offset:0 atIndex:0];
		[encoder setBuffer:scaleRecord->value offset:0 atIndex:1];
		[encoder setBuffer:biasRecord->value offset:0 atIndex:2];
		[encoder setBuffer:meanRecord->value offset:0 atIndex:3];
		[encoder setBuffer:varianceRecord->value offset:0 atIndex:4];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:5];
		[encoder setBytes:params length:sizeof(params) atIndex:6];

		MTLSize limits = [nnMetalDevice maxThreadsPerThreadgroup];
		NSUInteger maxTG = MIN((NSUInteger)256, [pipeline maxTotalThreadsPerThreadgroup]);
		NSUInteger tgX = MIN((NSUInteger)gridX, MIN(maxTG, limits.width));
		NSUInteger tgY = MIN((NSUInteger)channels, MIN(maxTG / tgX, limits.height));
		NSUInteger tgZ = MIN((NSUInteger)batch, MIN(maxTG / (tgX * tgY), limits.depth));
		[encoder dispatchThreads:MTLSizeMake(gridX, channels, batch)
			threadsPerThreadgroup:MTLSizeMake(tgX, tgY, tgZ)];
		[scopeRecord->retainedResources addObject:inputRecord->value];
		[scopeRecord->retainedResources addObject:scaleRecord->value];
		[scopeRecord->retainedResources addObject:biasRecord->value];
		[scopeRecord->retainedResources addObject:meanRecord->value];
		[scopeRecord->retainedResources addObject:varianceRecord->value];
		[scopeRecord->retainedResources addObject:resultRecord->value];
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_tensor_pool2d(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer result,
	NNMetalPool2DParams params,
	uint32_t average
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *inputRecord = nn_metal_buffer_record(input);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);

	if (scopeRecord == NULL || inputRecord == NULL || resultRecord == NULL) {
		nn_metal_set_error("metal: encode tensor Pool2D: invalid handles");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || inputRecord == resultRecord ||
		params.channelsTotal == 0 || params.inH == 0 || params.inW == 0 ||
		params.outH == 0 || params.outW == 0 ||
		params.kernelH == 0 || params.kernelW == 0 ||
		params.strideH == 0 || params.strideW == 0 ||
		params.dilationH == 0 || params.dilationW == 0 ||
		average > 1u) {
		nn_metal_set_error("metal: encode tensor Pool2D: invalid state, alias, dimensions or mode");
		return NNMetalStatusError;
	}
	uint64_t inSpatial = (uint64_t)params.inH * (uint64_t)params.inW;
	uint64_t outSpatial = (uint64_t)params.outH * (uint64_t)params.outW;
	if (inSpatial > UINT32_MAX || outSpatial > UINT32_MAX) {
		nn_metal_set_error("metal: encode tensor Pool2D: spatial extent exceeds uint32");
		return NNMetalStatusError;
	}
	uint64_t inTotal = (uint64_t)params.channelsTotal * inSpatial;
	uint64_t outTotal = (uint64_t)params.channelsTotal * outSpatial;
	if (inTotal > UINT32_MAX || outTotal > UINT32_MAX) {
		nn_metal_set_error("metal: encode tensor Pool2D: element count exceeds uint32");
		return NNMetalStatusError;
	}
	if (inTotal * sizeof(float) != inputRecord->bytes || outTotal * sizeof(float) != resultRecord->bytes) {
		nn_metal_set_error("metal: encode tensor Pool2D: buffer length mismatch");
		return NNMetalStatusError;
	}

	pthread_once(&nnMetalTensorPool2DOnce, nn_metal_initialize_tensor_pool2d);
	id<MTLComputePipelineState> pipeline = nnMetalTensorPool2DPipelines[average ? NNMetalTensorAvgPool2D : NNMetalTensorMaxPool2D];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalTensorPool2DError);
		return NNMetalStatusError;
	}

	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode tensor Pool2D");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:inputRecord->value offset:0 atIndex:0];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:1];
		[encoder setBytes:&params length:sizeof(params) atIndex:2];

		MTLSize limits = [nnMetalDevice maxThreadsPerThreadgroup];
		NSUInteger maxTG = MIN((NSUInteger)256, [pipeline maxTotalThreadsPerThreadgroup]);
		NSUInteger targetX = (params.outH > 1u) ? (NSUInteger)16 : maxTG;
		NSUInteger tgX = MIN((NSUInteger)params.outW, MIN(targetX, MIN(maxTG, limits.width)));
		NSUInteger tgY = MIN((NSUInteger)params.outH, MIN(maxTG / tgX, limits.height));
		NSUInteger tgZ = MIN((NSUInteger)params.channelsTotal, MIN(maxTG / (tgX * tgY), limits.depth));
		[encoder dispatchThreads:MTLSizeMake(params.outW, params.outH, params.channelsTotal)
			threadsPerThreadgroup:MTLSizeMake(tgX, tgY, tgZ)];
		[scopeRecord->retainedResources addObject:inputRecord->value];
		[scopeRecord->retainedResources addObject:resultRecord->value];
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_tensor_pool2d_f16(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer result,
	NNMetalPool2DParams params,
	uint32_t average
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *inputRecord = nn_metal_buffer_record(input);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);

	if (scopeRecord == NULL || inputRecord == NULL || resultRecord == NULL) {
		nn_metal_set_error("metal: encode tensor Pool2D f16: invalid handles");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || inputRecord == resultRecord ||
		params.channelsTotal == 0 || params.inH == 0 || params.inW == 0 ||
		params.outH == 0 || params.outW == 0 ||
		params.kernelH == 0 || params.kernelW == 0 ||
		params.strideH == 0 || params.strideW == 0 ||
		params.dilationH == 0 || params.dilationW == 0 ||
		average > 1u) {
		nn_metal_set_error("metal: encode tensor Pool2D f16: invalid state, alias, dimensions or mode");
		return NNMetalStatusError;
	}
	uint64_t inSpatial = (uint64_t)params.inH * (uint64_t)params.inW;
	uint64_t outSpatial = (uint64_t)params.outH * (uint64_t)params.outW;
	if (inSpatial > UINT32_MAX || outSpatial > UINT32_MAX) {
		nn_metal_set_error("metal: encode tensor Pool2D f16: spatial extent exceeds uint32");
		return NNMetalStatusError;
	}
	uint64_t inTotal = (uint64_t)params.channelsTotal * inSpatial;
	uint64_t outTotal = (uint64_t)params.channelsTotal * outSpatial;
	if (inTotal > UINT32_MAX || outTotal > UINT32_MAX) {
		nn_metal_set_error("metal: encode tensor Pool2D f16: element count exceeds uint32");
		return NNMetalStatusError;
	}
	if (inTotal * sizeof(uint16_t) != inputRecord->bytes || outTotal * sizeof(uint16_t) != resultRecord->bytes) {
		nn_metal_set_error("metal: encode tensor Pool2D f16: buffer length mismatch");
		return NNMetalStatusError;
	}

	pthread_once(&nnMetalTensorPool2DOnce, nn_metal_initialize_tensor_pool2d);
	id<MTLComputePipelineState> pipeline = nnMetalTensorPool2DPipelines[average ? NNMetalTensorAvgPool2DF16 : NNMetalTensorMaxPool2DF16];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalTensorPool2DError);
		return NNMetalStatusError;
	}

	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode tensor Pool2D f16");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:inputRecord->value offset:0 atIndex:0];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:1];
		[encoder setBytes:&params length:sizeof(params) atIndex:2];

		MTLSize limits = [nnMetalDevice maxThreadsPerThreadgroup];
		NSUInteger maxTG = MIN((NSUInteger)256, [pipeline maxTotalThreadsPerThreadgroup]);
		NSUInteger targetX = (params.outH > 1u) ? (NSUInteger)16 : maxTG;
		NSUInteger tgX = MIN((NSUInteger)params.outW, MIN(targetX, MIN(maxTG, limits.width)));
		NSUInteger tgY = MIN((NSUInteger)params.outH, MIN(maxTG / tgX, limits.height));
		NSUInteger tgZ = MIN((NSUInteger)params.channelsTotal, MIN(maxTG / (tgX * tgY), limits.depth));
		[encoder dispatchThreads:MTLSizeMake(params.outW, params.outH, params.channelsTotal)
			threadsPerThreadgroup:MTLSizeMake(tgX, tgY, tgZ)];
		[scopeRecord->retainedResources addObject:inputRecord->value];
		[scopeRecord->retainedResources addObject:resultRecord->value];
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_tensor_conv2d(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer weights,
	NNMetalBuffer bias,
	NNMetalBuffer result,
	NNMetalConv2DParams params,
	uint32_t weightDType
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *inputRecord = nn_metal_buffer_record(input);
	NNMetalBufferRecord *weightsRecord = nn_metal_buffer_record(weights);
	NNMetalBufferRecord *biasRecord = (bias != NULL) ? nn_metal_buffer_record(bias) : NULL;
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);

	if (scopeRecord == NULL || inputRecord == NULL || weightsRecord == NULL || resultRecord == NULL ||
		(bias != NULL && biasRecord == NULL)) {
		nn_metal_set_error("metal: encode tensor Conv2D: invalid handles");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || inputRecord == resultRecord || weightsRecord == resultRecord ||
		(biasRecord != NULL && biasRecord == resultRecord) ||
		(params.hasBias != 0u) != (biasRecord != NULL) ||
		params.batch == 0 || params.inChannels == 0 || params.inH == 0 || params.inW == 0 ||
		params.outChannels == 0 || params.outH == 0 || params.outW == 0 ||
		params.kernelH == 0 || params.kernelW == 0 ||
		params.strideH == 0 || params.strideW == 0 ||
		params.dilationH == 0 || params.dilationW == 0 ||
		params.groups == 0 || params.inChannels % params.groups != 0 || params.outChannels % params.groups != 0 ||
		weightDType > 2u || (biasRecord != NULL && params.biasDType > 2u)) {
		nn_metal_set_error("metal: encode tensor Conv2D: invalid state, alias, dimensions, groups or dtype");
		return NNMetalStatusError;
	}
	uint64_t inSpatial = (uint64_t)params.inH * (uint64_t)params.inW;
	uint64_t outSpatial = (uint64_t)params.outH * (uint64_t)params.outW;
	uint64_t kernelSpatial = (uint64_t)params.kernelH * (uint64_t)params.kernelW;
	uint64_t inChannelsPerGroup = (uint64_t)(params.inChannels / params.groups);
	uint64_t outChannelsPerGroup = (uint64_t)(params.outChannels / params.groups);
	if (inSpatial > UINT32_MAX || outSpatial > UINT32_MAX || kernelSpatial > UINT32_MAX) {
		nn_metal_set_error("metal: encode tensor Conv2D: spatial extent exceeds uint32");
		return NNMetalStatusError;
	}
	uint64_t inTotal = (uint64_t)params.batch * (uint64_t)params.inChannels * inSpatial;
	uint64_t outTotal = (uint64_t)params.batch * (uint64_t)params.outChannels * outSpatial;
	uint64_t weightTotal = (uint64_t)params.outChannels * inChannelsPerGroup * kernelSpatial;
	if (inTotal > UINT32_MAX || outTotal > UINT32_MAX || weightTotal > UINT32_MAX) {
		nn_metal_set_error("metal: encode tensor Conv2D: element count exceeds uint32");
		return NNMetalStatusError;
	}
	uint64_t weightElemBytes = (weightDType == 0u) ? sizeof(float) : sizeof(uint16_t);
	if (inTotal * sizeof(float) != inputRecord->bytes ||
		outTotal * sizeof(float) != resultRecord->bytes ||
		weightTotal * weightElemBytes != weightsRecord->bytes) {
		nn_metal_set_error("metal: encode tensor Conv2D: buffer length mismatch");
		return NNMetalStatusError;
	}
	if (biasRecord != NULL) {
		uint64_t biasElemBytes = (params.biasDType == 0u) ? sizeof(float) : sizeof(uint16_t);
		if ((uint64_t)params.outChannels * biasElemBytes != biasRecord->bytes) {
			nn_metal_set_error("metal: encode tensor Conv2D: bias buffer length mismatch");
			return NNMetalStatusError;
		}
	}

	pthread_once(&nnMetalTensorConv2DOnce, nn_metal_initialize_tensor_conv2d);
	uint64_t gemmM = (uint64_t)params.batch * outSpatial;
	uint64_t gemmN = outChannelsPerGroup;
	uint64_t gemmK = inChannelsPerGroup * kernelSpatial;
	int use1x1FastPath = (
		params.kernelH == 1u && params.kernelW == 1u &&
		params.strideH == 1u && params.strideW == 1u &&
		params.padTop == 0u && params.padLeft == 0u &&
		params.outH == params.inH && params.outW == params.inW &&
		params.groups == 1u &&
		params.outChannels >= 8u && params.inChannels >= 8u && inSpatial >= 8u
	);
	int useImplicitGEMM = (!use1x1FastPath && gemmN >= 8u && gemmM >= 8u && gemmK >= 8u);
	NSUInteger pipelineBase = NNMetalTensorConv2DDirectF32;
	if (use1x1FastPath) {
		pipelineBase = NNMetalTensorConv2D1x1F32;
	} else if (useImplicitGEMM) {
		pipelineBase = NNMetalTensorConv2DImplicitGEMMF32;
	}
	id<MTLComputePipelineState> pipeline = nnMetalTensorConv2DPipelines[pipelineBase + weightDType];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalTensorConv2DError);
		return NNMetalStatusError;
	}

	MTLSize limits = [nnMetalDevice maxThreadsPerThreadgroup];
	if (use1x1FastPath || useImplicitGEMM) {
		if (128u > limits.width || 128u > [pipeline maxTotalThreadsPerThreadgroup]) {
			nn_metal_set_error("metal: encode tensor Conv2D: threadgroup size exceeds Metal limits");
			return NNMetalStatusError;
		}
	}

	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode tensor Conv2D");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:inputRecord->value offset:0 atIndex:0];
		[encoder setBuffer:weightsRecord->value offset:0 atIndex:1];
		[encoder setBuffer:(biasRecord != NULL ? biasRecord->value : weightsRecord->value) offset:0 atIndex:2];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:3];
		[encoder setBytes:&params length:sizeof(params) atIndex:4];

		if (use1x1FastPath) {
			NSUInteger gridX = ((NSUInteger)inSpatial + 63u) / 64u;
			NSUInteger gridY = ((NSUInteger)params.outChannels + 31u) / 32u;
			NSUInteger gridZ = (NSUInteger)params.batch;
			[encoder dispatchThreadgroups:MTLSizeMake(gridX, gridY, gridZ)
				threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
		} else if (useImplicitGEMM) {
			NSUInteger gridX = ((NSUInteger)gemmN + 63u) / 64u;
			NSUInteger gridY = ((NSUInteger)gemmM + 31u) / 32u;
			NSUInteger gridZ = (NSUInteger)params.groups;
			[encoder dispatchThreadgroups:MTLSizeMake(gridX, gridY, gridZ)
				threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
		} else {
			NSUInteger totalNM = (NSUInteger)params.batch * (NSUInteger)params.outChannels;
			NSUInteger maxTG = MIN((NSUInteger)256, [pipeline maxTotalThreadsPerThreadgroup]);
			NSUInteger targetX = (params.outH > 1u) ? (NSUInteger)16 : maxTG;
			NSUInteger tgX = MIN((NSUInteger)params.outW, MIN(targetX, MIN(maxTG, limits.width)));
			NSUInteger tgY = MIN((NSUInteger)params.outH, MIN(maxTG / tgX, limits.height));
			NSUInteger tgZ = MIN(totalNM, MIN(maxTG / (tgX * tgY), limits.depth));
			[encoder dispatchThreads:MTLSizeMake(params.outW, params.outH, totalNM)
				threadsPerThreadgroup:MTLSizeMake(tgX, tgY, tgZ)];
		}
		[scopeRecord->retainedResources addObject:inputRecord->value];
		[scopeRecord->retainedResources addObject:weightsRecord->value];
		if (biasRecord != NULL) {
			[scopeRecord->retainedResources addObject:biasRecord->value];
		}
		[scopeRecord->retainedResources addObject:resultRecord->value];
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_tensor_conv2d_f16(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer weights,
	NNMetalBuffer bias,
	NNMetalBuffer result,
	NNMetalConv2DParams params
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *inputRecord = nn_metal_buffer_record(input);
	NNMetalBufferRecord *weightsRecord = nn_metal_buffer_record(weights);
	NNMetalBufferRecord *biasRecord = (bias != NULL) ? nn_metal_buffer_record(bias) : NULL;
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);

	if (scopeRecord == NULL || inputRecord == NULL || weightsRecord == NULL || resultRecord == NULL ||
		(bias != NULL && biasRecord == NULL)) {
		nn_metal_set_error("metal: encode tensor Conv2D f16: invalid handles");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || inputRecord == resultRecord || weightsRecord == resultRecord ||
		(biasRecord != NULL && biasRecord == resultRecord) ||
		(params.hasBias != 0u) != (biasRecord != NULL) ||
		params.batch == 0 || params.inChannels == 0 || params.inH == 0 || params.inW == 0 ||
		params.outChannels == 0 || params.outH == 0 || params.outW == 0 ||
		params.kernelH == 0 || params.kernelW == 0 ||
		params.strideH == 0 || params.strideW == 0 ||
		params.dilationH == 0 || params.dilationW == 0 ||
		params.groups == 0 || params.inChannels % params.groups != 0 || params.outChannels % params.groups != 0 ||
		(biasRecord != NULL && params.biasDType > 1u)) {
		nn_metal_set_error("metal: encode tensor Conv2D f16: invalid state, alias, dimensions, groups or dtype");
		return NNMetalStatusError;
	}
	uint64_t inSpatial = (uint64_t)params.inH * (uint64_t)params.inW;
	uint64_t outSpatial = (uint64_t)params.outH * (uint64_t)params.outW;
	uint64_t kernelSpatial = (uint64_t)params.kernelH * (uint64_t)params.kernelW;
	uint64_t inChannelsPerGroup = (uint64_t)(params.inChannels / params.groups);
	uint64_t outChannelsPerGroup = (uint64_t)(params.outChannels / params.groups);
	if (inSpatial > UINT32_MAX || outSpatial > UINT32_MAX || kernelSpatial > UINT32_MAX) {
		nn_metal_set_error("metal: encode tensor Conv2D f16: spatial extent exceeds uint32");
		return NNMetalStatusError;
	}
	uint64_t inTotal = (uint64_t)params.batch * (uint64_t)params.inChannels * inSpatial;
	uint64_t outTotal = (uint64_t)params.batch * (uint64_t)params.outChannels * outSpatial;
	uint64_t weightTotal = (uint64_t)params.outChannels * inChannelsPerGroup * kernelSpatial;
	if (inTotal > UINT32_MAX || outTotal > UINT32_MAX || weightTotal > UINT32_MAX) {
		nn_metal_set_error("metal: encode tensor Conv2D f16: element count exceeds uint32");
		return NNMetalStatusError;
	}
	if (inTotal * sizeof(uint16_t) != inputRecord->bytes ||
		outTotal * sizeof(uint16_t) != resultRecord->bytes ||
		weightTotal * sizeof(uint16_t) != weightsRecord->bytes) {
		nn_metal_set_error("metal: encode tensor Conv2D f16: buffer length mismatch");
		return NNMetalStatusError;
	}
	if (biasRecord != NULL) {
		uint64_t biasElemBytes = (params.biasDType == 0u) ? sizeof(float) : sizeof(uint16_t);
		if ((uint64_t)params.outChannels * biasElemBytes != biasRecord->bytes) {
			nn_metal_set_error("metal: encode tensor Conv2D f16: bias buffer length mismatch");
			return NNMetalStatusError;
		}
	}

	pthread_once(&nnMetalTensorConv2DOnce, nn_metal_initialize_tensor_conv2d);
	uint64_t gemmM = (uint64_t)params.batch * outSpatial;
	uint64_t gemmN = outChannelsPerGroup;
	uint64_t gemmK = inChannelsPerGroup * kernelSpatial;
	int use1x1FastPath = (
		params.kernelH == 1u && params.kernelW == 1u &&
		params.strideH == 1u && params.strideW == 1u &&
		params.padTop == 0u && params.padLeft == 0u &&
		params.outH == params.inH && params.outW == params.inW &&
		params.groups == 1u &&
		params.outChannels >= 8u && params.inChannels >= 8u && inSpatial >= 8u
	);
	int useImplicitGEMM = (!use1x1FastPath && gemmN >= 8u && gemmM >= 8u && gemmK >= 8u);
	NSUInteger pipelineIndex = NNMetalTensorConv2DDirectIOF16;
	if (use1x1FastPath) {
		pipelineIndex = NNMetalTensorConv2D1x1IOF16;
	} else if (useImplicitGEMM) {
		pipelineIndex = NNMetalTensorConv2DImplicitGEMMIOF16;
	}
	id<MTLComputePipelineState> pipeline = nnMetalTensorConv2DPipelines[pipelineIndex];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalTensorConv2DError);
		return NNMetalStatusError;
	}

	MTLSize limits = [nnMetalDevice maxThreadsPerThreadgroup];
	if (use1x1FastPath || useImplicitGEMM) {
		if (128u > limits.width || 128u > [pipeline maxTotalThreadsPerThreadgroup]) {
			nn_metal_set_error("metal: encode tensor Conv2D f16: threadgroup size exceeds Metal limits");
			return NNMetalStatusError;
		}
	}

	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode tensor Conv2D f16");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:inputRecord->value offset:0 atIndex:0];
		[encoder setBuffer:weightsRecord->value offset:0 atIndex:1];
		[encoder setBuffer:(biasRecord != NULL ? biasRecord->value : weightsRecord->value) offset:0 atIndex:2];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:3];
		[encoder setBytes:&params length:sizeof(params) atIndex:4];

		if (use1x1FastPath) {
			NSUInteger gridX = ((NSUInteger)inSpatial + 63u) / 64u;
			NSUInteger gridY = ((NSUInteger)params.outChannels + 31u) / 32u;
			NSUInteger gridZ = (NSUInteger)params.batch;
			[encoder dispatchThreadgroups:MTLSizeMake(gridX, gridY, gridZ)
				threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
		} else if (useImplicitGEMM) {
			NSUInteger gridX = ((NSUInteger)gemmN + 63u) / 64u;
			NSUInteger gridY = ((NSUInteger)gemmM + 31u) / 32u;
			NSUInteger gridZ = (NSUInteger)params.groups;
			[encoder dispatchThreadgroups:MTLSizeMake(gridX, gridY, gridZ)
				threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
		} else {
			NSUInteger totalNM = (NSUInteger)params.batch * (NSUInteger)params.outChannels;
			NSUInteger maxTG = MIN((NSUInteger)256, [pipeline maxTotalThreadsPerThreadgroup]);
			NSUInteger targetX = (params.outH > 1u) ? (NSUInteger)16 : maxTG;
			NSUInteger tgX = MIN((NSUInteger)params.outW, MIN(targetX, MIN(maxTG, limits.width)));
			NSUInteger tgY = MIN((NSUInteger)params.outH, MIN(maxTG / tgX, limits.height));
			NSUInteger tgZ = MIN(totalNM, MIN(maxTG / (tgX * tgY), limits.depth));
			[encoder dispatchThreads:MTLSizeMake(params.outW, params.outH, totalNM)
				threadsPerThreadgroup:MTLSizeMake(tgX, tgY, tgZ)];
		}
		[scopeRecord->retainedResources addObject:inputRecord->value];
		[scopeRecord->retainedResources addObject:weightsRecord->value];
		if (biasRecord != NULL) {
			[scopeRecord->retainedResources addObject:biasRecord->value];
		}
		[scopeRecord->retainedResources addObject:resultRecord->value];
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_tensor_transpose(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer result,
	NNMetalTransposeParams params,
	uint32_t elemBytes
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *inputRecord = nn_metal_buffer_record(input);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);

	if (scopeRecord == NULL || inputRecord == NULL || resultRecord == NULL) {
		nn_metal_set_error("metal: encode tensor transpose: invalid handles");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || inputRecord == resultRecord ||
		params.rank == 0 || params.rank > 6 || params.count == 0 ||
		(elemBytes != 2 && elemBytes != 4)) {
		nn_metal_set_error("metal: encode tensor transpose: invalid state, alias, rank, count or element width");
		return NNMetalStatusError;
	}
	uint64_t expectedBytes = (uint64_t)params.count * (uint64_t)elemBytes;
	if (inputRecord->bytes != expectedBytes || resultRecord->bytes != expectedBytes) {
		nn_metal_set_error("metal: encode tensor transpose: buffer length mismatch");
		return NNMetalStatusError;
	}

	pthread_once(&nnMetalTensorTransposeOnce, nn_metal_initialize_tensor_transpose);
	int is2D = (params.rank == 2 && params.inStrides[0] == 1 && params.inStrides[1] == params.dims[0]);
	NSUInteger pipelineIndex = 0;
	if (is2D) {
		pipelineIndex = (elemBytes == 4) ? NNMetalTensorTranspose2DU32 : NNMetalTensorTranspose2DU16;
	} else {
		pipelineIndex = (elemBytes == 4) ? NNMetalTensorTransposeGeneralU32 : NNMetalTensorTransposeGeneralU16;
	}
	id<MTLComputePipelineState> pipeline = nnMetalTensorTransposePipelines[pipelineIndex];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalTensorTransposeError);
		return NNMetalStatusError;
	}

	NSUInteger tile = 16;
	if (is2D) {
		MTLSize limits = [nnMetalDevice maxThreadsPerThreadgroup];
		if (tile > limits.width || tile > limits.height ||
			tile * tile > [pipeline maxTotalThreadsPerThreadgroup]) {
			nn_metal_set_error("metal: encode tensor transpose: threadgroup size exceeds Metal limits");
			return NNMetalStatusError;
		}
	}

	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode tensor transpose");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:inputRecord->value offset:0 atIndex:0];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:1];
		[encoder setBytes:&params length:sizeof(params) atIndex:2];
		if (is2D) {
			NSUInteger groupWidth = ((NSUInteger)params.dims[0] + tile - 1) / tile;
			NSUInteger groupHeight = ((NSUInteger)params.dims[1] + tile - 1) / tile;
			[encoder dispatchThreadgroups:MTLSizeMake(groupWidth, groupHeight, 1) threadsPerThreadgroup:MTLSizeMake(tile, tile, 1)];
		} else {
			NSUInteger threadWidth = MIN((NSUInteger)256, [pipeline maxTotalThreadsPerThreadgroup]);
			[encoder dispatchThreads:MTLSizeMake(params.count, 1, 1) threadsPerThreadgroup:MTLSizeMake(threadWidth, 1, 1)];
		}
		[scopeRecord->retainedResources addObject:inputRecord->value];
		[scopeRecord->retainedResources addObject:resultRecord->value];
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_tensor_concat(
	NNMetalScope scope,
	const NNMetalBuffer *inputs,
	const uint32_t *srcAxisLens,
	uint64_t inputCount,
	NNMetalBuffer result,
	uint32_t outer,
	uint32_t dstAxisLen,
	uint32_t inner,
	uint32_t elemBytes
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);

	if (scopeRecord == NULL || resultRecord == NULL || inputs == NULL || srcAxisLens == NULL) {
		nn_metal_set_error("metal: encode tensor concat: invalid handles");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || inputCount == 0 ||
		outer == 0 || dstAxisLen == 0 || inner == 0 ||
		(elemBytes != 2 && elemBytes != 4)) {
		nn_metal_set_error("metal: encode tensor concat: invalid state, dimensions or element width");
		return NNMetalStatusError;
	}

	uint64_t totalDst = (uint64_t)outer * (uint64_t)dstAxisLen;
	if (totalDst > UINT32_MAX) {
		nn_metal_set_error("metal: encode tensor concat: destination count exceeds uint32");
		return NNMetalStatusError;
	}
	totalDst *= (uint64_t)inner;
	if (totalDst > UINT32_MAX || resultRecord->bytes != totalDst * (uint64_t)elemBytes) {
		nn_metal_set_error("metal: encode tensor concat: destination buffer length mismatch");
		return NNMetalStatusError;
	}

	uint64_t axisSum = 0;
	for (uint64_t i = 0; i < inputCount; i++) {
		NNMetalBufferRecord *inRecord = nn_metal_buffer_record(inputs[i]);
		if (inRecord == NULL || inRecord == resultRecord || srcAxisLens[i] == 0) {
			nn_metal_set_error("metal: encode tensor concat: invalid input handle, alias or axis length");
			return NNMetalStatusError;
		}
		if ((uint64_t)srcAxisLens[i] > (uint64_t)dstAxisLen - axisSum) {
			nn_metal_set_error("metal: encode tensor concat: input axis sum exceeds destination");
			return NNMetalStatusError;
		}
		axisSum += (uint64_t)srcAxisLens[i];
		uint64_t srcBytes = (uint64_t)outer * (uint64_t)srcAxisLens[i] * (uint64_t)inner * (uint64_t)elemBytes;
		if (inRecord->bytes != srcBytes) {
			nn_metal_set_error("metal: encode tensor concat: input buffer length mismatch");
			return NNMetalStatusError;
		}
	}
	if (axisSum != (uint64_t)dstAxisLen) {
		nn_metal_set_error("metal: encode tensor concat: input axis sum does not match destination");
		return NNMetalStatusError;
	}

	if (outer == 1) {
		@autoreleasepool {
			nn_metal_scope_end_compute_encoder(scopeRecord);
			id<MTLBlitCommandEncoder> encoder = [scopeRecord->commandBuffer blitCommandEncoder];
			if (encoder == nil) {
				nn_metal_set_error("metal: encode tensor concat: create blit encoder returned nil");
				return NNMetalStatusError;
			}
			uint64_t dstOffsetBytes = 0;
			for (uint64_t i = 0; i < inputCount; i++) {
				NNMetalBufferRecord *inRecord = nn_metal_buffer_record(inputs[i]);
				[encoder copyFromBuffer:inRecord->value
					sourceOffset:0
					toBuffer:resultRecord->value
					destinationOffset:(NSUInteger)dstOffsetBytes
					size:(NSUInteger)inRecord->bytes];
				dstOffsetBytes += inRecord->bytes;
				[scopeRecord->retainedResources addObject:inRecord->value];
			}
			[encoder endEncoding];
			[scopeRecord->retainedResources addObject:resultRecord->value];
		}
		return NNMetalStatusSuccess;
	}

	pthread_once(&nnMetalTensorConcatOnce, nn_metal_initialize_tensor_concat);
	NSUInteger pipelineIndex = (elemBytes == 4) ? NNMetalTensorConcatU32 : NNMetalTensorConcatU16;
	id<MTLComputePipelineState> pipeline = nnMetalTensorConcatPipelines[pipelineIndex];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalTensorConcatError);
		return NNMetalStatusError;
	}

	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode tensor concat");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:1];

		MTLSize limits = [nnMetalDevice maxThreadsPerThreadgroup];
		NSUInteger maxTG = MIN((NSUInteger)256, [pipeline maxTotalThreadsPerThreadgroup]);
		uint32_t dstAxisOffset = 0;
		for (uint64_t i = 0; i < inputCount; i++) {
			NNMetalBufferRecord *inRecord = nn_metal_buffer_record(inputs[i]);
			uint32_t srcAxisLen = srcAxisLens[i];
			struct {
				uint32_t outer;
				uint32_t srcAxisLen;
				uint32_t dstAxisLen;
				uint32_t dstAxisOffset;
				uint32_t inner;
			} params = {
				outer,
				srcAxisLen,
				dstAxisLen,
				dstAxisOffset,
				inner,
			};
			[encoder setBuffer:inRecord->value offset:0 atIndex:0];
			[encoder setBytes:&params length:sizeof(params) atIndex:2];
			NSUInteger tgX = MIN((NSUInteger)inner, MIN(maxTG, limits.width));
			NSUInteger tgY = MIN((NSUInteger)srcAxisLen, MIN(maxTG / tgX, limits.height));
			NSUInteger tgZ = MIN((NSUInteger)outer, MIN(maxTG / (tgX * tgY), limits.depth));
			[encoder dispatchThreads:MTLSizeMake(inner, srcAxisLen, outer)
				threadsPerThreadgroup:MTLSizeMake(tgX, tgY, tgZ)];
			[scopeRecord->retainedResources addObject:inRecord->value];
			dstAxisOffset += srcAxisLen;
		}
		[scopeRecord->retainedResources addObject:resultRecord->value];
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_matmul_left_transpose(
	NNMetalScope scope,
	NNMetalBuffer left,
	NNMetalBuffer right,
	NNMetalBuffer result,
	uint32_t m,
	uint32_t n,
	uint32_t k,
	uint32_t rightDType
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *leftRecord = nn_metal_buffer_record(left);
	NNMetalBufferRecord *rightRecord = nn_metal_buffer_record(right);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);

	if (scopeRecord == NULL || leftRecord == NULL || rightRecord == NULL || resultRecord == NULL) {
		nn_metal_set_error("metal: encode left-transposed matmul: nil handle");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || leftRecord == resultRecord || rightRecord == resultRecord ||
		m == 0 || n == 0 || k == 0 || rightDType > 2) {
		nn_metal_set_error("metal: encode left-transposed matmul: invalid state, alias, dimensions or dtype");
		return NNMetalStatusError;
	}
	uint64_t leftBytes = (uint64_t)k * (uint64_t)m * sizeof(float);
	uint64_t rightElemBytes = (rightDType == 0) ? sizeof(float) : sizeof(uint16_t);
	uint64_t rightBytes = (uint64_t)k * (uint64_t)n * rightElemBytes;
	uint64_t resultBytes = (uint64_t)m * (uint64_t)n * sizeof(float);
	if (leftBytes != leftRecord->bytes || rightBytes != rightRecord->bytes || resultBytes != resultRecord->bytes) {
		nn_metal_set_error("metal: encode left-transposed matmul: buffer length mismatch");
		return NNMetalStatusError;
	}

	pthread_once(&nnMetalBatchedMatMulOnce, nn_metal_initialize_batched_matmul);
	int useTiled = (m >= 4 && n >= 8 && k >= 8);
	NSUInteger pipelineIndex = (useTiled ? NNMetalMatMulLeftTransposeF32Tiled : NNMetalMatMulLeftTransposeF32) + rightDType;
	id<MTLComputePipelineState> pipeline = nnMetalBatchedMatMulPipelines[pipelineIndex];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalBatchedMatMulError);
		return NNMetalStatusError;
	}

	MTLSize limits = [nnMetalDevice maxThreadsPerThreadgroup];
	if (useTiled) {
		if (128 > limits.width || 128 > [pipeline maxTotalThreadsPerThreadgroup]) {
			nn_metal_set_error("metal: encode left-transposed matmul: threadgroup size exceeds Metal limits");
			return NNMetalStatusError;
		}
	} else {
		NSUInteger threadWidth = 16;
		NSUInteger threadHeight = 16;
		if (threadWidth > limits.width || threadHeight > limits.height ||
			threadWidth * threadHeight > [pipeline maxTotalThreadsPerThreadgroup]) {
			nn_metal_set_error("metal: encode left-transposed matmul: threadgroup size exceeds Metal limits");
			return NNMetalStatusError;
		}
	}

	NNMetalBatchedMatMulParams params;
	memset(&params, 0, sizeof(params));
	params.m = m;
	params.n = n;
	params.k = k;
	params.totalBatches = 1;

	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode left-transposed matmul");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:leftRecord->value offset:0 atIndex:0];
		[encoder setBuffer:rightRecord->value offset:0 atIndex:1];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:2];
		[encoder setBytes:&params length:sizeof(params) atIndex:3];
		if (useTiled) {
			NSUInteger groupWidth = ((NSUInteger)n + 63) / 64;
			NSUInteger groupHeight = ((NSUInteger)m + 31) / 32;
			[encoder dispatchThreadgroups:MTLSizeMake(groupWidth, groupHeight, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
		} else {
			NSUInteger groupWidth = ((NSUInteger)n + 15) / 16;
			NSUInteger groupHeight = ((NSUInteger)m + 15) / 16;
			[encoder dispatchThreadgroups:MTLSizeMake(groupWidth, groupHeight, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
		}
		[scopeRecord->retainedResources addObject:leftRecord->value];
		[scopeRecord->retainedResources addObject:rightRecord->value];
		[scopeRecord->retainedResources addObject:resultRecord->value];
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_batched_matmul(
	NNMetalScope scope,
	NNMetalBuffer left,
	NNMetalBuffer right,
	NNMetalBuffer result,
	NNMetalBatchedMatMulParams params,
	uint32_t rightDType
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *leftRecord = nn_metal_buffer_record(left);
	NNMetalBufferRecord *rightRecord = nn_metal_buffer_record(right);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);

	if (scopeRecord == NULL || leftRecord == NULL || rightRecord == NULL || resultRecord == NULL) {
		nn_metal_set_error("metal: encode batched matmul: nil handle");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || leftRecord == resultRecord || rightRecord == resultRecord ||
		params.m == 0 || params.n == 0 || params.k == 0 ||
		params.totalBatches == 0 || params.batchRank > 4 || rightDType > 2) {
		nn_metal_set_error("metal: encode batched matmul: invalid state, alias, dimensions or dtype");
		return NNMetalStatusError;
	}
	uint64_t leftMatBytes = (uint64_t)params.m * (uint64_t)params.k * sizeof(float);
	uint64_t rightElemBytes = (rightDType == 0) ? sizeof(float) : sizeof(uint16_t);
	uint64_t rightMatBytes = (uint64_t)params.k * (uint64_t)params.n * rightElemBytes;
	uint64_t resultBytes = (uint64_t)params.totalBatches * (uint64_t)params.m * (uint64_t)params.n * sizeof(float);
	if (leftMatBytes == 0 || rightMatBytes == 0 || resultBytes != resultRecord->bytes ||
		leftRecord->bytes == 0 || leftRecord->bytes % leftMatBytes != 0 ||
		rightRecord->bytes == 0 || rightRecord->bytes % rightMatBytes != 0) {
		nn_metal_set_error("metal: encode batched matmul: buffer length mismatch");
		return NNMetalStatusError;
	}

	pthread_once(&nnMetalBatchedMatMulOnce, nn_metal_initialize_batched_matmul);
	int useTiled = (params.n >= 8 && params.k >= 8 &&
		(params.rightTransposed != 0 ? params.m >= 8 : params.m >= 4));
	NSUInteger pipelineIndex = 0;
	if (useTiled) {
		pipelineIndex = NNMetalBatchedMatMulF32TiledNN + (NSUInteger)rightDType * 2 + (params.rightTransposed != 0 ? 1 : 0);
	} else {
		pipelineIndex = NNMetalBatchedMatMulF32 + rightDType;
	}
	id<MTLComputePipelineState> pipeline = nnMetalBatchedMatMulPipelines[pipelineIndex];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalBatchedMatMulError);
		return NNMetalStatusError;
	}

	MTLSize limits = [nnMetalDevice maxThreadsPerThreadgroup];
	if (useTiled) {
		if (128 > limits.width || 128 > [pipeline maxTotalThreadsPerThreadgroup]) {
			nn_metal_set_error("metal: encode batched matmul: threadgroup size exceeds Metal limits");
			return NNMetalStatusError;
		}
	} else {
		NSUInteger threadWidth = 16;
		NSUInteger threadHeight = 16;
		if (threadWidth > limits.width || threadHeight > limits.height ||
			threadWidth * threadHeight > [pipeline maxTotalThreadsPerThreadgroup]) {
			nn_metal_set_error("metal: encode batched matmul: threadgroup size exceeds Metal limits");
			return NNMetalStatusError;
		}
	}

	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode batched matmul");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:leftRecord->value offset:0 atIndex:0];
		[encoder setBuffer:rightRecord->value offset:0 atIndex:1];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:2];
		[encoder setBytes:&params length:sizeof(params) atIndex:3];
		if (useTiled) {
			NSUInteger groupWidth = ((NSUInteger)params.n + 63) / 64;
			NSUInteger groupHeight = ((NSUInteger)params.m + 31) / 32;
			[encoder dispatchThreadgroups:MTLSizeMake(groupWidth, groupHeight, params.totalBatches)
				threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
		} else {
			NSUInteger groupWidth = ((NSUInteger)params.n + 15) / 16;
			NSUInteger groupHeight = ((NSUInteger)params.m + 15) / 16;
			[encoder dispatchThreadgroups:MTLSizeMake(groupWidth, groupHeight, params.totalBatches)
				threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
		}
		[scopeRecord->retainedResources addObject:leftRecord->value];
		[scopeRecord->retainedResources addObject:rightRecord->value];
		[scopeRecord->retainedResources addObject:resultRecord->value];
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_kv_append(
	NNMetalScope scope, NNMetalBuffer keys, NNMetalBuffer values,
	NNMetalBuffer target, uint32_t plane, uint32_t prefix
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *keyRows = nn_metal_buffer_record(keys);
	NNMetalBufferRecord *valueRows = nn_metal_buffer_record(values);
	NNMetalBufferRecord *result = nn_metal_buffer_record(target);
	uint64_t planeBytes = (uint64_t)plane * sizeof(float);
	uint64_t prefixBytes = (uint64_t)prefix * sizeof(float);

	if (scopeRecord == NULL || keyRows == NULL || valueRows == NULL || result == NULL ||
		scopeRecord->committed || keyRows == result || valueRows == result ||
		keyRows->bytes == 0 || keyRows->bytes != valueRows->bytes || prefixBytes > planeBytes ||
		keyRows->bytes > planeBytes - prefixBytes || result->bytes != 2 * planeBytes) {
		nn_metal_set_error("metal: encode KV append: invalid state, buffers or range");
		return NNMetalStatusError;
	}

	@autoreleasepool {
		nn_metal_scope_end_compute_encoder(scopeRecord);
		id<MTLBlitCommandEncoder> encoder = [scopeRecord->commandBuffer blitCommandEncoder];
		if (encoder == nil) {
			nn_metal_set_error("metal: encode KV append: create blit encoder returned nil");
			return NNMetalStatusError;
		}
		[encoder copyFromBuffer:keyRows->value sourceOffset:0 toBuffer:result->value destinationOffset:(NSUInteger)prefixBytes size:(NSUInteger)keyRows->bytes];
		[encoder copyFromBuffer:valueRows->value sourceOffset:0 toBuffer:result->value destinationOffset:(NSUInteger)(planeBytes + prefixBytes) size:(NSUInteger)valueRows->bytes];
		[encoder endEncoding];
		[scopeRecord->retainedResources addObject:keyRows->value];
		[scopeRecord->retainedResources addObject:valueRows->value];
		[scopeRecord->retainedResources addObject:result->value];
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_kv_append_f16(
	NNMetalScope scope, NNMetalBuffer keys, NNMetalBuffer values,
	NNMetalBuffer target, uint32_t plane, uint32_t prefix
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *keyRows = nn_metal_buffer_record(keys);
	NNMetalBufferRecord *valueRows = nn_metal_buffer_record(values);
	NNMetalBufferRecord *result = nn_metal_buffer_record(target);
	uint64_t planeBytes = (uint64_t)plane * sizeof(uint16_t);

	if (scopeRecord == NULL || keyRows == NULL || valueRows == NULL || result == NULL ||
		scopeRecord->committed || keyRows == result || valueRows == result ||
		keyRows->bytes == 0 || keyRows->bytes % sizeof(float) != 0 ||
		keyRows->bytes != valueRows->bytes || prefix > plane ||
		keyRows->bytes / sizeof(float) > (uint64_t)(plane - prefix) ||
		result->bytes != 2 * planeBytes) {
		nn_metal_set_error("metal: encode FP16 KV append: invalid state, buffers or range");
		return NNMetalStatusError;
	}

	pthread_once(&nnMetalAttentionMathOnce, nn_metal_initialize_attention_math);
	id<MTLComputePipelineState> pipeline = nnMetalAttentionMathPipelines[NNMetalTensorKVAppendFloat16];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalAttentionMathError);
		return NNMetalStatusError;
	}

	uint32_t count = (uint32_t)(keyRows->bytes / sizeof(float));
	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode FP16 KV append");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		uint32_t params[3] = { plane, prefix, count };
		NSUInteger threadWidth = MIN((NSUInteger)256, [pipeline maxTotalThreadsPerThreadgroup]);
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:keyRows->value offset:0 atIndex:0];
		[encoder setBuffer:valueRows->value offset:0 atIndex:1];
		[encoder setBuffer:result->value offset:0 atIndex:2];
		[encoder setBytes:params length:sizeof(params) atIndex:3];
		[encoder dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(threadWidth, 1, 1)];
		[scopeRecord->retainedResources addObject:keyRows->value];
		[scopeRecord->retainedResources addObject:valueRows->value];
		[scopeRecord->retainedResources addObject:result->value];
	}
	return NNMetalStatusSuccess;
}

static int nn_metal_attention_math_valid(
	uint32_t operation, NNMetalBufferRecord *first, NNMetalBufferRecord *second,
	NNMetalBufferRecord *target, NNMetalBufferRecord *extra, const uint32_t params[6], uint32_t threads
) {
	if (params[0] == 0 || threads == 0 || first->bytes != target->bytes ||
		first->bytes % sizeof(float) != 0 || target->bytes / sizeof(float) > UINT32_MAX) {
		return 0;
	}
	uint64_t firstCount = first->bytes / sizeof(float);
	switch (operation) {
	case NNMetalTensorRMSNorm:
		return (uint64_t)threads * params[0] == firstCount && second->bytes == (uint64_t)params[0] * sizeof(float);
	case NNMetalTensorRMSNormFloat16:
	case NNMetalTensorRMSNormBFloat16:
		return (uint64_t)threads * params[0] == firstCount && second->bytes == (uint64_t)params[0] * sizeof(uint16_t);
	case NNMetalTensorRotatePairs: {
		uint64_t secondCount = second->bytes / sizeof(float);
		uint64_t rowPairs = (uint64_t)params[0] * params[1];
		return second->bytes % sizeof(float) == 0 && rowPairs > 0 && threads % rowPairs == 0 && threads * (uint64_t)2 == firstCount &&
			second->bytes == extra->bytes && secondCount <= UINT32_MAX &&
			secondCount % params[0] == 0 && (uint64_t)params[2] + threads / rowPairs <= secondCount / params[0];
	}
	case NNMetalTensorCausalAttention:
	case NNMetalTensorCausalAttentionFloat16: {
		uint64_t elemBytes = (operation == NNMetalTensorCausalAttentionFloat16) ? sizeof(uint16_t) : sizeof(float);
		uint64_t kvRow = (uint64_t)params[0] * params[2];
		return kvRow > 0 && params[1] > 0 && params[1] % params[2] == 0 &&
			threads % params[1] == 0 && (uint64_t)threads * params[0] == firstCount &&
			params[3] <= UINT32_MAX / 2 && second->bytes == 2 * (uint64_t)params[3] * elemBytes &&
			params[3] % kvRow == 0 && params[4] > 0 && params[4] <= params[3] / kvRow && params[5] <= params[4];
	}
	default:
		return 0;
	}
}

int nn_metal_scope_encode_attention_math(
	NNMetalScope scope, uint32_t operation, NNMetalBuffer first, NNMetalBuffer second,
	NNMetalBuffer target, NNMetalBuffer extra, const uint32_t params[6], uint32_t threads
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *buffers[4] = {
		nn_metal_buffer_record(first), nn_metal_buffer_record(second),
		nn_metal_buffer_record(target), nn_metal_buffer_record(extra),
	};
	if (scopeRecord == NULL || scopeRecord->committed || operation >= NNMetalTensorGatherRowsFloat16ToFloat32 ||
		buffers[0] == NULL || buffers[1] == NULL || buffers[2] == NULL ||
		(buffers[3] != NULL) != (operation == NNMetalTensorRotatePairs) ||
		buffers[0] == buffers[2] || buffers[1] == buffers[2] || buffers[3] == buffers[2] ||
		params == NULL || !nn_metal_attention_math_valid(operation, buffers[0], buffers[1], buffers[2], buffers[3], params, threads)) {
		nn_metal_set_error("metal: encode attention math: invalid state, buffers or range");
		return NNMetalStatusError;
	}

	pthread_once(&nnMetalAttentionMathOnce, nn_metal_initialize_attention_math);
	id<MTLComputePipelineState> pipeline = nnMetalAttentionMathPipelines[operation];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalAttentionMathError);
		return NNMetalStatusError;
	}

	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode attention math");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		[encoder setComputePipelineState:pipeline];
		for (NSUInteger index = 0; index < 4 && buffers[index] != NULL; index++) {
			[encoder setBuffer:buffers[index]->value offset:0 atIndex:index];
			[scopeRecord->retainedResources addObject:buffers[index]->value];
		}
		[encoder setBytes:params length:6 * sizeof(uint32_t) atIndex:4];
		if (operation == NNMetalTensorRMSNorm ||
			operation == NNMetalTensorRMSNormFloat16 ||
			operation == NNMetalTensorRMSNormBFloat16) {
			NSUInteger tgSize = 256;
			if (params[0] <= 32) {
				tgSize = 32;
			} else if (params[0] <= 64) {
				tgSize = 64;
			} else if (params[0] <= 128) {
				tgSize = 128;
			}
			tgSize = MIN(tgSize, [pipeline maxTotalThreadsPerThreadgroup]);
			[encoder dispatchThreadgroups:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(tgSize, 1, 1)];
		} else if (operation == NNMetalTensorCausalAttention ||
			operation == NNMetalTensorCausalAttentionFloat16) {
			NSUInteger simdWidth = [pipeline threadExecutionWidth];
			if (simdWidth == 0) {
				simdWidth = 32;
			}
			uint64_t queryRows = (uint64_t)threads / params[1];
			uint64_t maxVisible = (uint64_t)params[5] + queryRows;
			if (maxVisible > params[4]) {
				maxVisible = params[4];
			}
			NSUInteger tgSize = simdWidth;
			if (params[0] <= 128) {
				if (maxVisible >= 256) {
					tgSize = simdWidth * 8;
				} else if (maxVisible >= 64) {
					tgSize = simdWidth * 4;
				}
			}
			NSUInteger maxThreads = [pipeline maxTotalThreadsPerThreadgroup];
			if (tgSize > maxThreads) {
				tgSize = (maxThreads / simdWidth) * simdWidth;
			}
			if (tgSize < simdWidth) {
				tgSize = simdWidth;
			}
			[encoder dispatchThreadgroups:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(tgSize, 1, 1)];
		} else {
			NSUInteger threadWidth = MIN([pipeline threadExecutionWidth], [pipeline maxTotalThreadsPerThreadgroup]);
			[encoder dispatchThreads:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(threadWidth, 1, 1)];
		}
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_add_row_vector(
	NNMetalScope scope,
	NNMetalBuffer values,
	NNMetalBuffer rowVector,
	uint32_t rows,
	uint32_t cols
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *valuesRecord = nn_metal_buffer_record(values);
	NNMetalBufferRecord *rowVectorRecord = nn_metal_buffer_record(rowVector);
	id<MTLComputeCommandEncoder> encoder = nil;
	NSUInteger threadWidth = 0;
	NSUInteger groupCount = 0;
	uint64_t countValue = (uint64_t)rows * cols;
	uint32_t count = 0;

	if (scopeRecord == NULL || valuesRecord == NULL || rowVectorRecord == NULL) {
		nn_metal_set_error("metal: encode row-vector addition: nil handle");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || rows == 0 || cols == 0 || countValue > UINT32_MAX ||
		countValue * sizeof(float) != valuesRecord->bytes ||
		(uint64_t)cols * sizeof(float) != rowVectorRecord->bytes) {
		nn_metal_set_error("metal: encode row-vector addition: invalid state, dimensions, or buffer length");
		return NNMetalStatusError;
	}

	@autoreleasepool {
		count = (uint32_t)countValue;
		encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode row-vector addition");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		threadWidth = MIN((NSUInteger)256, [nnMetalAddRowVectorPipeline maxTotalThreadsPerThreadgroup]);
		groupCount = ((NSUInteger)count + threadWidth - 1) / threadWidth;
		[encoder setComputePipelineState:nnMetalAddRowVectorPipeline];
		[encoder setBuffer:valuesRecord->value offset:0 atIndex:0];
		[encoder setBuffer:rowVectorRecord->value offset:0 atIndex:1];
		[encoder setBytes:&count length:sizeof(count) atIndex:2];
		[encoder setBytes:&cols length:sizeof(cols) atIndex:3];
		[encoder dispatchThreadgroups:MTLSizeMake(groupCount, 1, 1) threadsPerThreadgroup:MTLSizeMake(threadWidth, 1, 1)];
		[scopeRecord->retainedResources addObject:valuesRecord->value];
		[scopeRecord->retainedResources addObject:rowVectorRecord->value];
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_add_scaled(
	NNMetalScope scope,
	NNMetalBuffer left,
	NNMetalBuffer right,
	NNMetalBuffer result,
	float scale,
	uint32_t count
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *leftRecord = nn_metal_buffer_record(left);
	NNMetalBufferRecord *rightRecord = nn_metal_buffer_record(right);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);
	id<MTLComputeCommandEncoder> encoder = nil;
	NSUInteger threadWidth = 0;
	NSUInteger groupCount = 0;
	uint64_t bytes = (uint64_t)count * sizeof(float);

	if (scopeRecord == NULL || leftRecord == NULL || rightRecord == NULL || resultRecord == NULL) {
		nn_metal_set_error("metal: encode scaled addition: nil handle");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || count == 0 || bytes != leftRecord->bytes ||
		bytes != rightRecord->bytes || bytes != resultRecord->bytes) {
		nn_metal_set_error("metal: encode scaled addition: invalid state, element count, or buffer length");
		return NNMetalStatusError;
	}

	@autoreleasepool {
		encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode scaled addition");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		threadWidth = MIN((NSUInteger)256, [nnMetalAddScaledPipeline maxTotalThreadsPerThreadgroup]);
		groupCount = ((NSUInteger)count + threadWidth - 1) / threadWidth;
		[encoder setComputePipelineState:nnMetalAddScaledPipeline];
		[encoder setBuffer:leftRecord->value offset:0 atIndex:0];
		[encoder setBuffer:rightRecord->value offset:0 atIndex:1];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:2];
		[encoder setBytes:&scale length:sizeof(scale) atIndex:3];
		[encoder setBytes:&count length:sizeof(count) atIndex:4];
		[encoder dispatchThreadgroups:MTLSizeMake(groupCount, 1, 1) threadsPerThreadgroup:MTLSizeMake(threadWidth, 1, 1)];
		[scopeRecord->retainedResources addObject:leftRecord->value];
		[scopeRecord->retainedResources addObject:rightRecord->value];
		[scopeRecord->retainedResources addObject:resultRecord->value];
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_relu(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer result,
	uint32_t count
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *inputRecord = nn_metal_buffer_record(input);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);
	id<MTLComputeCommandEncoder> encoder = nil;
	NSUInteger threadWidth = 0;
	NSUInteger groupCount = 0;
	uint64_t bytes = (uint64_t)count * sizeof(float);

	if (scopeRecord == NULL || inputRecord == NULL || resultRecord == NULL) {
		nn_metal_set_error("metal: encode ReLU: nil handle");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || count == 0 || bytes != inputRecord->bytes || bytes != resultRecord->bytes) {
		nn_metal_set_error("metal: encode ReLU: invalid state, element count, or buffer length");
		return NNMetalStatusError;
	}

	@autoreleasepool {
		encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode ReLU");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		threadWidth = MIN((NSUInteger)256, [nnMetalReLUPipeline maxTotalThreadsPerThreadgroup]);
		groupCount = ((NSUInteger)count + threadWidth - 1) / threadWidth;
		[encoder setComputePipelineState:nnMetalReLUPipeline];
		[encoder setBuffer:inputRecord->value offset:0 atIndex:0];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:1];
		[encoder setBytes:&count length:sizeof(count) atIndex:2];
		[encoder dispatchThreadgroups:MTLSizeMake(groupCount, 1, 1) threadsPerThreadgroup:MTLSizeMake(threadWidth, 1, 1)];
		[scopeRecord->retainedResources addObject:inputRecord->value];
		[scopeRecord->retainedResources addObject:resultRecord->value];
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_relu_backward(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer outputGradient,
	NNMetalBuffer result,
	uint32_t count
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *inputRecord = nn_metal_buffer_record(input);
	NNMetalBufferRecord *outputGradientRecord = nn_metal_buffer_record(outputGradient);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);
	id<MTLComputeCommandEncoder> encoder = nil;
	NSUInteger threadWidth = 0;
	NSUInteger groupCount = 0;
	uint64_t bytes = (uint64_t)count * sizeof(float);

	if (scopeRecord == NULL || inputRecord == NULL || outputGradientRecord == NULL || resultRecord == NULL) {
		nn_metal_set_error("metal: encode ReLU backward: nil handle");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || count == 0 || bytes != inputRecord->bytes ||
		bytes != outputGradientRecord->bytes || bytes != resultRecord->bytes) {
		nn_metal_set_error("metal: encode ReLU backward: invalid state, element count, or buffer length");
		return NNMetalStatusError;
	}

	@autoreleasepool {
		encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode ReLU backward");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		threadWidth = MIN((NSUInteger)256, [nnMetalReLUBackwardPipeline maxTotalThreadsPerThreadgroup]);
		groupCount = ((NSUInteger)count + threadWidth - 1) / threadWidth;
		[encoder setComputePipelineState:nnMetalReLUBackwardPipeline];
		[encoder setBuffer:inputRecord->value offset:0 atIndex:0];
		[encoder setBuffer:outputGradientRecord->value offset:0 atIndex:1];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:2];
		[encoder setBytes:&count length:sizeof(count) atIndex:3];
		[encoder dispatchThreadgroups:MTLSizeMake(groupCount, 1, 1) threadsPerThreadgroup:MTLSizeMake(threadWidth, 1, 1)];
		[scopeRecord->retainedResources addObject:inputRecord->value];
		[scopeRecord->retainedResources addObject:outputGradientRecord->value];
		[scopeRecord->retainedResources addObject:resultRecord->value];
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_softmax_rows(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer result,
	uint32_t rows,
	uint32_t cols
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *inputRecord = nn_metal_buffer_record(input);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);
	id<MTLComputeCommandEncoder> encoder = nil;
	NSUInteger threadWidth = 0;
	NSUInteger groupCount = 0;
	uint64_t count = (uint64_t)rows * cols;
	uint64_t bytes = count * sizeof(float);

	if (scopeRecord == NULL || inputRecord == NULL || resultRecord == NULL) {
		nn_metal_set_error("metal: encode Softmax: nil handle");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || rows == 0 || cols == 0 || count > UINT32_MAX ||
		bytes != inputRecord->bytes || bytes != resultRecord->bytes) {
		nn_metal_set_error("metal: encode Softmax: invalid state, dimensions, or buffer length");
		return NNMetalStatusError;
	}

	@autoreleasepool {
		encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode Softmax");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		threadWidth = MIN((NSUInteger)256, [nnMetalSoftmaxRowsPipeline maxTotalThreadsPerThreadgroup]);
		groupCount = ((NSUInteger)rows + threadWidth - 1) / threadWidth;
		[encoder setComputePipelineState:nnMetalSoftmaxRowsPipeline];
		[encoder setBuffer:inputRecord->value offset:0 atIndex:0];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:1];
		[encoder setBytes:&rows length:sizeof(rows) atIndex:2];
		[encoder setBytes:&cols length:sizeof(cols) atIndex:3];
		[encoder dispatchThreadgroups:MTLSizeMake(groupCount, 1, 1) threadsPerThreadgroup:MTLSizeMake(threadWidth, 1, 1)];
		[scopeRecord->retainedResources addObject:inputRecord->value];
		[scopeRecord->retainedResources addObject:resultRecord->value];
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_softmax_rows_backward(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer outputGradient,
	NNMetalBuffer result,
	uint32_t rows,
	uint32_t cols
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *inputRecord = nn_metal_buffer_record(input);
	NNMetalBufferRecord *outputGradientRecord = nn_metal_buffer_record(outputGradient);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);
	id<MTLComputeCommandEncoder> encoder = nil;
	NSUInteger threadWidth = 0;
	NSUInteger groupCount = 0;
	uint64_t count = (uint64_t)rows * cols;
	uint64_t bytes = count * sizeof(float);

	if (scopeRecord == NULL || inputRecord == NULL || outputGradientRecord == NULL || resultRecord == NULL) {
		nn_metal_set_error("metal: encode Softmax backward: nil handle");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || rows == 0 || cols == 0 || count > UINT32_MAX ||
		bytes != inputRecord->bytes || bytes != outputGradientRecord->bytes ||
		bytes != resultRecord->bytes) {
		nn_metal_set_error("metal: encode Softmax backward: invalid state, dimensions, or buffer length");
		return NNMetalStatusError;
	}

	@autoreleasepool {
		encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode Softmax backward");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		threadWidth = MIN((NSUInteger)256, [nnMetalSoftmaxRowsBackwardPipeline maxTotalThreadsPerThreadgroup]);
		groupCount = ((NSUInteger)rows + threadWidth - 1) / threadWidth;
		[encoder setComputePipelineState:nnMetalSoftmaxRowsBackwardPipeline];
		[encoder setBuffer:inputRecord->value offset:0 atIndex:0];
		[encoder setBuffer:outputGradientRecord->value offset:0 atIndex:1];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:2];
		[encoder setBytes:&rows length:sizeof(rows) atIndex:3];
		[encoder setBytes:&cols length:sizeof(cols) atIndex:4];
		[encoder dispatchThreadgroups:MTLSizeMake(groupCount, 1, 1) threadsPerThreadgroup:MTLSizeMake(threadWidth, 1, 1)];
		[scopeRecord->retainedResources addObject:inputRecord->value];
		[scopeRecord->retainedResources addObject:outputGradientRecord->value];
		[scopeRecord->retainedResources addObject:resultRecord->value];
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_column_sums(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer result,
	uint32_t rows,
	uint32_t cols,
	uint32_t accumulate
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *inputRecord = nn_metal_buffer_record(input);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);
	id<MTLComputeCommandEncoder> encoder = nil;
	NSUInteger threadWidth = 0;
	NSUInteger groupCount = 0;
	uint64_t inputBytes = (uint64_t)rows * cols * sizeof(float);
	uint64_t resultBytes = (uint64_t)cols * sizeof(float);

	if (scopeRecord == NULL || inputRecord == NULL || resultRecord == NULL) {
		nn_metal_set_error("metal: encode column sums: nil handle");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || rows == 0 || cols == 0 || accumulate > 1 ||
		inputBytes != inputRecord->bytes || resultBytes != resultRecord->bytes) {
		nn_metal_set_error("metal: encode column sums: invalid state, dimensions, or buffer length");
		return NNMetalStatusError;
	}

	@autoreleasepool {
		encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode column sums");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		threadWidth = MIN((NSUInteger)256, [nnMetalColumnSumsPipeline maxTotalThreadsPerThreadgroup]);
		groupCount = ((NSUInteger)cols + threadWidth - 1) / threadWidth;
		[encoder setComputePipelineState:nnMetalColumnSumsPipeline];
		[encoder setBuffer:inputRecord->value offset:0 atIndex:0];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:1];
		[encoder setBytes:&rows length:sizeof(rows) atIndex:2];
		[encoder setBytes:&cols length:sizeof(cols) atIndex:3];
		[encoder setBytes:&accumulate length:sizeof(accumulate) atIndex:4];
		[encoder dispatchThreadgroups:MTLSizeMake(groupCount, 1, 1) threadsPerThreadgroup:MTLSizeMake(threadWidth, 1, 1)];
		[scopeRecord->retainedResources addObject:inputRecord->value];
		[scopeRecord->retainedResources addObject:resultRecord->value];
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_categorical_cross_entropy(
	NNMetalScope scope,
	NNMetalBuffer predictions,
	NNMetalBuffer targets,
	NNMetalBuffer result,
	uint32_t rows,
	uint32_t cols,
	float epsilon
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *predictionRecord = nn_metal_buffer_record(predictions);
	NNMetalBufferRecord *targetRecord = nn_metal_buffer_record(targets);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);
	id<MTLComputeCommandEncoder> encoder = nil;
	uint64_t valueBytes = (uint64_t)rows * cols * sizeof(float);

	if (scopeRecord == NULL || predictionRecord == NULL ||
		targetRecord == NULL || resultRecord == NULL) {
		nn_metal_set_error("metal: encode categorical cross entropy: nil handle");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || rows == 0 || cols == 0 ||
		!(epsilon > 0.0f && epsilon < 0.5f) ||
		valueBytes != predictionRecord->bytes ||
		valueBytes != targetRecord->bytes ||
		5 * sizeof(float) != resultRecord->bytes) {
		nn_metal_set_error("metal: encode categorical cross entropy: invalid state, dimensions, epsilon, or buffer length");
		return NNMetalStatusError;
	}

	@autoreleasepool {
		encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode categorical cross entropy");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		[encoder setComputePipelineState:nnMetalCategoricalCrossEntropyPipeline];
		[encoder setBuffer:predictionRecord->value offset:0 atIndex:0];
		[encoder setBuffer:targetRecord->value offset:0 atIndex:1];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:2];
		[encoder setBytes:&rows length:sizeof(rows) atIndex:3];
		[encoder setBytes:&cols length:sizeof(cols) atIndex:4];
		[encoder setBytes:&epsilon length:sizeof(epsilon) atIndex:5];
		[encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
		[scopeRecord->retainedResources addObject:predictionRecord->value];
		[scopeRecord->retainedResources addObject:targetRecord->value];
		[scopeRecord->retainedResources addObject:resultRecord->value];
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_categorical_cross_entropy_gradient(
	NNMetalScope scope,
	NNMetalBuffer predictions,
	NNMetalBuffer targets,
	NNMetalBuffer result,
	uint32_t rows,
	uint32_t cols,
	float epsilon
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *predictionRecord = nn_metal_buffer_record(predictions);
	NNMetalBufferRecord *targetRecord = nn_metal_buffer_record(targets);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);
	id<MTLComputeCommandEncoder> encoder = nil;
	NSUInteger threadWidth = 0;
	NSUInteger groupCount = 0;
	uint64_t countValue = (uint64_t)rows * cols;
	uint64_t bytes = countValue * sizeof(float);
	uint32_t count = 0;

	if (scopeRecord == NULL || predictionRecord == NULL ||
		targetRecord == NULL || resultRecord == NULL) {
		nn_metal_set_error("metal: encode categorical cross entropy gradient: nil handle");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || rows == 0 || cols == 0 ||
		countValue > UINT32_MAX ||
		!(epsilon > 0.0f && epsilon < 0.5f) ||
		bytes != predictionRecord->bytes ||
		bytes != targetRecord->bytes ||
		bytes != resultRecord->bytes) {
		nn_metal_set_error("metal: encode categorical cross entropy gradient: invalid state, dimensions, epsilon, or buffer length");
		return NNMetalStatusError;
	}

	@autoreleasepool {
		count = (uint32_t)countValue;
		encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode categorical cross entropy gradient");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		threadWidth = MIN(
			(NSUInteger)256,
			[nnMetalCategoricalCrossEntropyGradientPipeline maxTotalThreadsPerThreadgroup]
		);
		groupCount = ((NSUInteger)count + threadWidth - 1) / threadWidth;
		[encoder setComputePipelineState:nnMetalCategoricalCrossEntropyGradientPipeline];
		[encoder setBuffer:predictionRecord->value offset:0 atIndex:0];
		[encoder setBuffer:targetRecord->value offset:0 atIndex:1];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:2];
		[encoder setBytes:&count length:sizeof(count) atIndex:3];
		[encoder setBytes:&rows length:sizeof(rows) atIndex:4];
		[encoder setBytes:&epsilon length:sizeof(epsilon) atIndex:5];
		[encoder dispatchThreadgroups:MTLSizeMake(groupCount, 1, 1) threadsPerThreadgroup:MTLSizeMake(threadWidth, 1, 1)];
		[scopeRecord->retainedResources addObject:predictionRecord->value];
		[scopeRecord->retainedResources addObject:targetRecord->value];
		[scopeRecord->retainedResources addObject:resultRecord->value];
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_matmul(
	NNMetalScope scope,
	NNMetalBuffer left,
	NNMetalBuffer right,
	NNMetalBuffer result,
	NNMetalMatMulDimensions dimensions,
	int tensorPipeline
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *leftRecord = nn_metal_buffer_record(left);
	NNMetalBufferRecord *rightRecord = nn_metal_buffer_record(right);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);
	id<MTLComputePipelineState> pipeline = nnMetalMatMulPipeline;
	id<MTLComputeCommandEncoder> encoder = nil;
	NSUInteger threadWidth = 16;
	NSUInteger threadHeight = 16;
	NSUInteger groupWidth = 0;
	NSUInteger groupHeight = 0;
	uint64_t leftBytes = 0;
	uint64_t rightBytes = 0;
	uint64_t resultBytes = 0;

	if (scopeRecord == NULL || leftRecord == NULL || rightRecord == NULL || resultRecord == NULL) {
		nn_metal_set_error("metal: encode matrix multiplication: nil handle");
		return NNMetalStatusError;
	}
	leftBytes = (uint64_t)dimensions.leftRows * dimensions.leftCols * sizeof(float);
	rightBytes = (uint64_t)dimensions.rightRows * dimensions.rightCols * sizeof(float);
	resultBytes = (uint64_t)dimensions.resultRows * dimensions.resultCols * sizeof(float);
	if (scopeRecord->committed || dimensions.variant > 2 ||
		leftBytes != leftRecord->bytes || rightBytes != rightRecord->bytes || resultBytes != resultRecord->bytes) {
		nn_metal_set_error("metal: encode matrix multiplication: invalid state, dimensions, or buffer length");
		return NNMetalStatusError;
	}
	if (tensorPipeline) {
		int useRowRT = (dimensions.resultRows == 1 && dimensions.variant == 2);
		int useTiled = (!useRowRT &&
			(dimensions.variant == 0 || dimensions.variant == 2) &&
			dimensions.resultCols >= 8 &&
			dimensions.leftCols >= 8 &&
			dimensions.resultRows >= 4);
		NSUInteger pipelineIndex = NNMetalMatMulF32Fallback;

		pthread_once(&nnMetalTensorMatMulOnce, nn_metal_initialize_tensor_matmul);
		if (useRowRT) {
			pipelineIndex = NNMetalMatMulF32RowRT;
		} else if (useTiled) {
			pipelineIndex = (dimensions.variant == 2) ? NNMetalMatMulF32TiledNT : NNMetalMatMulF32TiledNN;
		}
		pipeline = nnMetalTensorMatMulPipelines[pipelineIndex];
		if (pipeline == nil) {
			nn_metal_set_error(nnMetalTensorMatMulError);
			return NNMetalStatusError;
		}

		MTLSize limits = [nnMetalDevice maxThreadsPerThreadgroup];
		if (useRowRT) {
			NSUInteger threads = 128;
			if (threads > limits.width || threads > [pipeline maxTotalThreadsPerThreadgroup]) {
				nn_metal_set_error("metal: encode tensor row matmul: threadgroup size exceeds Metal limits");
				return NNMetalStatusError;
			}
			@autoreleasepool {
				encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode tensor row matmul");
				if (encoder == nil) {
					return NNMetalStatusError;
				}
				NSUInteger groups = ((NSUInteger)dimensions.resultCols + 7) / 8;
				[encoder setComputePipelineState:pipeline];
				[encoder setBuffer:leftRecord->value offset:0 atIndex:0];
				[encoder setBuffer:rightRecord->value offset:0 atIndex:1];
				[encoder setBuffer:resultRecord->value offset:0 atIndex:2];
				[encoder setBytes:&dimensions length:sizeof(dimensions) atIndex:3];
				[encoder dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
				[scopeRecord->retainedResources addObject:leftRecord->value];
				[scopeRecord->retainedResources addObject:rightRecord->value];
				[scopeRecord->retainedResources addObject:resultRecord->value];
			}
			return NNMetalStatusSuccess;
		}

		if (useTiled) {
			NSUInteger threads = 128;
			if (threads > limits.width || threads > [pipeline maxTotalThreadsPerThreadgroup]) {
				nn_metal_set_error("metal: encode tensor tiled matmul: threadgroup size exceeds Metal limits");
				return NNMetalStatusError;
			}
			@autoreleasepool {
				encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode tensor tiled matmul");
				if (encoder == nil) {
					return NNMetalStatusError;
				}
				groupWidth = ((NSUInteger)dimensions.resultCols + 63) / 64;
				groupHeight = ((NSUInteger)dimensions.resultRows + 31) / 32;
				[encoder setComputePipelineState:pipeline];
				[encoder setBuffer:leftRecord->value offset:0 atIndex:0];
				[encoder setBuffer:rightRecord->value offset:0 atIndex:1];
				[encoder setBuffer:resultRecord->value offset:0 atIndex:2];
				[encoder setBytes:&dimensions length:sizeof(dimensions) atIndex:3];
				[encoder dispatchThreadgroups:MTLSizeMake(groupWidth, groupHeight, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
				[scopeRecord->retainedResources addObject:leftRecord->value];
				[scopeRecord->retainedResources addObject:rightRecord->value];
				[scopeRecord->retainedResources addObject:resultRecord->value];
			}
			return NNMetalStatusSuccess;
		}

		if (threadWidth > limits.width || threadHeight > limits.height ||
			threadWidth * threadHeight > [pipeline maxTotalThreadsPerThreadgroup]) {
			nn_metal_set_error("metal: encode tensor matmul: threadgroup size exceeds Metal limits");
			return NNMetalStatusError;
		}
	}

	@autoreleasepool {
		encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode matrix multiplication");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		groupWidth = ((NSUInteger)dimensions.resultCols + threadWidth - 1) / threadWidth;
		groupHeight = ((NSUInteger)dimensions.resultRows + threadHeight - 1) / threadHeight;
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:leftRecord->value offset:0 atIndex:0];
		[encoder setBuffer:rightRecord->value offset:0 atIndex:1];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:2];
		[encoder setBytes:&dimensions length:sizeof(dimensions) atIndex:3];
		[encoder dispatchThreadgroups:MTLSizeMake(groupWidth, groupHeight, 1) threadsPerThreadgroup:MTLSizeMake(threadWidth, threadHeight, 1)];
		[scopeRecord->retainedResources addObject:leftRecord->value];
		[scopeRecord->retainedResources addObject:rightRecord->value];
		[scopeRecord->retainedResources addObject:resultRecord->value];
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_matmul_mixed(
	NNMetalScope scope,
	NNMetalBuffer left,
	NNMetalBuffer right,
	NNMetalBuffer result,
	NNMetalMatMulDimensions dimensions,
	uint32_t weightDType
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *leftRecord = nn_metal_buffer_record(left);
	NNMetalBufferRecord *rightRecord = nn_metal_buffer_record(right);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);
	id<MTLComputePipelineState> pipeline = nil;
	id<MTLComputeCommandEncoder> encoder = nil;
	uint64_t leftBytes = 0;
	uint64_t rightBytes = 0;
	uint64_t resultBytes = 0;
	int useRowRT = 0;
	int useTiled = 0;
	NSUInteger pipelineIndex = 0;

	if (scopeRecord == NULL || leftRecord == NULL || rightRecord == NULL || resultRecord == NULL) {
		nn_metal_set_error("metal: encode mixed matrix multiplication: nil handle");
		return NNMetalStatusError;
	}
	leftBytes = (uint64_t)dimensions.leftRows * dimensions.leftCols * sizeof(float);
	rightBytes = (uint64_t)dimensions.rightRows * dimensions.rightCols * sizeof(uint16_t);
	resultBytes = (uint64_t)dimensions.resultRows * dimensions.resultCols * sizeof(float);
	if (scopeRecord->committed ||
		(dimensions.variant != 0 && dimensions.variant != 2) ||
		(weightDType != NNMetalWeightFloat16 && weightDType != NNMetalWeightBFloat16) ||
		leftBytes == 0 || rightBytes == 0 || resultBytes == 0 ||
		leftBytes != leftRecord->bytes || rightBytes != rightRecord->bytes || resultBytes != resultRecord->bytes) {
		nn_metal_set_error("metal: encode mixed matrix multiplication: invalid state, dimensions, dtype, or buffer length");
		return NNMetalStatusError;
	}

	pthread_once(&nnMetalTensorMatMulMixedOnce, nn_metal_initialize_tensor_matmul_mixed);
	useRowRT = (dimensions.resultRows == 1 && dimensions.variant == 2);
	useTiled = (!useRowRT &&
		dimensions.resultCols >= 8 &&
		dimensions.leftCols >= 8 &&
		(dimensions.variant == 0 ? dimensions.resultRows >= 4 : dimensions.resultRows >= 8));
	if (weightDType == NNMetalWeightFloat16) {
		if (useRowRT) {
			pipelineIndex = NNMetalMatMulMixedF16RowRT;
		} else if (useTiled) {
			pipelineIndex = (dimensions.variant == 2) ? NNMetalMatMulMixedF16TiledNT : NNMetalMatMulMixedF16TiledNN;
		} else {
			pipelineIndex = NNMetalMatMulMixedF16;
		}
	} else {
		if (useRowRT) {
			pipelineIndex = NNMetalMatMulMixedBF16RowRT;
		} else if (useTiled) {
			pipelineIndex = (dimensions.variant == 2) ? NNMetalMatMulMixedBF16TiledNT : NNMetalMatMulMixedBF16TiledNN;
		} else {
			pipelineIndex = NNMetalMatMulMixedBF16;
		}
	}
	pipeline = nnMetalTensorMatMulMixedPipelines[pipelineIndex];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalTensorMatMulMixedError);
		return NNMetalStatusError;
	}

	MTLSize limits = [nnMetalDevice maxThreadsPerThreadgroup];
	if (useRowRT) {
		NSUInteger threads = 128;
		if (threads > limits.width || threads > [pipeline maxTotalThreadsPerThreadgroup]) {
			nn_metal_set_error("metal: encode mixed row matmul: threadgroup size exceeds Metal limits");
			return NNMetalStatusError;
		}
		@autoreleasepool {
			encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode mixed row matmul");
			if (encoder == nil) {
				return NNMetalStatusError;
			}
			NSUInteger groups = ((NSUInteger)dimensions.resultCols + 7) / 8;
			[encoder setComputePipelineState:pipeline];
			[encoder setBuffer:leftRecord->value offset:0 atIndex:0];
			[encoder setBuffer:rightRecord->value offset:0 atIndex:1];
			[encoder setBuffer:resultRecord->value offset:0 atIndex:2];
			[encoder setBytes:&dimensions length:sizeof(dimensions) atIndex:3];
			[encoder dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
			[scopeRecord->retainedResources addObject:leftRecord->value];
			[scopeRecord->retainedResources addObject:rightRecord->value];
			[scopeRecord->retainedResources addObject:resultRecord->value];
		}
		return NNMetalStatusSuccess;
	}

	if (useTiled) {
		NSUInteger threads = 128;
		if (threads > limits.width || threads > [pipeline maxTotalThreadsPerThreadgroup]) {
			nn_metal_set_error("metal: encode mixed tiled matmul: threadgroup size exceeds Metal limits");
			return NNMetalStatusError;
		}
		@autoreleasepool {
			encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode mixed tiled matmul");
			if (encoder == nil) {
				return NNMetalStatusError;
			}
			NSUInteger groupWidth = ((NSUInteger)dimensions.resultCols + 63) / 64;
			NSUInteger groupHeight = ((NSUInteger)dimensions.resultRows + 31) / 32;
			[encoder setComputePipelineState:pipeline];
			[encoder setBuffer:leftRecord->value offset:0 atIndex:0];
			[encoder setBuffer:rightRecord->value offset:0 atIndex:1];
			[encoder setBuffer:resultRecord->value offset:0 atIndex:2];
			[encoder setBytes:&dimensions length:sizeof(dimensions) atIndex:3];
			[encoder dispatchThreadgroups:MTLSizeMake(groupWidth, groupHeight, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
			[scopeRecord->retainedResources addObject:leftRecord->value];
			[scopeRecord->retainedResources addObject:rightRecord->value];
			[scopeRecord->retainedResources addObject:resultRecord->value];
		}
		return NNMetalStatusSuccess;
	}

	NSUInteger threadWidth = 16;
	NSUInteger threadHeight = 16;
	if (threadWidth > limits.width || threadHeight > limits.height ||
		threadWidth * threadHeight > [pipeline maxTotalThreadsPerThreadgroup]) {
		nn_metal_set_error("metal: encode mixed matmul: threadgroup size exceeds Metal limits");
		return NNMetalStatusError;
	}
	@autoreleasepool {
		encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode mixed matmul");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		NSUInteger groupWidth = ((NSUInteger)dimensions.resultCols + threadWidth - 1) / threadWidth;
		NSUInteger groupHeight = ((NSUInteger)dimensions.resultRows + threadHeight - 1) / threadHeight;
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:leftRecord->value offset:0 atIndex:0];
		[encoder setBuffer:rightRecord->value offset:0 atIndex:1];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:2];
		[encoder setBytes:&dimensions length:sizeof(dimensions) atIndex:3];
		[encoder dispatchThreadgroups:MTLSizeMake(groupWidth, groupHeight, 1) threadsPerThreadgroup:MTLSizeMake(threadWidth, threadHeight, 1)];
		[scopeRecord->retainedResources addObject:leftRecord->value];
		[scopeRecord->retainedResources addObject:rightRecord->value];
		[scopeRecord->retainedResources addObject:resultRecord->value];
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_matmul_quant(
	NNMetalScope scope,
	NNMetalBuffer left,
	NNMetalBuffer right,
	NNMetalBuffer result,
	NNMetalMatMulDimensions dimensions,
	uint32_t weightDType
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *leftRecord = nn_metal_buffer_record(left);
	NNMetalBufferRecord *rightRecord = nn_metal_buffer_record(right);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);
	id<MTLComputePipelineState> pipeline = nil;
	id<MTLComputeCommandEncoder> encoder = nil;
	uint64_t leftBytes = 0;
	uint64_t rightBytes = 0;
	uint64_t resultBytes = 0;
	uint64_t blockBytes = 0;
	int useRowRT = 0;
	int useTiled = 0;
	NSUInteger pipelineIndex = 0;

	if (scopeRecord == NULL || leftRecord == NULL || rightRecord == NULL || resultRecord == NULL) {
		nn_metal_set_error("metal: encode quantized matrix multiplication: nil handle");
		return NNMetalStatusError;
	}
	if (weightDType == NNMetalWeightQ8_0) {
		blockBytes = 34;
	} else if (weightDType == NNMetalWeightQ4_0) {
		blockBytes = 18;
	} else if (weightDType == NNMetalWeightQ4_1) {
		blockBytes = 20;
	} else {
		nn_metal_set_error("metal: encode quantized matrix multiplication: unsupported weight dtype");
		return NNMetalStatusError;
	}
	if (dimensions.leftCols == 0 || (dimensions.leftCols % 32) != 0 || dimensions.rightCols != dimensions.leftCols) {
		nn_metal_set_error("metal: encode quantized matrix multiplication: inner dimension must be a positive multiple of 32");
		return NNMetalStatusError;
	}
	leftBytes = (uint64_t)dimensions.leftRows * dimensions.leftCols * sizeof(float);
	rightBytes = (uint64_t)dimensions.rightRows * ((uint64_t)dimensions.rightCols / 32) * blockBytes;
	resultBytes = (uint64_t)dimensions.resultRows * dimensions.resultCols * sizeof(float);
	if (scopeRecord->committed ||
		dimensions.variant != 2 ||
		leftBytes == 0 || rightBytes == 0 || resultBytes == 0 ||
		leftBytes != leftRecord->bytes || rightBytes != rightRecord->bytes || resultBytes != resultRecord->bytes) {
		nn_metal_set_error("metal: encode quantized matrix multiplication: invalid state, dimensions, or buffer length");
		return NNMetalStatusError;
	}

	pthread_once(&nnMetalTensorMatMulQuantOnce, nn_metal_initialize_tensor_matmul_quant);
	useRowRT = (dimensions.resultRows == 1);
	useTiled = (!useRowRT && dimensions.resultRows >= 8 && dimensions.resultCols >= 8);
	if (weightDType == NNMetalWeightQ8_0) {
		if (useRowRT) {
			pipelineIndex = NNMetalMatMulQuantQ8_0RowRT;
		} else if (useTiled) {
			pipelineIndex = NNMetalMatMulQuantQ8_0Tiled;
		} else {
			pipelineIndex = NNMetalMatMulQuantQ8_0;
		}
	} else if (weightDType == NNMetalWeightQ4_0) {
		if (useRowRT) {
			pipelineIndex = NNMetalMatMulQuantQ4_0RowRT;
		} else if (useTiled) {
			pipelineIndex = NNMetalMatMulQuantQ4_0Tiled;
		} else {
			pipelineIndex = NNMetalMatMulQuantQ4_0;
		}
	} else {
		if (useRowRT) {
			pipelineIndex = NNMetalMatMulQuantQ4_1RowRT;
		} else if (useTiled) {
			pipelineIndex = NNMetalMatMulQuantQ4_1Tiled;
		} else {
			pipelineIndex = NNMetalMatMulQuantQ4_1;
		}
	}
	pipeline = nnMetalTensorMatMulQuantPipelines[pipelineIndex];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalTensorMatMulQuantError);
		return NNMetalStatusError;
	}

	MTLSize limits = [nnMetalDevice maxThreadsPerThreadgroup];
	if (useRowRT) {
		NSUInteger threads = 128;
		if (threads > limits.width || threads > [pipeline maxTotalThreadsPerThreadgroup]) {
			nn_metal_set_error("metal: encode quantized row matmul: threadgroup size exceeds Metal limits");
			return NNMetalStatusError;
		}
		@autoreleasepool {
			encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode quantized row matmul");
			if (encoder == nil) {
				return NNMetalStatusError;
			}
			NSUInteger groups = ((NSUInteger)dimensions.resultCols + 7) / 8;
			[encoder setComputePipelineState:pipeline];
			[encoder setBuffer:leftRecord->value offset:0 atIndex:0];
			[encoder setBuffer:rightRecord->value offset:0 atIndex:1];
			[encoder setBuffer:resultRecord->value offset:0 atIndex:2];
			[encoder setBytes:&dimensions length:sizeof(dimensions) atIndex:3];
			[encoder dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
			[scopeRecord->retainedResources addObject:leftRecord->value];
			[scopeRecord->retainedResources addObject:rightRecord->value];
			[scopeRecord->retainedResources addObject:resultRecord->value];
		}
		return NNMetalStatusSuccess;
	}

	if (useTiled) {
		NSUInteger threads = 128;
		if (threads > limits.width || threads > [pipeline maxTotalThreadsPerThreadgroup]) {
			nn_metal_set_error("metal: encode quantized tiled matmul: threadgroup size exceeds Metal limits");
			return NNMetalStatusError;
		}
		@autoreleasepool {
			encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode quantized tiled matmul");
			if (encoder == nil) {
				return NNMetalStatusError;
			}
			NSUInteger groupWidth = ((NSUInteger)dimensions.resultCols + 63) / 64;
			NSUInteger groupHeight = ((NSUInteger)dimensions.resultRows + 31) / 32;
			[encoder setComputePipelineState:pipeline];
			[encoder setBuffer:leftRecord->value offset:0 atIndex:0];
			[encoder setBuffer:rightRecord->value offset:0 atIndex:1];
			[encoder setBuffer:resultRecord->value offset:0 atIndex:2];
			[encoder setBytes:&dimensions length:sizeof(dimensions) atIndex:3];
			[encoder dispatchThreadgroups:MTLSizeMake(groupWidth, groupHeight, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
			[scopeRecord->retainedResources addObject:leftRecord->value];
			[scopeRecord->retainedResources addObject:rightRecord->value];
			[scopeRecord->retainedResources addObject:resultRecord->value];
		}
		return NNMetalStatusSuccess;
	}

	NSUInteger threadWidth = 16;
	NSUInteger threadHeight = 16;
	if (threadWidth > limits.width || threadHeight > limits.height ||
		threadWidth * threadHeight > [pipeline maxTotalThreadsPerThreadgroup]) {
		nn_metal_set_error("metal: encode quantized matmul: threadgroup size exceeds Metal limits");
		return NNMetalStatusError;
	}
	@autoreleasepool {
		encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode quantized matmul");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		NSUInteger groupWidth = ((NSUInteger)dimensions.resultCols + threadWidth - 1) / threadWidth;
		NSUInteger groupHeight = ((NSUInteger)dimensions.resultRows + threadHeight - 1) / threadHeight;
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:leftRecord->value offset:0 atIndex:0];
		[encoder setBuffer:rightRecord->value offset:0 atIndex:1];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:2];
		[encoder setBytes:&dimensions length:sizeof(dimensions) atIndex:3];
		[encoder dispatchThreadgroups:MTLSizeMake(groupWidth, groupHeight, 1) threadsPerThreadgroup:MTLSizeMake(threadWidth, threadHeight, 1)];
		[scopeRecord->retainedResources addObject:leftRecord->value];
		[scopeRecord->retainedResources addObject:rightRecord->value];
		[scopeRecord->retainedResources addObject:resultRecord->value];
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_commit(NNMetalScope scope) {
	NNMetalScopeRecord *record = nn_metal_scope_record(scope);

	if (record == NULL || record->commandBuffer == nil) {
		nn_metal_set_error("metal: commit command scope: nil handle");
		return NNMetalStatusError;
	}
	if (record->committed) {
		nn_metal_set_error("metal: commit command scope: already committed");
		return NNMetalStatusError;
	}

	@autoreleasepool {
		nn_metal_scope_end_compute_encoder(record);
		[record->commandBuffer commit];
		record->committed = 1;
	}
	nn_metal_record_command_submitted();
	return NNMetalStatusSuccess;
}

int nn_metal_scope_completed(NNMetalScope scope) {
	int status = NNMetalStatusError;

	@autoreleasepool {
		status = nn_metal_scope_completion_status(nn_metal_scope_record(scope), 0);
	}
	return status;
}

int nn_metal_scope_wait(NNMetalScope scope) {
	int status = NNMetalStatusError;

	@autoreleasepool {
		status = nn_metal_scope_completion_status(nn_metal_scope_record(scope), 1);
	}
	return status;
}

void nn_metal_scope_release(NNMetalScope scope) {
	NNMetalScopeRecord *record = nn_metal_scope_record(scope);

	if (record == NULL) {
		return;
	}

	@autoreleasepool {
		nn_metal_scope_end_compute_encoder(record);
		if (record->committed && [record->commandBuffer status] != MTLCommandBufferStatusCompleted &&
			[record->commandBuffer status] != MTLCommandBufferStatusError) {
			[record->commandBuffer waitUntilCompleted];
			nn_metal_record_command_completed(record);
		}
		[record->retainedResources release];
		[record->commandBuffer release];
		record->retainedResources = nil;
		record->commandBuffer = nil;
	}
	nn_metal_record_scope_released();
	free(record);
}

void nn_metal_resource_snapshot(NNMetalResourceSnapshot *snapshot) {
	if (snapshot == NULL) {
		return;
	}

	pthread_mutex_lock(&nnMetalResourceMutex);
	memcpy(snapshot, &nnMetalResources, sizeof(*snapshot));
	pthread_mutex_unlock(&nnMetalResourceMutex);
}

int nn_metal_resource_reset(void) {
	pthread_mutex_lock(&nnMetalResourceMutex);
	if (nnMetalResources.liveBuffers != 0 || nnMetalResources.liveScopes != 0) {
		pthread_mutex_unlock(&nnMetalResourceMutex);
		nn_metal_set_error("metal: reset resource counters: runtime has live resources");
		return NNMetalStatusError;
	}
	memset(&nnMetalResources, 0, sizeof(nnMetalResources));
	pthread_mutex_unlock(&nnMetalResourceMutex);
	return NNMetalStatusSuccess;
}

const char *nn_metal_last_error(void) {
	return nnMetalLastError;
}

int nn_metal_test_missing_kernel(const char *name) {
	id<MTLFunction> function = nil;
	NSString *kernelName = nil;

	if (name == NULL || nn_metal_initialize() != NNMetalStatusSuccess) {
		nn_metal_set_error("metal: test missing kernel: invalid name or unavailable runtime");
		return NNMetalStatusError;
	}

	@autoreleasepool {
		kernelName = [NSString stringWithUTF8String:name];
		function = [nnMetalLibrary newFunctionWithName:kernelName];
		if (function == nil) {
			nn_metal_set_error_ns([NSString stringWithFormat:@"metal: kernel %@ not found", kernelName]);
			return NNMetalStatusError;
		}
		[function release];
	}
	return NNMetalStatusSuccess;
}

int nn_metal_test_compile_source(const char *sourceText) {
	NSError *error = nil;
	id<MTLLibrary> library = nil;
	NSString *source = nil;

	if (sourceText == NULL || nn_metal_initialize() != NNMetalStatusSuccess) {
		nn_metal_set_error("metal: test shader compilation: invalid source or unavailable runtime");
		return NNMetalStatusError;
	}

	@autoreleasepool {
		source = [NSString stringWithUTF8String:sourceText];
		library = [nnMetalDevice newLibraryWithSource:source options:nil error:&error];
		if (library == nil) {
			nn_metal_set_error_ns([NSString stringWithFormat:@"metal: compile test shader: %@", [error localizedDescription]]);
			return NNMetalStatusError;
		}
		[library release];
	}
	return NNMetalStatusSuccess;
}

int nn_metal_test_scope_fail(NNMetalScope scope) {
	NNMetalScopeRecord *record = nn_metal_scope_record(scope);

	if (record == NULL || record->committed) {
		nn_metal_set_error("metal: inject command failure: nil or committed scope");
		return NNMetalStatusError;
	}
	record->forcedFailure = 1;
	return NNMetalStatusSuccess;
}
