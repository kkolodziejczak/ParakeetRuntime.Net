namespace ParakeetRuntime.Net.Transcription.Gpu.Weights;

internal sealed record GpuConvolutionModuleWeights(
    GpuNormWeights Norm, GpuQ8Weight Pointwise1, ulong Depthwise, ulong BatchNormScale, ulong BatchNormShift, GpuQ8Weight Pointwise2);
