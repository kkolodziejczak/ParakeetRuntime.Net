namespace ParakeetRuntime.Net.Transcription.Gpu;

internal sealed record GpuFeedForwardWeights(GpuNormWeights Norm, GpuQ8Weight In, GpuQ8Weight Out);
