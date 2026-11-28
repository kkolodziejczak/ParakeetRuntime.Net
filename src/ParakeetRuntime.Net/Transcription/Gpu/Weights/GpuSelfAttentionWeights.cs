namespace ParakeetRuntime.Net.Transcription.Gpu.Weights;

internal sealed record GpuSelfAttentionWeights(
    GpuNormWeights Norm, GpuQ8Weight QueryKeyValue, GpuQ8Weight Positions, ulong PositionBiasU, ulong PositionBiasV, GpuQ8Weight Out);
