namespace ParakeetRuntime.Net.Transcription.Gpu;

internal sealed record GpuDecoderWeights(ulong Embedding, GpuLstmLayerWeights[] Lstm, GpuQ8Weight JointPrediction, GpuQ8Weight JointOutput);
