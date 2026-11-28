namespace ParakeetRuntime.Net.Transcription.Gpu.Weights;

internal sealed record GpuDecoderWeights(ulong Embedding, GpuLstmLayerWeights[] Lstm, GpuQ8Weight JointPrediction, GpuQ8Weight JointOutput);
