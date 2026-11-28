namespace ParakeetRuntime.Net.Transcription.Gpu;

internal readonly record struct GpuQ8Weight(int Rows, int K, ulong QByteOffset, ulong DByteOffset, ulong BiasByteOffset, bool HasBias);
