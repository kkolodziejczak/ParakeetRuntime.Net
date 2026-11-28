namespace ParakeetRuntime.Net.Transcription.Gpu;

internal enum GpuEpilogue : uint
{
    Store = 0,
    Silu = 1,
    AddResidual = 2,
    AddHalfResidual = 3,
}
