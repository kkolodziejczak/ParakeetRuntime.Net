namespace ParakeetRuntime.Net.Tests.Transcription.Gpu;

internal sealed class GpuTheoryAttribute : TheoryAttribute
{
    public GpuTheoryAttribute()
    {
        if (!GpuTestSupport.HasHardwareGpu)
            Skip = "No eligible hardware D3D12 GPU available on this machine.";
    }
}
