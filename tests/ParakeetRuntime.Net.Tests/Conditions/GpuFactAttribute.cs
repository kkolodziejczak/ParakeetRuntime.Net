using ParakeetRuntime.Net.Tests.Transcription.Gpu;

namespace ParakeetRuntime.Net.Tests.Conditions;

internal sealed class GpuFactAttribute : FactAttribute
{
    public GpuFactAttribute()
    {
        if (!GpuTestSupport.HasHardwareGpu)
            Skip = "No eligible hardware D3D12 GPU available on this machine.";
    }
}
