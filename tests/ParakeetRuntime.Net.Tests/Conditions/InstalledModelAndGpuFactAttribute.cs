using ParakeetRuntime.Net.Models;
using ParakeetRuntime.Net.Tests.Transcription.Gpu;

namespace ParakeetRuntime.Net.Tests.Conditions;

internal sealed class InstalledModelAndGpuFactAttribute : FactAttribute
{
    public InstalledModelAndGpuFactAttribute()
    {
        if (!SpeechModel.Default().IsInstalled)
            Skip = "The speech model is not installed on this machine.";
        else if (!GpuTestSupport.HasDiscreteGpu)
            Skip = "No eligible discrete D3D12 GPU available on this machine.";
    }
}
