using ParakeetRuntime.Net.Models;

namespace ParakeetRuntime.Net.Tests.Conditions;

internal sealed class InstalledModelFactAttribute : FactAttribute
{
    public InstalledModelFactAttribute()
    {
        if (!SpeechModel.Default().IsInstalled)
            Skip = "The speech model is not installed on this machine.";
    }
}
