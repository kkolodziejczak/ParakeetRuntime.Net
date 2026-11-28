using ParakeetRuntime.Net.Recording;

namespace ParakeetRuntime.Net.Tests.Conditions;

internal sealed class MicrophoneFactAttribute : FactAttribute
{
    public MicrophoneFactAttribute()
    {
        if (!HasMicrophone())
            Skip = "This machine has no microphone.";
    }

    private static bool HasMicrophone()
    {
        try
        {
            return new Microphone().Devices().Count > 0;
        }
        catch (IOException)
        {
            return false;
        }
    }
}
