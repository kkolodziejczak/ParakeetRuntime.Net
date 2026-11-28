namespace ParakeetRuntime.Net.Transcription.Gpu;

internal static class Require
{
    public static void That(bool condition, string message)
    {
        if (!condition)
            throw new InvalidDataException(message);
    }
}
