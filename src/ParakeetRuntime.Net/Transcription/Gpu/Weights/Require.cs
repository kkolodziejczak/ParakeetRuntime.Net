namespace ParakeetRuntime.Net.Transcription.Gpu.Weights;

internal static class Require
{
    public static void That(bool condition, string message)
    {
        if (!condition)
            throw new InvalidDataException(message);
    }
}
