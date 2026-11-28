namespace ParakeetRuntime.Net.Tests.Transcription.Gpu;

internal static class GpuAssert
{
    public static void Close(float[] expected, float[] actual, float relativeTolerance)
    {
        for (int i = 0; i < expected.Length; i++)
            Assert.Equal(expected[i], actual[i], tolerance: relativeTolerance * Math.Max(1f, Math.Abs(expected[i])));
    }
}
