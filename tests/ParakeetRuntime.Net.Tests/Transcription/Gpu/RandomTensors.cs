using ParakeetRuntime.Net.Transcription.ModelFile;

namespace ParakeetRuntime.Net.Tests.Transcription.Gpu;

internal static class RandomTensors
{
    public static float[] Floats(Random random, int count, double range = 2) =>
        Enumerable.Range(0, count).Select(_ => (float)(random.NextDouble() * range - range / 2)).ToArray();

    public static Q8Matrix Q8(Random random, int rows, int k, float scaleDivisor = 50f)
    {
        var w = new Q8Matrix(rows, k);
        for (var i = 0; i < w.Q.Length; i++)
            w.Q[i] = (sbyte)random.Next(-127, 128);
        for (var i = 0; i < w.D.Length; i++)
            w.D[i] = (float)(Half)((float)random.NextDouble() / scaleDivisor);
        return w;
    }
}
