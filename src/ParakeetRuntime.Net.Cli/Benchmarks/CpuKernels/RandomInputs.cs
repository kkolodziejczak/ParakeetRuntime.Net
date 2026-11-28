using ParakeetRuntime.Net.Transcription.Cpu.Kernels;
using ParakeetRuntime.Net.Transcription.ModelFile;

namespace ParakeetRuntime.Net.Cli.Benchmarks.CpuKernels;

internal static class RandomInputs
{
    public static Q8Weights Weights(Random random, int n, int k, Int8Path path)
    {
        var m = new Q8Matrix(n, k);
        for (var i = 0; i < m.Q.Length; i++)
            m.Q[i] = (sbyte)random.Next(-127, 128);
        for (var i = 0; i < m.D.Length; i++)
            m.D[i] = (float)(Half)(random.NextDouble() / 50);
        return Q8Weights.Pack(m, null, path);
    }

    public static float[] Floats(Random random, int count, float scale)
    {
        var values = new float[count];
        for (var i = 0; i < count; i++)
            values[i] = (float)(random.NextDouble() * 2 - 1) * scale;
        return values;
    }
}
