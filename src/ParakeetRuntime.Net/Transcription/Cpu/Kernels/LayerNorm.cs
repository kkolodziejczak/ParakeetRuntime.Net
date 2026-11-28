// Part of ParakeetRuntime.Net; a C# port of NeMo-Speech.cpp (Apache-2.0), see THIRD-PARTY-NOTICES.md.
using System.Numerics;
using System.Runtime.CompilerServices;

namespace ParakeetRuntime.Net.Transcription.Cpu.Kernels;

internal static unsafe class LayerNorm
{
    const float Epsilon = 1e-5f;

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float[] Apply(float[] x, int m, int d, float[] g, float[] b)
    {
        var o = EncoderScratch.Rent(checked(m * d));
        Parallel.For(0, m, KernelThreads.Options, [MethodImpl(MethodImplOptions.AggressiveOptimization)] (r) =>
        {
            fixed (float* xp = x, op = o, gp = g, bp = b)
                NormRow(xp + (long)r * d, op + (long)r * d, gp, bp, d);
        });
        return o;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    static void NormRow(float* x, float* o, float* g, float* b, int d)
    {
        int n = Vector<float>.Count;
        var sum = Vector<float>.Zero;
        for (int i = 0; i < d; i += n) sum += Vector.Load(x + i);
        var mean = Vector.Sum(sum) / d;
        var squares = Vector<float>.Zero;
        for (int i = 0; i < d; i += n) { var t = Vector.Load(x + i) - new Vector<float>(mean); squares += t * t; }
        var inverse = new Vector<float>(1f / MathF.Sqrt(Vector.Sum(squares) / d + Epsilon));
        for (int i = 0; i < d; i += n)
            ((Vector.Load(x + i) - new Vector<float>(mean)) * inverse * Vector.Load(g + i) + Vector.Load(b + i)).Store(o + i);
    }
}
