// Part of ParakeetRuntime.Net; a C# port of NeMo-Speech.cpp (Apache-2.0), see THIRD-PARTY-NOTICES.md.
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;

namespace ParakeetRuntime.Net.Transcription.Cpu.Kernels;

internal static unsafe class PortableQ8Gemm
{
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void Multiply(Q8Activations X, Q8Weights W, float[] Y, Epilogue e)
    {
        Parallel.For(0, W.Rows, KernelThreads.Options, [MethodImpl(MethodImplOptions.AggressiveOptimization)] (n) =>
        {
            fixed (sbyte* xq = X.Q, wq = W.Q)
                for (int m = 0; m < X.Rows; m++)
                {
                    float sum = 0;
                    for (int b = 0; b < X.Blocks; b++)
                        sum += BlockDot(xq + m * X.K + b * 32, wq + n * W.K + b * 32) * X.D[m * X.Blocks + b] * W.D[n * W.Blocks + b];
                    long i = (long)m * W.Rows + n;
                    Y[i] = e.Apply(sum + (W.Bias?[n] ?? 0f), Y[i]);
                }
        });
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    static int BlockDot(sbyte* x, sbyte* w)
    {
        var acc = Vector128<int>.Zero;
        for (int half = 0; half < 32; half += 16)
        {
            var (xl, xh) = Vector128.Widen(Vector128.Load(x + half));
            var (wl, wh) = Vector128.Widen(Vector128.Load(w + half));
            var (p0, p1) = Vector128.Widen(xl * wl);
            var (p2, p3) = Vector128.Widen(xh * wh);
            acc += p0 + p1 + p2 + p3;
        }
        return Vector128.Sum(acc);
    }
}
