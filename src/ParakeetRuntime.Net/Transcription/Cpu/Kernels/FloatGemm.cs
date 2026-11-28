// Part of ParakeetRuntime.Net; a C# port of NeMo-Speech.cpp (Apache-2.0), see THIRD-PARTY-NOTICES.md.
using System.Numerics;
using System.Runtime.CompilerServices;

namespace ParakeetRuntime.Net.Transcription.Cpu.Kernels;

internal static unsafe class FloatGemm
{
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float[] GemmRelu(float[] x, int m, float[] weightsTransposed, int n, int k, float[] bias)
    {
        var y = new float[(long)m * n];
        GemmReluInto(x, m, weightsTransposed, n, k, bias, y);
        return y;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void GemmReluInto(float[] x, int m, float[] weightsTransposed, int n, int k, float[] bias, float[] y)
    {
        RequireVectorPairs(n, nameof(n));
        int tiles = (m + 3) / 4;
        KernelThreads.ForRanges(tiles, [MethodImpl(MethodImplOptions.AggressiveOptimization)] (start, end) =>
        {
            fixed (float* xp = x, wp = weightsTransposed, yp = y, bp = bias)
                for (int tile = start; tile < end; tile++)
                    Rows(xp + (long)tile * 4 * k, k, wp, n, yp + (long)tile * 4 * n, n, Math.Min(4, m - tile * 4), n, k, bp, relu: true);
        });
    }

    public static void RequireVectorPairs(int n, string name)
    {
        if (n % (2 * Vector<float>.Count) != 0)
            throw new ArgumentException($"{name} = {n} is not a multiple of {2 * Vector<float>.Count} floats.", name);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void Rows(float* x, int ldx, float* w, int ldw, float* y, int ldy, int rows, int n, int k, float* bias, bool relu)
    {
        for (int n0 = 0; n0 < n; n0 += 2 * Vector<float>.Count)
            if (rows == 4) Tile4(x, ldx, w + n0, ldw, y + n0, ldy, k, FloatPointer.OffsetOrNull(bias, n0), relu);
            else for (int r = 0; r < rows; r++) Tile1(x + (long)r * ldx, w + n0, ldw, y + (long)r * ldy + n0, k, FloatPointer.OffsetOrNull(bias, n0), relu);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    static void Tile4(float* x, int ldx, float* w, int ldw, float* y, int ldy, int k, float* bias, bool relu)
    {
        int v = Vector<float>.Count;
        Vector<float> b0 = bias == null ? default : Vector.Load(bias), b1 = bias == null ? default : Vector.Load(bias + v);
        Vector<float> a00 = b0, a01 = b1, a10 = b0, a11 = b1, a20 = b0, a21 = b1, a30 = b0, a31 = b1;
        float* x1 = x + ldx, x2 = x1 + ldx, x3 = x2 + ldx;
        for (int i = 0; i < k; i++, w += ldw)
        {
            var w0 = Vector.Load(w); var w1 = Vector.Load(w + v);
            var s = new Vector<float>(x[i]); a00 = MultiplyAdd(s, w0, a00); a01 = MultiplyAdd(s, w1, a01);
            s = new Vector<float>(x1[i]); a10 = MultiplyAdd(s, w0, a10); a11 = MultiplyAdd(s, w1, a11);
            s = new Vector<float>(x2[i]); a20 = MultiplyAdd(s, w0, a20); a21 = MultiplyAdd(s, w1, a21);
            s = new Vector<float>(x3[i]); a30 = MultiplyAdd(s, w0, a30); a31 = MultiplyAdd(s, w1, a31);
        }
        StorePair(a00, a01, y, relu); StorePair(a10, a11, y + ldy, relu);
        StorePair(a20, a21, y + 2 * ldy, relu); StorePair(a30, a31, y + 3 * ldy, relu);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    static void Tile1(float* x, float* w, int ldw, float* y, int k, float* bias, bool relu)
    {
        int v = Vector<float>.Count;
        Vector<float> a0 = bias == null ? default : Vector.Load(bias), a1 = bias == null ? default : Vector.Load(bias + v);
        for (int i = 0; i < k; i++, w += ldw)
        {
            var s = new Vector<float>(x[i]);
            a0 = MultiplyAdd(s, Vector.Load(w), a0); a1 = MultiplyAdd(s, Vector.Load(w + v), a1);
        }
        StorePair(a0, a1, y, relu);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static void StorePair(Vector<float> a, Vector<float> b, float* y, bool relu)
    {
        if (relu) { a = Vector.Max(a, Vector<float>.Zero); b = Vector.Max(b, Vector<float>.Zero); }
        a.Store(y); b.Store(y + Vector<float>.Count);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<float> MultiplyAdd(Vector<float> a, Vector<float> b, Vector<float> c) =>
        CpuInstructions.HasAvx2AndFma ? Vector.FusedMultiplyAdd(a, b, c) : a * b + c;
}
