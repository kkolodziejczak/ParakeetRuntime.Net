// Part of ParakeetRuntime.Net; a C# port of NeMo-Speech.cpp (Apache-2.0), see THIRD-PARTY-NOTICES.md.
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics.X86;
using System.Runtime.Intrinsics;

namespace ParakeetRuntime.Net.Transcription.Cpu.Kernels;

internal static unsafe class PackedQ8Gemm
{
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void Multiply<TDot>(Q8Activations X, Q8Weights W, float[] Y, Epilogue e) where TDot : struct, IInt8Dot
    {
        int groups = (W.Rows + 7) / 8, threads = Math.Min(KernelThreads.Count, groups);
        Parallel.For(0, threads, KernelThreads.Options, t =>
            GroupsOfThread<TDot>(X, W, Y, e, (int)((long)groups * t / threads), (int)((long)groups * (t + 1) / threads)));
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    static void GroupsOfThread<TDot>(Q8Activations X, Q8Weights W, float[] Y, Epilogue e, int start, int end) where TDot : struct, IInt8Dot
    {
        fixed (sbyte* xq = X.Q, wq = W.Q) fixed (float* xd = X.D, wd = W.D, y = Y, bias = W.Bias) fixed (int* xs = X.Sums)
            for (int g = start; g < end; g++)
            {
                sbyte* wg = wq + (long)g * 8 * W.K; float* dg = wd + g * 8 * W.Blocks;
                float* bg = FloatPointer.OffsetOrNull(bias, g * 8);
                int n0 = g * 8;
                if (g + 1 < end && W.Rows - n0 >= 16)
                {
                    TwoGroups<TDot>(X, W, xq, xd, xs, wg, dg, bg, y + n0, e);
                    g++;
                }
                else
                    OneGroup<TDot>(X, W, xq, xd, xs, wg, dg, bg, y + n0, Math.Min(8, W.Rows - n0), e);
            }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    static void TwoGroups<TDot>(Q8Activations X, Q8Weights W, sbyte* xq, float* xd, int* xs, sbyte* wg, float* dg, float* bg, float* yg, Epilogue e) where TDot : struct, IInt8Dot
    {
        int m0 = 0;
        for (; m0 + 4 <= X.Rows; m0 += 4)
            Tile4x16<TDot>(xq + (long)m0 * X.K, xd + m0 * X.Blocks, xs + m0 * X.Blocks, X.K, X.Blocks, wg, dg, bg, yg + (long)m0 * W.Rows, W.Rows, e);
        for (int m = m0; m < X.Rows; m++)
            for (int half = 0; half < 2; half++)
                Tile1<TDot>(xq + (long)m * X.K, xd + m * X.Blocks, xs + m * X.Blocks, X.Blocks, wg + half * 8 * W.K, dg + half * 8 * W.Blocks, FloatPointer.OffsetOrNull(bg, half * 8), yg + (long)m * W.Rows + half * 8, 8, e);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    static void OneGroup<TDot>(Q8Activations X, Q8Weights W, sbyte* xq, float* xd, int* xs, sbyte* wg, float* dg, float* bg, float* yg, int nc, Epilogue e) where TDot : struct, IInt8Dot
    {
        int m0 = 0;
        for (; m0 + 4 <= X.Rows; m0 += 4)
            Tile4<TDot>(xq + (long)m0 * X.K, xd + m0 * X.Blocks, xs + m0 * X.Blocks, X.K, X.Blocks, wg, dg, bg, yg + (long)m0 * W.Rows, W.Rows, nc, e);
        for (; m0 < X.Rows; m0++)
            Tile1<TDot>(xq + (long)m0 * X.K, xd + m0 * X.Blocks, xs + m0 * X.Blocks, X.Blocks, wg, dg, bg, yg + (long)m0 * W.Rows, nc, e);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    static void Tile4x16<TDot>(sbyte* x, float* xd, int* xs, int K, int blocks, sbyte* w, float* wd, float* bias, float* y, int N, Epilogue e) where TDot : struct, IInt8Dot
    {
        Vector256<float> f0 = default, f1 = default, f2 = default, f3 = default, h0 = default, h1 = default, h2 = default, h3 = default;
        sbyte* x1 = x + K, x2 = x1 + K, x3 = x2 + K, v = w + 8 * K; float* vd = wd + 8 * blocks;
        for (int b = 0; b < blocks; b++)
        {
            var i0 = TDot.Start(xs[b]); var i1 = TDot.Start(xs[blocks + b]); var i2 = TDot.Start(xs[2 * blocks + b]);
            var i3 = TDot.Start(xs[3 * blocks + b]); var j0 = i0; var j1 = i1; var j2 = i2; var j3 = i3;
            sbyte* wb = w + b * 256, vb = v + b * 256; int o = b * 32;
            for (int c = 0; c < 32; c += 4)
            {
                var wv = TDot.Weights(Avx.LoadVector256(wb + c * 8)); var vv = TDot.Weights(Avx.LoadVector256(vb + c * 8));
                var a = Vector256.Create(*(int*)(x + o + c)).AsSByte(); i0 = TDot.Add(i0, a, wv); j0 = TDot.Add(j0, a, vv);
                a = Vector256.Create(*(int*)(x1 + o + c)).AsSByte(); i1 = TDot.Add(i1, a, wv); j1 = TDot.Add(j1, a, vv);
                a = Vector256.Create(*(int*)(x2 + o + c)).AsSByte(); i2 = TDot.Add(i2, a, wv); j2 = TDot.Add(j2, a, vv);
                a = Vector256.Create(*(int*)(x3 + o + c)).AsSByte(); i3 = TDot.Add(i3, a, wv); j3 = TDot.Add(j3, a, vv);
            }
            var s = Avx.LoadVector256(wd + b * 8); var t = Avx.LoadVector256(vd + b * 8);
            var d0 = Vector256.Create(xd[b]); var d1 = Vector256.Create(xd[blocks + b]); var d2 = Vector256.Create(xd[2 * blocks + b]);
            f0 = Fma.MultiplyAdd(Avx.ConvertToVector256Single(i0), s * d0, f0); h0 = Fma.MultiplyAdd(Avx.ConvertToVector256Single(j0), t * d0, h0);
            f1 = Fma.MultiplyAdd(Avx.ConvertToVector256Single(i1), s * d1, f1); h1 = Fma.MultiplyAdd(Avx.ConvertToVector256Single(j1), t * d1, h1);
            f2 = Fma.MultiplyAdd(Avx.ConvertToVector256Single(i2), s * d2, f2); h2 = Fma.MultiplyAdd(Avx.ConvertToVector256Single(j2), t * d2, h2);
            var d3 = Vector256.Create(xd[3 * blocks + b]);
            f3 = Fma.MultiplyAdd(Avx.ConvertToVector256Single(i3), s * d3, f3); h3 = Fma.MultiplyAdd(Avx.ConvertToVector256Single(j3), t * d3, h3);
        }
        float* b2 = FloatPointer.OffsetOrNull(bias, 8);
        Store(f0, bias, y, 8, e); Store(h0, b2, y + 8, 8, e);
        Store(f1, bias, y + N, 8, e); Store(h1, b2, y + N + 8, 8, e);
        Store(f2, bias, y + 2 * N, 8, e); Store(h2, b2, y + 2 * N + 8, 8, e);
        Store(f3, bias, y + 3 * N, 8, e); Store(h3, b2, y + 3 * N + 8, 8, e);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    static void Tile4<TDot>(sbyte* x, float* xd, int* xs, int K, int blocks, sbyte* w, float* wd, float* bias, float* y, int N, int nc, Epilogue e) where TDot : struct, IInt8Dot
    {
        Vector256<float> f0 = default, f1 = default, f2 = default, f3 = default;
        sbyte* x1 = x + K, x2 = x1 + K, x3 = x2 + K;
        for (int b = 0; b < blocks; b++)
        {
            var i0 = TDot.Start(xs[b]); var i1 = TDot.Start(xs[blocks + b]); var i2 = TDot.Start(xs[2 * blocks + b]); var i3 = TDot.Start(xs[3 * blocks + b]);
            sbyte* wb = w + b * 256; int o = b * 32;
            for (int c = 0; c < 32; c += 4)
            {
                var wv = TDot.Weights(Avx.LoadVector256(wb + c * 8));
                i0 = TDot.Add(i0, Vector256.Create(*(int*)(x + o + c)).AsSByte(), wv);
                i1 = TDot.Add(i1, Vector256.Create(*(int*)(x1 + o + c)).AsSByte(), wv);
                i2 = TDot.Add(i2, Vector256.Create(*(int*)(x2 + o + c)).AsSByte(), wv);
                i3 = TDot.Add(i3, Vector256.Create(*(int*)(x3 + o + c)).AsSByte(), wv);
            }
            var s = Avx.LoadVector256(wd + b * 8);
            f0 = Fma.MultiplyAdd(Avx.ConvertToVector256Single(i0), s * Vector256.Create(xd[b]), f0);
            f1 = Fma.MultiplyAdd(Avx.ConvertToVector256Single(i1), s * Vector256.Create(xd[blocks + b]), f1);
            f2 = Fma.MultiplyAdd(Avx.ConvertToVector256Single(i2), s * Vector256.Create(xd[2 * blocks + b]), f2);
            f3 = Fma.MultiplyAdd(Avx.ConvertToVector256Single(i3), s * Vector256.Create(xd[3 * blocks + b]), f3);
        }
        Store(f0, bias, y, nc, e); Store(f1, bias, y + N, nc, e); Store(f2, bias, y + 2 * N, nc, e); Store(f3, bias, y + 3 * N, nc, e);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    static void Tile1<TDot>(sbyte* x, float* xd, int* xs, int blocks, sbyte* w, float* wd, float* bias, float* y, int nc, Epilogue e) where TDot : struct, IInt8Dot
    {
        Vector256<float> f = default;
        for (int b = 0; b < blocks; b++)
        {
            var i = TDot.Start(xs[b]);
            sbyte* wb = w + b * 256; int o = b * 32;
            for (int c = 0; c < 32; c += 4)
                i = TDot.Add(i, Vector256.Create(*(int*)(x + o + c)).AsSByte(), TDot.Weights(Avx.LoadVector256(wb + c * 8)));
            f = Fma.MultiplyAdd(Avx.ConvertToVector256Single(i), Avx.LoadVector256(wd + b * 8) * Vector256.Create(xd[b]), f);
        }
        Store(f, bias, y, nc, e);
    }

    const int OutputsPerGroup = 8;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static void Store(Vector256<float> f, float* bias, float* y, int nc, Epilogue e)
    {
        if (bias != null) f += Avx.LoadVector256(bias);
        if (e.Activation == Activation.Silu) f /= Vector256<float>.One + Vector256.Exp(-f);
        if (nc == OutputsPerGroup) StoreWholeGroup(f, y, e);
        else StoreFirstOfGroup(f, y, nc, e);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static void StoreWholeGroup(Vector256<float> f, float* y, Epilogue e)
    {
        if (e.Add) f = Fma.MultiplyAdd(f, Vector256.Create(e.Scale), Avx.LoadVector256(y));
        Avx.Store(y, f);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static void StoreFirstOfGroup(Vector256<float> f, float* y, int nc, Epilogue e)
    {
        float* group = stackalloc float[OutputsPerGroup];
        if (e.Add)
            for (int j = 0; j < nc; j++) group[j] = y[j];
        StoreWholeGroup(f, group, e);
        for (int j = 0; j < nc; j++) y[j] = group[j];
    }
}
