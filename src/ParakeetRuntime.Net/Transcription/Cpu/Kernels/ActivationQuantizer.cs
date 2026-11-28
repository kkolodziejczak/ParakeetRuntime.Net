// Part of ParakeetRuntime.Net; a C# port of NeMo-Speech.cpp (Apache-2.0), see THIRD-PARTY-NOTICES.md.
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics.X86;
using System.Runtime.Intrinsics;

namespace ParakeetRuntime.Net.Transcription.Cpu.Kernels;

internal static unsafe class ActivationQuantizer
{
    const int WidestRowWithInverseScalesOnStack = 32 * 1024;
    const float SilentBlockInverse = 0f;

    public static Q8Activations Quantize(float[] x, int m, int k) => Quantize(x, m, k, avx2: CpuInstructions.HasAvx2AndFma);

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static Q8Activations Quantize(float[] x, int m, int k, bool avx2)
    {
        if (avx2 && !CpuInstructions.HasAvx2AndFma)
            throw new PlatformNotSupportedException("This CPU has no AVX2 and FMA.");
        ArgumentOutOfRangeException.ThrowIfGreaterThan(k, WidestRowWithInverseScalesOnStack);
        var q = EncoderScratch.Quant(m, k);
        Parallel.For(0, m, KernelThreads.Options, r => QuantizeRow(x, r, k, q, avx2));
        return q;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    static void QuantizeRow(float[] x, int r, int k, Q8Activations q, bool avx2)
    {
        int blocks = q.Blocks;
        float* inverses = stackalloc float[blocks];
        fixed (float* xp = x, d = q.D) fixed (sbyte* qp = q.Q) fixed (int* sums = q.Sums)
        {
            float* row = xp + (long)r * k, scales = d + r * blocks;
            if (avx2) LargestMagnitudes256(row, blocks, scales); else LargestMagnitudes128(row, blocks, scales);
            ScalesRoundedToHalf(scales, inverses, blocks);
            if (avx2) Round256(row, blocks, inverses, qp + (long)r * k, sums + r * blocks);
            else Round128(row, blocks, inverses, qp + (long)r * k, sums + r * blocks);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static void ScalesRoundedToHalf(float* largestThenScales, float* inverses, int blocks)
    {
        for (int b = 0; b < blocks; b++)
        {
            float amax = largestThenScales[b], scale = (float)(Half)(amax / 127f);
            largestThenScales[b] = scale;
            inverses[b] = float.IsFinite(amax) && scale != 0 ? 127f / amax : SilentBlockInverse;
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
    static void LargestMagnitudes256(float* x, int blocks, float* largest)
    {
        var withoutSignBit = Vector256.Create(int.MaxValue);
        int* bits = (int*)x;
        for (int b = 0; b < blocks; b++, bits += 32)
        {
            var m = Avx2.Max(Avx2.Max(Avx2.And(Avx.LoadVector256(bits), withoutSignBit), Avx2.And(Avx.LoadVector256(bits + 8), withoutSignBit)),
                             Avx2.Max(Avx2.And(Avx.LoadVector256(bits + 16), withoutSignBit), Avx2.And(Avx.LoadVector256(bits + 24), withoutSignBit)));
            var half = Sse41.Max(m.GetLower(), m.GetUpper());
            half = Sse41.Max(half, Sse2.Shuffle(half, 0b_01_00_11_10));
            largest[b] = Sse41.Max(half, Sse2.Shuffle(half, 0b_10_11_00_01)).AsSingle().ToScalar();
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
    static void Round256(float* x, int blocks, float* inverses, sbyte* q, int* sums)
    {
        var perHalfPackToSequentialOrder = Vector256.Create(0, 4, 1, 5, 2, 6, 3, 7);
        for (int b = 0; b < blocks; b++, x += 32, q += 32)
        {
            if (inverses[b] == SilentBlockInverse)
            {
                Vector256<sbyte>.Zero.Store(q);
                sums[b] = 0;
                continue;
            }
            var inverse = Vector256.Create(inverses[b]);
            Vector256<int> ia = RoundToInt(Avx.LoadVector256(x), inverse), ib = RoundToInt(Avx.LoadVector256(x + 8), inverse);
            Vector256<int> ic = RoundToInt(Avx.LoadVector256(x + 16), inverse), ie = RoundToInt(Avx.LoadVector256(x + 24), inverse);
            var packed = Avx2.PackSignedSaturate(Avx2.PackSignedSaturate(ia, ib), Avx2.PackSignedSaturate(ic, ie));
            Avx2.PermuteVar8x32(packed.AsInt32(), perHalfPackToSequentialOrder).AsSByte().Store(q);
            sums[b] = Vector256.Sum(Avx2.Add(Avx2.Add(ia, ib), Avx2.Add(ic, ie)));
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static Vector256<int> RoundToInt(Vector256<float> x, Vector256<float> inverse) =>
        Avx.ConvertToVector256Int32WithTruncation(Avx.RoundToNearestInteger(Avx.Multiply(x, inverse)));

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    static void LargestMagnitudes128(float* x, int blocks, float* largest)
    {
        for (int b = 0; b < blocks; b++, x += 32)
        {
            var m = Vector128.Max(Vector128.Max(Vector128.Abs(Vector128.Load(x)), Vector128.Abs(Vector128.Load(x + 4))),
                                  Vector128.Max(Vector128.Abs(Vector128.Load(x + 8)), Vector128.Abs(Vector128.Load(x + 12))));
            for (int i = 16; i < 32; i += 8)
                m = Vector128.Max(m, Vector128.Max(Vector128.Abs(Vector128.Load(x + i)), Vector128.Abs(Vector128.Load(x + i + 4))));
            largest[b] = MathF.Max(MathF.Max(m[0], m[1]), MathF.Max(m[2], m[3]));
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    static void Round128(float* x, int blocks, float* inverses, sbyte* q, int* sums)
    {
        for (int block = 0; block < blocks; block++, x += 32, q += 32)
        {
            float inverse = inverses[block];
            if (inverse == SilentBlockInverse)
            {
                new Span<sbyte>(q, 32).Clear();
                sums[block] = 0;
                continue;
            }
            var sum = Vector128<int>.Zero;
            for (int i = 0; i < 32; i += 16)
            {
                var a = RoundBlock(Vector128.Load(x + i), inverse); var b = RoundBlock(Vector128.Load(x + i + 4), inverse);
                var c = RoundBlock(Vector128.Load(x + i + 8), inverse); var e = RoundBlock(Vector128.Load(x + i + 12), inverse);
                Vector128.Narrow(Vector128.Narrow(a, b), Vector128.Narrow(c, e)).Store(q + i);
                sum += a + b + c + e;
            }
            sums[block] = Vector128.Sum(sum);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static Vector128<int> RoundBlock(Vector128<float> x, float inverse)
    {
        return Vector128.ConvertToInt32(Vector128.Round(x * inverse));
    }
}
