// Part of ParakeetRuntime.Net; a C# port of NeMo-Speech.cpp (Apache-2.0), see THIRD-PARTY-NOTICES.md.
using System.Buffers;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics.X86;
using System.Runtime.Intrinsics;

namespace ParakeetRuntime.Net.Transcription.Cpu.Kernels;

internal sealed unsafe class RelativeAttention
{
    const int DestinationRowsPerSourceCacheLine = 16;

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static (float[] Table, int Stride) TransposePositions(float[] p, int P, int d)
    {
        int stride = P + 4 * Vector<float>.Count;
        var t = EncoderScratch.Rent(d * stride);
        KernelThreads.ForRanges((d + DestinationRowsPerSourceCacheLine - 1) / DestinationRowsPerSourceCacheLine, [MethodImpl(MethodImplOptions.AggressiveOptimization)] (start, end) =>
        {
            for (int block = start; block < end; block++)
            {
                int c0 = block * DestinationRowsPerSourceCacheLine, c1 = Math.Min(d, c0 + DestinationRowsPerSourceCacheLine);
                for (int r = 0; r < P; r++)
                    for (int c = c0; c < c1; c++)
                        t[(long)c * stride + r] = p[(long)r * d + c];
                for (int c = c0; c < c1; c++)
                    Array.Clear(t, c * stride + P, stride - P);
            }
        });
        return (t, stride);
    }

    const int QueryRowsPerAttentionTask = 32;

    readonly float[] qkv, u, v, positions, ctx;
    readonly int T, d, heads, dk, pair, width, blocks, stride, first;
    readonly float scale;
    readonly float[] qu, qv, keysInColumnPairRuns, valuesInColumnPairRuns;

    private RelativeAttention(float[] qkv, int T, int d, int heads, float[] u, float[] v, float[] positions, int stride, int first, float[] ctx)
    {
        (this.qkv, this.T, this.d, this.heads, this.u, this.v, this.positions, this.stride, this.first, this.ctx) = (qkv, T, d, heads, u, v, positions, stride, first, ctx);
        dk = d / heads; pair = 2 * Vector<float>.Count; width = (T + pair - 1) / pair * pair; blocks = (T + QueryRowsPerAttentionTask - 1) / QueryRowsPerAttentionTask;
        FloatGemm.RequireVectorPairs(dk, nameof(dk));
        scale = 1f / MathF.Sqrt(dk);
        qu = EncoderScratch.Rent(T * d);
        qv = EncoderScratch.Rent(T * d);
        keysInColumnPairRuns = EncoderScratch.Rent(d * width);
        valuesInColumnPairRuns = EncoderScratch.Rent(T * d);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void Apply(float[] qkv, int T, int d, int heads, float[] u, float[] v, float[] positions, int stride, int first, float[] ctx)
    {
        var attention = new RelativeAttention(qkv, T, d, heads, u, v, positions, stride, first, ctx);
        KernelThreads.For(T, attention.LayOutRowPerHead);
        KernelThreads.For(heads * attention.blocks, attention.AttendBlockOfQueryRows);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    void LayOutRowPerHead(int i)
    {
        fixed (float* row = &qkv[i * 3 * d], up = u, vp = v, qup = qu, qvp = qv, kp = keysInColumnPairRuns, valuesp = valuesInColumnPairRuns)
            for (int h = 0, c = 0; h < heads; h++)
            {
                float* quRow = qup + ((long)h * T + i) * dk, qvRow = qvp + ((long)h * T + i) * dk;
                float* keyColumn = kp + (long)h * dk * width + i / pair * dk * pair + i % pair;
                float* valueRow = valuesp + (long)h * dk * T + i * pair;
                for (int e = 0; e < dk; e += Vector<float>.Count)
                {
                    var q = Vector.Load(row + c + e);
                    (q + Vector.Load(up + c + e)).Store(quRow + e);
                    (q + Vector.Load(vp + c + e)).Store(qvRow + e);
                }
                for (int e = 0; e < dk; e++)
                {
                    keyColumn[e * pair] = row[d + c + e];
                    valueRow[(e - e % pair) * T + e % pair] = row[2 * d + c + e];
                }
                c += dk;
            }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    void AttendBlockOfQueryRows(int task)
    {
        int h = task / blocks, i0 = task % blocks * QueryRowsPerAttentionTask, rows = Math.Min(QueryRowsPerAttentionTask, T - i0);
        var scores = ArrayPool<float>.Shared.Rent(QueryRowsPerAttentionTask * width);
        fixed (float* s = scores, qup = qu, qvp = qv, kp = keysInColumnPairRuns, pp = positions, vp = valuesInColumnPairRuns, cp = ctx)
        {
            float* qur = qup + (h * T + i0) * dk, qvr = qvp + (h * T + i0) * dk;
            float* kh = kp + h * dk * width, ph = pp + (long)h * dk * stride + first + T - 1 - i0;
            Scores(qur, qvr, kh, ph, s, rows);
            for (int r = 0; r < rows; r++)
                Softmax(s + r * width, T, width);
            WeightedValues(s, vp + (long)h * dk * T, cp, h, i0, rows);
        }
        ArrayPool<float>.Shared.Return(scores);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    void Scores(float* qur, float* qvr, float* kh, float* ph, float* s, int rows)
    {
        for (int j0 = 0; j0 < width; j0 += pair)
            for (int r0 = 0; r0 < rows; r0 += 4)
                if (rows - r0 >= 4) ScoreTile4(qur + r0 * dk, qvr + r0 * dk, dk, kh + j0 * dk, pair, ph + j0 - r0, stride, s + r0 * width + j0, width, scale);
                else for (int r = r0; r < rows; r++) ScoreTile1(qur + r * dk, qvr + r * dk, dk, kh + j0 * dk, pair, ph + j0 - r, stride, s + r * width + j0, scale);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    void WeightedValues(float* s, float* vh, float* cp, int h, int i0, int rows)
    {
        for (int n0 = 0; n0 < dk; n0 += pair)
            for (int r0 = 0; r0 < rows; r0 += 4)
                FloatGemm.Rows(s + r0 * width, width, vh + n0 * T, pair, cp + (i0 + r0) * d + h * dk + n0, d, Math.Min(4, rows - r0), pair, T, null, relu: false);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    static void ScoreTile4(float* qu, float* qv, int dk, float* k, int ldk, float* p, int ldp, float* s, int lds, float scale)
    {
        int v = Vector<float>.Count;
        Vector<float> a00 = default, a01 = default, a10 = default, a11 = default, a20 = default, a21 = default, a30 = default, a31 = default;
        for (int e = 0; e < dk; e++)
        {
            float* kr = k + e * ldk; var k0 = Vector.Load(kr); var k1 = Vector.Load(kr + v);
            var q = new Vector<float>(qu[e]); a00 = FloatGemm.MultiplyAdd(q, k0, a00); a01 = FloatGemm.MultiplyAdd(q, k1, a01);
            q = new Vector<float>(qu[dk + e]); a10 = FloatGemm.MultiplyAdd(q, k0, a10); a11 = FloatGemm.MultiplyAdd(q, k1, a11);
            q = new Vector<float>(qu[2 * dk + e]); a20 = FloatGemm.MultiplyAdd(q, k0, a20); a21 = FloatGemm.MultiplyAdd(q, k1, a21);
            q = new Vector<float>(qu[3 * dk + e]); a30 = FloatGemm.MultiplyAdd(q, k0, a30); a31 = FloatGemm.MultiplyAdd(q, k1, a31);
        }
        for (int e = 0; e < dk; e++)
        {
            float* pr = p + (long)e * ldp;
            var q = new Vector<float>(qv[e]); a00 = FloatGemm.MultiplyAdd(q, Vector.Load(pr), a00); a01 = FloatGemm.MultiplyAdd(q, Vector.Load(pr + v), a01);
            q = new Vector<float>(qv[dk + e]); a10 = FloatGemm.MultiplyAdd(q, Vector.Load(pr - 1), a10); a11 = FloatGemm.MultiplyAdd(q, Vector.Load(pr - 1 + v), a11);
            q = new Vector<float>(qv[2 * dk + e]); a20 = FloatGemm.MultiplyAdd(q, Vector.Load(pr - 2), a20); a21 = FloatGemm.MultiplyAdd(q, Vector.Load(pr - 2 + v), a21);
            q = new Vector<float>(qv[3 * dk + e]); a30 = FloatGemm.MultiplyAdd(q, Vector.Load(pr - 3), a30); a31 = FloatGemm.MultiplyAdd(q, Vector.Load(pr - 3 + v), a31);
        }
        var sc = new Vector<float>(scale);
        (a00 * sc).Store(s); (a01 * sc).Store(s + v); s += lds;
        (a10 * sc).Store(s); (a11 * sc).Store(s + v); s += lds;
        (a20 * sc).Store(s); (a21 * sc).Store(s + v); s += lds;
        (a30 * sc).Store(s); (a31 * sc).Store(s + v);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    static void ScoreTile1(float* qu, float* qv, int dk, float* k, int ldk, float* p, int ldp, float* s, float scale)
    {
        int v = Vector<float>.Count;
        Vector<float> a0 = default, a1 = default;
        for (int e = 0; e < dk; e++)
        {
            float* kr = k + e * ldk, pr = p + (long)e * ldp;
            var q = new Vector<float>(qu[e]); a0 = FloatGemm.MultiplyAdd(q, Vector.Load(kr), a0); a1 = FloatGemm.MultiplyAdd(q, Vector.Load(kr + v), a1);
            q = new Vector<float>(qv[e]); a0 = FloatGemm.MultiplyAdd(q, Vector.Load(pr), a0); a1 = FloatGemm.MultiplyAdd(q, Vector.Load(pr + v), a1);
        }
        (a0 * scale).Store(s); (a1 * scale).Store(s + v);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    static void Softmax(float* s, int n, int width)
    {
        int v = Vector<float>.Count;
        for (int j = n; j < width; j++) s[j] = float.NegativeInfinity;
        var max = new Vector<float>(float.NegativeInfinity);
        for (int j = 0; j < width; j += v) max = LargerOf(max, Vector.Load(s + j));
        float m = float.NegativeInfinity;
        for (int l = 0; l < v; l++) m = MathF.Max(m, max[l]);
        var sum = Vector<float>.Zero;
        for (int j = 0; j < width; j += v) { var e = Vector.Exp(Vector.Load(s + j) - new Vector<float>(m)); e.Store(s + j); sum += e; }
        var inverse = new Vector<float>(1f / Vector.Sum(sum));
        for (int j = 0; j < width; j += v) (Vector.Load(s + j) * inverse).Store(s + j);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static Vector<float> LargerOf(Vector<float> a, Vector<float> b) =>
        Vector<float>.Count == 8 && Avx.IsSupported ? Avx.Max(a.AsVector256(), b.AsVector256()).AsVector() : Vector.Max(a, b);
}
