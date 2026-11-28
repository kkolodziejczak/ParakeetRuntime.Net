// Part of ParakeetRuntime.Net; a C# port of NeMo-Speech.cpp (Apache-2.0), see THIRD-PARTY-NOTICES.md.
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using ParakeetRuntime.Net.Transcription.ModelFile;

namespace ParakeetRuntime.Net.Transcription.Cpu.Kernels;

internal sealed class Q8Weights
{
    public Int8Path Path { get; }
    public int Rows { get; }
    public int K { get; }
    public int Blocks { get; }
    public sbyte[] Q { get; }
    public float[] D { get; }
    public float[]? Bias { get; }

    private Q8Weights(Int8Path path, int rows, int k, sbyte[] q, float[] d, float[]? bias)
    {
        Path = path;
        Rows = rows;
        K = k;
        Blocks = k / 32;
        Q = q;
        D = d;
        Bias = bias;
    }

    public static Q8Weights Pack(Q8Matrix takenOver, float[]? bias, Int8Path path)
    {
        if (!CpuInstructions.Supports(path))
            throw new PlatformNotSupportedException($"This CPU has no {path} int8 product.");
        if (path == Int8Path.Portable)
            return new Q8Weights(path, takenOver.Rows, takenOver.K, takenOver.Q, takenOver.D, bias);
        int groups = (takenOver.Rows + 7) / 8;
        var (q, d) = takenOver.Rows % 8 == 0 ? (takenOver.Q, takenOver.D) : PaddedToWholeGroups(takenOver, groups);
        int blocks = takenOver.K / 32;
        Parallel.For(0, groups,
            () => (Rows: new sbyte[8 * takenOver.K], Scales: new float[8 * blocks]),
            (g, _, scratch) =>
            {
                PackGroupInterleavingRowsByFourBytes(takenOver, g, scratch.Rows, scratch.Scales, q, d);
                return scratch;
            },
            _ => { });
        return new Q8Weights(path, takenOver.Rows, takenOver.K, q, d, bias is null ? null : PaddedBias(bias, groups));
    }

    private static (sbyte[] Q, float[] D) PaddedToWholeGroups(Q8Matrix source, int groups) =>
        (new sbyte[checked(groups * 8 * source.K)], new float[groups * 8 * (source.K / 32)]);

    private static float[] PaddedBias(float[] bias, int groups)
    {
        var padded = new float[groups * 8];
        bias.CopyTo(padded, 0);
        return padded;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void PackGroupInterleavingRowsByFourBytes(Q8Matrix source, int g, sbyte[] rows, float[] scales, sbyte[] q, float[] d)
    {
        int k = source.K, blocks = k / 32, count = Math.Min(8, source.Rows - g * 8);
        Array.Clear(rows); Array.Clear(scales);
        Array.Copy(source.Q, (long)g * 8 * k, rows, 0, count * k);
        Array.Copy(source.D, g * 8 * blocks, scales, 0, count * blocks);
        var rowWords = MemoryMarshal.Cast<sbyte, int>(rows.AsSpan());
        var groupWords = MemoryMarshal.Cast<sbyte, int>(q.AsSpan(g * 8 * k, 8 * k));
        int wordsPerRow = k / 4;
        for (int j = 0; j < 8; j++)
            for (int b = 0; b < blocks; b++)
            {
                d[(g * blocks + b) * 8 + j] = scales[j * blocks + b];
                for (int c = 0; c < 8; c++)
                    groupWords[b * 64 + c * 8 + j] = rowWords[j * wordsPerRow + b * 8 + c];
            }
    }
}
