using System.Diagnostics;
using System.Globalization;
using System.Numerics;
using ParakeetRuntime.Net.Transcription.Cpu.Kernels;
using ParakeetRuntime.Net.Transcription.Cpu;
using ParakeetRuntime.Net.Transcription.ModelFile;

namespace ParakeetRuntime.Net.Cli.Benchmarks;

internal static class CpuBench
{
    private const int D = 1024, Heads = 8, Runs = 7;
    private const int MostFramesUsingTheLoadTimePositionTable = 251;
    private const ulong FnvOffsetBasis = 14695981039346656037UL, FnvPrime = 1099511628211UL;

    private static readonly (string Name, int N, int K, int RowsPerFrame, int TimesPerLayer, Output Output)[] LayerShapes =
    [
        ("ff in", 4096, 1024, 1, 2, Output.Silu),
        ("ff out", 1024, 4096, 1, 2, Output.AddHalfToResidual),
        ("qkv", 3072, 1024, 1, 1, Output.Plain),
        ("positions", 1024, 1024, 2, 1, Output.Plain),
        ("out, pw2", 1024, 1024, 1, 2, Output.AddToResidual),
        ("pw1", 2048, 1024, 1, 1, Output.Plain),
    ];

    private enum Output { Plain, Silu, AddHalfToResidual, AddToResidual }

    public static int Run(string[] args)
    {
        CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
        string? Value(string name) => Array.IndexOf(args, name) is var i and >= 0 && i + 1 < args.Length ? args[i + 1] : null;
        if (Value("--affinity") is { } mask)
            Process.GetCurrentProcess().ProcessorAffinity = (nint)long.Parse(mask.Replace("0x", "", StringComparison.OrdinalIgnoreCase), NumberStyles.HexNumber);
        if (Value("--threads") is { } threads)
            KernelThreads.OverrideBudgetForBenchmark(int.Parse(threads, CultureInfo.InvariantCulture));
        var path = CpuInstructions.BestInt8Path;
        if (Value("--int8-path") is { } name && (!Enum.TryParse(name, out path) || !CpuInstructions.Supports(path)))
        {
            Console.Error.WriteLine($"--int8-path is one this CPU has: {string.Join(", ", Enum.GetValues<Int8Path>().Where(CpuInstructions.Supports))}.");
            return 2;
        }
        var frameCounts = (Value("--frames") ?? "250,1500").Split(',').Select(int.Parse).ToArray();
        Console.WriteLine($"CPU kernels, {path}, {KernelThreads.Count} threads, affinity 0x{Process.GetCurrentProcess().ProcessorAffinity:X}, best of {Runs}");

        var random = new Random(1);
        var weights = LayerShapes.Select(shape => RandomWeights(random, shape.N, shape.K, path)).ToArray();
        foreach (var frames in frameCounts)
        {
            var total = 0.0;
            for (var s = 0; s < LayerShapes.Length; s++)
            {
                var (shape, w) = (LayerShapes[s], weights[s]);
                if (shape.Name == "positions" && frames <= MostFramesUsingTheLoadTimePositionTable)
                    continue;
                int rows = frames * shape.RowsPerFrame - (shape.RowsPerFrame - 1);
                var inputs = new Random(frames * 100 + s);
                var x = RandomFloats(inputs, rows * shape.K, 1f);
                bool residual = shape.Output is Output.AddHalfToResidual or Output.AddToResidual;
                var y = residual ? RandomFloats(inputs, rows * shape.N, 1f) : [];
                var ms = Best(() =>
                {
                    if (residual)
                        Q8Linear.AddScaled(x, rows, w, shape.Output == Output.AddHalfToResidual ? 0.5f : 1f, y);
                    else
                        y = Q8Linear.Apply(x, rows, w, shape.Output == Output.Silu ? Activation.Silu : Activation.None);
                });
                var quantizeMs = Best(() => ActivationQuantizer.Quantize(x, rows, shape.K));
                total += ms * shape.TimesPerLayer;
                Console.WriteLine($"  T={frames,5}  {shape.Name,-10} {rows,5} x {shape.K,4} x {shape.N,4}  {ms * shape.TimesPerLayer,8:0.00} ms (quantizing {quantizeMs * shape.TimesPerLayer:0.00})  {Checksum(y)}");
            }
            {
                var inputs = new Random(frames * 100 + LayerShapes.Length);
                var (qkv, u, v) = (RandomFloats(inputs, frames * 3 * D, 1f), RandomFloats(inputs, D, 0.1f), RandomFloats(inputs, D, 0.1f));
                int positionsRows = 2 * frames - 1, stride = positionsRows + 4 * Vector<float>.Count;
                var positions = RandomFloats(inputs, D * stride, 1f);
                var ctx = new float[frames * D];
                var ms = Best(() => RelativeAttention.Apply(qkv, frames, D, Heads, u, v, positions, stride, 0, ctx));
                total += ms;
                Console.WriteLine($"  T={frames,5}  {"attention",-10} {frames,5} frames, {Heads} heads       {ms,8:0.00} ms  {Checksum(ctx)}");
            }
            Console.WriteLine($"  T={frames,5}  {"kernels",-10} {"",22}  {total,8:0.00} ms");
        }
        return 0;
    }

    private static double Best(Action run)
    {
        var scratch = new EncoderScratch();
        using var utterance = scratch.BeginUtterance();
        var best = double.MaxValue;
        for (var i = 0; i <= Runs; i++)
        {
            scratch.Rewind();
            var clock = Stopwatch.StartNew();
            run();
            if (i > 0)
                best = Math.Min(best, clock.Elapsed.TotalMilliseconds);
        }
        return best;
    }

    private static Q8Weights RandomWeights(Random random, int n, int k, Int8Path path)
    {
        var m = new Q8Matrix(n, k);
        for (var i = 0; i < m.Q.Length; i++)
            m.Q[i] = (sbyte)random.Next(-127, 128);
        for (var i = 0; i < m.D.Length; i++)
            m.D[i] = (float)(Half)(random.NextDouble() / 50);
        return Q8Weights.Pack(m, null, path);
    }

    private static float[] RandomFloats(Random random, int count, float scale)
    {
        var values = new float[count];
        for (var i = 0; i < count; i++)
            values[i] = (float)(random.NextDouble() * 2 - 1) * scale;
        return values;
    }

    private static string Checksum(float[] values)
    {
        var hash = FnvOffsetBasis;
        foreach (var value in values)
            hash = (hash ^ (uint)BitConverter.SingleToInt32Bits(value)) * FnvPrime;
        return $"bits {hash:X16}";
    }
}
