using System.Diagnostics;
using System.Globalization;
using System.Numerics;
using ParakeetRuntime.Net.Transcription.Cpu;
using ParakeetRuntime.Net.Transcription.Cpu.Kernels;
using ParakeetRuntime.Net.Transcription.ModelFile;

namespace ParakeetRuntime.Net.Cli.Benchmarks.CpuKernels;

internal static class CpuBench
{
    private const int D = 1024, Heads = 8;

    public static int Run(string[] args)
    {
        CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
        var arguments = new BenchmarkArguments(args);
        arguments.PinAffinityAndThreads();
        if (ChosenInt8Path(arguments) is not { } path)
            return 2;
        var frameCounts = (arguments.Value("--frames") ?? "250,1500").Split(',').Select(int.Parse).ToArray();
        Console.WriteLine($"CPU kernels, {path}, {KernelThreads.Count} threads, affinity 0x{Process.GetCurrentProcess().ProcessorAffinity:X}, best of {KernelTimer.Runs}");
        var random = new Random(1);
        var weights = LayerShape.All.Select(shape => RandomInputs.Weights(random, shape.N, shape.K, path)).ToArray();
        foreach (var frames in frameCounts)
            TimeEncoderLayer(frames, weights);
        return 0;
    }

    private static Int8Path? ChosenInt8Path(BenchmarkArguments arguments)
    {
        if (arguments.Value("--int8-path") is not { } name)
            return CpuInstructions.BestInt8Path;
        if (Enum.TryParse(name, out Int8Path path) && CpuInstructions.Supports(path))
            return path;
        Console.Error.WriteLine($"--int8-path is one this CPU has: {string.Join(", ", Enum.GetValues<Int8Path>().Where(CpuInstructions.Supports))}.");
        return null;
    }

    private static void TimeEncoderLayer(int frames, Q8Weights[] weights)
    {
        var total = 0.0;
        for (var s = 0; s < LayerShape.All.Length; s++)
            total += TimeProduct(frames, s, LayerShape.All[s], weights[s]);
        total += TimeAttention(frames);
        Console.WriteLine($"  T={frames,5}  {"kernels",-10} {"",22}  {total,8:0.00} ms");
    }

    private static double TimeProduct(int frames, int s, LayerShape shape, Q8Weights w)
    {
        if (shape.SkippedAt(frames))
            return 0;
        int rows = frames * shape.RowsPerFrame - (shape.RowsPerFrame - 1);
        var inputs = new Random(frames * 100 + s);
        var x = RandomInputs.Floats(inputs, rows * shape.K, 1f);
        var y = shape.AddsToResidual ? RandomInputs.Floats(inputs, rows * shape.N, 1f) : [];
        var ms = KernelTimer.BestOf(() =>
        {
            if (shape.AddsToResidual)
                Q8Linear.AddScaled(x, rows, w, shape.ResidualScale, y);
            else
                y = Q8Linear.Apply(x, rows, w, shape.Activation);
        });
        var quantizeMs = KernelTimer.BestOf(() => ActivationQuantizer.Quantize(x, rows, shape.K));
        Console.WriteLine($"  T={frames,5}  {shape.Name,-10} {rows,5} x {shape.K,4} x {shape.N,4}  {ms * shape.TimesPerLayer,8:0.00} ms (quantizing {quantizeMs * shape.TimesPerLayer:0.00})  {OutputChecksum.Of(y)}");
        return ms * shape.TimesPerLayer;
    }

    private static double TimeAttention(int frames)
    {
        var inputs = new Random(frames * 100 + LayerShape.All.Length);
        var (qkv, u, v) = (RandomInputs.Floats(inputs, frames * 3 * D, 1f), RandomInputs.Floats(inputs, D, 0.1f), RandomInputs.Floats(inputs, D, 0.1f));
        int positionsRows = 2 * frames - 1, stride = positionsRows + 4 * Vector<float>.Count;
        var positions = RandomInputs.Floats(inputs, D * stride, 1f);
        var ctx = new float[frames * D];
        var ms = KernelTimer.BestOf(() => RelativeAttention.Apply(qkv, frames, D, Heads, u, v, positions, stride, 0, ctx));
        Console.WriteLine($"  T={frames,5}  {"attention",-10} {frames,5} frames, {Heads} heads       {ms,8:0.00} ms  {OutputChecksum.Of(ctx)}");
        return ms;
    }
}
