using ParakeetRuntime.Net.Transcription.Gpu.Direct3D;

namespace ParakeetRuntime.Net.Cli.Benchmarks.GpuGemm;

internal static class GemmBench
{
    public static int Run(string[] args)
    {
        if (GemmOptions.Read(new BenchmarkArguments(args)) is not { } options)
            return 2;
        foreach (var adapter in D3D12Device.EnumerateAdapters().Where(options.Includes))
        {
            using var gpu = D3D12Device.TryCreate(adapterNameFilter: adapter.Name);
            if (gpu is not null)
                RunOn(gpu, options);
        }
        return 0;
    }

    private static void RunOn(D3D12Device gpu, GemmOptions options)
    {
        Console.WriteLine($"== {gpu.AdapterName}");
        using var pipelines = CompiledPipelines.Compile(gpu, options.Variants);
        foreach (var frames in options.FrameCounts)
            ReportLayer(frames, ConformerLayer.Measure(gpu, pipelines, options.Variants, frames));
    }

    private static void ReportLayer(int frames, IReadOnlyList<VariantMeasurement> measurements)
    {
        var baselineMs = measurements[0].LayerMs;
        foreach (var measured in measurements)
            Console.WriteLine($"  T={frames,5}  {measured.Variant.Entry,-12} {measured.Variant.Tile,2}x{measured.Variant.Tile,-2} {Path.GetFileName(measured.Variant.File ?? "shipped"),-14}  {measured.LayerMs,7:0.000} ms per layer  {baselineMs / measured.LayerMs,5:0.00}x  worst relative difference {measured.WorstDifference:E1}" +
                (measured.Unwritten > 0 ? $", {measured.Unwritten} outputs NOT WRITTEN" : ""));
    }
}
