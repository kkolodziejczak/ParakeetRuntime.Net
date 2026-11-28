using ParakeetRuntime.Net.Transcription.Gpu.Direct3D;

namespace ParakeetRuntime.Net.Cli.Benchmarks.GpuGemm;

internal sealed record GemmOptions(IReadOnlyList<GemmVariant> Variants, int[] FrameCounts, string? AdapterFilter)
{
    public static GemmOptions? Read(BenchmarkArguments arguments)
    {
        if (GemmVariant.ReadAll(arguments) is not { } variants)
            return null;
        var frameCounts = FrameCountsAfter(arguments);
        var device = arguments.Value("--device") ?? "gpu";
        if (!IsGpu(device))
        {
            Console.Error.WriteLine($"--gemm-bench runs on GPUs only: --device gpu or gpu:<adapter>, not {device}.");
            return null;
        }
        return new GemmOptions(variants, frameCounts, device == "gpu" ? null : device["gpu:".Length..]);
    }

    private static int[] FrameCountsAfter(BenchmarkArguments arguments) =>
        (arguments.Value("--frames") ?? "1500,250").Split(',').Select(int.Parse).ToArray();

    private static bool IsGpu(string device) => device == "gpu" || device.StartsWith("gpu:", StringComparison.Ordinal);

    public bool Includes(GpuAdapterInfo adapter) =>
        adapter.MeetsMinimumMemory && (AdapterFilter is null || adapter.Name.Contains(AdapterFilter, StringComparison.OrdinalIgnoreCase));
}
