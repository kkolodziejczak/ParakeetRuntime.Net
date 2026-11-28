using System.Diagnostics;
using ParakeetRuntime.Net.Transcription.Gpu.Direct3D;
using static ParakeetRuntime.Net.Transcription.Gpu.Direct3D.D3D12Native;

namespace ParakeetRuntime.Net.Cli.Benchmarks.GpuGemm;

internal sealed class CompiledPipelines : IDisposable
{
    private readonly List<nint> pipelines = [];

    public nint this[int variant] => pipelines[variant];

    public static CompiledPipelines Compile(D3D12Device gpu, IReadOnlyList<GemmVariant> variants)
    {
        var compiled = new CompiledPipelines();
        try
        {
            foreach (var variant in variants)
                compiled.pipelines.Add(CompileTimed(gpu, variant));
            return compiled;
        }
        catch
        {
            compiled.Dispose();
            throw;
        }
    }

    private static nint CompileTimed(D3D12Device gpu, GemmVariant variant)
    {
        var compile = Stopwatch.StartNew();
        var pipeline = variant.File is null
            ? gpu.EmbeddedPipeline("Q8Gemm.hlsl", variant.Entry)
            : gpu.CompilePipeline(File.ReadAllText(variant.File), variant.File, variant.Entry);
        Console.WriteLine($"  {variant.Entry} from {Path.GetFileName(variant.File ?? "shipped")} compiled in {compile.Elapsed.TotalMilliseconds:0} ms");
        return pipeline;
    }

    public void Dispose()
    {
        foreach (var pipeline in pipelines)
        {
            var released = pipeline;
            SafeRelease(ref released);
        }
    }
}
