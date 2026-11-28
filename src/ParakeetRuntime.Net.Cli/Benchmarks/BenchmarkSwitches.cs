using ParakeetRuntime.Net.Cli.Benchmarks.Corpus;
using ParakeetRuntime.Net.Cli.Benchmarks.CpuKernels;
using ParakeetRuntime.Net.Cli.Benchmarks.GpuGemm;

namespace ParakeetRuntime.Net.Cli.Benchmarks;

internal static class BenchmarkSwitches
{
    private static readonly (string Switch, Func<string[], Task<int>> Run)[] Benchmarks =
    [
        ("--list-gpus", _ => Task.FromResult(GpuList.Run())),
        ("--corpus", CorpusBench.RunAsync),
        ("--gemm-bench", args => Task.FromResult(GemmBench.Run(args))),
        ("--cpu-bench", args => Task.FromResult(CpuBench.Run(args))),
        ("--session-memory", SessionMemory.RunAsync),
    ];

    public static Func<string[], Task<int>>? Chosen(string[] args) =>
        Benchmarks.FirstOrDefault(benchmark => args.Contains(benchmark.Switch)).Run;
}
