// Part of ParakeetRuntime.Net; a C# port of NeMo-Speech.cpp (Apache-2.0), see THIRD-PARTY-NOTICES.md.
namespace ParakeetRuntime.Net.Transcription.Cpu.Kernels;

internal static class KernelThreads
{
    public static int Count { get; private set; } = ThreadBudget.ForThisProcess();

    public static ParallelOptions Options { get; private set; } = new() { MaxDegreeOfParallelism = Count };

    internal static void OverrideBudgetForBenchmark(int threads)
    {
        Count = threads;
        Options = new() { MaxDegreeOfParallelism = threads };
    }

    public static void For(int n, Action<int> body) => Parallel.For(0, n, Options, body);

    public static void ForRanges(int n, Action<int, int> body)
    {
        int threads = Math.Max(1, Math.Min(Count, n));
        Parallel.For(0, threads, Options, t => body((int)((long)n * t / threads), (int)((long)n * (t + 1) / threads)));
    }
}
