using System.Diagnostics;
using ParakeetRuntime.Net.Transcription.Cpu;

namespace ParakeetRuntime.Net.Cli.Benchmarks.CpuKernels;

internal static class KernelTimer
{
    public const int Runs = 7;

    public static double BestOf(Action run)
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
}
