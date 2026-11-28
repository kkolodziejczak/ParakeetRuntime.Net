using System.Diagnostics;
using System.Globalization;
using ParakeetRuntime.Net.Transcription.Cpu.Kernels;

namespace ParakeetRuntime.Net.Cli.Benchmarks;

internal sealed class BenchmarkArguments(string[] args)
{
    public string? Value(string name) => Array.IndexOf(args, name) is var i and >= 0 && i + 1 < args.Length ? args[i + 1] : null;

    public IEnumerable<string?> EveryValueAfter(string name) =>
        Enumerable.Range(0, args.Length).Where(i => args[i] == name).Select(i => i + 1 < args.Length ? args[i + 1] : null);

    public bool Has(string name) => args.Contains(name);

    public void PinAffinityAndThreads()
    {
        if (Value("--affinity") is { } mask)
            Process.GetCurrentProcess().ProcessorAffinity = (nint)long.Parse(mask.Replace("0x", "", StringComparison.OrdinalIgnoreCase), NumberStyles.HexNumber);
        if (Value("--threads") is { } threads)
            KernelThreads.OverrideBudgetForBenchmark(int.Parse(threads, CultureInfo.InvariantCulture));
    }
}
