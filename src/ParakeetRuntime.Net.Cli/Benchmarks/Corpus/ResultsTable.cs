namespace ParakeetRuntime.Net.Cli.Benchmarks.Corpus;

internal static class ResultsTable
{
    private const string Header = "engine\tdevice\tcorpus\tclips\taudio_s\tbest_rtf\twer\tdiff_vs_compare\tidentical\tload_s\tpeak_ram_mb\tpeak_gpu_dedicated_mb\tpeak_gpu_shared_mb\n";

    public static object[] Row(IBenchEngine engine, CorpusRunOptions options, CorpusSelection corpus, CorpusScore score, TimeSpan best, TimeSpan load, GpuMemory gpuMemory) =>
    [
        engine.Product, options.Device, corpus.Label(options.Cut), corpus.Clips.Count, corpus.AudioSeconds.ToString("0.0"),
        (best.TotalSeconds / corpus.AudioSeconds).ToString("0.00000"), PercentOrEmpty(score.VsReference), PercentOrEmpty(score.VsCompare),
        corpus.Compare is null ? "" : $"{score.Identical}/{corpus.Clips.Count}", load.TotalSeconds.ToString("0.00"),
        engine.PeakWorkingSetMegabytes, gpuMemory.PeakDedicatedMegabytes, gpuMemory.PeakSharedMegabytes,
    ];

    private static string PercentOrEmpty(Wer? wer) => wer?.Percent ?? "";

    public static void Append(string path, object[] row)
    {
        if (!File.Exists(path))
            File.WriteAllText(path, Header);
        File.AppendAllText(path, string.Join('\t', row) + "\n");
    }
}
