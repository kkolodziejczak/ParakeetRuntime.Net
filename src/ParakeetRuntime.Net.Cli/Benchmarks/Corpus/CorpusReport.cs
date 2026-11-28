using System.Diagnostics;

namespace ParakeetRuntime.Net.Cli.Benchmarks.Corpus;

internal static class CorpusReport
{
    public static void Loaded(IBenchEngine engine, TimeSpan load, GpuMemory gpuMemory, CorpusSelection corpus)
    {
        Console.WriteLine($"{engine.Name}, affinity 0x{Process.GetCurrentProcess().ProcessorAffinity:X}, loaded in {load.TotalSeconds:0.00} s, " +
                          $"memory after load {engine.WorkingSetMegabytes:N0} MB, peak during load {engine.PeakWorkingSetMegabytes:N0} MB, GPU {gpuMemory}");
        Console.WriteLine($"{corpus.Clips.Count} clips, {corpus.AudioSeconds:0.0} s audio, longest {corpus.Clips.Max(clip => clip.Seconds):0.0} s");
    }

    public static void Stages(IBenchEngine engine, GpuMemory gpuMemory)
    {
        foreach (var line in engine.StageReport())
            Console.WriteLine(line);
        Console.WriteLine($"memory peak {engine.PeakWorkingSetMegabytes:N0} MB, GPU peak {gpuMemory}");
    }

    public static void Accuracy(CorpusScore score, CorpusSelection corpus)
    {
        if (score.VsReference is { } reference)
            Console.WriteLine($"WER vs reference: {reference}");
        if (corpus.Compare is { } compared)
            Console.WriteLine($"vs {Path.GetFileName(compared.Path)}: {score.VsCompare}, identical text in {score.Identical}/{corpus.Clips.Count}");
    }
}
