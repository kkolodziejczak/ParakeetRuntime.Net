using System.Diagnostics;

namespace ParakeetRuntime.Net.Cli.Benchmarks.Corpus;

internal static class CorpusPasses
{
    public static async Task<PassResults> RunAsync(IBenchEngine engine, CorpusSelection corpus, int passes, GpuMemory gpuMemory)
    {
        var clips = corpus.Clips;
        await engine.TranscribeAsync(clips[0], clips[0].ReadSamplesAgain());
        engine.ResetClock();
        var texts = new Dictionary<string, string>();
        var best = TimeSpan.MaxValue;
        for (var pass = 1; pass <= passes; pass++)
        {
            var (gcPause, fullCollections) = (GC.GetTotalPauseDuration(), GC.CollectionCount(2));
            var compute = await TranscribeEveryClipAsync(engine, clips, texts, gpuMemory);
            best = compute < best ? compute : best;
            Console.WriteLine($"pass {pass}: {compute.TotalSeconds:0.00} s compute, RTF {compute.TotalSeconds / corpus.AudioSeconds:0.00000}, " +
                              $"GC pauses {(GC.GetTotalPauseDuration() - gcPause).TotalSeconds:0.00} s, {GC.CollectionCount(2) - fullCollections} full collections");
        }
        return new PassResults(texts, best);
    }

    private static async Task<TimeSpan> TranscribeEveryClipAsync(IBenchEngine engine, List<Clip> clips, Dictionary<string, string> texts, GpuMemory gpuMemory)
    {
        var compute = TimeSpan.Zero;
        foreach (var clip in clips)
        {
            var samples = clip.ReadSamplesAgain();
            var watch = Stopwatch.StartNew();
            var text = await engine.TranscribeAsync(clip, samples);
            compute += watch.Elapsed;
            texts.TryAdd(clip.Name, text);
            gpuMemory.Sample();
        }
        return compute;
    }
}
