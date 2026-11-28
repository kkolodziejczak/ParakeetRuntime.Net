using System.Diagnostics;
using System.Globalization;

namespace ParakeetRuntime.Net.Cli.Benchmarks.Corpus;

internal static class CorpusBench
{
    public static async Task<int> RunAsync(string[] args)
    {
        CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
        var arguments = new BenchmarkArguments(args);
        arguments.PinAffinityAndThreads();
        var corpus = CorpusSelection.Read(arguments);
        if (corpus.Clips.Count == 0)
        {
            Console.WriteLine("No WAV clips matched.");
            return 1;
        }
        var options = CorpusRunOptions.Read(arguments);
        await RunAsync(corpus, options);
        return 0;
    }

    private static async Task RunAsync(CorpusSelection corpus, CorpusRunOptions options)
    {
        var load = Stopwatch.StartNew();
        await using var engine = await LoadAsync(options);
        load.Stop();
        var gpuMemory = new GpuMemory(engine.ProcessId);
        gpuMemory.Sample();
        CorpusReport.Loaded(engine, load.Elapsed, gpuMemory, corpus);
        var transcripts = await CorpusPasses.RunAsync(engine, corpus, options.Passes, gpuMemory);
        CorpusReport.Stages(engine, gpuMemory);
        if (options.OutPath is { } output)
            transcripts.Write(output, corpus.Clips);
        var score = CorpusScore.Of(corpus, transcripts);
        CorpusReport.Accuracy(score, corpus);
        if (options.ResultsPath is { } results)
            ResultsTable.Append(results, ResultsTable.Row(engine, options, corpus, score, transcripts.BestPass, load.Elapsed, gpuMemory));
    }

    private static async Task<IBenchEngine> LoadAsync(CorpusRunOptions options) => options.Nemo is { } nemo
        ? await NemoEngine.StartAsync(nemo, options.ModelPath, options.Device, Process.GetCurrentProcess().ProcessorAffinity)
        : LocalEngine.Load(options.ModelPath, options.Device, options.Int8Path, options.Cut, options.TimeGpuOperations);
}
