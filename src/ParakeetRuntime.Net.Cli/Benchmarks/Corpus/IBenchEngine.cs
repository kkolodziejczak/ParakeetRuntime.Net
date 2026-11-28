namespace ParakeetRuntime.Net.Cli.Benchmarks.Corpus;

internal interface IBenchEngine : IAsyncDisposable
{
    string Product { get; }
    string Name { get; }
    int ProcessId { get; }
    long WorkingSetMegabytes { get; }
    long PeakWorkingSetMegabytes { get; }
    Task<string> TranscribeAsync(Clip clip, float[] samples);
    void ResetClock();
    IEnumerable<string> StageReport();
}
