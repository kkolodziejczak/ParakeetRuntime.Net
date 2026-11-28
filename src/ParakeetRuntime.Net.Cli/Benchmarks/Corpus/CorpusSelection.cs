using System.Globalization;

namespace ParakeetRuntime.Net.Cli.Benchmarks.Corpus;

internal sealed record CorpusSelection(string Corpus, double MaxSeconds, Transcripts? Reference, Transcripts? Compare, List<Clip> Clips)
{
    public double AudioSeconds { get; } = Clips.Sum(clip => clip.Seconds);

    public static CorpusSelection Read(BenchmarkArguments arguments)
    {
        var corpus = arguments.Value("--corpus") ?? throw new ArgumentException("Missing path after --corpus.");
        var reference = TranscriptsAfter(arguments, "--reference", key: 1, value: 2);
        var compare = TranscriptsAfter(arguments, "--compare", key: 0, value: 1);
        var maxSeconds = double.Parse(arguments.Value("--max-seconds") ?? "Infinity", CultureInfo.InvariantCulture);
        var clips = ClipPaths(corpus)
            .Where(path => KeptBy(compare, path))
            .Where(path => KeptBy(reference, path))
            .Select(Clip.Read)
            .Where(clip => clip.Seconds <= maxSeconds)
            .Take(int.Parse(arguments.Value("--limit") ?? int.MaxValue.ToString()))
            .ToList();
        return new CorpusSelection(corpus, maxSeconds, reference, compare, clips);
    }

    private static Transcripts? TranscriptsAfter(BenchmarkArguments arguments, string name, int key, int value) =>
        arguments.Value(name) is { } path ? Transcripts.Read(path, key, value) : null;

    private static bool KeptBy(Transcripts? onlyTheseClips, string path) => onlyTheseClips?.Has(Path.GetFileName(path)) ?? true;

    private static IEnumerable<string> ClipPaths(string listFileOrWavFolder) => Directory.Exists(listFileOrWavFolder)
        ? Directory.EnumerateFiles(listFileOrWavFolder, "*.wav").Order(StringComparer.Ordinal)
        : File.ReadAllLines(listFileOrWavFolder).Where(line => line.Length > 0);

    public string Label(bool cut)
    {
        var folder = Directory.Exists(Corpus) ? Path.GetFullPath(Corpus) : Path.GetDirectoryName(Path.GetFullPath(Corpus))!;
        var label = $"{Path.GetFileName(Path.GetDirectoryName(folder))}/{Path.GetFileName(folder)}";
        label = double.IsInfinity(MaxSeconds) ? label : $"{label}<={MaxSeconds}s";
        return cut ? $"{label} cut" : label;
    }
}
