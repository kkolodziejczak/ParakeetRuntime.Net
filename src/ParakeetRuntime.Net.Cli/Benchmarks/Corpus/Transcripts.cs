using System.Text;

namespace ParakeetRuntime.Net.Cli.Benchmarks.Corpus;

internal sealed record Transcripts(string Path, Dictionary<string, string> TextByClip)
{
    public static Transcripts Read(string path, int key, int value) => new(path,
        File.ReadLines(path, Encoding.UTF8)
            .Select(line => line.Split('\t'))
            .Where(cells => cells.Length > Math.Max(key, value))
            .GroupBy(cells => cells[key])
            .ToDictionary(group => group.Key, group => group.Last()[value]));

    public bool Has(string clipName) => TextByClip.ContainsKey(clipName);

    public string this[string clipName] => TextByClip[clipName];
}
