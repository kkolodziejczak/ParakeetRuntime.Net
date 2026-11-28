namespace ParakeetRuntime.Net.Testing;

internal sealed class ScriptedTranscripts
{
    private readonly Dictionary<string, string> byFullPath = new(StringComparer.OrdinalIgnoreCase);
    private readonly Dictionary<string, string> byFileName = new(StringComparer.OrdinalIgnoreCase);

    public ScriptedTranscripts(IReadOnlyDictionary<string, string>? transcripts)
    {
        foreach (var (file, text) in transcripts ?? new Dictionary<string, string>())
            Add(file, text);
    }

    private void Add(string file, string text)
    {
        if (IsFileNameOnly(file))
            byFileName[file] = text;
        else
            byFullPath[Path.GetFullPath(file)] = text;
    }

    private static bool IsFileNameOnly(string file) => Path.GetFileName(file) == file;

    public string? For(string? wavPath)
    {
        if (wavPath is null)
            return null;
        if (byFullPath.TryGetValue(Path.GetFullPath(wavPath), out var text))
            return text;
        return byFileName.GetValueOrDefault(Path.GetFileName(wavPath));
    }
}
