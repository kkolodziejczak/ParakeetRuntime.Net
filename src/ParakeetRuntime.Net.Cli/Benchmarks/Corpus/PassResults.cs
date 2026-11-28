using System.Text;

namespace ParakeetRuntime.Net.Cli.Benchmarks.Corpus;

internal sealed record PassResults(Dictionary<string, string> TextByClip, TimeSpan BestPass)
{
    public string this[Clip clip] => TextByClip[clip.Name];

    public void Write(string path, List<Clip> clips) =>
        File.WriteAllLines(path, clips.Select(clip => $"{clip.Name}\t{this[clip]}"), new UTF8Encoding(false));
}
