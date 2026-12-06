using System.Globalization;

namespace ParakeetRuntime.Net.Acceptance.Page;

internal sealed class Clips(string audioFolder)
{
    public const double MostWordErrorsPercent = 15;

    private readonly Dictionary<string, string> references = File.ReadLines(Path.Combine(audioFolder, "clips.tsv"))
        .Skip(1)
        .Select(line => line.Split('\t'))
        .ToDictionary(columns => columns[0], columns => columns[3]);

    public string Folder => audioFolder;

    public string PathOf(string file) => Path.Combine(audioFolder, file);

    public void CheckTranscript(Report report, string file, string transcript)
    {
        var wer = WordErrors.Between(references[file], transcript);
        report.Check(wer.Percent() <= MostWordErrorsPercent, string.Create(CultureInfo.InvariantCulture,
            $"{file}: {wer.Errors} of {wer.Words} words wrong ({wer.Percent():0.#}%, at most {MostWordErrorsPercent}%): \"{transcript}\""));
    }
}
