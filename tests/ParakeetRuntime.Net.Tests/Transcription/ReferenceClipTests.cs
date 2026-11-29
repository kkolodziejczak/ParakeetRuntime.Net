using ParakeetRuntime.Net.Models;
using ParakeetRuntime.Net.Tests.Conditions;
using ParakeetRuntime.Net.Transcription;

namespace ParakeetRuntime.Net.Tests.Transcription;

public sealed class ReferenceClipTests
{
    private const double MostWrongWordsPerWord = 0.25;
    private static readonly string[] Clips = ["en-01.wav", "en-02.wav", "pl-01.wav", "pl-02.wav"];

    [InstalledModelFact]
    public async Task On_the_CPU_each_clip_reads_close_to_its_reference_text()
    {
        using var engine = await SpeechModel.Default().LoadAsync(new SpeechEngineOptions(UseGpu: false));

        await AssertEachClipReadsCloseToItsReference(engine);
    }

    [InstalledModelAndGpuFact]
    public async Task On_the_GPU_each_clip_reads_close_to_its_reference_text()
    {
        using var engine = await SpeechModel.Default().LoadAsync();

        await AssertEachClipReadsCloseToItsReference(engine);
    }

    [InstalledModelFact]
    public async Task Empty_audio_reads_as_empty_text()
    {
        using var engine = await SpeechModel.Default().LoadAsync(new SpeechEngineOptions(UseGpu: false));

        Assert.Equal("", await engine.TranscribeAsync([]));
    }

    private static async Task AssertEachClipReadsCloseToItsReference(ISpeechEngine engine)
    {
        var references = ReferenceTexts();
        foreach (var clip in Clips)
        {
            var text = await engine.TranscribeWavAsync(Path.Combine(AudioFolder, clip));
            var wrong = WrongWordsPerWord(references[clip], text);
            Assert.True(wrong <= MostWrongWordsPerWord, $"{clip}: {wrong:P0} wrong words in \"{text}\" against \"{references[clip]}\".");
        }
    }

    private static string AudioFolder { get; } = FindAudioFolder();

    private static string FindAudioFolder()
    {
        for (var folder = new DirectoryInfo(AppContext.BaseDirectory); folder is not null; folder = folder.Parent)
        {
            var audio = Path.Combine(folder.FullName, "scripts", "acceptance", "audio");
            if (File.Exists(Path.Combine(audio, "clips.tsv")))
                return audio;
        }
        throw new DirectoryNotFoundException("scripts/acceptance/audio was not found above the test assembly.");
    }

    private static Dictionary<string, string> ReferenceTexts() =>
        File.ReadLines(Path.Combine(AudioFolder, "clips.tsv")).Skip(1)
            .Select(line => line.Split('\t'))
            .ToDictionary(columns => columns[0], columns => columns[3]);

    private static double WrongWordsPerWord(string reference, string hypothesis)
    {
        var expected = Words(reference);
        var heard = Words(hypothesis);
        var previous = Enumerable.Range(0, heard.Length + 1).ToArray();
        for (var i = 1; i <= expected.Length; i++)
        {
            var current = new int[heard.Length + 1];
            current[0] = i;
            for (var j = 1; j <= heard.Length; j++)
                current[j] = Math.Min(Math.Min(previous[j] + 1, current[j - 1] + 1), previous[j - 1] + (expected[i - 1] == heard[j - 1] ? 0 : 1));
            previous = current;
        }
        return (double)previous[heard.Length] / expected.Length;
    }

    private static string[] Words(string text) =>
        new string([.. text.ToLowerInvariant().Select(ch => char.IsLetterOrDigit(ch) ? ch : ' ')])
            .Split(' ', StringSplitOptions.RemoveEmptyEntries);
}
