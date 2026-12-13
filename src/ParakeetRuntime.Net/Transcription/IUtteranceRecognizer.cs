namespace ParakeetRuntime.Net.Transcription;

internal interface IUtteranceRecognizer : IDisposable
{
    string BackendName { get; }
    bool IsUsingGpu { get; }
    TimeSpan MaxAudio => TimeSpan.FromMinutes(10);
    string Transcribe(float[] samples16KhzMono);
    IReadOnlyList<TimedWord> TranscribeWords(float[] samples16KhzMono, long baseSampleOffset) =>
        EstimatedWordsOf(Transcribe(samples16KhzMono), baseSampleOffset, samples16KhzMono.Length);

    private static List<TimedWord> EstimatedWordsOf(string text, long baseSampleOffset, int length)
    {
        var parts = text.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries);
        if (parts.Length == 0)
            return [];
        var words = new List<TimedWord>(parts.Length);
        double step = length / (double)parts.Length;
        for (int i = 0; i < parts.Length; i++)
            words.Add(new TimedWord(parts[i], baseSampleOffset + (long)(i * step), baseSampleOffset + (long)((i + 1) * step), 1f));
        return words;
    }
}
