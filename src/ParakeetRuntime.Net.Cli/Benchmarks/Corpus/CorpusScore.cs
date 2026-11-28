namespace ParakeetRuntime.Net.Cli.Benchmarks.Corpus;

internal sealed record CorpusScore(Wer? VsReference, Wer? VsCompare, int Identical)
{
    public static CorpusScore Of(CorpusSelection corpus, PassResults results) => new(
        WerAgainst(corpus.Reference, corpus.Clips, results),
        WerAgainst(corpus.Compare, corpus.Clips, results),
        corpus.Compare is { } compare ? corpus.Clips.Count(clip => compare[clip.Name] == results[clip]) : 0);

    private static Wer? WerAgainst(Transcripts? expected, List<Clip> clips, PassResults results) =>
        expected is null ? null : Wer.Measure(clips.Select(clip => (expected[clip.Name], results[clip])));
}
