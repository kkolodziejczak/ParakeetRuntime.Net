using ParakeetRuntime.Net.AudioConversion;

namespace ParakeetRuntime.Net.Transcription;

internal static class DetailedTranscriber
{
    private const float ConsensusEmptyWeight = 0.80f;
    private const float BalancedConfidenceThreshold = 0.96f;
    private const double BalancedMinSpeechSeconds = 1.0;
    private const double BalancedGapSeconds = 2.0;
    private const double BalancedGapMinSpeechSeconds = 1.5;
    private const float SpeechFrameRmsThreshold = 0.012f;
    private const int SpeechFrameSamples = 480;

    private readonly record struct PieceTranscript(int Start, int End, List<TimedWord> Words, float MeanConfidence, double MaxGapSeconds, double SpeechSeconds);

    public static TranscriptionResult Transcribe(
        IUtteranceRecognizer model,
        float[] rawSamples,
        TranscriptionOptions options,
        CancellationToken cancellationToken)
    {
        var duration = SamplesToTime(rawSamples.Length);
        if (rawSamples.Length == 0)
            return new TranscriptionResult(string.Empty, duration, []);
        var primary = options.Dereverberation == Dereverberation.Enabled
            ? WpeDereverberator.Process(rawSamples)
            : rawSamples;
        var segments = options.Quality switch
        {
            TranscriptionQuality.Fast => RunFast(model, primary, cancellationToken),
            TranscriptionQuality.Balanced => RunBalanced(model, rawSamples, primary, cancellationToken),
            TranscriptionQuality.Maximum => RunMaximum(model, rawSamples, primary, options.Dereverberation, cancellationToken),
            _ => throw new ArgumentOutOfRangeException(nameof(options), options.Quality, "Unknown transcription quality."),
        };
        string fullText = string.Join(' ', segments.Select(s => s.Text));
        return new TranscriptionResult(fullText, duration, segments);
    }

    private static List<SpeechSegment> RunFast(IUtteranceRecognizer model, float[] primary, CancellationToken ct)
    {
        var pieces = QuietestPointCutter.Pieces(primary, CutPolicy.Default, []);
        var transcripts = DecodePieces(model, primary, pieces, 0, ct);
        return BuildSegmentsFromPieces(transcripts);
    }

    private static List<SpeechSegment> RunMaximum(
        IUtteranceRecognizer model,
        float[] raw,
        float[] primary,
        Dereverberation dereverberation,
        CancellationToken ct)
    {
        if (raw.Length <= QuietestPointCutter.LongestPiece && dereverberation == Dereverberation.Off)
            return RunFast(model, primary, ct);
        var pass1Pieces = QuietestPointCutter.Pieces(primary, CutPolicy.Default, []);
        var pass1Words = DecodePassWords(model, primary, pass1Pieces, 0, ct);
        var cuts1 = InteriorCutsOf(pass1Pieces);
        var pass2Pieces = QuietestPointCutter.Pieces(raw, CutPolicy.ShortShifted, cuts1);
        var pass2Words = DecodePassWords(model, raw, pass2Pieces, 0, ct);
        var cuts12 = CombineCuts(cuts1, InteriorCutsOf(pass2Pieces));
        var pass3Pieces = QuietestPointCutter.Pieces(primary, CutPolicy.LongShifted, cuts12);
        var pass3Words = DecodePassWords(model, primary, pass3Pieces, 0, ct);
        var merged = TimeBandedConsensus.Merge([pass1Words, pass2Words, pass3Words], ConsensusEmptyWeight);
        return PartitionWordsIntoSegments(merged, pass1Pieces);
    }

    private static List<SpeechSegment> RunBalanced(
        IUtteranceRecognizer model,
        float[] raw,
        float[] primary,
        CancellationToken ct)
    {
        var pass1Pieces = QuietestPointCutter.Pieces(primary, CutPolicy.Default, []);
        var transcripts = DecodePieces(model, primary, pass1Pieces, 0, ct);
        var suspectRuns = SuspectPieceRuns(transcripts);
        if (suspectRuns.Count == 0)
            return BuildSegmentsFromPieces(transcripts);
        return SpliceBalancedRuns(model, raw, primary, transcripts, suspectRuns, ct);
    }

    private static List<SpeechSegment> SpliceBalancedRuns(
        IUtteranceRecognizer model,
        float[] raw,
        float[] primary,
        List<PieceTranscript> transcripts,
        List<(int First, int Last)> runs,
        CancellationToken ct)
    {
        var segments = new List<SpeechSegment>();
        int cursor = 0;
        foreach (var (first, last) in runs)
        {
            AppendRangeSegments(transcripts, cursor, first, segments);
            segments.AddRange(RetrySuspectRun(model, raw, primary, transcripts, first, last, ct));
            cursor = last + 1;
        }
        AppendRangeSegments(transcripts, cursor, transcripts.Count, segments);
        return segments;
    }

    private static void AppendRangeSegments(List<PieceTranscript> transcripts, int from, int toExclusive, List<SpeechSegment> target)
    {
        for (int i = from; i < toExclusive; i++)
            if (transcripts[i].Words.Count > 0)
                target.Add(ToSpeechSegment(transcripts[i].Words, PreviousEndSample(target)));
    }

    private static List<SpeechSegment> RetrySuspectRun(
        IUtteranceRecognizer model,
        float[] raw,
        float[] primary,
        List<PieceTranscript> transcripts,
        int first,
        int last,
        CancellationToken ct)
    {
        int spanStart = transcripts[first].Start;
        int spanEnd = transcripts[last].End;
        var baseWords = CollectWords(transcripts, first, last);
        var spanPieces = CollectPieceRanges(transcripts, first, last);
        var rawSlice = SliceAudio(raw, spanStart, spanEnd);
        var primarySlice = ReferenceEquals(raw, primary) ? rawSlice : SliceAudio(primary, spanStart, spanEnd);
        var localAvoid = RelativeInteriorCuts(spanPieces, spanStart);
        var p2Pieces = RetryShortPieces(rawSlice, localAvoid);
        var p2Words = DecodePassWords(model, rawSlice, p2Pieces, spanStart, ct);
        var p3Avoid = CombineCuts(localAvoid, InteriorCutsOf(p2Pieces));
        var p3Pieces = QuietestPointCutter.Pieces(primarySlice, CutPolicy.LongShifted, p3Avoid);
        var p3Words = DecodePassWords(model, primarySlice, p3Pieces, spanStart, ct);
        var merged = TimeBandedConsensus.Merge([baseWords, p2Words, p3Words], ConsensusEmptyWeight);
        return PartitionWordsIntoSegments(merged, spanPieces);
    }

    private static List<(int Start, int End)> RetryShortPieces(float[] slice, int[] avoid)
    {
        if (slice.Length > (int)(CutPolicy.ShortShifted.MaxSeconds * Wav.SampleRate))
            return QuietestPointCutter.Pieces(slice, CutPolicy.ShortShifted, avoid);
        double halfSec = slice.Length / (2.0 * Wav.SampleRate);
        if (halfSec < 3.0)
            return [(0, slice.Length)];
        return QuietestPointCutter.Pieces(slice, new CutPolicy(halfSec * 0.6, halfSec * 1.3), avoid);
    }

    private static List<PieceTranscript> DecodePieces(
        IUtteranceRecognizer model,
        float[] audio,
        List<(int Start, int End)> pieces,
        long baseOffset,
        CancellationToken ct)
    {
        var list = new List<PieceTranscript>(pieces.Count);
        foreach (var (start, end) in pieces)
        {
            ct.ThrowIfCancellationRequested();
            var slice = SliceOrWhole(audio, start, end);
            var words = model.TranscribeWords(slice, baseOffset + start).ToList();
            list.Add(AnalyzePiece(slice, start, end, words, baseOffset));
        }
        return list;
    }

    private static List<TimedWord> DecodePassWords(
        IUtteranceRecognizer model,
        float[] audio,
        List<(int Start, int End)> pieces,
        long baseOffset,
        CancellationToken ct)
    {
        var all = new List<TimedWord>();
        foreach (var (start, end) in pieces)
        {
            ct.ThrowIfCancellationRequested();
            var slice = SliceOrWhole(audio, start, end);
            all.AddRange(model.TranscribeWords(slice, baseOffset + start));
        }
        return all;
    }

    private static PieceTranscript AnalyzePiece(float[] slice, int start, int end, List<TimedWord> words, long baseOffset)
    {
        float meanConf = words.Count == 0 ? 0f : (float)words.Average(w => w.Confidence);
        double maxGap = MaxGapSeconds(words, baseOffset + start, baseOffset + end);
        double speechSeconds = ActiveSpeechSeconds(slice);
        return new PieceTranscript(start, end, words, meanConf, maxGap, speechSeconds);
    }

    private static double MaxGapSeconds(List<TimedWord> words, long startSample, long endSample)
    {
        if (words.Count == 0)
            return (endSample - startSample) / (double)Wav.SampleRate;
        long maxGap = Math.Max(words[0].StartSample - startSample, endSample - words[^1].EndSample);
        for (int i = 1; i < words.Count; i++)
            maxGap = Math.Max(maxGap, words[i].StartSample - words[i - 1].EndSample);
        return maxGap / (double)Wav.SampleRate;
    }

    private static double ActiveSpeechSeconds(float[] slice)
    {
        int frames = slice.Length / SpeechFrameSamples;
        int active = 0;
        for (int f = 0; f < frames; f++)
            if (FrameRms(slice, f * SpeechFrameSamples) > SpeechFrameRmsThreshold)
                active++;
        return active * (SpeechFrameSamples / (double)Wav.SampleRate);
    }

    private static float FrameRms(float[] slice, int offset)
    {
        double sum = 0.0;
        for (int i = 0; i < SpeechFrameSamples; i++)
        {
            float v = slice[offset + i];
            sum += v * v;
        }
        return (float)Math.Sqrt(sum / SpeechFrameSamples);
    }

    private static List<(int First, int Last)> SuspectPieceRuns(List<PieceTranscript> transcripts)
    {
        var runs = new List<(int, int)>();
        int i = 0;
        while (i < transcripts.Count)
        {
            if (!IsSuspect(transcripts[i]))
            {
                i++;
                continue;
            }
            int first = i;
            while (i + 1 < transcripts.Count && IsSuspect(transcripts[i + 1]))
                i++;
            runs.Add((first, i));
            i++;
        }
        return runs;
    }

    private static bool IsSuspect(PieceTranscript p) =>
        (p.Words.Count == 0 && p.SpeechSeconds >= BalancedMinSpeechSeconds)
        || (p.Words.Count > 0 && p.MeanConfidence < BalancedConfidenceThreshold)
        || (p.MaxGapSeconds >= BalancedGapSeconds && p.SpeechSeconds >= BalancedGapMinSpeechSeconds);

    private static List<SpeechSegment> BuildSegmentsFromPieces(List<PieceTranscript> transcripts)
    {
        var segments = new List<SpeechSegment>();
        foreach (var piece in transcripts)
            if (piece.Words.Count > 0)
                segments.Add(ToSpeechSegment(piece.Words, PreviousEndSample(segments)));
        return segments;
    }

    private static List<SpeechSegment> PartitionWordsIntoSegments(List<TimedWord> words, List<(int Start, int End)> pieces)
    {
        if (words.Count == 0)
            return [];
        var buckets = CreateBuckets(pieces.Count);
        foreach (var word in words)
            buckets[PieceIndexFor(word, pieces)].Add(word);
        return BuildNonEmptyBucketSegments(buckets);
    }

    private static List<TimedWord>[] CreateBuckets(int count)
    {
        var buckets = new List<TimedWord>[count];
        for (int i = 0; i < count; i++)
            buckets[i] = [];
        return buckets;
    }

    private static int PieceIndexFor(TimedWord word, List<(int Start, int End)> pieces)
    {
        long mid = (word.StartSample + word.EndSample) / 2;
        for (int i = 0; i < pieces.Count; i++)
            if (mid < pieces[i].End)
                return i;
        return pieces.Count - 1;
    }

    private static List<SpeechSegment> BuildNonEmptyBucketSegments(List<TimedWord>[] buckets)
    {
        var segments = new List<SpeechSegment>();
        for (int i = 0; i < buckets.Length; i++)
            if (buckets[i].Count > 0)
                segments.Add(ToSpeechSegment(buckets[i], PreviousEndSample(segments)));
        return segments;
    }

    private static long PreviousEndSample(List<SpeechSegment> segments) =>
        segments.Count == 0 ? 0L : (long)Math.Round(segments[^1].End.TotalSeconds * Wav.SampleRate);

    private static SpeechSegment ToSpeechSegment(List<TimedWord> words, long minStartSample)
    {
        var speechWords = new SpeechWord[words.Count];
        long cursor = minStartSample;
        for (int i = 0; i < words.Count; i++)
        {
            var w = words[i];
            long wStart = Math.Max(w.StartSample, cursor);
            long wEnd = Math.Max(w.EndSample, wStart);
            speechWords[i] = new SpeechWord(w.Text, SamplesToTime(wStart), SamplesToTime(wEnd), w.Confidence, w.SupportingPasses);
            cursor = wStart;
        }
        long start = Math.Max(minStartSample, words[0].StartSample);
        long end = Math.Max(start, words[^1].EndSample);
        string text = string.Join(' ', speechWords.Select(w => w.Text));
        return new SpeechSegment(text, SamplesToTime(start), SamplesToTime(end), speechWords);
    }

    private static List<TimedWord> CollectWords(List<PieceTranscript> transcripts, int first, int last)
    {
        var list = new List<TimedWord>();
        for (int i = first; i <= last; i++)
            list.AddRange(transcripts[i].Words);
        return list;
    }

    private static List<(int Start, int End)> CollectPieceRanges(List<PieceTranscript> transcripts, int first, int last)
    {
        var list = new List<(int, int)>(last - first + 1);
        for (int i = first; i <= last; i++)
            list.Add((transcripts[i].Start, transcripts[i].End));
        return list;
    }

    private static int[] InteriorCutsOf(List<(int Start, int End)> pieces)
    {
        if (pieces.Count <= 1)
            return [];
        var cuts = new int[pieces.Count - 1];
        for (int i = 0; i < cuts.Length; i++)
            cuts[i] = pieces[i].End;
        return cuts;
    }

    private static int[] RelativeInteriorCuts(List<(int Start, int End)> pieces, int baseStart)
    {
        var cuts = InteriorCutsOf(pieces);
        for (int i = 0; i < cuts.Length; i++)
            cuts[i] -= baseStart;
        return cuts;
    }

    private static int[] CombineCuts(int[] a, int[] b)
    {
        var merged = new int[a.Length + b.Length];
        Array.Copy(a, merged, a.Length);
        Array.Copy(b, 0, merged, a.Length, b.Length);
        return merged;
    }

    private static float[] SliceOrWhole(float[] audio, int start, int end) =>
        start == 0 && end == audio.Length ? audio : SliceAudio(audio, start, end);

    private static float[] SliceAudio(float[] audio, int start, int end)
    {
        var slice = new float[end - start];
        Array.Copy(audio, start, slice, 0, slice.Length);
        return slice;
    }

    private static TimeSpan SamplesToTime(long samples) =>
        TimeSpan.FromSeconds(samples / (double)Wav.SampleRate);
}
