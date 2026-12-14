using ParakeetRuntime.Net.AudioConversion;

namespace ParakeetRuntime.Net.Transcription;

internal static class DetailedTranscriber
{
    private const float BalancedConfidenceThreshold = 0.96f;
    private const double BalancedMinSpeechSeconds = 1.0;
    private const double BalancedGapSeconds = 2.0;
    private const double BalancedGapMinSpeechSeconds = 1.5;
    private const double MinSplitSecondsForPass2 = 6.0;
    private const double MinSplitSecondsForPass3 = 8.0;
    private const float SpeechFrameRmsThreshold = 0.012f;
    private const int SpeechFrameSamples = 480;
    private const int QuarterFrame = Vocabulary.SamplesPerEncoderFrame / 4;
    private const double QuietRmsFraction = 0.05;
    private const double MinimumQuietFrameFraction = 0.10;

    private sealed record CutSchedules(
        List<(int Start, int End)> First,
        List<(int Start, int End)> Second,
        List<(int Start, int End)> Third);

    private readonly record struct PieceTranscript(int Start, int End, List<TimedWord> Words, float MeanConfidence, double MaxGapSeconds, double SpeechSeconds);

    public static TranscriptionResult Transcribe(
        IUtteranceRecognizer model,
        float[] rawSamples,
        TranscriptionOptions options,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(rawSamples);
        options.Validate();
        cancellationToken.ThrowIfCancellationRequested();
        var duration = SamplesToTime(rawSamples.Length);
        if (rawSamples.Length == 0)
            return new TranscriptionResult(string.Empty, duration, []);
        var cleanRaw = SanitizeIfNeeded(rawSamples);
        var primary = options.Dereverberation == Dereverberation.Enabled
            ? WpeDereverberator.Process(cleanRaw, cancellationToken)
            : cleanRaw;
        var segments = options.Quality switch
        {
            TranscriptionQuality.Fast => RunFast(model, primary, cancellationToken),
            TranscriptionQuality.Balanced => RunBalanced(model, cleanRaw, primary, cancellationToken),
            TranscriptionQuality.Maximum => RunMaximum(model, cleanRaw, primary, cancellationToken),
            _ => throw new ArgumentOutOfRangeException(nameof(options), options.Quality, "Unknown transcription quality."),
        };
        string fullText = string.Join(' ', segments.Select(s => s.Text));
        return new TranscriptionResult(fullText, duration, segments);
    }

    private static float[] SanitizeIfNeeded(float[] samples)
    {
        int bad = FirstNonFiniteIndex(samples);
        if (bad < 0)
            return samples;
        var clean = new float[samples.Length];
        Array.Copy(samples, clean, bad);
        for (int i = bad; i < samples.Length; i++)
            clean[i] = float.IsFinite(samples[i]) ? samples[i] : 0f;
        return clean;
    }

    private static int FirstNonFiniteIndex(float[] samples)
    {
        for (int i = 0; i < samples.Length; i++)
            if (!float.IsFinite(samples[i]))
                return i;
        return -1;
    }

    private static List<SpeechSegment> RunFast(IUtteranceRecognizer model, float[] primary, CancellationToken ct)
    {
        var pieces = QuietestPointCutter.Pieces(primary, ClampPolicy(CutPolicy.Default, MaxAudioSeconds(model)), []);
        var transcripts = DecodePieces(model, primary, pieces, 0, ct);
        return BuildSegmentsFromPieces(transcripts);
    }

    private static List<SpeechSegment> RunMaximum(
        IUtteranceRecognizer model,
        float[] raw,
        float[] primary,
        CancellationToken ct)
    {
        var limit = MaxAudioSeconds(model);
        var pass1Pieces = QuietestPointCutter.Pieces(primary, ClampPolicy(CutPolicy.Default, limit), []);
        var cuts = BuildCutSchedules(raw, primary, pass1Pieces, 0, limit);
        var merged = HasPersistentBackground(raw, ct)
            ? TimeBandedConsensus.Merge([DecodeAtOffset(0), DecodeAtOffset(QuarterFrame), DecodeAtOffset(3 * QuarterFrame)])
            : TimeBandedConsensus.Merge([
                DecodePassWords(model, primary, pass1Pieces, 0, ct, 0),
                DecodePassWords(model, raw, cuts.Second, 0, ct, QuarterFrame),
                DecodePassWords(model, primary, cuts.Third, 0, ct, 3 * QuarterFrame)]);
        return PartitionWordsIntoSegments(merged, pass1Pieces);

        List<TimedWord> DecodeAtOffset(int leadIn)
        {
            var first = DecodePassWords(model, primary, pass1Pieces, 0, ct, leadIn);
            return MergeCutSchedules(model, raw, primary, cuts, first, 0, ct, leadIn);
        }
    }

    private static bool HasPersistentBackground(float[] audio, CancellationToken ct)
    {
        if (audio.Length < Wav.SampleRate)
            return false;
        var levels = new float[audio.Length / SpeechFrameSamples];
        double power = 0;
        for (int i = 0; i < levels.Length; i++)
        {
            ct.ThrowIfCancellationRequested();
            float rms = FrameRms(audio, i * SpeechFrameSamples);
            levels[i] = rms;
            power += rms * rms;
        }
        double quiet = Math.Sqrt(power / levels.Length) * QuietRmsFraction;
        return double.IsFinite(quiet) && levels.Count(level => level <= quiet) < levels.Length * MinimumQuietFrameFraction;
    }

    private static CutSchedules BuildCutSchedules(
        float[] raw, float[] primary, List<(int Start, int End)> first, int baseOffset, double maxAudioSeconds)
    {
        var cuts = RelativeInteriorCuts(first, baseOffset);
        var second = BuildPass2Pieces(raw, cuts, maxAudioSeconds);
        var third = BuildPass3Pieces(primary, CombineCuts(cuts, InteriorCutsOf(second)), maxAudioSeconds);
        return new(first, second, third);
    }

    private static List<TimedWord> MergeCutSchedules(
        IUtteranceRecognizer model,
        float[] raw,
        float[] primary,
        CutSchedules cuts,
        List<TimedWord> pass1Words,
        long baseOffset,
        CancellationToken ct,
        int leadIn = 0)
    {
        var passes = new List<IReadOnlyList<TimedWord>>(3) { pass1Words };
        if (!SameSinglePieceAsPass1(raw, primary, cuts.First, cuts.Second))
            passes.Add(DecodePassWords(model, raw, cuts.Second, baseOffset, ct, leadIn));
        if (!SameSinglePieceAsPass1(primary, primary, cuts.First, cuts.Third))
            passes.Add(DecodePassWords(model, primary, cuts.Third, baseOffset, ct, leadIn));
        return TimeBandedConsensus.Merge(passes);
    }

    private static bool SameSinglePieceAsPass1(
        float[] candidateAudio,
        float[] primaryAudio,
        List<(int Start, int End)> pass1Pieces,
        List<(int Start, int End)> candidatePieces) =>
        ReferenceEquals(candidateAudio, primaryAudio) && pass1Pieces.Count == 1 && candidatePieces.Count == 1;

    private static List<(int Start, int End)> BuildPass2Pieces(float[] slice, int[] avoid, double maxAudioSeconds)
    {
        var policy = ClampPolicy(CutPolicy.ShortShifted, maxAudioSeconds);
        double seconds = slice.Length / (double)Wav.SampleRate;
        if (seconds > policy.MaxSeconds)
            return QuietestPointCutter.Pieces(slice, policy, avoid);
        if (seconds < MinSplitSecondsForPass2)
            return [(0, slice.Length)];
        return QuietestPointCutter.Pieces(slice, new CutPolicy(seconds * 0.35, seconds * 0.65), avoid);
    }

    private static List<(int Start, int End)> BuildPass3Pieces(float[] slice, int[] avoid, double maxAudioSeconds)
    {
        var policy = ClampPolicy(CutPolicy.LongShifted, maxAudioSeconds);
        double seconds = slice.Length / (double)Wav.SampleRate;
        if (seconds > policy.MaxSeconds)
            return QuietestPointCutter.Pieces(slice, policy, avoid);
        if (seconds < MinSplitSecondsForPass3)
            return [(0, slice.Length)];
        return QuietestPointCutter.Pieces(slice, new CutPolicy(seconds * 0.55, seconds * 0.85), avoid);
    }

    private static CutPolicy ClampPolicy(CutPolicy policy, double maxAudioSeconds)
    {
        if (policy.MaxSeconds <= maxAudioSeconds)
            return policy;
        double ratio = maxAudioSeconds / policy.MaxSeconds;
        return policy with
        {
            MinSeconds = policy.MinSeconds * ratio,
            MaxSeconds = maxAudioSeconds,
            FirstPieceMaxSeconds = policy.FirstPieceMaxSeconds * ratio,
        };
    }

    private static double MaxAudioSeconds(IUtteranceRecognizer model) =>
        model.MaxAudio.TotalSeconds > 0.0 ? model.MaxAudio.TotalSeconds : 1.0;

    private static List<SpeechSegment> RunBalanced(
        IUtteranceRecognizer model,
        float[] raw,
        float[] primary,
        CancellationToken ct)
    {
        var pass1Pieces = QuietestPointCutter.Pieces(primary, ClampPolicy(CutPolicy.Default, MaxAudioSeconds(model)), []);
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
            var retried = RetrySuspectRun(model, raw, primary, transcripts, first, last, PreviousEndSample(segments), ct);
            segments.AddRange(retried);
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
        long minStartSample,
        CancellationToken ct)
    {
        int spanStart = transcripts[first].Start;
        int spanEnd = transcripts[last].End;
        var baseWords = CollectWords(transcripts, first, last);
        var spanPieces = CollectPieceRanges(transcripts, first, last);
        var rawSlice = SliceAudio(raw, spanStart, spanEnd);
        var primarySlice = ReferenceEquals(raw, primary) ? rawSlice : SliceAudio(primary, spanStart, spanEnd);
        var cuts = BuildCutSchedules(rawSlice, primarySlice, spanPieces, spanStart, MaxAudioSeconds(model));
        var merged = MergeCutSchedules(model, rawSlice, primarySlice, cuts, baseWords, spanStart, ct);
        return PartitionWordsIntoSegments(merged, spanPieces, minStartSample);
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
        CancellationToken ct,
        int leadIn)
    {
        var all = new List<TimedWord>();
        double maxSamples = Math.Floor(MaxAudioSeconds(model) * Wav.SampleRate);
        foreach (var (start, end) in pieces)
        {
            ct.ThrowIfCancellationRequested();
            long offset = baseOffset + start;
            int padding = (int)Math.Clamp(maxSamples - (end - start), 0, leadIn);
            if (padding == 0)
                all.AddRange(model.TranscribeWords(SliceOrWhole(audio, start, end), offset));
            else
                AppendWithLeadIn(model, audio.AsSpan(start, end - start), offset, padding, all);
        }
        return all;
    }

    private static void AppendWithLeadIn(IUtteranceRecognizer model, ReadOnlySpan<float> audio, long offset,
        int leadIn, List<TimedWord> words)
    {
        var padded = new float[leadIn + audio.Length];
        audio.CopyTo(padded.AsSpan(leadIn));
        foreach (var word in model.TranscribeWords(padded, 0))
        {
            if (word.EndSample <= leadIn)
                continue;
            words.Add(word with
            {
                StartSample = offset + Math.Max(0, word.StartSample - leadIn),
                EndSample = offset + word.EndSample - leadIn,
            });
        }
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

    private static List<SpeechSegment> PartitionWordsIntoSegments(
        List<TimedWord> words,
        List<(int Start, int End)> pieces,
        long initialMinStartSample = 0L)
    {
        if (words.Count == 0)
            return [];
        var buckets = CreateBuckets(pieces.Count);
        int minBucket = 0;
        foreach (var word in words)
        {
            int bucket = Math.Max(minBucket, PieceIndexFor(word, pieces));
            minBucket = bucket;
            buckets[bucket].Add(word);
        }
        return BuildNonEmptyBucketSegments(buckets, initialMinStartSample);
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

    private static List<SpeechSegment> BuildNonEmptyBucketSegments(List<TimedWord>[] buckets, long initialMinStartSample)
    {
        var segments = new List<SpeechSegment>();
        for (int i = 0; i < buckets.Length; i++)
            if (buckets[i].Count > 0)
                segments.Add(ToSpeechSegment(buckets[i], segments.Count == 0 ? initialMinStartSample : PreviousEndSample(segments)));
        return segments;
    }

    private static long PreviousEndSample(List<SpeechSegment> segments) =>
        segments.Count == 0 ? 0L : (long)Math.Round(segments[^1].End.TotalSeconds * Wav.SampleRate);

    private static SpeechSegment ToSpeechSegment(List<TimedWord> words, long minStartSample)
    {
        var speechWords = new SpeechWord[words.Count];
        long cursor = minStartSample;
        long maxEnd = minStartSample;
        for (int i = 0; i < words.Count; i++)
        {
            var w = words[i];
            long wStart = Math.Max(w.StartSample, cursor);
            long wEnd = Math.Max(w.EndSample, wStart);
            speechWords[i] = new SpeechWord(w.Text, SamplesToTime(wStart), SamplesToTime(wEnd), w.Confidence, w.SupportingPasses);
            cursor = wStart;
            maxEnd = Math.Max(maxEnd, wEnd);
        }
        long segStart = Math.Max(minStartSample, words[0].StartSample);
        long segEnd = Math.Max(segStart, maxEnd);
        string text = string.Join(' ', speechWords.Select(w => w.Text));
        return new SpeechSegment(text, SamplesToTime(segStart), SamplesToTime(segEnd), speechWords);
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
