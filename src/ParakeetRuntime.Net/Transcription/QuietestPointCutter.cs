using ParakeetRuntime.Net.AudioConversion;

namespace ParakeetRuntime.Net.Transcription;

internal readonly record struct CutPolicy(
    double MinSeconds,
    double MaxSeconds,
    double FirstPieceMaxSeconds = 0.0,
    double AvoidRadiusSeconds = 0.64,
    double AvoidPenalty = 10.0)
{
    public static readonly CutPolicy Default = new(10.0, 20.0);
    public static readonly CutPolicy ShortShifted = new(10.0, 15.0, FirstPieceMaxSeconds: 7.5);
    public static readonly CutPolicy LongShifted = new(17.0, 25.0, FirstPieceMaxSeconds: 12.5);
}

internal static class QuietestPointCutter
{
    internal const int LongestPiece = 20 * Wav.SampleRate;
    private const int FrameSamples = Wav.SampleRate * 30 / 1000;
    private const int QuietWindowFrames = 10;
    private const int FramesInLongestPiece = LongestPiece / FrameSamples;

    public static string TranscribeInPieces(float[] samples, Func<float[], string> transcribe, CancellationToken stopBetweenPieces)
    {
        var texts = new List<string>();
        foreach (var piece in Pieces(samples))
        {
            stopBetweenPieces.ThrowIfCancellationRequested();
            var audio = piece.GetOffsetAndLength(samples.Length).Length == samples.Length ? samples : samples[piece];
            texts.Add(transcribe(audio).Trim());
        }
        return string.Join(' ', texts.Where(text => text.Length > 0));
    }

    public static List<Range> Pieces(float[] samples)
    {
        if (samples.Length <= LongestPiece)
            return [Range.All];
        var loudness = FrameLoudness(samples);
        var pieces = new List<Range>();
        var startFrame = 0;
        while (samples.Length - startFrame * FrameSamples > LongestPiece)
        {
            var cutFrame = QuietestWindowCentre(loudness, startFrame);
            pieces.Add((startFrame * FrameSamples)..(cutFrame * FrameSamples));
            startFrame = cutFrame;
        }
        pieces.Add((startFrame * FrameSamples)..);
        return pieces;
    }

    public static List<(int Start, int End)> Pieces(float[] samples, CutPolicy policy, ReadOnlySpan<int> avoidCutSamples)
    {
        if (policy == CutPolicy.Default && avoidCutSamples.IsEmpty)
            return ToBounds(Pieces(samples), samples.Length);
        int maxSamples = SecondsToSamples(policy.MaxSeconds);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(maxSamples);
        if (samples.Length <= maxSamples)
            return [(0, samples.Length)];
        if (maxSamples < QuietWindowFrames * FrameSamples)
            return FixedLengthPieces(samples.Length, maxSamples);
        var prefix = LoudnessPrefixSum(FrameLoudness(samples));
        var avoidFrames = AvoidFramesOf(avoidCutSamples);
        int avoidRadius = Math.Max(1, (int)Math.Round(policy.AvoidRadiusSeconds * Wav.SampleRate / FrameSamples));
        return CutWithPolicy(samples.Length, maxSamples, prefix, policy, avoidFrames, avoidRadius);
    }

    private static List<(int Start, int End)> FixedLengthPieces(int length, int limit)
    {
        var pieces = new List<(int, int)>();
        int start = 0;
        while (start < length)
        {
            int end = start + Math.Min(limit, length - start);
            pieces.Add((start, end));
            start = end;
        }
        return pieces;
    }

    private static List<(int Start, int End)> ToBounds(List<Range> ranges, int length)
    {
        var bounds = new List<(int, int)>(ranges.Count);
        foreach (var range in ranges)
        {
            var (offset, count) = range.GetOffsetAndLength(length);
            bounds.Add((offset, offset + count));
        }
        return bounds;
    }

    private static List<(int Start, int End)> CutWithPolicy(
        int sampleCount,
        int maxSamples,
        double[] prefix,
        CutPolicy policy,
        int[] avoidFrames,
        int avoidRadius)
    {
        int totalFrames = prefix.Length - 1;
        var pieces = new List<(int, int)>();
        int startFrame = 0;
        while (sampleCount - startFrame * FrameSamples > maxSamples)
        {
            var (lo, hi) = SearchBounds(startFrame, totalFrames, policy);
            int cutFrame = hi < lo
                ? Math.Min(totalFrames, startFrame + SecondsToFrames(policy.MaxSeconds))
                : BestCutFrame(prefix, lo, hi, avoidFrames, avoidRadius, policy.AvoidPenalty);
            pieces.Add((startFrame * FrameSamples, cutFrame * FrameSamples));
            startFrame = cutFrame;
        }
        if (startFrame * FrameSamples < sampleCount)
            pieces.Add((startFrame * FrameSamples, sampleCount));
        return pieces;
    }

    private static (int Lo, int Hi) SearchBounds(int startFrame, int totalFrames, CutPolicy policy)
    {
        int half = QuietWindowFrames / 2;
        if (startFrame == 0 && policy.FirstPieceMaxSeconds > 0.0)
        {
            double loSec = Math.Max(1.0, policy.FirstPieceMaxSeconds - (policy.MaxSeconds - policy.MinSeconds) * 0.4);
            return (Math.Max(half, SecondsToFrames(loSec)), Math.Min(totalFrames - half, SecondsToFrames(policy.FirstPieceMaxSeconds)));
        }
        return (startFrame + SecondsToFrames(policy.MinSeconds), Math.Min(totalFrames - half, startFrame + SecondsToFrames(policy.MaxSeconds) - half));
    }

    private static int BestCutFrame(double[] prefix, int lo, int hi, int[] avoidFrames, int avoidRadius, double avoidPenalty)
    {
        int half = QuietWindowFrames / 2;
        int best = hi;
        double lowest = double.MaxValue;
        for (int centre = lo; centre <= hi; centre++)
        {
            double window = prefix[centre + half] - prefix[centre - half];
            double factor = AvoidanceFactor(centre, avoidFrames, avoidRadius, avoidPenalty);
            double score = factor > 1.0 ? (window + 1e-3) * factor : window;
            if (score <= lowest)
                (lowest, best) = (score, centre);
        }
        return best;
    }

    private static double AvoidanceFactor(int centre, int[] avoidFrames, int avoidRadius, double avoidPenalty)
    {
        double factor = 1.0;
        for (int i = 0; i < avoidFrames.Length; i++)
            if (Math.Abs(centre - avoidFrames[i]) <= avoidRadius)
                factor *= avoidPenalty;
        return factor;
    }

    private static double[] LoudnessPrefixSum(float[] loudness)
    {
        var prefix = new double[loudness.Length + 1];
        for (int i = 0; i < loudness.Length; i++)
            prefix[i + 1] = prefix[i] + loudness[i];
        return prefix;
    }

    private static int[] AvoidFramesOf(ReadOnlySpan<int> avoidCutSamples)
    {
        var frames = new int[avoidCutSamples.Length];
        for (int i = 0; i < avoidCutSamples.Length; i++)
            frames[i] = (int)Math.Round(avoidCutSamples[i] / (double)FrameSamples);
        return frames;
    }

    private static int SecondsToSamples(double seconds) => (int)Math.Round(seconds * Wav.SampleRate);

    private static int SecondsToFrames(double seconds) => SecondsToSamples(seconds) / FrameSamples;

    private static float[] FrameLoudness(float[] samples)
    {
        var frames = new float[samples.Length / FrameSamples];
        for (var frame = 0; frame < frames.Length; frame++)
        {
            double sum = 0;
            foreach (var sample in samples.AsSpan(frame * FrameSamples, FrameSamples))
                sum += sample * sample;
            frames[frame] = (float)Math.Sqrt(sum / FrameSamples);
        }
        return frames;
    }

    private static int QuietestWindowCentre(float[] loudness, int startFrame)
    {
        var quietest = startFrame + FramesInLongestPiece;
        var quietestLoudness = double.MaxValue;
        for (var centre = startFrame + FramesInLongestPiece / 2; centre <= startFrame + FramesInLongestPiece - QuietWindowFrames / 2; centre++)
        {
            double sum = 0;
            foreach (var frame in loudness.AsSpan(centre - QuietWindowFrames / 2, QuietWindowFrames))
                sum += frame;
            if (sum <= quietestLoudness)
            {
                quietestLoudness = sum;
                quietest = centre;
            }
        }
        return quietest;
    }
}
