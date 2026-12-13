using System.Text;
using ParakeetRuntime.Net.AudioConversion;

namespace ParakeetRuntime.Net.Transcription;

internal static class TimeBandedConsensus
{
    private const double MaxMatchDistanceSeconds = 0.64;
    private const double TimePenaltyScaleSeconds = 0.32;
    private const double BandSlackSeconds = 2.5;
    private const double CompoundMergeCost = 0.15;
    private const string MergedSentinel = "__MERGED__";

    internal readonly record struct KeyedWord(string Text, string Key, long StartSample, long EndSample, float Weight);
    internal readonly record struct AlignOp(int AStart, int AEnd, int BStart, int BEnd);

    public static List<TimedWord> Merge(IReadOnlyList<IReadOnlyList<TimedWord>> passes, float emptyWeight = 0.80f)
    {
        if (passes.Count == 0)
            return [];
        if (passes.Count == 1)
            return [.. passes[0]];
        var keyed = KeyedPassesOf(passes);
        var (slots, gaps) = AlignAllPassesToFirst(keyed);
        var merged = CollectConsensusWords(slots, gaps, passes.Count, emptyWeight);
        return ClampMonotonic(merged);
    }

    internal static string NormalizeKey(string text)
    {
        var sb = new StringBuilder(text.Length);
        foreach (char ch in text)
            if (char.IsLetterOrDigit(ch))
                sb.Append(char.ToLowerInvariant(ch));
        return sb.ToString();
    }

    private static List<List<KeyedWord>> KeyedPassesOf(IReadOnlyList<IReadOnlyList<TimedWord>> passes)
    {
        var result = new List<List<KeyedWord>>(passes.Count);
        foreach (var pass in passes)
            result.Add(KeyedPassOf(pass));
        return result;
    }

    private static List<KeyedWord> KeyedPassOf(IReadOnlyList<TimedWord> pass)
    {
        var list = new List<KeyedWord>(pass.Count);
        foreach (var w in pass)
        {
            string k = NormalizeKey(w.Text);
            if (k.Length > 0)
                list.Add(new KeyedWord(w.Text, k, w.StartSample, w.EndSample, w.Confidence));
        }
        return list;
    }

    private static (List<List<KeyedWord?>> Slots, List<List<List<KeyedWord>>> Gaps) AlignAllPassesToFirst(List<List<KeyedWord>> passes)
    {
        var anchor = passes[0];
        var slots = InitSlots(anchor);
        var gaps = InitGaps(anchor.Count + 1, passes.Count - 1);
        for (int p = 1; p < passes.Count; p++)
            ApplyAlignment(anchor, passes[p], p - 1, slots, gaps);
        return (slots, gaps);
    }

    private static List<List<KeyedWord?>> InitSlots(List<KeyedWord> anchor)
    {
        var slots = new List<List<KeyedWord?>>(anchor.Count);
        foreach (var word in anchor)
            slots.Add([word]);
        return slots;
    }

    private static List<List<List<KeyedWord>>> InitGaps(int gapCount, int altCount)
    {
        var gaps = new List<List<List<KeyedWord>>>(gapCount);
        for (int g = 0; g < gapCount; g++)
        {
            var perAlt = new List<List<KeyedWord>>(altCount);
            for (int a = 0; a < altCount; a++)
                perAlt.Add([]);
            gaps.Add(perAlt);
        }
        return gaps;
    }

    private static void ApplyAlignment(
        List<KeyedWord> anchor,
        List<KeyedWord> alt,
        int altIndex,
        List<List<KeyedWord?>> slots,
        List<List<List<KeyedWord>>> gaps)
    {
        foreach (var op in Align(anchor, alt))
            RecordAlignedOp(op, alt, altIndex, slots, gaps);
    }

    private static void RecordAlignedOp(
        AlignOp op,
        List<KeyedWord> alt,
        int altIndex,
        List<List<KeyedWord?>> slots,
        List<List<List<KeyedWord>>> gaps)
    {
        int da = op.AEnd - op.AStart, db = op.BEnd - op.BStart;
        if (da == 0)
            AppendGapWords(gaps[op.AStart][altIndex], alt, op.BStart, op.BEnd);
        else if (db == 0)
            AppendMissingVotes(slots, op.AStart, op.AEnd);
        else
            RecordMatchedOp(op.AStart, da, op.BStart, db, alt, slots);
    }

    private static void RecordMatchedOp(int aStart, int da, int bStart, int db, List<KeyedWord> alt, List<List<KeyedWord?>> slots)
    {
        switch (da, db)
        {
            case (1, 1):
                slots[aStart].Add(alt[bStart]);
                break;
            case (1, 2):
                slots[aStart].Add(CombineTwoWords(alt[bStart], alt[bStart + 1]));
                break;
            case (2, 1):
                RecordTwoToOneMerge(slots, aStart, alt[bStart]);
                break;
        }
    }

    private static void AppendGapWords(List<KeyedWord> gap, List<KeyedWord> alt, int start, int end)
    {
        for (int j = start; j < end; j++)
            gap.Add(alt[j]);
    }

    private static void AppendMissingVotes(List<List<KeyedWord?>> slots, int start, int end)
    {
        for (int i = start; i < end; i++)
            slots[i].Add(null);
    }

    private static KeyedWord CombineTwoWords(KeyedWord first, KeyedWord second) =>
        new($"{first.Text} {second.Text}", $"{first.Key} {second.Key}", first.StartSample, second.EndSample, (first.Weight + second.Weight) * 0.5f);

    private static void RecordTwoToOneMerge(List<List<KeyedWord?>> slots, int start, KeyedWord compound)
    {
        slots[start].Add(compound);
        slots[start + 1].Add(new KeyedWord(string.Empty, MergedSentinel, compound.StartSample, compound.EndSample, compound.Weight));
    }

    private static List<TimedWord> CollectConsensusWords(
        List<List<KeyedWord?>> slots,
        List<List<List<KeyedWord>>> gaps,
        int passCount,
        float emptyWeight)
    {
        var result = new List<TimedWord>(slots.Count);
        for (int i = 0; i < slots.Count; i++)
        {
            EmitGap(gaps[i], passCount, emptyWeight, result);
            PickWinner(slots[i], emptyWeight, result);
        }
        EmitGap(gaps[slots.Count], passCount, emptyWeight, result);
        return result;
    }

    private static void EmitGap(List<List<KeyedWord>> altLists, int passCount, float emptyWeight, List<TimedWord> output)
    {
        var nonEmpty = altLists.Where(list => list.Count > 0).ToList();
        if (nonEmpty.Count == 0)
            return;
        if (nonEmpty.Count == 1)
        {
            EmitSingleAltGap(nonEmpty[0], passCount, emptyWeight, output);
            return;
        }
        EmitAlignedPairGap(nonEmpty[0], nonEmpty[1], emptyWeight, output);
    }

    private static void EmitSingleAltGap(List<KeyedWord> alt, int passCount, float emptyWeight, List<TimedWord> output)
    {
        float threshold = (passCount - 1) * emptyWeight;
        foreach (var w in alt)
            if (w.Weight > threshold)
                output.Add(new TimedWord(w.Text, w.StartSample, w.EndSample, w.Weight, SupportingPasses: 1));
    }

    private static void EmitAlignedPairGap(List<KeyedWord> first, List<KeyedWord> second, float emptyWeight, List<TimedWord> output)
    {
        foreach (var op in Align(first, second))
        {
            var entries = new List<KeyedWord?>(3) { null };
            entries.Add(op.AEnd > op.AStart ? first[op.AStart] : null);
            entries.Add(op.BEnd > op.BStart ? second[op.BStart] : null);
            PickWinner(entries, emptyWeight, output);
        }
    }

    private static void PickWinner(List<KeyedWord?> entries, float emptyWeight, List<TimedWord> output)
    {
        var scores = new Dictionary<string, double>(StringComparer.Ordinal);
        int missing = TallyVotes(entries, scores);
        scores[string.Empty] = missing * emptyWeight;
        string winnerKey = HighestScoringKey(scores);
        if (winnerKey.Length == 0 || winnerKey == MergedSentinel)
            return;
        EmitWinningEntries(entries, winnerKey, output);
    }

    private static int TallyVotes(List<KeyedWord?> entries, Dictionary<string, double> scores)
    {
        int missing = 0;
        foreach (var entry in entries)
        {
            if (entry is not { } word)
                missing++;
            else
                scores[word.Key] = scores.GetValueOrDefault(word.Key) + word.Weight;
        }
        return missing;
    }

    private static string HighestScoringKey(Dictionary<string, double> scores)
    {
        string bestKey = string.Empty;
        double bestScore = double.NegativeInfinity;
        foreach (var kv in scores)
            if (kv.Value > bestScore)
                (bestKey, bestScore) = (kv.Key, kv.Value);
        return bestKey;
    }

    private static void EmitWinningEntries(List<KeyedWord?> entries, string winnerKey, List<TimedWord> output)
    {
        string bestSurface = BestSurfaceForm(entries, winnerKey);
        var (start, end, confidence, count) = WeightedSpanOf(entries, winnerKey);
        if (!bestSurface.Contains(' '))
        {
            output.Add(new TimedWord(bestSurface, start, end, confidence, count));
            return;
        }
        var parts = bestSurface.Split(' ', StringSplitOptions.RemoveEmptyEntries);
        long mid = (start + end) / 2;
        output.Add(new TimedWord(parts[0], start, mid, confidence, count));
        output.Add(new TimedWord(parts[1], mid, end, confidence, count));
    }

    private static string BestSurfaceForm(List<KeyedWord?> entries, string winnerKey)
    {
        var forms = new Dictionary<string, double>(StringComparer.Ordinal);
        foreach (var entry in entries)
            if (entry is { } w && w.Key == winnerKey)
                forms[w.Text] = forms.GetValueOrDefault(w.Text) + w.Weight;
        return HighestScoringKey(forms);
    }

    private static (long Start, long End, float Confidence, int Count) WeightedSpanOf(List<KeyedWord?> entries, string winnerKey)
    {
        double wSum = 0.0, sSum = 0.0, eSum = 0.0;
        int count = 0;
        foreach (var entry in entries)
        {
            if (entry is not { } w || w.Key != winnerKey)
                continue;
            double wt = Math.Max(w.Weight, 1e-4);
            wSum += wt;
            sSum += w.StartSample * wt;
            eSum += w.EndSample * wt;
            count++;
        }
        long start = (long)Math.Round(sSum / Math.Max(wSum, 1e-6));
        long end = Math.Max(start, (long)Math.Round(eSum / Math.Max(wSum, 1e-6)));
        return (start, end, (float)(wSum / Math.Max(count, 1)), count);
    }

    private static List<TimedWord> ClampMonotonic(List<TimedWord> words)
    {
        if (words.Count <= 1)
            return words;
        var fixedWords = new List<TimedWord>(words.Count) { words[0] };
        for (int i = 1; i < words.Count; i++)
        {
            var prev = fixedWords[^1];
            var cur = words[i];
            long start = Math.Max(cur.StartSample, prev.StartSample);
            long end = Math.Max(cur.EndSample, start);
            fixedWords.Add(cur with { StartSample = start, EndSample = end });
        }
        return fixedWords;
    }

    internal static List<AlignOp> Align(List<KeyedWord> a, List<KeyedWord> b)
    {
        if (a.Count == 0)
            return [.. Enumerable.Range(0, b.Count).Select(j => new AlignOp(0, 0, j, j + 1))];
        if (b.Count == 0)
            return [.. Enumerable.Range(0, a.Count).Select(i => new AlignOp(i, i + 1, 0, 0))];
        var (jLo, jHi) = ComputeTimeBands(a, b);
        var (dp, bt) = RunBandedDp(a, b, jLo, jHi);
        return Backtrack(a.Count, b.Count, dp, bt);
    }

    private static (int[] Lo, int[] Hi) ComputeTimeBands(List<KeyedWord> a, List<KeyedWord> b)
    {
        int n = a.Count, m = b.Count;
        var jLo = new int[n + 1];
        var jHi = new int[n + 1];
        int pLo = 0, pHi = 0;
        for (int i = 1; i <= n; i++)
        {
            double t = MidSeconds(a[i - 1]);
            while (pLo < m && MidSeconds(b[pLo]) < t - BandSlackSeconds)
                pLo++;
            while (pHi < m && MidSeconds(b[pHi]) <= t + BandSlackSeconds)
                pHi++;
            jLo[i] = Math.Max(0, pLo - 3);
            jHi[i] = Math.Min(m, pHi + 3);
        }
        EnsureMonotonicBands(jLo, jHi, n, m);
        return (jLo, jHi);
    }

    private static void EnsureMonotonicBands(int[] jLo, int[] jHi, int n, int m)
    {
        jLo[0] = 0;
        jHi[0] = Math.Min(m, jHi[1] + 2);
        jHi[n] = m;
        for (int i = n - 1; i >= 0; i--)
        {
            jLo[i] = Math.Min(jLo[i], jLo[i + 1]);
            jHi[i] = Math.Max(jHi[i], Math.Min(m, jLo[i + 1]));
        }
    }

    private static (Dictionary<int, double>[] Dp, Dictionary<int, (int Pi, int Pj)>[] Bt) RunBandedDp(
        List<KeyedWord> a,
        List<KeyedWord> b,
        int[] jLo,
        int[] jHi)
    {
        int n = a.Count;
        var dp = new Dictionary<int, double>[n + 1];
        var bt = new Dictionary<int, (int, int)>[n + 1];
        InitFirstRow(dp, bt, jHi[0]);
        for (int i = 1; i <= n; i++)
            FillDpRow(a, b, i, jLo[i], jHi[i], dp, bt);
        return (dp, bt);
    }

    private static void InitFirstRow(Dictionary<int, double>[] dp, Dictionary<int, (int, int)>[] bt, int firstHi)
    {
        dp[0] = new Dictionary<int, double>(firstHi + 1) { [0] = 0.0 };
        bt[0] = new Dictionary<int, (int, int)>(firstHi + 1);
        for (int j = 1; j <= firstHi; j++)
        {
            dp[0][j] = j;
            bt[0][j] = (0, j - 1);
        }
    }

    private static void FillDpRow(
        List<KeyedWord> a,
        List<KeyedWord> b,
        int i,
        int lo,
        int hi,
        Dictionary<int, double>[] dp,
        Dictionary<int, (int, int)>[] bt)
    {
        int cap = Math.Max(hi - lo + 2, 4);
        dp[i] = new Dictionary<int, double>(cap);
        bt[i] = new Dictionary<int, (int, int)>(cap);
        for (int j = lo; j <= hi; j++)
        {
            var (best, prev) = BestTransition(a, b, i, j, lo, dp);
            if (best < double.PositiveInfinity)
            {
                dp[i][j] = best;
                bt[i][j] = prev;
            }
        }
    }

    private static (double Best, (int Pi, int Pj) Prev) BestTransition(
        List<KeyedWord> a,
        List<KeyedWord> b,
        int i,
        int j,
        int lo,
        Dictionary<int, double>[] dp)
    {
        double best = double.PositiveInfinity;
        var prev = (-1, -1);
        TryStep(dp[i - 1], j, 1.0, (i - 1, j), ref best, ref prev);
        if (j > lo)
            TryStep(dp[i], j - 1, 1.0, (i, j - 1), ref best, ref prev);
        TryOneToOne(a, b, i, j, dp[i - 1], ref best, ref prev);
        TryOneToTwo(a, b, i, j, dp[i - 1], ref best, ref prev);
        if (i >= 2)
            TryTwoToOne(a, b, i, j, dp[i - 2], ref best, ref prev);
        return (best, prev);
    }

    private static void TryStep(
        Dictionary<int, double> row,
        int col,
        double cost,
        (int, int) from,
        ref double best,
        ref (int, int) prev)
    {
        if (row.TryGetValue(col, out double prior) && prior + cost < best)
            (best, prev) = (prior + cost, from);
    }

    private static void TryOneToOne(
        List<KeyedWord> a,
        List<KeyedWord> b,
        int i,
        int j,
        Dictionary<int, double> prevRow,
        ref double best,
        ref (int, int) prev)
    {
        if (j < 1 || !prevRow.TryGetValue(j - 1, out double prior))
            return;
        var wa = a[i - 1];
        var wb = b[j - 1];
        if (!CanMatch(wa.StartSample, wa.EndSample, wb.StartSample, wb.EndSample))
            return;
        double cost = (wa.Key == wb.Key ? 0.0 : 1.0) + TimePenalty(wa.StartSample, wa.EndSample, wb.StartSample, wb.EndSample);
        if (prior + cost < best)
            (best, prev) = (prior + cost, (i - 1, j - 1));
    }

    private static void TryOneToTwo(
        List<KeyedWord> a,
        List<KeyedWord> b,
        int i,
        int j,
        Dictionary<int, double> prevRow,
        ref double best,
        ref (int, int) prev)
    {
        if (j < 2 || !prevRow.TryGetValue(j - 2, out double prior))
            return;
        var wa = a[i - 1];
        if (wa.Key != b[j - 2].Key + b[j - 1].Key)
            return;
        if (!CanMatch(wa.StartSample, wa.EndSample, b[j - 2].StartSample, b[j - 1].EndSample))
            return;
        double cost = CompoundMergeCost + TimePenalty(wa.StartSample, wa.EndSample, b[j - 2].StartSample, b[j - 1].EndSample);
        if (prior + cost < best)
            (best, prev) = (prior + cost, (i - 1, j - 2));
    }

    private static void TryTwoToOne(
        List<KeyedWord> a,
        List<KeyedWord> b,
        int i,
        int j,
        Dictionary<int, double> prevRow2,
        ref double best,
        ref (int, int) prev)
    {
        if (j < 1 || !prevRow2.TryGetValue(j - 1, out double prior))
            return;
        var wb = b[j - 1];
        if (a[i - 2].Key + a[i - 1].Key != wb.Key)
            return;
        if (!CanMatch(a[i - 2].StartSample, a[i - 1].EndSample, wb.StartSample, wb.EndSample))
            return;
        double cost = CompoundMergeCost + TimePenalty(a[i - 2].StartSample, a[i - 1].EndSample, wb.StartSample, wb.EndSample);
        if (prior + cost < best)
            (best, prev) = (prior + cost, (i - 2, j - 1));
    }

    private static List<AlignOp> Backtrack(int n, int m, Dictionary<int, double>[] dp, Dictionary<int, (int Pi, int Pj)>[] bt)
    {
        if (!dp[n].ContainsKey(m))
            return UnalignedFallback(n, m);
        var ops = new List<AlignOp>();
        int i = n, j = m;
        while (i > 0 || j > 0)
        {
            var (pi, pj) = bt[i][j];
            ops.Add(new AlignOp(pi, i, pj, j));
            (i, j) = (pi, pj);
        }
        ops.Reverse();
        return ops;
    }

    private static List<AlignOp> UnalignedFallback(int n, int m)
    {
        var ops = new List<AlignOp>(n + m);
        for (int i = 0; i < n; i++)
            ops.Add(new AlignOp(i, i + 1, 0, 0));
        for (int j = 0; j < m; j++)
            ops.Add(new AlignOp(n, n, j, j + 1));
        return ops;
    }

    private static double MidSeconds(KeyedWord w) => (w.StartSample + w.EndSample) * 0.5 / Wav.SampleRate;

    private static bool CanMatch(long a0, long a1, long b0, long b1)
    {
        if (a0 <= b1 && b0 <= a1)
            return true;
        double dist = Math.Abs((a0 + a1 - b0 - b1) * 0.5 / Wav.SampleRate);
        return dist <= MaxMatchDistanceSeconds;
    }

    private static double TimePenalty(long a0, long a1, long b0, long b1)
    {
        double dist = Math.Abs((a0 + a1 - b0 - b1) * 0.5 / Wav.SampleRate);
        return 0.5 * Math.Min(1.0, dist / TimePenaltyScaleSeconds);
    }
}
