using System.Text;
using ParakeetRuntime.Net.AudioConversion;

namespace ParakeetRuntime.Net.Transcription;

internal static class TimeBandedConsensus
{
    private const double MaxMatchDistanceSeconds = 0.64;
    private const double TimePenaltyScaleSeconds = 0.32;
    private const double BandSlackSeconds = 2.5;
    private const double CompoundMergeCost = 0.15;

    internal readonly record struct KeyedWord(string Text, string Key, long StartSample, long EndSample, float Weight);
    internal readonly record struct AlignOp(int AStart, int AEnd, int BStart, int BEnd);

    private sealed class ConsensusTable(int anchorCount, int passCount)
    {
        public KeyedWord?[,] Slots { get; } = new KeyedWord?[anchorCount, passCount];
        public bool[,] MergedIntoPrevious { get; } = new bool[anchorCount, passCount];
        public bool[] CoupledWithNext { get; } = new bool[anchorCount];
        public List<KeyedWord>[,] Gaps { get; } = InitGaps(anchorCount + 1, passCount - 1);

        private static List<KeyedWord>[,] InitGaps(int gapCount, int altCount)
        {
            var gaps = new List<KeyedWord>[gapCount, altCount];
            for (int g = 0; g < gapCount; g++)
                for (int a = 0; a < altCount; a++)
                    gaps[g, a] = [];
            return gaps;
        }
    }

    public static List<TimedWord> Merge(IReadOnlyList<IReadOnlyList<TimedWord>> passes, float emptyWeight = 0.80f)
    {
        if (passes.Count == 0)
            return [];
        if (passes.Count == 1)
            return [.. passes[0]];
        var keyed = KeyedPassesOf(passes);
        var table = AlignAllPassesToFirst(keyed);
        var merged = CollectConsensusWords(table, keyed[0].Count, passes.Count, emptyWeight);
        return ClampMonotonic(merged);
    }

    internal static string NormalizeKey(string text)
    {
        var sb = new StringBuilder(text.Length);
        foreach (char ch in text)
            if (char.IsLetterOrDigit(ch))
                sb.Append(char.ToLowerInvariant(ch));
        return sb.Length > 0 ? sb.ToString() : text.Trim();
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

    private static ConsensusTable AlignAllPassesToFirst(List<List<KeyedWord>> passes)
    {
        var anchor = passes[0];
        var table = new ConsensusTable(anchor.Count, passes.Count);
        for (int i = 0; i < anchor.Count; i++)
            table.Slots[i, 0] = anchor[i];
        for (int p = 1; p < passes.Count; p++)
            ApplyAlignment(anchor, passes[p], p, table);
        return table;
    }

    private static void ApplyAlignment(List<KeyedWord> anchor, List<KeyedWord> alt, int passIndex, ConsensusTable table)
    {
        foreach (var op in Align(anchor, alt))
            RecordAlignedOp(op, alt, passIndex, table);
    }

    private static void RecordAlignedOp(AlignOp op, List<KeyedWord> alt, int passIndex, ConsensusTable table)
    {
        int da = op.AEnd - op.AStart, db = op.BEnd - op.BStart;
        if (da == 0)
            AppendGapWords(table.Gaps[op.AStart, passIndex - 1], alt, op.BStart, op.BEnd);
        else if (db > 0)
            RecordMatchedOp(op.AStart, da, op.BStart, db, alt, passIndex, table);
    }

    private static void RecordMatchedOp(int aStart, int da, int bStart, int db, List<KeyedWord> alt, int passIndex, ConsensusTable table)
    {
        switch (da, db)
        {
            case (1, 1):
                table.Slots[aStart, passIndex] = alt[bStart];
                break;
            case (1, 2):
                table.Slots[aStart, passIndex] = CombineTwoWords(alt[bStart], alt[bStart + 1]);
                break;
            case (2, 1):
                table.Slots[aStart, passIndex] = alt[bStart];
                table.MergedIntoPrevious[aStart + 1, passIndex] = true;
                table.CoupledWithNext[aStart] = true;
                break;
        }
    }

    private static void AppendGapWords(List<KeyedWord> gap, List<KeyedWord> alt, int start, int end)
    {
        for (int j = start; j < end; j++)
            gap.Add(alt[j]);
    }

    private static KeyedWord CombineTwoWords(KeyedWord first, KeyedWord second) =>
        new($"{first.Text} {second.Text}", $"{first.Key} {second.Key}", first.StartSample, second.EndSample, (first.Weight + second.Weight) * 0.5f);

    private static List<TimedWord> CollectConsensusWords(ConsensusTable table, int anchorCount, int passCount, float emptyWeight)
    {
        var result = new List<TimedWord>(anchorCount);
        int i = 0;
        while (i < anchorCount)
        {
            EmitGap(table, i, passCount, emptyWeight, result);
            i += EmitSlotOrCoupledPair(table, i, anchorCount, passCount, emptyWeight, result);
        }
        EmitGap(table, anchorCount, passCount, emptyWeight, result);
        return result;
    }

    private static int EmitSlotOrCoupledPair(ConsensusTable table, int i, int anchorCount, int passCount, float emptyWeight, List<TimedWord> result)
    {
        if (i + 1 < anchorCount && table.CoupledWithNext[i])
        {
            var entries = CoupledPairEntries(table, i, passCount);
            PickWinner(entries, emptyWeight, result);
            return 2;
        }
        var single = SingleSlotEntries(table, i, passCount);
        PickWinner(single, emptyWeight, result);
        return 1;
    }

    private static List<KeyedWord?> SingleSlotEntries(ConsensusTable table, int slotIndex, int passCount)
    {
        var list = new List<KeyedWord?>(passCount);
        for (int p = 0; p < passCount; p++)
            list.Add(table.Slots[slotIndex, p]);
        return list;
    }

    private static List<KeyedWord?> CoupledPairEntries(ConsensusTable table, int firstIndex, int passCount)
    {
        var list = new List<KeyedWord?>(passCount);
        for (int p = 0; p < passCount; p++)
            list.Add(CoupledEntryForPass(table, firstIndex, p));
        return list;
    }

    private static KeyedWord? CoupledEntryForPass(ConsensusTable table, int firstIndex, int p)
    {
        var first = table.Slots[firstIndex, p];
        if (table.MergedIntoPrevious[firstIndex + 1, p])
            return first;
        var second = table.Slots[firstIndex + 1, p];
        if (first is { } w1 && second is { } w2)
            return CombineTwoWords(w1, w2);
        return first ?? second;
    }

    private static void EmitGap(ConsensusTable table, int gapIndex, int passCount, float emptyWeight, List<TimedWord> output)
    {
        var nonEmpty = NonEmptyGapLists(table, gapIndex, passCount - 1);
        if (nonEmpty.Count == 0)
            return;
        if (nonEmpty.Count == 1)
        {
            EmitSingleAltGap(nonEmpty[0], passCount, emptyWeight, output);
            return;
        }
        EmitAlignedPairGap(nonEmpty[0], nonEmpty[1], emptyWeight, output);
    }

    private static List<List<KeyedWord>> NonEmptyGapLists(ConsensusTable table, int gapIndex, int altCount)
    {
        var list = new List<List<KeyedWord>>(altCount);
        for (int a = 0; a < altCount; a++)
            if (table.Gaps[gapIndex, a].Count > 0)
                list.Add(table.Gaps[gapIndex, a]);
        return list;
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
            var entries = new List<KeyedWord?>(3)
            {
                null,
                SpanEntryOf(first, op.AStart, op.AEnd),
                SpanEntryOf(second, op.BStart, op.BEnd),
            };
            PickWinner(entries, emptyWeight, output);
        }
    }

    private static KeyedWord? SpanEntryOf(List<KeyedWord> list, int start, int end) => (end - start) switch
    {
        <= 0 => null,
        1 => list[start],
        _ => CombineTwoWords(list[start], list[start + 1]),
    };

    private static void PickWinner(List<KeyedWord?> entries, float emptyWeight, List<TimedWord> output)
    {
        var groupScores = new Dictionary<string, double>(StringComparer.Ordinal);
        int missing = TallyGroupedVotes(entries, groupScores);
        groupScores[string.Empty] = missing * emptyWeight;
        string winnerGroup = HighestScoringKey(groupScores);
        if (winnerGroup.Length == 0)
            return;
        EmitWinningGroup(entries, winnerGroup, output);
    }

    private static int TallyGroupedVotes(List<KeyedWord?> entries, Dictionary<string, double> scores)
    {
        int missing = 0;
        foreach (var entry in entries)
        {
            if (entry is not { } word)
                missing++;
            else
                scores[GroupKeyOf(word.Key)] = scores.GetValueOrDefault(GroupKeyOf(word.Key)) + word.Weight;
        }
        return missing;
    }

    private static string GroupKeyOf(string key) => key.Replace(" ", string.Empty);

    private static string HighestScoringKey(Dictionary<string, double> scores)
    {
        string bestKey = string.Empty;
        double bestScore = double.NegativeInfinity;
        foreach (var kv in scores)
            if (kv.Value > bestScore)
                (bestKey, bestScore) = (kv.Key, kv.Value);
        return bestKey;
    }

    private static void EmitWinningGroup(List<KeyedWord?> entries, string winnerGroup, List<TimedWord> output)
    {
        string bestSurface = BestSurfaceForm(entries, winnerGroup);
        var (start, end, confidence, count) = WeightedSpanOf(entries, winnerGroup);
        var parts = bestSurface.Split(' ', StringSplitOptions.RemoveEmptyEntries);
        if (parts.Length <= 1)
        {
            output.Add(new TimedWord(bestSurface, start, end, confidence, count));
            return;
        }
        EmitSplitWords(parts, start, end, confidence, count, output);
    }

    private static void EmitSplitWords(string[] parts, long start, long end, float confidence, int count, List<TimedWord> output)
    {
        double step = (end - start) / (double)parts.Length;
        for (int i = 0; i < parts.Length; i++)
        {
            long s = start + (long)Math.Round(i * step);
            long e = i == parts.Length - 1 ? end : Math.Max(s, start + (long)Math.Round((i + 1) * step));
            output.Add(new TimedWord(parts[i], s, e, confidence, count));
        }
    }

    private static string BestSurfaceForm(List<KeyedWord?> entries, string winnerGroup)
    {
        var forms = new Dictionary<string, double>(StringComparer.Ordinal);
        foreach (var entry in entries)
            if (entry is { } w && GroupKeyOf(w.Key) == winnerGroup)
                forms[w.Text] = forms.GetValueOrDefault(w.Text) + w.Weight;
        return HighestScoringKey(forms);
    }

    private static (long Start, long End, float Confidence, int Count) WeightedSpanOf(List<KeyedWord?> entries, string winnerGroup)
    {
        double wSum = 0.0, sSum = 0.0, eSum = 0.0;
        int count = 0;
        foreach (var entry in entries)
        {
            if (entry is not { } w || GroupKeyOf(w.Key) != winnerGroup)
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
        jHi[n] = m;
        for (int i = n - 1; i >= 0; i--)
        {
            jLo[i] = Math.Min(jLo[i], Math.Max(0, jLo[i + 1] - 1));
            jHi[i] = Math.Max(jHi[i], Math.Max(0, jHi[i + 1] - 1));
        }
        jHi[0] = Math.Min(m, Math.Max(jHi[0], jHi[1]));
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
