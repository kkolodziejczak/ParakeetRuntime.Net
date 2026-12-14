using System.Text;
using ParakeetRuntime.Net.AudioConversion;

namespace ParakeetRuntime.Net.Transcription;

internal static class TimeBandedConsensus
{
    private const double MaxMatchDistanceSeconds = 0.64;
    private const long MaxCompoundGapSamples = (long)(0.64 * Wav.SampleRate);
    private const double TimePenaltyScaleSeconds = 0.32;
    private const double BandSlackSeconds = 2.5;
    private const double CompoundMergeCost = 0.15;
    private const byte OpNone = 0;
    private const byte OpDelete = 1;
    private const byte OpInsert = 2;
    private const byte OpOneToOne = 3;
    private const byte OpOneToTwo = 4;
    private const byte OpTwoToOne = 5;

    private static readonly (int Di, int Dj)[] BacktrackDeltas =
    [
        (0, 0),
        (1, 0),
        (0, 1),
        (1, 1),
        (1, 2),
        (2, 1),
    ];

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
            return ClampMonotonic(FilterNonEmptyWords(passes[0]));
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
            i += EmitSlotOrCoupledRun(table, i, anchorCount, passCount, emptyWeight, result);
        }
        EmitGap(table, anchorCount, passCount, emptyWeight, result);
        return result;
    }

    private static int EmitSlotOrCoupledRun(ConsensusTable table, int start, int anchorCount, int passCount, float emptyWeight, List<TimedWord> result)
    {
        int end = FindCoupledRunEnd(table.CoupledWithNext, start, anchorCount);
        var entries = end > start
            ? CoupledRunEntries(table, start, end, passCount)
            : SingleSlotEntries(table, start, passCount);
        PickWinner(entries, emptyWeight, result);
        return end - start + 1;
    }

    private static int FindCoupledRunEnd(bool[] coupledWithNext, int start, int anchorCount)
    {
        int end = start;
        while (end + 1 < anchorCount && coupledWithNext[end])
            end++;
        return end;
    }

    private static List<KeyedWord?> SingleSlotEntries(ConsensusTable table, int slotIndex, int passCount)
    {
        var list = new List<KeyedWord?>(passCount);
        for (int p = 0; p < passCount; p++)
            list.Add(table.Slots[slotIndex, p]);
        return list;
    }

    private static List<KeyedWord?> CoupledRunEntries(ConsensusTable table, int start, int end, int passCount)
    {
        var list = new List<KeyedWord?>(passCount);
        for (int p = 0; p < passCount; p++)
            list.Add(CoupledRunEntryForPass(table, start, end, p));
        return list;
    }

    private static KeyedWord? CoupledRunEntryForPass(ConsensusTable table, int start, int end, int p)
    {
        var words = new List<KeyedWord>(end - start + 1);
        for (int k = start; k <= end; k++)
            AppendPassWordsAtSlot(table, k, start, p, words);
        return CombineWordSpan(words);
    }

    private static void AppendPassWordsAtSlot(ConsensusTable table, int k, int runStart, int p, List<KeyedWord> words)
    {
        if (k > runStart && p > 0)
            words.AddRange(table.Gaps[k, p - 1]);
        if (ShouldIncludeSlot(table, k, runStart, p) && table.Slots[k, p] is { } word)
            words.Add(word);
    }

    private static bool ShouldIncludeSlot(ConsensusTable table, int k, int runStart, int p) =>
        k == runStart || !table.MergedIntoPrevious[k, p];

    private static KeyedWord? CombineWordSpan(List<KeyedWord> words)
    {
        if (words.Count == 0)
            return null;
        if (words.Count == 1)
            return words[0];
        string text = string.Join(' ', words.Select(w => w.Text));
        string key = string.Join(' ', words.Select(w => w.Key));
        float weight = (float)words.Average(w => w.Weight);
        long startSample = words[0].StartSample;
        long endSample = Math.Max(startSample, words[^1].EndSample);
        return new KeyedWord(text, key, startSample, endSample, weight);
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

    private static List<TimedWord> FilterNonEmptyWords(IReadOnlyList<TimedWord> pass)
    {
        var list = new List<TimedWord>(pass.Count);
        foreach (var w in pass)
            if (NormalizeKey(w.Text).Length > 0)
                list.Add(w);
        return list;
    }

    private static List<TimedWord> ClampMonotonic(List<TimedWord> words)
    {
        if (words.Count == 0)
            return words;
        var first = words[0];
        var fixedWords = new List<TimedWord>(words.Count) { first with { EndSample = Math.Max(first.EndSample, first.StartSample) } };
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
        var bt = RunBandedDp(a, b, jLo, jHi);
        return Backtrack(a.Count, b.Count, jLo, bt);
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
        for (int i = 0; i < n; i++)
            jHi[i] = Math.Max(jHi[i], jHi[i + 1]);
        jHi[n] = m;
    }

    private static byte[][] RunBandedDp(List<KeyedWord> a, List<KeyedWord> b, int[] jLo, int[] jHi)
    {
        int n = a.Count;
        var bt = new byte[n + 1][];
        double[]? prev2 = null;
        var prev1 = InitFirstRow(jHi[0], out bt[0]);
        for (int i = 1; i <= n; i++)
        {
            var curr = FillDpRow(a, b, i, jLo, jHi, prev2, prev1, out bt[i]);
            prev2 = prev1;
            prev1 = curr;
        }
        return bt;
    }

    private static double[] InitFirstRow(int firstHi, out byte[] firstBt)
    {
        var row = new double[firstHi + 1];
        firstBt = new byte[firstHi + 1];
        for (int j = 1; j <= firstHi; j++)
        {
            row[j] = j;
            firstBt[j] = OpInsert;
        }
        return row;
    }

    private static double[] FillDpRow(
        List<KeyedWord> a,
        List<KeyedWord> b,
        int i,
        int[] jLo,
        int[] jHi,
        double[]? prev2,
        double[] prev1,
        out byte[] rowBt)
    {
        int lo = jLo[i], hi = jHi[i];
        int len = hi - lo + 1;
        var curr = new double[len];
        rowBt = new byte[len];
        for (int j = lo; j <= hi; j++)
        {
            var (best, op) = BestTransition(a, b, i, j, lo, jLo, prev2, prev1, curr);
            curr[j - lo] = best;
            rowBt[j - lo] = op;
        }
        return curr;
    }

    private static (double Best, byte Op) BestTransition(
        List<KeyedWord> a,
        List<KeyedWord> b,
        int i,
        int j,
        int lo,
        int[] jLo,
        double[]? prev2,
        double[] prev1,
        double[] curr)
    {
        double best = double.PositiveInfinity;
        byte op = OpNone;
        TryStep(prev1, jLo[i - 1], j, 1.0, OpDelete, ref best, ref op);
        if (j > lo)
            TryStep(curr, lo, j - 1, 1.0, OpInsert, ref best, ref op);
        TryOneToOne(a, b, i, j, prev1, jLo[i - 1], ref best, ref op);
        TryOneToTwo(a, b, i, j, prev1, jLo[i - 1], ref best, ref op);
        if (prev2 is not null)
            TryTwoToOne(a, b, i, j, prev2, jLo[i - 2], ref best, ref op);
        return (best, op);
    }

    private static bool TryRead(double[] row, int rowLo, int col, out double value)
    {
        int idx = col - rowLo;
        if ((uint)idx < (uint)row.Length && row[idx] < double.PositiveInfinity)
        {
            value = row[idx];
            return true;
        }
        value = 0.0;
        return false;
    }

    private static void TryStep(double[] row, int rowLo, int col, double cost, byte op, ref double best, ref byte bestOp)
    {
        if (TryRead(row, rowLo, col, out double prior) && prior + cost < best)
            (best, bestOp) = (prior + cost, op);
    }

    private static void TryOneToOne(
        List<KeyedWord> a,
        List<KeyedWord> b,
        int i,
        int j,
        double[] prevRow,
        int prevLo,
        ref double best,
        ref byte bestOp)
    {
        if (j < 1 || !TryRead(prevRow, prevLo, j - 1, out double prior))
            return;
        var wa = a[i - 1];
        var wb = b[j - 1];
        if (!CanMatch(wa.StartSample, wa.EndSample, wb.StartSample, wb.EndSample))
            return;
        double cost = (wa.Key == wb.Key ? 0.0 : 1.0) + TimePenalty(wa.StartSample, wa.EndSample, wb.StartSample, wb.EndSample);
        if (prior + cost < best)
            (best, bestOp) = (prior + cost, OpOneToOne);
    }

    private static void TryOneToTwo(
        List<KeyedWord> a,
        List<KeyedWord> b,
        int i,
        int j,
        double[] prevRow,
        int prevLo,
        ref double best,
        ref byte bestOp)
    {
        if (j < 2 || !TryRead(prevRow, prevLo, j - 2, out double prior))
            return;
        var wa = a[i - 1];
        if (wa.Key != b[j - 2].Key + b[j - 1].Key)
            return;
        if (!CanCompoundMatch(wa, b[j - 2], b[j - 1]))
            return;
        double cost = CompoundMergeCost + TimePenalty(wa.StartSample, wa.EndSample, b[j - 2].StartSample, b[j - 1].EndSample);
        if (prior + cost < best)
            (best, bestOp) = (prior + cost, OpOneToTwo);
    }

    private static void TryTwoToOne(
        List<KeyedWord> a,
        List<KeyedWord> b,
        int i,
        int j,
        double[] prevRow2,
        int prevLo2,
        ref double best,
        ref byte bestOp)
    {
        if (j < 1 || !TryRead(prevRow2, prevLo2, j - 1, out double prior))
            return;
        var wb = b[j - 1];
        if (a[i - 2].Key + a[i - 1].Key != wb.Key)
            return;
        if (!CanCompoundMatch(wb, a[i - 2], a[i - 1]))
            return;
        double cost = CompoundMergeCost + TimePenalty(a[i - 2].StartSample, a[i - 1].EndSample, wb.StartSample, wb.EndSample);
        if (prior + cost < best)
            (best, bestOp) = (prior + cost, OpTwoToOne);
    }

    private static bool CanCompoundMatch(KeyedWord single, KeyedWord first, KeyedWord second) =>
        second.StartSample - first.EndSample <= MaxCompoundGapSamples
        && CanMatch(single.StartSample, single.EndSample, first.StartSample, second.EndSample);

    private static List<AlignOp> Backtrack(int n, int m, int[] jLo, byte[][] bt)
    {
        int endCol = m - jLo[n];
        if ((uint)endCol >= (uint)bt[n].Length || bt[n][endCol] == OpNone)
            return UnalignedFallback(n, m);
        var ops = new List<AlignOp>();
        int i = n, j = m;
        while (i > 0 || j > 0)
        {
            byte code = bt[i][j - jLo[i]];
            var (di, dj) = BacktrackDeltas[code];
            ops.Add(new AlignOp(i - di, i, j - dj, j));
            i -= di;
            j -= dj;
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
