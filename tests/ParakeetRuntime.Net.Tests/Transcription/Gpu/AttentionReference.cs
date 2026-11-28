namespace ParakeetRuntime.Net.Tests.Transcription.Gpu;

internal sealed record AttentionReference(float[] Qkv, float[] PosP, float[] U, float[] V, int T, int D, int Heads)
{
    private int Dk => D / Heads;
    private float Scale => 1f / MathF.Sqrt(Dk);

    public float[] AccumulatedInFloats() => Attend(AttendInFloats);

    public float[] AccumulatedInDoubles() => Attend(AttendInDoubles);

    private float[] Attend(Action<int, int, float[]> attendOneQuery)
    {
        var context = new float[T * D];
        for (int head = 0; head < Heads; head++)
            for (int query = 0; query < T; query++)
                attendOneQuery(head * Dk, query, context);
        return context;
    }

    private void AttendInFloats(int headOffset, int query, float[] context)
    {
        var scores = new float[T];
        for (int key = 0; key < T; key++)
            scores[key] = ScoreInFloats(headOffset, query, key) * Scale;
        float max = MaxOf(scores);
        float sum = 0;
        for (int key = 0; key < T; key++) { scores[key] = MathF.Exp(scores[key] - max); sum += scores[key]; }
        for (int key = 0; key < T; key++)
            AddWeightedValue(headOffset, query, key, scores[key] / sum, context);
    }

    private float ScoreInFloats(int headOffset, int query, int key)
    {
        float s = 0;
        for (int e = 0; e < Dk; e++)
            s += Term(headOffset + e, query, key);
        return s;
    }

    private void AttendInDoubles(int headOffset, int query, float[] context)
    {
        var scores = new float[T];
        for (int key = 0; key < T; key++)
            scores[key] = (float)ScoreInDoubles(headOffset, query, key) * Scale;
        float max = MaxOf(scores);
        double sum = 0;
        for (int key = 0; key < T; key++) { scores[key] = MathF.Exp(scores[key] - max); sum += scores[key]; }
        for (int key = 0; key < T; key++)
            AddWeightedValue(headOffset, query, key, (float)(scores[key] / sum), context);
    }

    private double ScoreInDoubles(int headOffset, int query, int key)
    {
        double s = 0;
        for (int e = 0; e < Dk; e++)
            s += Term(headOffset + e, query, key);
        return s;
    }

    private float Term(int channel, int query, int key)
    {
        float q = Qkv[query * 3 * D + channel];
        return (q + U[channel]) * Qkv[key * 3 * D + D + channel] + (q + V[channel]) * PosP[(T - 1 - query + key) * D + channel];
    }

    private static float MaxOf(float[] scores)
    {
        float max = float.NegativeInfinity;
        foreach (var score in scores)
            if (score > max) max = score;
        return max;
    }

    private void AddWeightedValue(int headOffset, int query, int key, float weight, float[] context)
    {
        for (int e = 0; e < Dk; e++)
            context[query * D + headOffset + e] += weight * Qkv[key * 3 * D + 2 * D + headOffset + e];
    }
}
