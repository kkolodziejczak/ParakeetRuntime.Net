// Part of ParakeetRuntime.Net; a C# port of NeMo-Speech.cpp (Apache-2.0), see THIRD-PARTY-NOTICES.md.
using System.Runtime.CompilerServices;
using ParakeetRuntime.Net.Transcription.ModelFile;

namespace ParakeetRuntime.Net.Transcription.Cpu.Decoder;

internal sealed class TdtGreedyDecoder
{
    const int BlankWithoutDurationMovesOneFrame = 1;
    readonly PredictionNetwork prediction;
    readonly JointNetwork joint;
    readonly int vocabulary, blank, maxSymbolsPerStep;
    readonly int[] durations;

    public TdtGreedyDecoder(PredictionNetwork prediction, JointNetwork joint, ModelShape shape)
    {
        (this.prediction, this.joint) = (prediction, joint);
        (vocabulary, blank, maxSymbolsPerStep, durations) = (shape.Vocabulary, shape.Blank, shape.MaxSymbolsPerStep, shape.Durations);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public List<int> Decode(float[] encoded, int T) =>
        [.. DecodeWithTimings(encoded, T).Select(token => token.Id)];

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public List<DecodedToken> DecodeWithTimings(float[] encoded, int T)
    {
        var utterance = new Utterance(this, joint.ProjectEncoder(encoded, T));
        for (int t = 0; t < T;)
            t = utterance.FrameAfter(t);
        return utterance.Tokens;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    static int ArgMax(float[] a, int from, int n) { int best = from; for (int i = from + 1; i < from + n; i++) if (a[i] > a[best]) best = i; return best - from; }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    static float SoftmaxProbability(float[] logits, int n, int chosen)
    {
        float max = logits[chosen];
        if (!float.IsFinite(max))
            return 0f;
        double sum = 0.0;
        for (int i = 0; i < n; i++)
            sum += Math.Exp(logits[i] - max);
        return double.IsFinite(sum) ? (float)(1.0 / Math.Max(sum, 1.0)) : 0f;
    }

    sealed class Utterance
    {
        readonly TdtGreedyDecoder decoder;
        readonly float[] encoderProjection, hidden, logits;
        float[][] h, c;
        float[] predictionProjection;

        public Utterance(TdtGreedyDecoder decoder, float[] encoderProjection)
        {
            (this.decoder, this.encoderProjection) = (decoder, encoderProjection);
            (var output, h, c) = decoder.prediction.BeforeTheFirstToken();
            predictionProjection = decoder.joint.ProjectPrediction(output);
            hidden = new float[decoder.joint.Width];
            logits = new float[decoder.joint.Outputs];
        }

        public List<DecodedToken> Tokens { get; } = [];

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public int FrameAfter(int t)
        {
            for (int symbols = 0; symbols < decoder.maxSymbolsPerStep; symbols++)
            {
                int skip = SymbolAt(t);
                if (skip != 0)
                    return t + skip;
            }
            return t + 1;
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        int SymbolAt(int t)
        {
            decoder.joint.Logits(encoderProjection, t, predictionProjection, hidden, logits);
            int token = ArgMax(logits, 0, decoder.vocabulary), skip = decoder.durations[ArgMax(logits, decoder.vocabulary, decoder.durations.Length)];
            if (token == decoder.blank)
                return skip == 0 ? BlankWithoutDurationMovesOneFrame : skip;
            Emit(token, t, SoftmaxProbability(logits, decoder.vocabulary, token));
            return skip;
        }

        void Emit(int token, int frame, float confidence)
        {
            Tokens.Add(new DecodedToken(token, frame, confidence));
            (var output, h, c) = decoder.prediction.Feed(token, h, c);
            predictionProjection = decoder.joint.ProjectPrediction(output);
        }
    }
}
