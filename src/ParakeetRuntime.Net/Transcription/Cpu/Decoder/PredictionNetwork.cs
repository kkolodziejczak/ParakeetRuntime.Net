// Part of ParakeetRuntime.Net; a C# port of NeMo-Speech.cpp (Apache-2.0), see THIRD-PARTY-NOTICES.md.
using System.Runtime.CompilerServices;
using ParakeetRuntime.Net.Transcription.Cpu.Kernels;
using ParakeetRuntime.Net.Transcription.ModelFile;

namespace ParakeetRuntime.Net.Transcription.Cpu.Decoder;

internal sealed class PredictionNetwork
{
    const int NoTokenYet = -1;
    readonly int hidden;
    readonly float[] embedding;
    readonly Q8Weights[] inputWeights, hiddenWeights;

    public PredictionNetwork(Gguf g, ModelShape shape, Int8Path path)
    {
        hidden = shape.PredictionHidden;
        embedding = g.Floats("decoder.prediction.embed.weight");
        inputWeights = new Q8Weights[shape.PredictionLayers]; hiddenWeights = new Q8Weights[shape.PredictionLayers];
        for (int i = 0; i < shape.PredictionLayers; i++)
        {
            inputWeights[i] = g.PackedQ8WithBias($"decoder.prediction.dec_rnn.lstm.ih_l{i}", path);
            hiddenWeights[i] = g.PackedQ8WithBias($"decoder.prediction.dec_rnn.lstm.hh_l{i}", path);
        }
    }

    public (float[] Output, float[][] H, float[][] C) BeforeTheFirstToken()
    {
        int layers = inputWeights.Length;
        var h = new float[layers][]; var c = new float[layers][];
        for (int i = 0; i < layers; i++) { h[i] = new float[hidden]; c[i] = new float[hidden]; }
        return Feed(NoTokenYet, h, c);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public (float[] Output, float[][] H, float[][] C) Feed(int label, float[][] h, float[][] c)
    {
        var x = new float[hidden];
        if (label >= 0) Array.Copy(embedding, (long)label * hidden, x, 0, hidden);
        var nh = new float[h.Length][]; var nc = new float[h.Length][];
        for (int i = 0; i < h.Length; i++)
        {
            var gi = Q8Linear.Apply(x, 1, inputWeights[i]); var gh = Q8Linear.Apply(h[i], 1, hiddenWeights[i]);
            nh[i] = new float[hidden]; nc[i] = new float[hidden];
            for (int k = 0; k < hidden; k++)
            {
                float ig = ScalarActivation.Sigmoid(gi[k] + gh[k]), fg = ScalarActivation.Sigmoid(gi[hidden + k] + gh[hidden + k]);
                float gg = MathF.Tanh(gi[2 * hidden + k] + gh[2 * hidden + k]), og = ScalarActivation.Sigmoid(gi[3 * hidden + k] + gh[3 * hidden + k]);
                nc[i][k] = fg * c[i][k] + ig * gg; nh[i][k] = og * MathF.Tanh(nc[i][k]);
            }
            x = nh[i];
        }
        return (x, nh, nc);
    }
}
