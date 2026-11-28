// Part of ParakeetRuntime.Net; a C# port of NeMo-Speech.cpp (Apache-2.0), see THIRD-PARTY-NOTICES.md.
using ParakeetRuntime.Net.Transcription.Cpu.Kernels;
using ParakeetRuntime.Net.Transcription.ModelFile;

namespace ParakeetRuntime.Net.Transcription.Cpu.Encoder;

internal sealed class ConformerLayer(FeedForward feedForward1, SelfAttention attention, ConvolutionModule convolution, FeedForward feedForward2, LayerNormWeights outputNorm)
{
    public static ConformerLayer Load(Gguf g, int index, ModelShape shape, PositionEncoding positions, Int8Path path)
    {
        string layer = $"encoder.layers.{index}.";
        return new(
            FeedForward.Load(g, layer, 1, path),
            new SelfAttention(g, layer, shape, positions, path),
            new ConvolutionModule(g, layer, shape, path),
            FeedForward.Load(g, layer, 2, path),
            LayerNormWeights.Load(g, layer + "norm_out"));
    }

    public float[] Apply(float[] x, int T, StageClock? clock)
    {
        feedForward1.AddHalfStep(x, T);
        clock?.Lap("feed-forward");
        attention.Add(x, T);
        clock?.Lap("attention");
        convolution.Add(x, T);
        clock?.Lap("convolution");
        feedForward2.AddHalfStep(x, T);
        clock?.Lap("feed-forward");
        var o = outputNorm.Apply(x, T);
        clock?.Lap("output norm");
        return o;
    }
}
