// Part of ParakeetRuntime.Net; a C# port of NeMo-Speech.cpp (Apache-2.0), see THIRD-PARTY-NOTICES.md.
using ParakeetRuntime.Net.Transcription.Cpu.Kernels;
using ParakeetRuntime.Net.Transcription.ModelFile;

namespace ParakeetRuntime.Net.Transcription.Cpu.Encoder;

internal sealed class FeedForward(LayerNormWeights norm, Q8Weights expand, Q8Weights contract)
{
    const float HalfStep = 0.5f;

    public static FeedForward Load(Gguf g, string layer, int number, Int8Path path) => new(
        LayerNormWeights.Load(g, $"{layer}norm_feed_forward{number}"),
        g.PackedQ8($"{layer}feed_forward{number}.linear1.weight", path),
        g.PackedQ8($"{layer}feed_forward{number}.linear2.weight", path));

    public void AddHalfStep(float[] x, int T)
    {
        var h = Q8Linear.Apply(norm.Apply(x, T), T, expand, Activation.Silu);
        Q8Linear.AddScaled(h, T, contract, HalfStep, x);
    }
}
