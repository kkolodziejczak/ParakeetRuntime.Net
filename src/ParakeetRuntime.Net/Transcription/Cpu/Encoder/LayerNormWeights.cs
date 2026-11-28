// Part of ParakeetRuntime.Net; a C# port of NeMo-Speech.cpp (Apache-2.0), see THIRD-PARTY-NOTICES.md.
using ParakeetRuntime.Net.Transcription.Cpu.Kernels;
using ParakeetRuntime.Net.Transcription.ModelFile;

namespace ParakeetRuntime.Net.Transcription.Cpu.Encoder;

internal sealed record LayerNormWeights(float[] Gain, float[] Bias)
{
    public static LayerNormWeights Load(Gguf g, string name) => new(g.Floats(name + ".weight"), g.Floats(name + ".bias"));

    public float[] Apply(float[] x, int T) => LayerNorm.Apply(x, T, Gain.Length, Gain, Bias);
}
