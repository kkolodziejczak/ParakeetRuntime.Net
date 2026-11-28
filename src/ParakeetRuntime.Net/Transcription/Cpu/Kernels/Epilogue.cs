// Part of ParakeetRuntime.Net; a C# port of NeMo-Speech.cpp (Apache-2.0), see THIRD-PARTY-NOTICES.md.
namespace ParakeetRuntime.Net.Transcription.Cpu.Kernels;

internal readonly record struct Epilogue(Activation Activation, bool Add, float Scale)
{
    public float Apply(float v, float previous)
    {
        if (Activation == Activation.Silu) v = ScalarActivation.Silu(v);
        return Add ? previous + Scale * v : v;
    }
}
