// Part of ParakeetRuntime.Net; a C# port of NeMo-Speech.cpp (Apache-2.0), see THIRD-PARTY-NOTICES.md.
namespace ParakeetRuntime.Net.Transcription.Cpu.Kernels;

internal static class ScalarActivation
{
    public static float Silu(float v) => v / (1f + MathF.Exp(-v));

    public static float Sigmoid(float v) => 1f / (1f + MathF.Exp(-v));
}
