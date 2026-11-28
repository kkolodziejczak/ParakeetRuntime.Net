// Part of ParakeetRuntime.Net; a C# port of NeMo-Speech.cpp (Apache-2.0), see THIRD-PARTY-NOTICES.md.
using ParakeetRuntime.Net.Transcription.Cpu.Kernels;
using ParakeetRuntime.Net.Transcription.ModelFile;

namespace ParakeetRuntime.Net.Transcription.Cpu;

internal static class CpuTensors
{
    public static Q8Weights PackedQ8(this Gguf g, string name, Int8Path path) => Q8Weights.Pack(g.Q8(name), null, path);

    public static Q8Weights PackedQ8WithBias(this Gguf g, string name, Int8Path path) =>
        Q8Weights.Pack(g.Q8(name + ".weight"), g.Floats(name + ".bias"), path);

    public static float[] TransposedFloats(this Gguf g, string name, int rows)
    {
        var a = g.Floats(name);
        int columns = a.Length / rows;
        var t = new float[(long)columns * rows];
        for (int r = 0; r < rows; r++) for (int c = 0; c < columns; c++) t[(long)c * rows + r] = a[(long)r * columns + c];
        return t;
    }
}
