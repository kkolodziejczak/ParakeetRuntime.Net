// Part of ParakeetRuntime.Net; a C# port of NeMo-Speech.cpp (Apache-2.0), see THIRD-PARTY-NOTICES.md.
namespace ParakeetRuntime.Net.Transcription.ModelFile;

internal sealed class Q8Matrix(int rows, int k)
{
    public int Rows { get; } = rows;
    public int K { get; } = k;
    public int Blocks { get; } = k / Gguf.Q8BlockValues;
    public sbyte[] Q { get; } = new sbyte[checked(rows * k)];
    public float[] D { get; } = new float[checked(rows * (k / Gguf.Q8BlockValues))];
}
