// Part of ParakeetRuntime.Net; a C# port of NeMo-Speech.cpp (Apache-2.0), see THIRD-PARTY-NOTICES.md.
namespace ParakeetRuntime.Net.Transcription.Cpu.Kernels;

internal sealed class Q8Activations(int rows, int k)
{
    public int CapacityRows { get; } = rows;
    public int Rows { get; private set; } = rows;
    public int K { get; } = k;
    public int Blocks { get; } = k / 32;
    public sbyte[] Q { get; } = new sbyte[checked(rows * k)];
    public float[] D { get; } = new float[checked(rows * (k / 32))];
    public int[] Sums { get; } = new int[checked(rows * (k / 32))];

    public void UseRows(int rows) => Rows = rows <= CapacityRows ? rows : throw new ArgumentOutOfRangeException(nameof(rows));
}
