using ParakeetRuntime.Net.Transcription.Cpu.Kernels;

namespace ParakeetRuntime.Net.Cli.Benchmarks.CpuKernels;

internal sealed record LayerShape(string Name, int N, int K, int RowsPerFrame, int TimesPerLayer, LayerOutput Output)
{
    private const int MostFramesUsingTheLoadTimePositionTable = 251;

    public static readonly LayerShape[] All =
    [
        new("ff in", 4096, 1024, 1, 2, LayerOutput.Silu),
        new("ff out", 1024, 4096, 1, 2, LayerOutput.AddHalfToResidual),
        new("qkv", 3072, 1024, 1, 1, LayerOutput.Plain),
        new("positions", 1024, 1024, 2, 1, LayerOutput.Plain),
        new("out, pw2", 1024, 1024, 1, 2, LayerOutput.AddToResidual),
        new("pw1", 2048, 1024, 1, 1, LayerOutput.Plain),
    ];

    public bool AddsToResidual => Output is LayerOutput.AddHalfToResidual or LayerOutput.AddToResidual;

    public float ResidualScale => Output == LayerOutput.AddHalfToResidual ? 0.5f : 1f;

    public Activation Activation => Output == LayerOutput.Silu ? Activation.Silu : Activation.None;

    public bool SkippedAt(int frames) => Name == "positions" && frames <= MostFramesUsingTheLoadTimePositionTable;
}
