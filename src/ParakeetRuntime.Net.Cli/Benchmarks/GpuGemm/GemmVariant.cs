using ParakeetRuntime.Net.Transcription.Gpu;

namespace ParakeetRuntime.Net.Cli.Benchmarks.GpuGemm;

internal sealed record GemmVariant(string Entry, int Tile, string? File)
{
    private static readonly GemmVariant[] Shipped =
    [
        new("Q8GemmSmallMain", GpuQ8Gemm.SmallTile, null),
        new("Q8GemmMain", GpuQ8Gemm.LargeTile, null),
    ];

    public static IReadOnlyList<GemmVariant>? ReadAll(BenchmarkArguments arguments)
    {
        var variants = new List<GemmVariant>();
        foreach (var value in arguments.EveryValueAfter("--variant"))
        {
            if (Parse(value) is not { } variant)
            {
                Console.Error.WriteLine("--variant is Entry:tile[:file.hlsl], for example Q8GemmMain:64.");
                return null;
            }
            variants.Add(variant);
        }
        return variants.Count > 0 ? variants : Shipped;
    }

    private static GemmVariant? Parse(string? value)
    {
        var parts = PartsOf(value);
        return parts.Length < 2 || !int.TryParse(parts[1], out var tile) || tile <= 0
            ? null
            : new GemmVariant(parts[0], tile, parts.Length > 2 ? parts[2] : null);
    }

    private static string[] PartsOf(string? value) => value is null ? [] : value.Split(':', 3);
}
