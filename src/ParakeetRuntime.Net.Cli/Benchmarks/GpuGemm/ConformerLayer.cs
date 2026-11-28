using ParakeetRuntime.Net.Transcription.Gpu.Direct3D;

namespace ParakeetRuntime.Net.Cli.Benchmarks.GpuGemm;

internal static class ConformerLayer
{
    private static readonly (int N, int K, int RowsPerFrame, int Count)
        FeedForwardInTwice = (4096, 1024, 1, 2),
        FeedForwardOutTwice = (1024, 4096, 1, 2),
        QueryKeyValue = (3072, 1024, 1, 1),
        PositionalProjectionOf2TMinus1Rows = (1024, 1024, 2, 1),
        AttentionOutAndPointwiseConv2 = (1024, 1024, 1, 2),
        PointwiseConv1 = (2048, 1024, 1, 1);

    private static readonly (int N, int K, int RowsPerFrame, int Count)[] Q8Products =
    [
        FeedForwardInTwice,
        FeedForwardOutTwice,
        QueryKeyValue,
        PositionalProjectionOf2TMinus1Rows,
        AttentionOutAndPointwiseConv2,
        PointwiseConv1,
    ];

    public static IReadOnlyList<VariantMeasurement> Measure(D3D12Device gpu, CompiledPipelines pipelines, IReadOnlyList<GemmVariant> variants, int frames)
    {
        var measurements = variants.Select(variant => new VariantMeasurement(variant)).ToArray();
        foreach (var shape in Q8Products)
        {
            using var problem = new RandomGemmResidentOnGpu(gpu, frames * shape.RowsPerFrame - (shape.RowsPerFrame - 1), shape.N, shape.K);
            float[]? reference = null;
            for (var v = 0; v < measurements.Length; v++)
            {
                measurements[v].AddDispatches(problem.BestMsPerDispatch(pipelines[v], variants[v]), shape.Count);
                var output = problem.Read();
                reference ??= output;
                measurements[v].CompareWith(output, reference);
            }
        }
        return measurements;
    }
}
