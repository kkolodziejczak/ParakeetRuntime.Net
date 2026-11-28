using ParakeetRuntime.Net.Transcription.Gpu.Direct3D;
using ParakeetRuntime.Net.Transcription.Gpu.Weights;

namespace ParakeetRuntime.Net.Transcription.Gpu;

internal sealed class GpuQ8Gemm(D3D12Device gpu, GpuPipelines pipelines, GpuWeights weights)
{
    internal const int LargeTile = 64, SmallTile = 32;
    private const int RowsUpToWhichLargeTileUnderfillsALargeGpu = 96;
    private const int RowsUpToWhichLargeTileUnderfillsASmallGpu = 40;
    private const long DedicatedMemoryBelowWhichAGpuCountsAsSmall = 3L << 30;

    public void Record(GpuBuffer input, GpuBuffer output, int rows, in GpuQ8Weight weight, GpuEpilogue epilogue)
    {
        gpu.ReadyForReading(input);
        gpu.ReadyForWriting(output);
        Dispatch(input, 0, 0, output, rows, weight, epilogue);
    }

    public void RecordFromFloatWeights(ulong inputOffset, uint inputRowByteOffset, GpuBuffer output, int rows, in GpuQ8Weight weight, GpuEpilogue epilogue)
    {
        gpu.ReadyForWriting(output);
        Dispatch(weights.Floats, inputOffset, inputRowByteOffset, output, rows, weight, epilogue);
    }

    public void Dispatch(GpuBuffer input, ulong inputSrvOffset, uint xByteOffset, GpuBuffer output, int rows, in GpuQ8Weight weight, GpuEpilogue epilogue, ulong outputUavOffset = 0)
    {
        int tile = TileFor(rows, gpu.DedicatedVideoMemoryBytes);
        var pipeline = pipelines.Q8GemmSmall;
        if (tile == LargeTile && pipelines.TryGetLargeGemm(out var largeGemm))
            pipeline = largeGemm;
        else
            tile = SmallTile;
        gpu.SetPipeline(pipeline);
        Span<uint> c = [(uint)rows, (uint)weight.Rows, (uint)weight.K, weight.HasBias ? 1u : 0u, (uint)epilogue, xByteOffset, 0u, 0u];
        gpu.SetRootConstants(c);
        gpu.SetSrv(0, input, inputSrvOffset);
        weights.BindQ8(gpu, weight);
        gpu.SetUav(0, output, outputUavOffset);
        gpu.Dispatch((uint)((weight.Rows + tile - 1) / tile), (uint)((rows + tile - 1) / tile));
    }

    internal static int TileFor(int rows, long dedicatedVideoMemoryBytes)
    {
        int rowsUpToWhichLargeTileUnderfills = dedicatedVideoMemoryBytes < DedicatedMemoryBelowWhichAGpuCountsAsSmall
            ? RowsUpToWhichLargeTileUnderfillsASmallGpu
            : RowsUpToWhichLargeTileUnderfillsALargeGpu;
        return rows > rowsUpToWhichLargeTileUnderfills ? LargeTile : SmallTile;
    }
}
