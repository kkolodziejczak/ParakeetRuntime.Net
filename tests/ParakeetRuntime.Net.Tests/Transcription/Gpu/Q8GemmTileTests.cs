using ParakeetRuntime.Net.Transcription.Gpu;

namespace ParakeetRuntime.Net.Tests.Transcription.Gpu;

public class Q8GemmTileTests
{
    private const long TwoGigabytes = 2L << 30;
    private const long ThreeGigabytes = 3L << 30;
    private const long SixteenGigabytes = 16L << 30;

    [Theory]
    [InlineData(40, GpuQ8Gemm.SmallTile)]
    [InlineData(41, GpuQ8Gemm.LargeTile)]
    [InlineData(96, GpuQ8Gemm.LargeTile)]
    public void A_small_gpu_takes_the_large_tile_above_40_rows(int rows, int tile)
    {
        Assert.Equal(tile, GpuQ8Gemm.TileFor(rows, TwoGigabytes));
        Assert.Equal(tile, GpuQ8Gemm.TileFor(rows, ThreeGigabytes - 1));
    }

    [Fact]
    public void A_gpu_with_3_GiB_counts_as_large()
    {
        Assert.Equal(GpuQ8Gemm.SmallTile, GpuQ8Gemm.TileFor(96, ThreeGigabytes));
    }

    [Theory]
    [InlineData(48, GpuQ8Gemm.SmallTile)]
    [InlineData(96, GpuQ8Gemm.SmallTile)]
    [InlineData(97, GpuQ8Gemm.LargeTile)]
    public void A_large_gpu_takes_the_large_tile_above_96_rows(int rows, int tile)
    {
        Assert.Equal(tile, GpuQ8Gemm.TileFor(rows, SixteenGigabytes));
    }
}
