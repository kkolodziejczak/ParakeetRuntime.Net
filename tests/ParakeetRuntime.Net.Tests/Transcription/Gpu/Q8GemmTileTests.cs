using ParakeetRuntime.Net.Transcription.Gpu;

namespace ParakeetRuntime.Net.Tests.Transcription.Gpu;

public sealed class Q8GemmTileTests
{
    private static readonly long[] DedicatedMemory = [0, 512L << 20, 2L << 30, 4L << 30, 16L << 30, 32L << 30];
    private static readonly int[] Rows = [.. Enumerable.Range(1, 2_048)];

    private static int[] TilesFor(long memory) => [.. Rows.Select(rows => GpuQ8Gemm.TileFor(rows, memory))];

    private static int FirstLargeTileRows(long memory) => Rows.First(rows => GpuQ8Gemm.TileFor(rows, memory) == GpuQ8Gemm.LargeTile);

    [Fact]
    public void Every_choice_is_a_tile_the_shaders_have()
    {
        Assert.All(DedicatedMemory.SelectMany(TilesFor), tile => Assert.Contains(tile, new[] { GpuQ8Gemm.SmallTile, GpuQ8Gemm.LargeTile }));
    }

    [Fact]
    public void Rows_that_fit_one_small_tile_take_the_small_tile_and_many_rows_take_the_large_one()
    {
        Assert.All(DedicatedMemory, memory =>
        {
            Assert.Equal(GpuQ8Gemm.SmallTile, GpuQ8Gemm.TileFor(GpuQ8Gemm.SmallTile, memory));
            Assert.Equal(GpuQ8Gemm.LargeTile, GpuQ8Gemm.TileFor(Rows[^1], memory));
        });
    }

    [Fact]
    public void Once_the_large_tile_is_chosen_more_rows_keep_it()
    {
        Assert.All(DedicatedMemory, memory => Assert.All(TilesFor(memory).Skip(FirstLargeTileRows(memory) - 1), tile => Assert.Equal(GpuQ8Gemm.LargeTile, tile)));
    }

    [Fact]
    public void A_GPU_with_less_memory_switches_to_the_large_tile_no_later()
    {
        var switchRows = DedicatedMemory.Select(FirstLargeTileRows).ToArray();

        Assert.Equal(switchRows.Order(), switchRows);
        Assert.True(switchRows[0] < switchRows[^1]);
    }
}
