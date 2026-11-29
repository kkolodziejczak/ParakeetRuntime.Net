using ParakeetRuntime.Net.AudioConversion;

namespace ParakeetRuntime.Net.Tests.AudioConversion;

public sealed class ResamplerTo16KhzTests
{
    [Fact]
    public void Audio_pushed_in_one_large_block_comes_out_exactly_as_in_small_blocks()
    {
        var random = new Random(5);
        var input = Enumerable.Range(0, 2 * 48_000).Select(_ => (float)(random.NextDouble() - 0.5)).ToArray();

        var whole = new ResamplerTo16Khz(48_000, expectedInputFrames: null);
        whole.Push(input);
        var inSmallBlocks = new ResamplerTo16Khz(48_000, expectedInputFrames: null);
        foreach (var block in input.Chunk(1_000))
            inSmallBlocks.Push(block);

        Assert.Equal(inSmallBlocks.Finish(), whole.Finish());
    }
}
