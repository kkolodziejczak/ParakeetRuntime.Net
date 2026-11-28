using ParakeetRuntime.Net.Transcription.Gpu.Decoder;

namespace ParakeetRuntime.Net.Tests.Transcription.Gpu;

public sealed class DecodeBatchTests
{
    private const double Budget = 350;

    private static readonly int[] RemainingFrames = [1, 10, 40, 100, 500, 1500, 10_000];
    private static readonly double[] MsPerStep = [0, 0.01, 0.05, 0.5, 5, 50, 200, 5_000];

    private static IEnumerable<(int Frames, double MsPerStep, int Steps)> EveryBatch(double budgetMs = Budget) =>
        from frames in RemainingFrames
        from msPerStep in MsPerStep
        select (frames, msPerStep, DecodeBatchSize.Steps(frames, budgetMs, msPerStep));

    [Fact]
    public void Every_batch_makes_progress()
    {
        Assert.All(EveryBatch(), batch => Assert.True(batch.Steps >= DecodeBatchSize.MinSteps, $"{batch}"));
        Assert.All(EveryBatch(budgetMs: 0), batch => Assert.True(batch.Steps >= DecodeBatchSize.MinSteps, $"{batch}"));
    }

    [Fact]
    public void A_batch_above_the_minimum_fits_the_budget_once_the_step_time_is_known()
    {
        var calibrated = EveryBatch().Where(batch => batch.MsPerStep > 0 && batch.Steps > DecodeBatchSize.MinSteps);

        Assert.All(calibrated, batch => Assert.True(batch.Steps * batch.MsPerStep <= Budget, $"{batch}"));
    }

    [Fact]
    public void A_faster_GPU_never_gets_a_shorter_batch()
    {
        foreach (var frames in RemainingFrames)
        {
            var steps = MsPerStep.Where(ms => ms > 0).Reverse().Select(ms => DecodeBatchSize.Steps(frames, Budget, ms)).ToArray();
            Assert.Equal(steps.Order(), steps);
        }
    }

    [Fact]
    public void More_audio_left_never_gets_a_shorter_batch()
    {
        foreach (var msPerStep in MsPerStep)
        {
            var steps = RemainingFrames.Select(frames => DecodeBatchSize.Steps(frames, Budget, msPerStep)).ToArray();
            Assert.Equal(steps.Order(), steps);
        }
    }

    [Fact]
    public void On_a_fast_GPU_short_audio_gets_a_shorter_batch_than_long_audio()
    {
        Assert.True(DecodeBatchSize.Steps(40, Budget, 0.05) < DecodeBatchSize.Steps(1500, Budget, 0.05));
    }

    [Fact]
    public void Before_the_step_time_is_known_a_batch_is_no_longer_than_a_fast_GPUs()
    {
        Assert.All(RemainingFrames, frames =>
            Assert.True(DecodeBatchSize.Steps(frames, Budget, 0) <= DecodeBatchSize.Steps(frames, Budget, 0.01), $"{frames}"));
    }
}
