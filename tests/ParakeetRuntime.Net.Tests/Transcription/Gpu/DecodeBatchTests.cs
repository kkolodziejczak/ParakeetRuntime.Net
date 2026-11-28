using ParakeetRuntime.Net.Transcription.Gpu.Decoder;

namespace ParakeetRuntime.Net.Tests.Transcription.Gpu;

public sealed class DecodeBatchTests
{
    private const double Budget = 350;

    [Fact]
    public void Before_the_step_time_is_known_a_batch_stays_at_64_steps()
    {
        Assert.Equal(64, DecodeBatchSize.Steps(remainingFrames: 1500, Budget, msPerStep: 0));
    }

    [Fact]
    public void A_fast_GPU_gets_long_batches_on_long_audio()
    {
        Assert.Equal(512, DecodeBatchSize.Steps(remainingFrames: 1500, Budget, msPerStep: 0.05));
    }

    [Fact]
    public void A_slow_GPU_gets_only_as_many_steps_as_fit_the_budget()
    {
        Assert.Equal(70, DecodeBatchSize.Steps(remainingFrames: 1500, Budget, msPerStep: 5));
    }

    [Fact]
    public void A_very_slow_GPU_still_makes_progress()
    {
        var steps = DecodeBatchSize.Steps(remainingFrames: 1500, Budget, msPerStep: 200);

        Assert.InRange(steps, 1, 8);
    }

    [Fact]
    public void Short_audio_needs_short_batches()
    {
        Assert.True(DecodeBatchSize.Steps(remainingFrames: 40, Budget, msPerStep: 0.05) < 64);
    }

    [Fact]
    public void Without_budget_left_after_the_encoder_a_batch_takes_the_minimum()
    {
        Assert.Equal(DecodeBatchSize.MinSteps, DecodeBatchSize.Steps(remainingFrames: 1500, budgetMs: 0, msPerStep: 0.05));
    }
}
