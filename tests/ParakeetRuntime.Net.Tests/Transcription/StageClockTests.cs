using ParakeetRuntime.Net.Transcription;

namespace ParakeetRuntime.Net.Tests.Transcription;

public sealed class StageClockTests
{
    [Fact]
    public void Each_stage_adds_up_the_time_of_all_its_laps()
    {
        var clock = new StageClock();
        clock.Start();

        Thread.Sleep(30);
        clock.Lap("encoder");
        clock.Lap("decoder");
        Thread.Sleep(30);
        clock.Lap("encoder");

        var totals = clock.Totals.ToDictionary(total => total.Stage, total => total.Time);
        Assert.InRange(totals["encoder"], TimeSpan.FromMilliseconds(55), TimeSpan.FromSeconds(5));
        Assert.InRange(totals["decoder"], TimeSpan.Zero, TimeSpan.FromMilliseconds(25));
    }

    [Fact]
    public void A_profile_totals_its_four_stages()
    {
        Assert.Equal(15, new TranscribeProfile(1, 2, 4, 8).TotalMs);
    }
}
