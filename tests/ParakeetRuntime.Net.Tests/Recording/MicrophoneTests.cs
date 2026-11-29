using ParakeetRuntime.Net.Recording;
using ParakeetRuntime.Net.Tests.Conditions;

namespace ParakeetRuntime.Net.Tests.Recording;

public sealed class MicrophoneTests
{
    [MicrophoneFact]
    public void Every_microphone_has_an_id_and_a_name()
    {
        var devices = new Microphone().Devices();

        Assert.All(devices, device =>
        {
            Assert.False(string.IsNullOrWhiteSpace(device.Id));
            Assert.False(string.IsNullOrWhiteSpace(device.Name));
        });
        Assert.Equal(devices.Count, devices.Select(device => device.Id).Distinct().Count());
    }

    [MicrophoneFact]
    public void One_second_from_the_default_microphone_is_about_16000_samples_of_finite_audio()
    {
        using var recording = new Microphone().StartRecording();
        Thread.Sleep(1000);

        var samples = recording.Stop();

        Assert.InRange(samples.Length, 12_000, 20_000);
        Assert.All(samples, sample => Assert.True(float.IsFinite(sample)));
    }

    [MicrophoneFact]
    public void A_recording_from_a_named_microphone_stops_at_exactly_its_longest_duration()
    {
        using var recording = new Microphone().StartRecording(new Microphone().Devices()[0], TimeSpan.FromMilliseconds(500));
        var deadline = DateTime.UtcNow.AddSeconds(5);
        while (recording.IsRecording && DateTime.UtcNow < deadline)
            Thread.Sleep(20);

        Assert.False(recording.IsRecording);
        Assert.Equal(8_000, recording.Stop().Length);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(-1)]
    public void A_longest_duration_of_zero_or_less_is_refused_before_any_microphone_opens(int seconds)
    {
        var thrown = Assert.Throws<ArgumentOutOfRangeException>(() => new Microphone().StartRecording(longest: TimeSpan.FromSeconds(seconds)));

        Assert.Equal("longest", thrown.ParamName);
    }

    [MicrophoneFact]
    public void A_microphone_that_is_no_longer_connected_is_named_as_such()
    {
        var gone = new MicrophoneDevice(@"{0.0.1.00000000}.{00000000-0000-0000-0000-000000000000}", "Unplugged");

        var thrown = Assert.Throws<IOException>(() => new Microphone().StartRecording(gone));

        Assert.Contains("no longer connected", thrown.Message);
    }
}
