using ParakeetRuntime.Net.Recording;
using ParakeetRuntime.Net.Testing;

namespace ParakeetRuntime.Net.Tests.Testing;

public sealed class FakeMicrophoneTests
{
    [Fact]
    public void A_recording_returns_the_given_audio_and_stops()
    {
        float[] audio = [0.5f, -0.5f, 0.25f];
        var microphone = new FakeMicrophone(audio);

        using var recording = microphone.StartRecording(FakeMicrophone.Device);
        var wasRecording = recording.IsRecording;
        var samples = recording.Stop();

        Assert.True(wasRecording);
        Assert.Equal(audio, samples);
        Assert.False(recording.IsRecording);
        Assert.Same(recording, microphone.Recordings.Single());
    }

    [Fact]
    public void A_microphone_given_no_audio_records_silence_of_no_length_from_a_named_device()
    {
        var microphone = new FakeMicrophone();

        var device = Assert.Single(microphone.Devices());
        using var recording = microphone.StartRecording(device);

        Assert.False(string.IsNullOrWhiteSpace(device.Id));
        Assert.False(string.IsNullOrWhiteSpace(device.Name));
        Assert.Empty(recording.Stop());
    }

    [Fact]
    public void A_disposed_recording_says_so()
    {
        var recording = new FakeMicrophone().StartRecording();
        var before = ((FakeMicrophoneRecording)recording).IsDisposed;

        recording.Dispose();

        Assert.False(before);
        Assert.True(((FakeMicrophoneRecording)recording).IsDisposed);
    }

    [Fact]
    public void A_recording_keeps_at_most_the_longest_duration()
    {
        var microphone = new FakeMicrophone(new float[32_000]);

        using var recording = microphone.StartRecording(longest: TimeSpan.FromSeconds(1));

        Assert.Equal(TimeSpan.FromSeconds(1), recording.Duration);
        Assert.False(recording.IsRecording);
        Assert.Equal(16_000, recording.Stop().Length);
    }

    [Fact]
    public void A_recording_keeps_its_duration_after_it_is_disposed_like_the_real_one()
    {
        var recording = new FakeMicrophone(new float[8_000]).StartRecording();

        recording.Dispose();

        Assert.Equal(TimeSpan.FromSeconds(0.5), recording.Duration);
        Assert.False(recording.IsRecording);
    }

    [Fact]
    public void The_level_is_the_loudness_of_the_last_20_ms()
    {
        var audio = new float[16_000];
        Array.Fill(audio, 0.5f, 16_000 - 320, 320);

        using var recording = new FakeMicrophone(audio).StartRecording();

        Assert.Equal(0.5f, recording.Level, 1e-6);
    }

    [Fact]
    public void A_disposed_recording_drops_its_audio()
    {
        var recording = new FakeMicrophone(new float[10]).StartRecording();

        recording.Dispose();

        Assert.Throws<ObjectDisposedException>(() => recording.Stop());
    }

    [Fact]
    public void Without_a_device_there_is_nothing_to_list_or_record()
    {
        var microphone = FakeMicrophone.NoDevice();

        Assert.Empty(microphone.Devices());
        Assert.Equal("Windows has no microphone to record from.", Assert.Throws<IOException>(() => microphone.StartRecording()).Message);
        Assert.Equal("That microphone is no longer connected.", Assert.Throws<IOException>(() => microphone.StartRecording(FakeMicrophone.Device)).Message);
    }

    [Fact]
    public void A_device_is_found_by_its_id_even_when_its_name_changed()
    {
        var renamed = FakeMicrophone.Device with { Name = "Headset (renamed)" };

        using var recording = new FakeMicrophone(new float[10]).StartRecording(renamed);

        Assert.Equal(10, recording.Stop().Length);
    }

    [Fact]
    public void A_device_that_is_not_listed_is_no_longer_connected()
    {
        var microphone = new FakeMicrophone();

        var failure = Assert.Throws<IOException>(() => microphone.StartRecording(new MicrophoneDevice("gone", "Gone")));

        Assert.Equal("That microphone is no longer connected.", failure.Message);
    }

    [Fact]
    public void A_failing_microphone_throws_its_failure_when_recording_starts()
    {
        var microphone = FakeMicrophone.Failing(new UnauthorizedAccessException("Blocked by privacy settings."));

        Assert.Throws<UnauthorizedAccessException>(() => microphone.StartRecording());
    }

    [Fact]
    public void A_microphone_unplugged_while_recording_fails_on_stop_as_on_Windows()
    {
        using var recording = FakeMicrophone.UnpluggedWhileRecording().StartRecording();
        var stillRecording = recording.IsRecording;

        var failure = Assert.Throws<IOException>(() => recording.Stop());

        Assert.False(stillRecording);

        Assert.Equal("The microphone stopped working: The microphone was unplugged or turned off.", failure.Message);
    }

    [Fact]
    public void A_longest_duration_of_zero_is_refused()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => new FakeMicrophone().StartRecording(longest: TimeSpan.Zero));
    }
}
