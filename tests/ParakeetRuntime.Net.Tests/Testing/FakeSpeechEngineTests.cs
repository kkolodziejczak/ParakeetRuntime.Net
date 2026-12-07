using ParakeetRuntime.Net.Testing;
using ParakeetRuntime.Net.Tests.AudioConversion;

namespace ParakeetRuntime.Net.Tests.Testing;

public sealed class FakeSpeechEngineTests : IDisposable
{
    private readonly string folder = Path.Combine(Path.GetTempPath(), $"parakeet-fake-{Guid.NewGuid():N}");

    public FakeSpeechEngineTests() => Directory.CreateDirectory(folder);

    public void Dispose() => Directory.Delete(folder, recursive: true);

    private string SilentWav(string name, double seconds = 0.5)
    {
        var data = new byte[(int)(seconds * 16_000) * 2];
        var path = Path.Combine(folder, name);
        File.WriteAllBytes(path, [.. WavAudioTests.WavHeader(1, 16, 1, 16_000, (uint)data.Length), .. data]);
        return path;
    }

    [Fact]
    public async Task A_key_that_is_a_file_name_answers_for_that_name_in_any_folder()
    {
        using var engine = new FakeSpeechEngine(new Dictionary<string, string> { ["hello.wav"] = "Hello there." });

        var text = await engine.TranscribeWavAsync(SilentWav("hello.wav"));

        Assert.Equal("Hello there.", text);
    }

    [Fact]
    public async Task A_key_with_a_folder_answers_only_for_that_path()
    {
        var path = SilentWav("hello.wav");
        Directory.CreateDirectory(Path.Combine(folder, "other"));
        var elsewhere = SilentWav(Path.Combine("other", "hello.wav"));
        using var engine = new FakeSpeechEngine(new Dictionary<string, string> { [path] = "Hello there." }) { Otherwise = "unknown" };

        Assert.Equal("Hello there.", await engine.TranscribeWavAsync(path));
        Assert.Equal("unknown", await engine.TranscribeWavAsync(elsewhere));
    }

    [Fact]
    public async Task A_file_stream_is_matched_by_its_name_and_other_audio_gets_Otherwise()
    {
        using var engine = new FakeSpeechEngine(new Dictionary<string, string> { ["hello.wav"] = "Hello there." }) { Otherwise = "unknown" };
        await using var file = File.OpenRead(SilentWav("hello.wav"));

        Assert.Equal("Hello there.", await engine.TranscribeWavAsync(file));
        Assert.Equal("unknown", await engine.TranscribeAsync(new float[1600]));
    }

    [Fact]
    public async Task Every_request_is_recorded_with_its_16_kHz_samples()
    {
        using var engine = new FakeSpeechEngine();
        var path = SilentWav("half-second.wav");

        await engine.TranscribeWavAsync(path);
        await engine.TranscribeAsync(new float[100]);

        Assert.Collection(engine.Requests,
            first => Assert.Equal((path, 8_000), (first.WavPath, first.Samples16KhzMono.Length)),
            second => Assert.Equal((null, 100), (second.WavPath, second.Samples16KhzMono.Length)));
    }

    [Fact]
    public async Task A_WAV_longer_than_ten_minutes_is_accepted_as_the_real_engine_accepts_it()
    {
        using var engine = new FakeSpeechEngine { Otherwise = "Long lecture." };

        Assert.Equal("Long lecture.", await engine.TranscribeWavAsync(SilentWav("lecture.wav", seconds: 11 * 60)));
    }

    [Fact]
    public async Task A_file_that_is_not_WAV_is_refused_as_the_real_engine_refuses_it()
    {
        var mp3 = Path.Combine(folder, "song.wav");
        await File.WriteAllBytesAsync(mp3, "ID3 an mp3 file"u8.ToArray());
        using var engine = new FakeSpeechEngine();

        var refused = await Assert.ThrowsAsync<InvalidDataException>(() => engine.TranscribeWavAsync(mp3));

        Assert.Contains("not a WAV file", refused.Message);
        Assert.Empty(engine.Requests);
    }

    [Fact]
    public async Task A_missing_file_is_FileNotFoundException_even_with_a_cancelled_token_like_the_real_engine()
    {
        using var engine = new FakeSpeechEngine();
        var missing = Path.Combine(folder, "missing.wav");

        await Assert.ThrowsAsync<FileNotFoundException>(() => engine.TranscribeWavAsync(missing));
        await Assert.ThrowsAsync<FileNotFoundException>(() => engine.TranscribeWavAsync(missing, new CancellationToken(canceled: true)));
    }

    [Fact]
    public async Task A_held_file_stays_open_until_its_transcription_finishes_like_the_real_engine()
    {
        using var engine = new FakeSpeechEngine();
        var path = SilentWav("held.wav");
        engine.HoldTranscriptions();

        var transcribing = engine.TranscribeWavAsync(path);
        await engine.WaitForRequestsAsync(1).WaitAsync(TimeSpan.FromSeconds(10));
        var deletingWhileHeld = Record.Exception(() => File.Delete(path));
        engine.ReleaseTranscriptions();
        await transcribing.WaitAsync(TimeSpan.FromSeconds(10));

        Assert.IsType<IOException>(deletingWhileHeld);
    }

    [Fact]
    public async Task A_held_transcription_finishes_only_when_released()
    {
        using var engine = new FakeSpeechEngine { Otherwise = "done" };
        engine.HoldTranscriptions();

        var transcribing = engine.TranscribeAsync(new float[10]);
        await engine.WaitForRequestsAsync(1).WaitAsync(TimeSpan.FromSeconds(10));
        var finishedWhileHeld = transcribing.IsCompleted;
        engine.ReleaseTranscriptions();

        Assert.False(finishedWhileHeld);
        Assert.Equal("done", await transcribing.WaitAsync(TimeSpan.FromSeconds(10)));
    }

    [Fact]
    public async Task Transcriptions_finish_one_at_a_time_in_the_order_they_were_asked_for()
    {
        using var engine = new FakeSpeechEngine();
        engine.HoldTranscriptions();
        var first = engine.TranscribeAsync(new float[10]);
        var second = engine.TranscribeAsync(new float[10]);
        await engine.WaitForRequestsAsync(2).WaitAsync(TimeSpan.FromSeconds(10));

        engine.ReleaseTranscriptions();
        await second.WaitAsync(TimeSpan.FromSeconds(10));

        Assert.True(first.IsCompletedSuccessfully);
    }

    [Fact]
    public async Task Holding_again_while_held_still_lets_everything_finish_on_one_release()
    {
        using var engine = new FakeSpeechEngine { Otherwise = "done" };
        engine.HoldTranscriptions();
        var first = engine.TranscribeAsync(new float[10]);
        await engine.WaitForRequestsAsync(1).WaitAsync(TimeSpan.FromSeconds(10));

        engine.HoldTranscriptions();
        engine.ReleaseTranscriptions();

        Assert.Equal("done", await first.WaitAsync(TimeSpan.FromSeconds(10)));
    }

    [Fact]
    public async Task Waiting_for_several_requests_finishes_only_when_all_have_arrived()
    {
        using var engine = new FakeSpeechEngine();
        var waiting = engine.WaitForRequestsAsync(2);

        await engine.TranscribeAsync(new float[10]);
        var afterOne = waiting.IsCompleted;
        await engine.TranscribeAsync(new float[10]);

        Assert.False(afterOne);
        await waiting.WaitAsync(TimeSpan.FromSeconds(10));
    }

    [Fact]
    public async Task By_default_audio_not_in_the_dictionary_reads_as_empty_text_on_the_CPU()
    {
        using var engine = new FakeSpeechEngine();

        Assert.Equal("", await engine.TranscribeAsync(new float[10]));
        Assert.Equal("Fake (CPU)", engine.Backend);
        Assert.False(engine.IsUsingGpu);
    }

    [Fact]
    public void Disposing_twice_does_nothing_the_second_time()
    {
        var engine = new FakeSpeechEngine();
        engine.Dispose();

        var second = Task.Run(engine.Dispose);

        Assert.True(second.Wait(TimeSpan.FromSeconds(10)));
    }

    [Fact]
    public async Task Disposing_lets_the_running_transcription_finish_and_refuses_the_ones_still_waiting()
    {
        var engine = new FakeSpeechEngine { Otherwise = "done" };
        engine.HoldTranscriptions();
        var running = engine.TranscribeAsync(new float[10]);
        var waiting = engine.TranscribeAsync(new float[10]);
        await engine.WaitForRequestsAsync(2).WaitAsync(TimeSpan.FromSeconds(10));

        await Task.Run(engine.Dispose).WaitAsync(TimeSpan.FromSeconds(10));

        Assert.Equal("done", await running);
        await Assert.ThrowsAsync<ObjectDisposedException>(() => waiting);
    }

    [Fact]
    public async Task Empty_audio_is_empty_text_whatever_the_script_says()
    {
        using var engine = new FakeSpeechEngine { Otherwise = "unknown" };

        Assert.Equal("", await engine.TranscribeAsync([]));
    }

    [Fact]
    public async Task Waiting_for_requests_on_a_disposed_engine_fails_instead_of_hanging()
    {
        var engine = new FakeSpeechEngine();
        var waiting = engine.WaitForRequestsAsync(1);

        engine.Dispose();

        await Assert.ThrowsAsync<ObjectDisposedException>(() => waiting.WaitAsync(TimeSpan.FromSeconds(10)));
        await Assert.ThrowsAsync<ObjectDisposedException>(() => engine.WaitForRequestsAsync(1));
    }

    [Fact]
    public async Task A_failure_is_thrown_after_the_request_is_recorded()
    {
        using var engine = new FakeSpeechEngine { TranscribeFailure = new InvalidOperationException("The GPU was reset.") };

        var failed = await Assert.ThrowsAsync<InvalidOperationException>(() => engine.TranscribeAsync(new float[10]));

        Assert.Equal("The GPU was reset.", failed.Message);
        Assert.Single(engine.Requests);
    }

    [Fact]
    public async Task A_disposed_engine_throws_ObjectDisposedException_and_a_cancelled_call_is_cancelled()
    {
        var engine = new FakeSpeechEngine();
        using var cancelled = new CancellationTokenSource();
        await cancelled.CancelAsync();

        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => engine.TranscribeAsync(new float[10], cancelled.Token));
        engine.Dispose();
        await Assert.ThrowsAsync<ObjectDisposedException>(() => engine.TranscribeAsync(new float[10]));
        Assert.True(engine.IsDisposed);
        Assert.Empty(engine.Requests);
    }
}
