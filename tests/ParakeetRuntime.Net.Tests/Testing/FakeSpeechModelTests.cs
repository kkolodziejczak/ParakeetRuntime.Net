using ParakeetRuntime.Net.Models;
using ParakeetRuntime.Net.Testing;
using ParakeetRuntime.Net.Transcription;

namespace ParakeetRuntime.Net.Tests.Testing;

public sealed class FakeSpeechModelTests
{
    private sealed class CollectedProgress : IProgress<double>
    {
        public List<double> Values { get; } = [];

        public void Report(double value) => Values.Add(value);
    }

    [Fact]
    public async Task Installing_reports_progress_and_then_the_model_is_installed()
    {
        var model = new FakeSpeechModel { IsInstalled = false };
        var progress = new CollectedProgress();

        await model.EnsureInstalledAsync(progress);

        Assert.Equal([0.5, 1.0], progress.Values);
        Assert.True(model.IsInstalled);
    }

    [Fact]
    public async Task An_installed_model_reports_a_single_1_like_the_real_one()
    {
        var model = new FakeSpeechModel();
        var progress = new CollectedProgress();

        await model.EnsureInstalledAsync(progress);

        Assert.Equal([1.0], progress.Values);
    }

    [Fact]
    public async Task Loading_a_model_that_is_not_installed_fails_with_the_real_models_message()
    {
        var folder = Path.Combine(Path.GetTempPath(), $"parakeet-fake-{Guid.NewGuid():N}");
        var real = new SpeechModel(folder, SpeechModel.Parakeet);
        var fake = new FakeSpeechModel { IsInstalled = false, Folder = folder };

        var realFailure = await Assert.ThrowsAsync<FileNotFoundException>(() => real.LoadAsync());
        var fakeFailure = await Assert.ThrowsAsync<FileNotFoundException>(() => fake.LoadAsync());

        Assert.Equal(realFailure.Message, fakeFailure.Message);
    }

    [Fact]
    public async Task An_installed_model_succeeds_even_with_a_cancelled_token_like_the_real_one()
    {
        var model = new FakeSpeechModel();
        var progress = new CollectedProgress();

        await model.EnsureInstalledAsync(progress, new CancellationToken(canceled: true));

        Assert.Equal([1.0], progress.Values);
    }

    [Fact]
    public async Task Cancelling_during_the_install_keeps_nothing_and_cancels_the_task()
    {
        var model = new FakeSpeechModel { IsInstalled = false };
        using var cancellation = new CancellationTokenSource();
        var progress = new CancelAt(0.5, cancellation);

        var installing = model.EnsureInstalledAsync(progress, cancellation.Token);

        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => installing);
        Assert.True(installing.IsCanceled);
        Assert.False(model.IsInstalled);
        Assert.Equal([0.5], progress.Reported);
    }

    [Fact]
    public async Task A_cancel_that_lands_with_the_last_progress_still_installs_nothing_like_the_real_one()
    {
        var model = new FakeSpeechModel { IsInstalled = false };
        using var cancellation = new CancellationTokenSource();

        var installing = model.EnsureInstalledAsync(new CancelAt(1.0, cancellation), cancellation.Token);

        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => installing);
        Assert.False(model.IsInstalled);
    }

    [Fact]
    public async Task An_install_cancelled_before_it_starts_reports_no_progress()
    {
        var model = new FakeSpeechModel { IsInstalled = false };
        var progress = new CollectedProgress();

        var installing = model.EnsureInstalledAsync(progress, new CancellationToken(canceled: true));

        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => installing);
        Assert.Empty(progress.Values);
    }

    [Fact]
    public async Task Installing_from_a_file_that_exists_installs_the_model()
    {
        var file = Path.GetTempFileName();
        try
        {
            var model = new FakeSpeechModel { IsInstalled = false };

            await model.InstallFromFileAsync(file);

            Assert.True(model.IsInstalled);
        }
        finally
        {
            File.Delete(file);
        }
    }

    [Fact]
    public async Task Installing_from_a_missing_file_fails_with_the_real_models_message()
    {
        var missing = Path.Combine(Path.GetTempPath(), $"{Guid.NewGuid():N}.gguf");
        var real = new SpeechModel(Path.Combine(Path.GetTempPath(), $"parakeet-fake-{Guid.NewGuid():N}"), SpeechModel.Parakeet);

        var realFailure = await Assert.ThrowsAsync<FileNotFoundException>(() => real.InstallFromFileAsync(missing));
        var fakeFailure = await Assert.ThrowsAsync<FileNotFoundException>(() => new FakeSpeechModel { IsInstalled = false }.InstallFromFileAsync(missing));

        Assert.Equal(realFailure.Message, fakeFailure.Message);
    }

    [Fact]
    public async Task A_load_cancelled_before_it_starts_is_cancelled_and_loads_nothing()
    {
        var model = new FakeSpeechModel();

        var loading = model.LoadAsync(cancellationToken: new CancellationToken(canceled: true));

        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => loading);
        Assert.True(loading.IsCanceled);
        Assert.Empty(model.LoadedEngines);
    }

    [Fact]
    public async Task By_default_a_loaded_engine_reads_unknown_audio_as_empty_text_and_the_fake_GPU_is_named_Fake()
    {
        var model = new FakeSpeechModel { HasGpu = true };

        using var engine = await model.LoadAsync(new SpeechEngineOptions(GpuNameContains: "fake"));

        Assert.Equal("", await engine.TranscribeAsync(new float[10]));
        Assert.True(engine.IsUsingGpu);
    }

    private sealed class CancelAt(double fraction, CancellationTokenSource cancellation) : IProgress<double>
    {
        public List<double> Reported { get; } = [];

        public void Report(double value)
        {
            Reported.Add(value);
            if (value >= fraction)
                cancellation.Cancel();
        }
    }

    [Fact]
    public async Task A_failed_install_leaves_the_model_uninstalled()
    {
        var model = new FakeSpeechModel { IsInstalled = false, InstallFailure = new HttpRequestException("No network.") };

        await Assert.ThrowsAsync<HttpRequestException>(() => model.EnsureInstalledAsync());

        Assert.False(model.IsInstalled);
    }

    [Fact]
    public async Task Installing_from_a_missing_file_is_FileNotFoundException()
    {
        var model = new FakeSpeechModel { IsInstalled = false };

        await Assert.ThrowsAsync<FileNotFoundException>(() => model.InstallFromFileAsync(Path.Combine(Path.GetTempPath(), $"{Guid.NewGuid():N}.gguf")));

        Assert.False(model.IsInstalled);
    }

    [Fact]
    public async Task A_loaded_engine_answers_from_the_models_dictionary_and_is_listed()
    {
        var model = new FakeSpeechModel(new Dictionary<string, string> { ["hello.wav"] = "Hello there." }) { Otherwise = "unknown" };

        using var engine = await model.LoadAsync();

        Assert.Equal("unknown", await engine.TranscribeAsync(new float[10]));
        Assert.Same(engine, model.LoadedEngines.Single());
    }

    [Theory]
    [InlineData(true, true, true)]
    [InlineData(true, false, false)]
    [InlineData(false, true, false)]
    public async Task The_engine_runs_on_the_GPU_only_when_there_is_one_and_the_options_allow_it(bool hasGpu, bool useGpu, bool onGpu)
    {
        var model = new FakeSpeechModel { HasGpu = hasGpu };

        using var engine = await model.LoadAsync(new SpeechEngineOptions(UseGpu: useGpu));

        Assert.Equal(onGpu, engine.IsUsingGpu);
        Assert.Equal(onGpu ? "Fake (GPU)" : "Fake (CPU)", engine.Backend);
    }

    [Theory]
    [InlineData("rtx", true)]
    [InlineData("Intel", false)]
    public async Task A_GPU_name_filter_is_matched_against_the_fake_GPUs_name(string nameContains, bool onGpu)
    {
        var model = new FakeSpeechModel { HasGpu = true, GpuName = "NVIDIA GeForce RTX 5070 Ti" };

        using var engine = await model.LoadAsync(new SpeechEngineOptions(GpuNameContains: nameContains));

        Assert.Equal(onGpu, engine.IsUsingGpu);
    }

    [Fact]
    public async Task A_load_failure_is_thrown_and_loads_nothing()
    {
        var model = new FakeSpeechModel { LoadFailure = new InvalidDataException("The model file is damaged.") };

        await Assert.ThrowsAsync<InvalidDataException>(() => model.LoadAsync());

        Assert.Empty(model.LoadedEngines);
    }
}
