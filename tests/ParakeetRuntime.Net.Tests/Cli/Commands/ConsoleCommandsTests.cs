using System.Globalization;
using ParakeetRuntime.Net.Cli.Commands;
using ParakeetRuntime.Net.Models;
using ParakeetRuntime.Net.Testing;
using ParakeetRuntime.Net.Tests.AudioConversion;
using ParakeetRuntime.Net.Tests.Conditions;
using ParakeetRuntime.Net.Transcription;

namespace ParakeetRuntime.Net.Tests.Cli.Commands;


public sealed class ConsoleCommandsTests : IDisposable
{
    private readonly string folder = Path.Combine(Path.GetTempPath(), $"parakeet-cli-{Guid.NewGuid():N}");
    private readonly StringWriter output = new();
    private readonly StringWriter errors = new();
    private readonly List<string> openedPages = [];
    private readonly FakeMicrophone microphone = new(recorded: new float[16_000]);

    public ConsoleCommandsTests() => Directory.CreateDirectory(folder);

    public void Dispose() => Directory.Delete(folder, recursive: true);

    private SpeechModel MissingModel => new(Path.Combine(folder, "models"), SpeechModel.Parakeet);

    private Task<int> Run(ISpeechModel model, string input, params string[] args) =>
        ConsoleCommands.RunAsync(args, model, microphone, new StringReader(input), output, errors, openedPages.Add, CancellationToken.None);

    [Theory]
    [InlineData("--help")]
    [InlineData("-h")]
    [InlineData("/?")]
    public async Task Help_lists_every_command_on_standard_output(string flag)
    {
        var exit = await Run(MissingModel, "", flag);

        Assert.Equal(0, exit);
        Assert.Contains("transcribe <file.wav>", output.ToString());
        Assert.Contains("record", output.ToString());
        Assert.Contains("download", output.ToString());
        Assert.Contains("--no-browser", output.ToString());
    }

    [Theory]
    [InlineData("translate")]
    [InlineData("transcribe")]
    [InlineData("transcribe", "a.wav", "--device", "tpu")]
    [InlineData("transcribe", "a.wav", "--device", "nvidia")]
    [InlineData("transcribe", "a.wav", "--device", "gpu:")]
    [InlineData("serve", "--port", "0")]
    [InlineData("transcribe", "a.wav", "--colour", "red")]
    [InlineData("download", "--from")]
    [InlineData("transcribe", "")]
    [InlineData("serve", "--port", "http")]
    [InlineData("serve", "--port", "70000")]
    [InlineData("serve", "--port", "80")]
    [InlineData("download", "--from", " ")]
    public async Task A_command_line_that_is_not_understood_shows_the_usage_and_exits_with_2(params string[] args)
    {
        var exit = await Run(MissingModel, "", args);

        Assert.Equal(2, exit);
        Assert.Contains("transcribe <file.wav>", errors.ToString());
        Assert.Empty(output.ToString());
    }

    [Fact]
    public async Task The_highest_port_number_is_accepted()
    {
        var exit = await ConsoleCommands.RunAsync(["serve", "--port", "65535", "--no-browser"], MissingModel, microphone, new StringReader(""), output, errors, openedPages.Add, new CancellationToken(canceled: true));

        Assert.NotEqual(2, exit);
        Assert.DoesNotContain("transcribe <file.wav>", errors.ToString());
    }

    [Theory]
    [InlineData("cpu", false)]
    [InlineData("gpu", true)]
    [InlineData("gpu:rtx", true)]
    [InlineData("gpu:intel", false)]
    public async Task The_device_option_chooses_where_the_model_runs(string device, bool onGpu)
    {
        var model = new FakeSpeechModel { HasGpu = true, GpuName = "NVIDIA GeForce RTX 5070 Ti" };

        var exit = await Run(model, "\n", "record", "--device", device);

        Assert.Equal(0, exit);
        Assert.Equal(onGpu, model.LoadedEngines.Single().IsUsingGpu);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(true, "transcribe", "a.wav")]
    [InlineData(true, "record", "--list-gpus")]
    [InlineData(true, "download")]
    [InlineData(true, "serve")]
    [InlineData(true, "--help")]
    [InlineData(true, "-h")]
    [InlineData(true, "/?")]
    [InlineData(false, "--corpus", "list.txt")]
    [InlineData(false, "--list-gpus")]
    public void Only_the_user_commands_are_run_as_user_commands(bool isUserCommand, params string[] args)
    {
        Assert.Equal(isUserCommand, ConsoleCommands.IsUserCommand(args));
    }

    [Fact]
    public void Version_prints_the_apps_version()
    {
        var (exit, standardOutput) = RunTheExe(["--version"]);

        Assert.Equal(0, exit);
        Assert.Matches(@"^\d+\.\d+\.\d+", standardOutput);
    }

    [Theory]
    [InlineData("transcribe", "speech.wav")]
    [InlineData("record")]
    public async Task Without_the_model_a_command_says_how_to_download_it(params string[] args)
    {
        using var culture = new CommaDecimalCulture();

        var exit = await Run(MissingModel, "\n", args);

        Assert.Equal(1, exit);
        Assert.Contains("parakeet-runtime download", errors.ToString());
        Assert.Contains($"It downloads {SpeechModel.Parakeet.Bytes.ToString("N0", CultureInfo.InvariantCulture)} bytes from {SpeechModel.Parakeet.Source}", errors.ToString());
        Assert.Empty(output.ToString());
    }

    [Fact]
    public async Task Transcribing_a_missing_file_names_it_and_exits_with_1()
    {
        var missing = Path.Combine(folder, "missing.wav");

        var exit = await Run(new FakeSpeechModel(), "", "transcribe", missing, "--device", "cpu");

        Assert.Equal(1, exit);
        Assert.Contains($"There is no file {missing}.", errors.ToString());
        Assert.Empty(output.ToString());
    }

    [Fact]
    public async Task Transcribe_prints_the_text_and_says_which_file_runs_where()
    {
        var wav = Path.Combine(folder, "hello.wav");
        await File.WriteAllBytesAsync(wav, ToneWav(seconds: 1));
        var model = new FakeSpeechModel(new Dictionary<string, string> { ["hello.wav"] = "Hello there." });

        var exit = await Run(model, "", "transcribe", wav, "--device", "cpu");

        Assert.Equal(0, exit);
        Assert.Equal("Hello there." + Environment.NewLine, output.ToString());
        Assert.Contains("hello.wav", errors.ToString());
        Assert.Contains("Fake (CPU)", errors.ToString());
    }

    [Fact]
    public async Task Transcribing_a_file_that_is_not_WAV_says_so_and_exits_with_1()
    {
        var mp3 = Path.Combine(folder, "song.wav");
        await File.WriteAllBytesAsync(mp3, "ID3 an mp3 file"u8.ToArray());

        var exit = await Run(new FakeSpeechModel(), "", "transcribe", mp3, "--device", "cpu");

        Assert.Equal(1, exit);
        Assert.Contains("not a WAV file", errors.ToString());
        Assert.Empty(output.ToString());
    }

    [InstalledModelFact]
    public async Task Transcribe_prints_exactly_what_the_library_returns_for_the_file()
    {
        var wav = Path.Combine(folder, "tone.wav");
        await File.WriteAllBytesAsync(wav, ToneWav(seconds: 2));
        using var engine = await SpeechModel.Default().LoadAsync(new SpeechEngineOptions(UseGpu: false));
        var expected = await engine.TranscribeWavAsync(wav);

        var exit = await Run(SpeechModel.Default(), "", "transcribe", wav, "--device", "cpu");

        Assert.Equal(0, exit);
        Assert.Equal(expected + Environment.NewLine, output.ToString());
    }

    [Fact]
    public async Task Download_with_the_model_installed_says_so_and_downloads_nothing()
    {
        var exit = await Run(new FakeSpeechModel(), "", "download");

        Assert.Equal(0, exit);
        Assert.Contains("already installed", errors.ToString());
    }

    [Fact]
    public async Task Download_shows_its_progress_and_then_on_a_new_line_where_the_model_is()
    {
        var model = new FakeSpeechModel { IsInstalled = false, Folder = folder };

        var exit = await Run(model, "", "download");

        Assert.Equal(0, exit);
        Assert.True(model.IsInstalled);
        Assert.Contains("Downloading the speech model: 50%", errors.ToString());
        Assert.Contains($"Downloading the speech model: 100%{Environment.NewLine}The speech model is installed at {model.Path}.", errors.ToString());
    }

    [Fact]
    public async Task Download_from_a_file_installs_it_even_when_a_model_is_installed()
    {
        var copy = Path.Combine(folder, "copy.gguf");
        await File.WriteAllBytesAsync(copy, [1]);

        var exit = await Run(new FakeSpeechModel(), "", "download", "--from", copy);

        Assert.Equal(0, exit);
        Assert.Contains("Installing the speech model: 100%", errors.ToString());
        Assert.DoesNotContain("already installed", errors.ToString());
    }

    [Fact]
    public async Task Download_from_a_missing_file_names_it_and_exits_with_1()
    {
        var missing = Path.Combine(folder, "missing.gguf");

        var exit = await Run(new FakeSpeechModel { IsInstalled = false }, "", "download", "--from", missing);

        Assert.Equal(1, exit);
        Assert.Contains($"There is no file {missing}.", errors.ToString());
    }

    [Fact]
    public void Progress_shows_each_whole_percent_once()
    {
        var shown = new StringWriter();
        var progress = new PercentProgress(shown, "Downloading");

        foreach (var fraction in new[] { 0.01, 0.019, 0.5, 0.5, 1.0 })
            progress.Report(fraction);

        Assert.Equal("\rDownloading: 1%\rDownloading: 50%\rDownloading: 100%", shown.ToString());
    }

    [Fact]
    public async Task Download_from_a_file_that_is_not_the_model_installs_nothing_and_exits_with_1()
    {
        var notTheModel = Path.Combine(folder, "other.gguf");
        await File.WriteAllBytesAsync(notTheModel, new byte[1024]);
        var model = MissingModel;

        var exit = await Run(model, "", "download", "--from", notTheModel);

        Assert.Equal(1, exit);
        Assert.Contains("does not match", errors.ToString());
        Assert.False(model.IsInstalled);
    }

    [InstalledModelFact]
    public async Task Download_from_a_local_copy_installs_the_model()
    {
        var model = MissingModel;

        var exit = await Run(model, "", "download", "--from", SpeechModel.Default().Path);

        Assert.Equal(0, exit);
        Assert.True(model.IsInstalled);
        Assert.Contains(model.Path, errors.ToString());
    }

    [Fact]
    public async Task Record_records_until_Enter_and_prints_what_it_heard()
    {
        var model = new FakeSpeechModel { Otherwise = "Hello there." };
        using var culture = new CommaDecimalCulture();

        var exit = await Run(model, "\n", "record", "--device", "cpu");

        Assert.Equal(0, exit);
        Assert.Contains("Press Enter", errors.ToString());
        Assert.Contains("1.0 s on Fake (CPU)", errors.ToString());
        Assert.Equal("Hello there." + Environment.NewLine, output.ToString());
        Assert.Equal(16_000, model.LoadedEngines.Single().Requests.Single().Samples16KhzMono.Length);
    }

    [Fact]
    public async Task Cancelling_record_while_it_waits_for_Enter_ends_it_at_once()
    {
        using var cancellation = new CancellationTokenSource(TimeSpan.FromMilliseconds(500));

        var exit = await ConsoleCommands.RunAsync(["record", "--device", "cpu"], new FakeSpeechModel(), microphone, new ReaderThatNeverAnswers(), output, errors, openedPages.Add, cancellation.Token)
            .WaitAsync(TimeSpan.FromSeconds(15));

        Assert.Equal(1, exit);
        Assert.Contains("Cancelled.", errors.ToString());
        Assert.Empty(output.ToString());
    }

    [Fact]
    public async Task Serve_answers_on_its_port_until_cancelled_and_says_how_to_get_the_model()
    {
        var port = FreePort();

        var (health, exit) = await ServeUntilItAnswersAsync(port, ["serve", "--port", port.ToString(), "--device", "cpu", "--no-browser"]);

        Assert.Equal(System.Net.HttpStatusCode.ServiceUnavailable, health);
        Assert.Equal(0, exit);
        Assert.Contains($"http://127.0.0.1:{port}/ until Ctrl+C", errors.ToString());
        Assert.Contains($"http://127.0.0.1:{port}/v1/audio/transcriptions", errors.ToString());
        Assert.Contains("parakeet-runtime download", errors.ToString());
        Assert.EndsWith("Stopped." + Environment.NewLine, errors.ToString());
        Assert.Empty(openedPages);
    }

    [Fact]
    public async Task Serve_opens_its_page_in_the_browser()
    {
        var port = FreePort();

        await ServeUntilItAnswersAsync(port, ["serve", "--device", "cpu", "--port", port.ToString()]);

        Assert.Equal([$"http://127.0.0.1:{port}/"], openedPages);
    }

    [Fact]
    public async Task Serve_with_no_browser_opens_nothing()
    {
        var port = FreePort();

        await ServeUntilItAnswersAsync(port, ["serve", "--no-browser", "--port", port.ToString()]);

        Assert.Empty(openedPages);
    }

    [DefaultPortFreeFact]
    public async Task Without_arguments_it_serves_on_port_5092_and_opens_the_page()
    {
        var (_, exit) = await ServeUntilItAnswersAsync(5092, []);

        Assert.Equal(0, exit);
        Assert.Equal(["http://127.0.0.1:5092/"], openedPages);
        Assert.DoesNotContain("Press Enter", errors.ToString());
    }

    [DefaultPortFreeFact]
    public async Task Without_arguments_an_error_stays_on_screen_until_Enter()
    {
        using var taken = new System.Net.Sockets.TcpListener(System.Net.IPAddress.Loopback, 5092);
        taken.Start();
        var input = new ReaderThatAnswersWhenAsked();

        var running = ConsoleCommands.RunAsync([], MissingModel, microphone, input, output, errors, openedPages.Add, CancellationToken.None);
        await input.Asked.WaitAsync(TimeSpan.FromSeconds(15));
        var stillOpen = !running.IsCompleted;
        input.Answer();
        var exit = await running.WaitAsync(TimeSpan.FromSeconds(15));

        Assert.True(stillOpen);
        Assert.Equal(1, exit);
        Assert.Contains("Port 5092 is already in use", errors.ToString());
        Assert.Contains("Press Enter to close", errors.ToString());
        Assert.Empty(openedPages);
    }

    private sealed class ReaderThatAnswersWhenAsked : TextReader
    {
        private readonly TaskCompletionSource asked = new(TaskCreationOptions.RunContinuationsAsynchronously);
        private readonly TaskCompletionSource<string?> answer = new(TaskCreationOptions.RunContinuationsAsynchronously);

        public Task Asked => asked.Task;

        public void Answer() => answer.TrySetResult("");

        public override ValueTask<string?> ReadLineAsync(CancellationToken cancellationToken)
        {
            asked.TrySetResult();
            return new(answer.Task.WaitAsync(cancellationToken));
        }
    }

    private async Task<(System.Net.HttpStatusCode Health, int Exit)> ServeUntilItAnswersAsync(int port, string[] args)
    {
        using var stop = new CancellationTokenSource();
        var serving = ConsoleCommands.RunAsync(args, MissingModel, microphone, new StringReader(""), output, errors, openedPages.Add, stop.Token);
        using var client = new HttpClient { BaseAddress = new Uri($"http://127.0.0.1:{port}") };
        var health = await HealthWhenUpAsync(client);
        await stop.CancelAsync();
        return (health, await serving.WaitAsync(TimeSpan.FromSeconds(15)));
    }

    [Fact]
    public async Task Serve_on_a_port_in_use_says_so_and_exits_with_1()
    {
        using var taken = new System.Net.Sockets.TcpListener(System.Net.IPAddress.Loopback, 0);
        taken.Start();
        var port = ((System.Net.IPEndPoint)taken.LocalEndpoint).Port;

        var exit = await Run(MissingModel, "", "serve", "--port", port.ToString());

        Assert.Equal(1, exit);
        Assert.Contains($"Port {port} is already in use", errors.ToString());
    }

    private static int FreePort()
    {
        using var listener = new System.Net.Sockets.TcpListener(System.Net.IPAddress.Loopback, 0);
        listener.Start();
        return ((System.Net.IPEndPoint)listener.LocalEndpoint).Port;
    }

    private static async Task<System.Net.HttpStatusCode> HealthWhenUpAsync(HttpClient client)
    {
        var deadline = DateTime.UtcNow.AddSeconds(10);
        while (true)
        {
            try
            {
                using var response = await client.GetAsync("/health");
                return response.StatusCode;
            }
            catch (HttpRequestException) when (DateTime.UtcNow < deadline)
            {
                await Task.Delay(50);
            }
        }
    }

    [Theory]
    [InlineData("transcribe", "--list-gpus")]
    [InlineData("record", "--corpus", "list.txt")]
    public void A_user_command_with_a_benchmark_flag_is_not_run_as_a_benchmark(params string[] args)
    {
        var (exit, standardOutput) = RunTheExe(args);

        Assert.Equal(2, exit);
        Assert.Empty(standardOutput);
    }

    private static (int Exit, string StandardOutput) RunTheExe(string[] args)
    {
        var start = new System.Diagnostics.ProcessStartInfo(Path.Combine(AppContext.BaseDirectory, "parakeet-runtime.exe"))
        {
            RedirectStandardOutput = true,
            RedirectStandardError = true,
        };
        foreach (var arg in args)
            start.ArgumentList.Add(arg);
        using var exe = System.Diagnostics.Process.Start(start)!;
        var standardOutput = exe.StandardOutput.ReadToEndAsync();
        _ = exe.StandardError.ReadToEndAsync();
        if (!exe.WaitForExit(30_000))
        {
            exe.Kill(entireProcessTree: true);
            Assert.Fail("parakeet-runtime.exe did not exit within 30 seconds.");
        }
        return (exe.ExitCode, standardOutput.Result);
    }

    private sealed class ReaderThatNeverAnswers : TextReader
    {
        private readonly TaskCompletionSource<string?> never = new();

        public override Task<string?> ReadLineAsync() => never.Task;

        public override ValueTask<string?> ReadLineAsync(CancellationToken cancellationToken) => new(never.Task);
    }

    private static byte[] ToneWav(int seconds)
    {
        var samples = new short[seconds * 16_000];
        for (var i = 0; i < samples.Length; i++)
            samples[i] = (short)(8000 * Math.Sin(2 * Math.PI * 440 * i / 16_000.0));
        var data = new byte[samples.Length * 2];
        Buffer.BlockCopy(samples, 0, data, 0, data.Length);
        return [.. WavAudioTests.WavHeader(1, 16, 1, 16_000, (uint)data.Length), .. data];
    }
}
