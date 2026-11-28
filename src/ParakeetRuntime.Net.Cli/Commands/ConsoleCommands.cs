using ParakeetRuntime.Net.Models;
using ParakeetRuntime.Net.Recording;
using ParakeetRuntime.Net.Transcription;

namespace ParakeetRuntime.Net.Cli.Commands;

internal static class ConsoleCommands
{
    private const int DefaultPort = 5092;
    private const string NoBrowser = "--no-browser";
    private const int BrowsersDropThisPortFromTheHostHeader = 80;

    public static bool IsUserCommand(string[] args) => args is [] or ["transcribe" or "record" or "download" or "serve" or "--help" or "-h" or "/?", ..];

    public static async Task<int> RunAsync(string[] args, ISpeechModel model, IMicrophone microphone, TextReader input, TextWriter output, TextWriter errors,
        Action<string> openPage, CancellationToken cancellationToken)
    {
        try
        {
            return args switch
            {
                [] => await KeptOnScreenIfFailedAsync(ServeCommand.RunAsync(DefaultPort, new SpeechEngineOptions(), openPage, model, errors, cancellationToken), input, errors, cancellationToken),
                ["--help" or "-h" or "/?"] => Usage.Show(output, ExitCodes.Done),
                ["transcribe", var path, .. var rest] when IsPath(path) && DeviceOption(rest) is { } options =>
                    await TranscribeCommand.RunAsync(path, options, model, output, errors, cancellationToken),
                ["record", .. var rest] when DeviceOption(rest) is { } options =>
                    await RecordCommand.RunAsync(options, model, microphone, input, output, errors, cancellationToken),
                ["download"] => await DownloadCommand.RunAsync(from: null, model, errors, cancellationToken),
                ["download", "--from", var from] when IsPath(from) => await DownloadCommand.RunAsync(from, model, errors, cancellationToken),
                ["serve", .. var rest] when ServeOptions(rest.Where(arg => arg != NoBrowser).ToArray()) is var (port, options) =>
                    await ServeCommand.RunAsync(port, options, rest.Contains(NoBrowser) ? _ => { } : openPage, model, errors, cancellationToken),
                _ => Usage.Show(errors, ExitCodes.NotUnderstood)
            };
        }
        catch (OperationCanceledException)
        {
            errors.WriteLine("Cancelled.");
            return ExitCodes.Failed;
        }
    }

    private static async Task<int> KeptOnScreenIfFailedAsync(Task<int> doubleClickedRun, TextReader input, TextWriter errors, CancellationToken cancellationToken)
    {
        var exit = await doubleClickedRun;
        if (exit == ExitCodes.Failed)
        {
            errors.WriteLine("Press Enter to close.");
            await input.ReadLineAsync(cancellationToken);
        }
        return exit;
    }

    private static bool IsPath(string arg) => !string.IsNullOrWhiteSpace(arg) && !arg.StartsWith("--", StringComparison.Ordinal);

    private static SpeechEngineOptions? DeviceOption(string[] rest) => rest switch
    {
        [] => new SpeechEngineOptions(),
        ["--device", "cpu"] => new SpeechEngineOptions(UseGpu: false),
        ["--device", "gpu"] => new SpeechEngineOptions(),
        ["--device", var device] when device.StartsWith("gpu:", StringComparison.Ordinal) && device.Length > 4 =>
            new SpeechEngineOptions(GpuNameContains: device[4..]),
        _ => null
    };

    private static (int Port, SpeechEngineOptions Engine)? ServeOptions(string[] rest) => rest switch
    {
        ["--port", var port, .. var more] when IsPort(port, out var number) && DeviceOption(more) is { } engine => (number, engine),
        [.. var device, "--port", var port] when IsPort(port, out var number) && DeviceOption(device) is { } engine => (number, engine),
        _ when DeviceOption(rest) is { } engine => (DefaultPort, engine),
        _ => null
    };

    private static bool IsPort(string text, out int port) =>
        int.TryParse(text, out port) && port is > 0 and <= ushort.MaxValue && port != BrowsersDropThisPortFromTheHostHeader;
}
