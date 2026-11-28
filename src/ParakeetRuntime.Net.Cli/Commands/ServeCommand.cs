using ParakeetRuntime.Net.Cli.Server;
using ParakeetRuntime.Net.Cli.Server.Models;
using ParakeetRuntime.Net.Models;
using ParakeetRuntime.Net.Transcription;

namespace ParakeetRuntime.Net.Cli.Commands;

internal static class ServeCommand
{
    public static async Task<int> RunAsync(int port, SpeechEngineOptions options, Action<string> openPage, SpeechModel model, TextWriter errors, CancellationToken cancellationToken)
    {
        var settings = new ServerSettings(port, model,
            loading => SpeechEngine.LoadAsync(model, options, loading),
            (progress, installing) => model.EnsureInstalledAsync(progress, installing));
        try
        {
            await using var server = await LocalServer.StartAsync(settings, cancellationToken);
            ShowHowToUse(server, model, errors);
            openPage($"{server.Origin}/");
            await Task.Delay(Timeout.Infinite, cancellationToken);
            return ExitCodes.Done;
        }
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
        {
            errors.WriteLine("Stopped.");
            return ExitCodes.Done;
        }
        catch (IOException exception)
        {
            errors.WriteLine(exception.Message);
            return ExitCodes.Failed;
        }
    }

    private static void ShowHowToUse(LocalServer server, SpeechModel model, TextWriter errors)
    {
        errors.WriteLine($"Serving on {server.Origin}/ until Ctrl+C. Transcribe with:");
        errors.WriteLine($"  curl.exe -F file=@speech.wav {server.Origin}/v1/audio/transcriptions");
        if (!model.IsInstalled)
            ModelNotInstalled.Explain(model, errors);
    }
}
