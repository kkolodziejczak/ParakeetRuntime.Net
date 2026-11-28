using ParakeetRuntime.Net.Models;
using ParakeetRuntime.Net.Transcription;

namespace ParakeetRuntime.Net.Cli.Commands;

internal static class TranscribeCommand
{
    public static async Task<int> RunAsync(string path, SpeechEngineOptions options, SpeechModel model, TextWriter output, TextWriter errors, CancellationToken cancellationToken)
    {
        if (!model.IsInstalled)
            return ModelNotInstalled.Explain(model, errors);
        try
        {
            using var wav = File.OpenRead(path);
            using var engine = await SpeechEngine.LoadAsync(model, options, cancellationToken);
            errors.WriteLine($"Transcribing {Path.GetFileName(path)} on {engine.Backend}.");
            output.WriteLine(await engine.TranscribeWavAsync(wav, cancellationToken));
            return ExitCodes.Done;
        }
        catch (Exception exception) when (exception is IOException or InvalidDataException or UnauthorizedAccessException or ArgumentException)
        {
            errors.WriteLine(exception is FileNotFoundException or DirectoryNotFoundException ? $"There is no file {Path.GetFullPath(path)}." : exception.Message);
            return ExitCodes.Failed;
        }
    }
}
