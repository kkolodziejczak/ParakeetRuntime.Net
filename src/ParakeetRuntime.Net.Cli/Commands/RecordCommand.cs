using System.Globalization;
using ParakeetRuntime.Net.Models;
using ParakeetRuntime.Net.Recording;
using ParakeetRuntime.Net.Transcription;

namespace ParakeetRuntime.Net.Cli.Commands;

internal static class RecordCommand
{
    public static async Task<int> RunAsync(SpeechEngineOptions options, ISpeechModel model, IMicrophone microphone, TextReader input, TextWriter output, TextWriter errors, CancellationToken cancellationToken)
    {
        if (!model.IsInstalled)
            return ModelNotInstalled.Explain(model, errors);
        try
        {
            using var recording = microphone.StartRecording();
            var loading = model.LoadAsync(options, cancellationToken);
            var samples = await RecordUntilEnterAsync(recording, loading, input, errors, cancellationToken);
            using var engine = await loading;
            errors.WriteLine(string.Create(CultureInfo.InvariantCulture, $"Transcribing {samples.Length / 16_000.0:0.0} s on {engine.Backend}."));
            output.WriteLine(await engine.TranscribeAsync(samples, cancellationToken));
            return ExitCodes.Done;
        }
        catch (Exception exception) when (exception is IOException or InvalidDataException or UnauthorizedAccessException)
        {
            errors.WriteLine(exception.Message);
            return ExitCodes.Failed;
        }
    }

    private static async Task<float[]> RecordUntilEnterAsync(IMicrophoneRecording recording, Task<ISpeechEngine> loading, TextReader input, TextWriter errors, CancellationToken cancellationToken)
    {
        try
        {
            errors.WriteLine("Recording from the default microphone (at most 10 minutes). Press Enter to stop.");
            await input.ReadLineAsync(cancellationToken).AsTask().WaitAsync(cancellationToken);
            return recording.Stop();
        }
        catch
        {
            _ = loading.ContinueWith(loaded => loaded.Result.Dispose(), TaskContinuationOptions.OnlyOnRanToCompletion);
            throw;
        }
    }
}
