using ParakeetRuntime.Net.Transcription;

namespace ParakeetRuntime.Net.Cli.Server.Transcriptions;

internal sealed record TranscriptionForm(UploadedWav Wav, ReplyFormat Format, TranscriptionOptions Options, bool Timestamps) : IDisposable
{
    public void Dispose() => Wav.Dispose();
}
