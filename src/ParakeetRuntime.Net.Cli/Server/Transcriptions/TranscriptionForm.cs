namespace ParakeetRuntime.Net.Cli.Server.Transcriptions;

internal sealed class TranscriptionForm(MemoryStream wav, ReplyFormat format) : IDisposable
{
    public MemoryStream Wav { get; } = wav;

    public ReplyFormat Format { get; } = format;

    public void Dispose() => Wav.Dispose();
}
