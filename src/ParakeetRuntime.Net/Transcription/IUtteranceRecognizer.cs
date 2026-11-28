namespace ParakeetRuntime.Net.Transcription;

internal interface IUtteranceRecognizer : IDisposable
{
    string BackendName { get; }
    bool IsUsingGpu { get; }
    string Transcribe(float[] samples16KhzMono);
}
