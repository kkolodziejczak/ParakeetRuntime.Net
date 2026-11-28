namespace ParakeetRuntime.Net.Transcription;

/// <summary>
/// A loaded speech model that turns audio into text, from <see cref="Models.ISpeechModel.LoadAsync"/>. Depend on
/// this interface rather than on <see cref="SpeechEngine"/> to replace the model in tests, for example with
/// <c>FakeSpeechEngine</c> from the ParakeetRuntime.Net.Testing package.
/// </summary>
public interface ISpeechEngine : IDisposable
{
    /// <summary>
    /// Where the model runs, for example "GPU: NVIDIA GeForce RTX 5070 Ti (D3D12)" or "CPU (AvxVnniInt8)".
    /// </summary>
    string Backend { get; }

    /// <summary>
    /// Whether the model runs on a GPU.
    /// </summary>
    bool IsUsingGpu { get; }

    /// <summary>
    /// Transcribes audio of any length; see <see cref="SpeechEngine.TranscribeAsync"/>.
    /// </summary>
    /// <param name="samples16KhzMono">The audio: 16 kHz mono samples in the range -1 to 1.</param>
    /// <param name="cancellationToken">Cancels the wait for an earlier transcription, and stops between pieces of long audio.</param>
    /// <returns>The text; empty for empty audio.</returns>
    Task<string> TranscribeAsync(float[] samples16KhzMono, CancellationToken cancellationToken = default);

    /// <summary>
    /// Transcribes a WAV file of up to 10 minutes; see <see cref="SpeechEngine.TranscribeWavAsync(string, CancellationToken)"/>.
    /// </summary>
    /// <param name="path">The WAV file.</param>
    /// <param name="cancellationToken">Cancels the wait for an earlier transcription, and stops between pieces of long audio.</param>
    /// <returns>The text.</returns>
    Task<string> TranscribeWavAsync(string path, CancellationToken cancellationToken = default);

    /// <summary>
    /// Transcribes a WAV stream of up to 10 minutes; see <see cref="SpeechEngine.TranscribeWavAsync(Stream, CancellationToken)"/>.
    /// </summary>
    /// <param name="wav">The WAV audio, read from its current position; left open.</param>
    /// <param name="cancellationToken">Cancels the wait for an earlier transcription, and stops between pieces of long audio.</param>
    /// <returns>The text.</returns>
    Task<string> TranscribeWavAsync(Stream wav, CancellationToken cancellationToken = default);
}
