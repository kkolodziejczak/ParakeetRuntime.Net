using ParakeetRuntime.Net.AudioConversion;
using ParakeetRuntime.Net.Models;

namespace ParakeetRuntime.Net.Transcription;

/// <summary>
/// Runs NVIDIA Parakeet TDT 0.6B v3 inside the calling process, loaded by <see cref="SpeechModel.LoadAsync"/>.
/// It transcribes one utterance at a time, and each transcription runs on the thread pool, so callers never block.
/// </summary>
public sealed class SpeechEngine : ISpeechEngine
{
    private IUtteranceRecognizer? modelUntilDisposed;
    private readonly SemaphoreSlim oneAtATime = new(1, 1);

    internal SpeechEngine(IUtteranceRecognizer model)
    {
        modelUntilDisposed = model;
        Backend = model.BackendName;
        IsUsingGpu = model.IsUsingGpu;
    }

    internal static async Task<SpeechEngine> LoadAsync(string modelPath, SpeechEngineOptions options, CancellationToken cancellationToken)
    {
        var model = await Task.Run(() => new ParakeetModel(modelPath, options.UseGpu, options.GpuNameContains), cancellationToken).ConfigureAwait(false);
        ReturnTheLoadsTemporaryArrays(model);
        return new SpeechEngine(model);
    }

    private static void ReturnTheLoadsTemporaryArrays(IUtteranceRecognizer model)
    {
        if (model.IsUsingGpu)
            ReturnTheModelsManagedMemoryNow();
        else
            FreeTheCpuPathsBuffersInTheBackground();
    }

    /// <summary>
    /// Where the model runs, for example "GPU: NVIDIA GeForce RTX 5070 Ti (D3D12)" or "CPU (AvxVnniInt8)".
    /// It changes to the CPU after a transcription in which the GPU was lost, for example to a driver reset.
    /// </summary>
    public string Backend { get; private set; }

    /// <summary>
    /// Whether the model runs on a GPU. False when the options turned the GPU off, and also when no
    /// usable GPU, or none whose name matched, was found.
    /// </summary>
    public bool IsUsingGpu { get; private set; }

    /// <summary>
    /// Transcribes audio of any length. Audio of 20 seconds or less is transcribed in one piece. Longer audio
    /// is cut at its quietest points into pieces of 20 seconds or less, because the model drops whole sentences
    /// from long audio, and the texts of the pieces are joined with a space. Calls made while another
    /// transcription runs wait for all of its pieces to finish.
    /// </summary>
    /// <param name="samples16KhzMono">The audio: 16 kHz mono samples in the range -1 to 1.</param>
    /// <param name="cancellationToken">Cancels the wait for an earlier transcription, and stops between pieces. A piece that has started always finishes.</param>
    /// <returns>The text, with punctuation and capitals as the model writes them; empty for empty audio.</returns>
    /// <exception cref="ObjectDisposedException">The engine has been disposed.</exception>
    /// <exception cref="OperationCanceledException">The token was cancelled.</exception>
    public async Task<string> TranscribeAsync(float[] samples16KhzMono, CancellationToken cancellationToken = default)
    {
        await oneAtATime.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            var running = modelUntilDisposed;
            ObjectDisposedException.ThrowIf(running is null, this);
            try
            {
                return await RunToCompletionWhileHoldingTheLock(running, samples16KhzMono, cancellationToken).ConfigureAwait(false);
            }
            finally
            {
                Backend = running.BackendName;
                IsUsingGpu = running.IsUsingGpu;
                if (!running.IsUsingGpu)
                    FreeTheCpuPathsBuffersInTheBackground();
            }
        }
        finally
        {
            oneAtATime.Release();
        }
    }

    private static Task<string> RunToCompletionWhileHoldingTheLock(IUtteranceRecognizer model, float[] samples16KhzMono, CancellationToken stopBetweenPieces) =>
        Task.Run(() => QuietestPointCutter.TranscribeInPieces(samples16KhzMono, model.Transcribe, stopBetweenPieces));

    private static void FreeTheCpuPathsBuffersInTheBackground() =>
        GC.Collect(GC.MaxGeneration, GCCollectionMode.Forced, blocking: false);

    /// <summary>
    /// Transcribes a WAV file of any length. Its audio is converted to 16 kHz mono first, and is then
    /// transcribed as <see cref="TranscribeAsync"/> does.
    /// </summary>
    /// <param name="path">The WAV file: PCM at 8, 16, 24 or 32 bits or float at 32 or 64 bits, 1 to 8 channels, 8,000 to 192,000 Hz.</param>
    /// <param name="cancellationToken">Cancels the wait for an earlier transcription, and stops between pieces of long audio.</param>
    /// <returns>The text, with punctuation and capitals as the model writes them.</returns>
    /// <exception cref="FileNotFoundException">There is no file at the path.</exception>
    /// <exception cref="DirectoryNotFoundException">The folder in the path does not exist.</exception>
    /// <exception cref="InvalidDataException">The file is not a supported WAV file or is damaged. The message says which.</exception>
    /// <exception cref="ObjectDisposedException">The engine has been disposed.</exception>
    /// <exception cref="OperationCanceledException">The token was cancelled.</exception>
    public async Task<string> TranscribeWavAsync(string path, CancellationToken cancellationToken = default)
    {
        using var file = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 16, FileOptions.SequentialScan);
        return await TranscribeWavAsync(file, cancellationToken).ConfigureAwait(false);
    }

    /// <summary>
    /// Transcribes a WAV stream of any length, read from its current position to the end of the audio.
    /// The stream need not support seeking, and is left open.
    /// </summary>
    /// <param name="wav">The WAV audio, in the formats <see cref="TranscribeWavAsync(string, CancellationToken)"/> accepts.</param>
    /// <param name="cancellationToken">Cancels the wait for an earlier transcription, and stops between pieces of long audio.</param>
    /// <returns>The text, with punctuation and capitals as the model writes them.</returns>
    /// <exception cref="InvalidDataException">The stream is not a supported WAV file or is damaged. The message says which.</exception>
    /// <exception cref="ObjectDisposedException">The engine has been disposed.</exception>
    /// <exception cref="OperationCanceledException">The token was cancelled.</exception>
    public async Task<string> TranscribeWavAsync(Stream wav, CancellationToken cancellationToken = default)
    {
        var samples = await Task.Run(() => WavAudio.Read16KhzMono(wav), cancellationToken).ConfigureAwait(false);
        return await TranscribeAsync(samples, cancellationToken).ConfigureAwait(false);
    }

    /// <summary>
    /// Transcribes audio of any length and returns segments, 80 ms frame-aligned word timestamps, and token confidences.
    /// </summary>
    /// <param name="samples16KhzMono">The audio: 16 kHz mono samples in the range -1 to 1.</param>
    /// <param name="options">Quality and dereverberation settings; defaults to <see cref="TranscriptionOptions.Default"/>.</param>
    /// <param name="cancellationToken">Cancels the wait for an earlier transcription, and stops between pieces.</param>
    /// <returns>The detailed transcription result; empty segments for empty or silent audio.</returns>
    /// <exception cref="ObjectDisposedException">The engine has been disposed.</exception>
    /// <exception cref="OperationCanceledException">The token was cancelled.</exception>
    public async Task<TranscriptionResult> TranscribeDetailedAsync(
        float[] samples16KhzMono,
        TranscriptionOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(samples16KhzMono);
        var effective = options ?? TranscriptionOptions.Default;
        effective.Validate();
        await oneAtATime.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            var running = modelUntilDisposed;
            ObjectDisposedException.ThrowIf(running is null, this);
            try
            {
                return await RunDetailedWhileHoldingTheLock(running, samples16KhzMono, effective, cancellationToken).ConfigureAwait(false);
            }
            finally
            {
                SyncBackendState(running);
            }
        }
        finally
        {
            oneAtATime.Release();
        }
    }

    /// <summary>
    /// Transcribes a WAV file of any length and returns timed segments and word confidences.
    /// </summary>
    public async Task<TranscriptionResult> TranscribeWavDetailedAsync(
        string path,
        TranscriptionOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(path);
        var effective = options ?? TranscriptionOptions.Default;
        effective.Validate();
        cancellationToken.ThrowIfCancellationRequested();
        using var file = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 16, FileOptions.SequentialScan);
        return await TranscribeWavDetailedAsync(file, effective, cancellationToken).ConfigureAwait(false);
    }

    /// <summary>
    /// Transcribes a WAV stream of any length and returns timed segments and word confidences.
    /// </summary>
    public async Task<TranscriptionResult> TranscribeWavDetailedAsync(
        Stream wav,
        TranscriptionOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(wav);
        var effective = options ?? TranscriptionOptions.Default;
        effective.Validate();
        var samples = await Task.Run(() => WavAudio.Read16KhzMono(wav), cancellationToken).ConfigureAwait(false);
        return await TranscribeDetailedAsync(samples, effective, cancellationToken).ConfigureAwait(false);
    }

    private static Task<TranscriptionResult> RunDetailedWhileHoldingTheLock(
        IUtteranceRecognizer model,
        float[] samples16KhzMono,
        TranscriptionOptions options,
        CancellationToken stopBetweenPieces) =>
        Task.Run(() => DetailedTranscriber.Transcribe(model, samples16KhzMono, options, stopBetweenPieces));

    private void SyncBackendState(IUtteranceRecognizer running)
    {
        Backend = running.BackendName;
        IsUsingGpu = running.IsUsingGpu;
        if (!running.IsUsingGpu)
            FreeTheCpuPathsBuffersInTheBackground();
    }

    /// <summary>
    /// Releases the model and its GPU resources, and returns the model's managed memory to the system
    /// right away. Waits for a running transcription to finish first. Calling it again does nothing.
    /// </summary>
    public void Dispose()
    {
        oneAtATime.Wait();
        try
        {
            if (modelUntilDisposed is null)
                return;
            modelUntilDisposed.Dispose();
            modelUntilDisposed = null;
        }
        finally
        {
            oneAtATime.Release();
        }
        ReturnTheModelsManagedMemoryNow();
    }

    private static void ReturnTheModelsManagedMemoryNow() =>
        GC.Collect(GC.MaxGeneration, GCCollectionMode.Aggressive, blocking: true, compacting: true);
}
