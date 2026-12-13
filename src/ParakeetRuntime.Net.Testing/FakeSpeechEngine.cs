using ParakeetRuntime.Net.AudioConversion;
using ParakeetRuntime.Net.Transcription;

namespace ParakeetRuntime.Net.Testing;

/// <summary>
/// An <see cref="ISpeechEngine"/> that answers with scripted text instead of running the model. WAV files and
/// streams are still read by the real engine's reader, so a file the real engine refuses fails here the same way.
/// Like the real engine, it answers one transcription at a time and returns empty text for empty audio.
/// </summary>
/// <example>
/// <code>
/// using var engine = new FakeSpeechEngine(new Dictionary&lt;string, string&gt; { ["hello.wav"] = "Hello there." });
/// var text = await engine.TranscribeWavAsync(@"audio\hello.wav");
/// </code>
/// </example>
public sealed class FakeSpeechEngine : ISpeechEngine
{
    private readonly ScriptedTranscripts transcripts;
    private readonly Lock gate = new();
    private readonly List<TranscriptionRequest> requests = [];
    private readonly RequestCountWaiters waiters = new();
    private readonly SemaphoreSlim oneAtATime = new(1, 1);
    private TaskCompletionSource released = ReleasedGate();
    private bool disposed;

    /// <summary>
    /// Creates an engine that answers from a dictionary of WAV files and their text.
    /// </summary>
    /// <param name="transcripts">The text per WAV file. A key that is only a file name, such as "hello.wav", matches a file of that name in any folder; a key with a folder matches that full path. Audio not in it gets <see cref="Otherwise"/>.</param>
    public FakeSpeechEngine(IReadOnlyDictionary<string, string>? transcripts = null) => this.transcripts = new ScriptedTranscripts(transcripts);

    private static TaskCompletionSource ReleasedGate()
    {
        var gate = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        gate.SetResult();
        return gate;
    }

    /// <summary>The text for samples, for streams that are not files, and for files not in the dictionary. Empty by default.</summary>
    public string Otherwise { get; set; } = string.Empty;

    /// <inheritdoc />
    public string Backend { get; init; } = "Fake (CPU)";

    /// <inheritdoc />
    public bool IsUsingGpu { get; init; }

    /// <summary>When set, every transcription fails with this exception, after it is recorded in <see cref="Requests"/>.</summary>
    public Exception? TranscribeFailure { get; set; }

    /// <summary>The transcriptions asked for so far, oldest first.</summary>
    public IReadOnlyList<TranscriptionRequest> Requests
    {
        get
        {
            lock (gate)
                return [.. requests];
        }
    }

    /// <summary>Whether <see cref="Dispose"/> has been called.</summary>
    public bool IsDisposed
    {
        get
        {
            lock (gate)
                return disposed;
        }
    }

    /// <summary>
    /// Makes later transcriptions wait, after they are recorded in <see cref="Requests"/>, until
    /// <see cref="ReleaseTranscriptions"/>; for testing what an app does while it waits for text. Does nothing once
    /// the engine is disposed.
    /// </summary>
    public void HoldTranscriptions()
    {
        lock (gate)
            if (!disposed && released.Task.IsCompleted)
                released = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
    }

    /// <summary>Lets every held transcription, and every later one, finish.</summary>
    public void ReleaseTranscriptions()
    {
        lock (gate)
            released.TrySetResult();
    }

    /// <summary>
    /// Waits until at least <paramref name="count"/> transcriptions have been asked for. Fails with
    /// <see cref="ObjectDisposedException"/> once the engine is disposed, because no more can be asked for.
    /// </summary>
    /// <param name="count">How many requests to wait for.</param>
    /// <param name="cancellationToken">Stops the wait.</param>
    public Task WaitForRequestsAsync(int count = 1, CancellationToken cancellationToken = default)
    {
        lock (gate)
            return disposed
                ? Task.FromException(new ObjectDisposedException(GetType().FullName))
                : waiters.WhenReached(count, requests.Count).WaitAsync(cancellationToken);
    }

    /// <inheritdoc />
    public Task<string> TranscribeAsync(float[] samples16KhzMono, CancellationToken cancellationToken = default) =>
        AnswerAsync(new TranscriptionRequest(null, samples16KhzMono), cancellationToken);

    /// <inheritdoc />
    public async Task<string> TranscribeWavAsync(string path, CancellationToken cancellationToken = default)
    {
        using var file = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 16, FileOptions.SequentialScan);
        return await TranscribeStreamAsync(file, path, cancellationToken).ConfigureAwait(false);
    }

    /// <inheritdoc />
    public Task<string> TranscribeWavAsync(Stream wav, CancellationToken cancellationToken = default) =>
        TranscribeStreamAsync(wav, (wav as FileStream)?.Name, cancellationToken);

    /// <inheritdoc />
    public async Task<TranscriptionResult> TranscribeDetailedAsync(
        float[] samples16KhzMono,
        TranscriptionOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(samples16KhzMono);
        var effective = options ?? TranscriptionOptions.Default;
        effective.Validate();
        var text = await AnswerAsync(new TranscriptionRequest(null, samples16KhzMono), cancellationToken).ConfigureAwait(false);
        return DetailedResultOf(text, samples16KhzMono.Length, effective);
    }

    /// <inheritdoc />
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
        return await TranscribeStreamDetailedAsync(file, path, effective, cancellationToken).ConfigureAwait(false);
    }

    /// <inheritdoc />
    public async Task<TranscriptionResult> TranscribeWavDetailedAsync(
        Stream wav,
        TranscriptionOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(wav);
        var effective = options ?? TranscriptionOptions.Default;
        effective.Validate();
        return await TranscribeStreamDetailedAsync(wav, (wav as FileStream)?.Name, effective, cancellationToken).ConfigureAwait(false);
    }

    private async Task<TranscriptionResult> TranscribeStreamDetailedAsync(
        Stream wav,
        string? wavPath,
        TranscriptionOptions options,
        CancellationToken cancellationToken)
    {
        var samples = await Task.Run(() => WavAudio.Read16KhzMono(wav), cancellationToken).ConfigureAwait(false);
        var text = await AnswerAsync(new TranscriptionRequest(wavPath, samples), cancellationToken).ConfigureAwait(false);
        return DetailedResultOf(text, samples.Length, options);
    }

    private static TranscriptionResult DetailedResultOf(string text, int sampleCount, TranscriptionOptions options)
    {
        var duration = TimeSpan.FromSeconds(sampleCount / (double)Wav.SampleRate);
        var words = FakeWordsOf(text, duration, FakeSupportingPasses(sampleCount, options));
        if (words.Length == 0)
            return new TranscriptionResult(string.Empty, duration, []);
        var normalized = string.Join(' ', words.Select(w => w.Text));
        return new TranscriptionResult(normalized, duration, [new SpeechSegment(normalized, TimeSpan.Zero, duration, words)]);
    }

    private static int FakeSupportingPasses(int sampleCount, TranscriptionOptions options)
    {
        if (options.Quality != TranscriptionQuality.Maximum)
            return 1;
        double seconds = sampleCount / (double)Wav.SampleRate;
        if (seconds >= 8.0)
            return 3;
        return options.Dereverberation == Dereverberation.Enabled || seconds >= 6.0 ? 2 : 1;
    }

    private static SpeechWord[] FakeWordsOf(string? text, TimeSpan duration, int passes)
    {
        if (string.IsNullOrWhiteSpace(text))
            return [];
        var parts = text.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries);
        var words = new SpeechWord[parts.Length];
        double step = duration.TotalSeconds / Math.Max(parts.Length, 1);
        for (int i = 0; i < parts.Length; i++)
            words[i] = new SpeechWord(parts[i], TimeSpan.FromSeconds(i * step), TimeSpan.FromSeconds((i + 1) * step), 1f, passes);
        return words;
    }

    private async Task<string> TranscribeStreamAsync(Stream wav, string? wavPath, CancellationToken cancellationToken)
    {
        var samples = await Task.Run(() => WavAudio.Read16KhzMono(wav), cancellationToken).ConfigureAwait(false);
        return await AnswerAsync(new TranscriptionRequest(wavPath, samples), cancellationToken).ConfigureAwait(false);
    }

    private async Task<string> AnswerAsync(TranscriptionRequest request, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        Record(request);
        await oneAtATime.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            await ReleasedUnlessDisposed().WaitAsync(cancellationToken).ConfigureAwait(false);
            return Reply(request);
        }
        finally
        {
            oneAtATime.Release();
        }
    }

    private void Record(TranscriptionRequest request)
    {
        lock (gate)
        {
            ObjectDisposedException.ThrowIf(disposed, this);
            requests.Add(request);
            waiters.Reached(requests.Count);
        }
    }

    private Task ReleasedUnlessDisposed()
    {
        lock (gate)
        {
            ObjectDisposedException.ThrowIf(disposed, this);
            return released.Task;
        }
    }

    private string Reply(TranscriptionRequest request)
    {
        if (TranscribeFailure is { } failure)
            throw failure;
        if (request.Samples16KhzMono.Length == 0)
            return string.Empty;
        return transcripts.For(request.WavPath) ?? Otherwise;
    }

    /// <summary>
    /// Releases held transcriptions and, as the real engine does, waits for the running one to finish. Calls that
    /// were still waiting their turn, and every later call, throw <see cref="ObjectDisposedException"/>.
    /// </summary>
    public void Dispose()
    {
        lock (gate)
        {
            disposed = true;
            released.TrySetResult();
            waiters.Fail(new ObjectDisposedException(GetType().FullName));
        }
        oneAtATime.Wait();
        oneAtATime.Release();
    }
}
