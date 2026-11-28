using ParakeetRuntime.Net.Models;
using ParakeetRuntime.Net.Transcription;

namespace ParakeetRuntime.Net.Testing;

/// <summary>
/// An <see cref="ISpeechModel"/> that installs without downloading and loads a <see cref="FakeSpeechEngine"/>
/// that answers from a dictionary of WAV files and their text.
/// </summary>
/// <example>
/// <code>
/// var model = new FakeSpeechModel(new Dictionary&lt;string, string&gt; { ["hello.wav"] = "Hello there." }) { IsInstalled = false };
/// await model.EnsureInstalledAsync(progress);
/// using var engine = await model.LoadAsync();
/// </code>
/// </example>
/// <param name="transcripts">The text per WAV file for every engine it loads; see <see cref="FakeSpeechEngine(IReadOnlyDictionary{string, string})"/>.</param>
public sealed class FakeSpeechModel(IReadOnlyDictionary<string, string>? transcripts = null) : ISpeechModel
{
    private readonly Lock gate = new();
    private readonly List<FakeSpeechEngine> loaded = [];
    private bool installed = true;

    /// <inheritdoc />
    public string Folder { get; init; } = System.IO.Path.Combine(System.IO.Path.GetTempPath(), "ParakeetRuntime.Net.Testing", "models");

    /// <inheritdoc />
    public SpeechModelFile Pinned { get; init; } = SpeechModel.Parakeet;

    /// <inheritdoc />
    public string Path => System.IO.Path.Combine(Folder, Pinned.FileName);

    /// <summary>Whether the model counts as installed. True by default; set it to false to test the download.</summary>
    public bool IsInstalled
    {
        get => Volatile.Read(ref installed);
        set => Volatile.Write(ref installed, value);
    }

    /// <summary>The text the engines loaded from now on give for audio not in the dictionary; see <see cref="FakeSpeechEngine.Otherwise"/>.</summary>
    public string Otherwise { get; set; } = string.Empty;

    /// <summary>Whether the engines run on a GPU when <see cref="SpeechEngineOptions.UseGpu"/> allows it and <see cref="SpeechEngineOptions.GpuNameContains"/> matches <see cref="GpuName"/>. False by default.</summary>
    public bool HasGpu { get; init; }

    /// <summary>The fake GPU's name, which <see cref="SpeechEngineOptions.GpuNameContains"/> is matched against, ignoring case.</summary>
    public string GpuName { get; init; } = "Fake GPU";

    /// <summary>When set, installing fails with this exception and the model stays uninstalled.</summary>
    public Exception? InstallFailure { get; set; }

    /// <summary>When set, loading fails with this exception.</summary>
    public Exception? LoadFailure { get; set; }

    /// <summary>The engines loaded so far, oldest first.</summary>
    public IReadOnlyList<FakeSpeechEngine> LoadedEngines
    {
        get
        {
            lock (gate)
                return [.. loaded];
        }
    }

    /// <summary>
    /// Installs the model unless it is installed: reports 0.5 and 1 and sets <see cref="IsInstalled"/>, or reports a single 1
    /// when it already is, as the real model does.
    /// </summary>
    public Task EnsureInstalledAsync(IProgress<double>? progress = null, CancellationToken cancellationToken = default) =>
        CompletedTask.Of(() => InstallUnlessInstalled(progress, cancellationToken));

    private void InstallUnlessInstalled(IProgress<double>? progress, CancellationToken cancellationToken)
    {
        if (IsInstalled)
            progress?.Report(1.0);
        else
            Install(progress, cancellationToken);
    }

    /// <summary>
    /// Installs the model from a local file, which must exist. Unlike the real model it does not check the file's
    /// size and SHA-256; set <see cref="InstallFailure"/> to test a file that does not match.
    /// </summary>
    public Task InstallFromFileAsync(string sourcePath, IProgress<double>? progress = null, CancellationToken cancellationToken = default) =>
        CompletedTask.Of(() =>
        {
            if (!File.Exists(sourcePath))
                throw new FileNotFoundException($"Could not find file '{System.IO.Path.GetFullPath(sourcePath)}'.", sourcePath);
            Install(progress, cancellationToken);
        });

    private void Install(IProgress<double>? progress, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        if (InstallFailure is { } failure)
            throw failure;
        progress?.Report(0.5);
        cancellationToken.ThrowIfCancellationRequested();
        progress?.Report(1.0);
        cancellationToken.ThrowIfCancellationRequested();
        IsInstalled = true;
    }

    /// <summary>
    /// Loads a <see cref="FakeSpeechEngine"/>; fails with <see cref="FileNotFoundException"/> when the model is not installed, as the real model does.
    /// </summary>
    public Task<ISpeechEngine> LoadAsync(SpeechEngineOptions? options = null, CancellationToken cancellationToken = default) =>
        CompletedTask.Of<ISpeechEngine>(() => Load(options ?? new SpeechEngineOptions(), cancellationToken));

    private bool NameMatches(string? nameContains) =>
        string.IsNullOrWhiteSpace(nameContains) || GpuName.Contains(nameContains, StringComparison.OrdinalIgnoreCase);

    private FakeSpeechEngine Load(SpeechEngineOptions options, CancellationToken cancellationToken)
    {
        if (!IsInstalled)
            throw new FileNotFoundException($"The speech model is not installed ({Path}).", Path);
        cancellationToken.ThrowIfCancellationRequested();
        if (LoadFailure is { } failure)
            throw failure;
        var onGpu = HasGpu && options.UseGpu && NameMatches(options.GpuNameContains);
        var engine = new FakeSpeechEngine(transcripts) { Otherwise = Otherwise, IsUsingGpu = onGpu, Backend = onGpu ? "Fake (GPU)" : "Fake (CPU)" };
        lock (gate)
            loaded.Add(engine);
        return engine;
    }
}
