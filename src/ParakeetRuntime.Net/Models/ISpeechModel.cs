using ParakeetRuntime.Net.Transcription;

namespace ParakeetRuntime.Net.Models;

/// <summary>
/// A speech model that can be installed and loaded. Depend on this interface rather than on
/// <see cref="SpeechModel"/> to replace the model in tests, for example with <c>FakeSpeechModel</c> from the
/// ParakeetRuntime.Net.Testing package.
/// </summary>
public interface ISpeechModel
{
    /// <summary>The folder that holds the model file.</summary>
    string Folder { get; }

    /// <summary>The file the folder must hold.</summary>
    SpeechModelFile Pinned { get; }

    /// <summary>The full path of the model file, whether or not it is installed.</summary>
    string Path { get; }

    /// <summary>Whether the pinned file is in the folder and has been checked.</summary>
    bool IsInstalled { get; }

    /// <summary>
    /// Downloads and installs the model unless it is already installed; see <see cref="SpeechModel.EnsureInstalledAsync"/>.
    /// </summary>
    /// <param name="progress">Receives the fraction of the file received, from 0 to 1, or a single 1 when the model is already installed; may be null.</param>
    /// <param name="cancellationToken">Stops the download and keeps nothing.</param>
    Task EnsureInstalledAsync(IProgress<double>? progress = null, CancellationToken cancellationToken = default);

    /// <summary>
    /// Installs the model from a local copy; see <see cref="SpeechModel.InstallFromFileAsync"/>.
    /// </summary>
    /// <param name="sourcePath">The local copy of the model file.</param>
    /// <param name="progress">Receives the fraction of the file read, from 0 to 1; may be null.</param>
    /// <param name="cancellationToken">Stops the install and keeps nothing.</param>
    Task InstallFromFileAsync(string sourcePath, IProgress<double>? progress = null, CancellationToken cancellationToken = default);

    /// <summary>
    /// Loads the installed model into memory; see <see cref="SpeechModel.LoadAsync"/>.
    /// </summary>
    /// <param name="options">Where the model runs; on a usable discrete GPU, else the CPU, when omitted.</param>
    /// <param name="cancellationToken">Cancels the load before it starts.</param>
    /// <returns>An engine ready to transcribe.</returns>
    /// <exception cref="FileNotFoundException">The model is not installed; see <see cref="IsInstalled"/>.</exception>
    Task<ISpeechEngine> LoadAsync(SpeechEngineOptions? options = null, CancellationToken cancellationToken = default);
}
