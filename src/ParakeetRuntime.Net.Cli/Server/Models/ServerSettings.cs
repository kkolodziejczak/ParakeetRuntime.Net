using ParakeetRuntime.Net.Models;
using ParakeetRuntime.Net.Transcription;

namespace ParakeetRuntime.Net.Cli.Server.Models;

internal sealed record ServerSettings(
    int Port,
    SpeechModel Model,
    Func<CancellationToken, Task<SpeechEngine>> LoadEngine,
    Func<IProgress<double>, CancellationToken, Task> InstallModel)
{
    public long UploadByteLimit { get; init; } = 256L * 1024 * 1024;

    public TimeSpan UploadDeadline { get; init; } = TimeSpan.FromMinutes(1);
}
