using ParakeetRuntime.Net.Models;

namespace ParakeetRuntime.Net.Cli.Commands;

internal static class DownloadCommand
{
    public static async Task<int> RunAsync(string? from, ISpeechModel model, TextWriter errors, CancellationToken cancellationToken)
    {
        if (from is null && model.IsInstalled)
        {
            errors.WriteLine($"The speech model is already installed at {model.Path}.");
            return ExitCodes.Done;
        }
        try
        {
            await InstallAsync(from, model, errors, cancellationToken);
            errors.WriteLine();
            errors.WriteLine($"The speech model is installed at {model.Path}.");
            return ExitCodes.Done;
        }
        catch (Exception exception) when (exception is IOException or InvalidDataException or UnauthorizedAccessException or ArgumentException or HttpRequestException or TimeoutException)
        {
            errors.WriteLine();
            errors.WriteLine(WhyNotInstalled(exception, from));
            return ExitCodes.Failed;
        }
    }

    private static Task InstallAsync(string? from, ISpeechModel model, TextWriter errors, CancellationToken cancellationToken) => from is null
        ? model.EnsureInstalledAsync(new PercentProgress(errors, "Downloading the speech model"), cancellationToken)
        : model.InstallFromFileAsync(from, new PercentProgress(errors, "Installing the speech model"), cancellationToken);

    private static string WhyNotInstalled(Exception exception, string? from) =>
        exception is FileNotFoundException or DirectoryNotFoundException && from is not null ? $"There is no file {Path.GetFullPath(from)}." : exception.Message;
}
