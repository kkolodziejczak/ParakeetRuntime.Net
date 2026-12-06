using System.Globalization;
using ParakeetRuntime.Net.Models;

namespace ParakeetRuntime.Net.Cli.Commands;

internal static class ModelNotInstalled
{
    public static int Explain(ISpeechModel model, TextWriter errors)
    {
        errors.WriteLine(string.Create(CultureInfo.InvariantCulture, $"""
            The speech model is not installed. Install it first with:
              parakeet-runtime download
            It downloads {model.Pinned.Bytes:N0} bytes from {model.Pinned.Source}
            into {model.Folder}.
            """));
        return ExitCodes.Failed;
    }
}
