using System.ComponentModel;
using System.Diagnostics;
using System.Text;
using ParakeetRuntime.Net.Models;
using ParakeetRuntime.Net.Recording;

namespace ParakeetRuntime.Net.Cli.Commands;

internal static class ConsoleSession
{
    public static async Task<int> RunAsync(string[] args)
    {
        var consoleEncoding = Console.OutputEncoding;
        Console.OutputEncoding = new UTF8Encoding(encoderShouldEmitUTF8Identifier: false);
        using var cancellation = new CancellationTokenSource();
        Console.CancelKeyPress += (_, press) =>
        {
            press.Cancel = !cancellation.IsCancellationRequested;
            cancellation.Cancel();
        };
        try
        {
            return await ConsoleCommands.RunAsync(args, SpeechModel.Default(), new Microphone(), Console.In, Console.Out, Console.Error, OpenInBrowser, cancellation.Token);
        }
        finally
        {
            Console.OutputEncoding = consoleEncoding;
        }
    }

    private static void OpenInBrowser(string url)
    {
        try
        {
            Process.Start(new ProcessStartInfo(url) { UseShellExecute = true })?.Dispose();
        }
        catch (Win32Exception)
        {
            Console.Error.WriteLine($"Open {url} in your browser.");
        }
    }
}
