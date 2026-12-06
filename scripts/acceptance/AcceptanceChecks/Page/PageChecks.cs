using System.Diagnostics;
using System.Text.Json;
using System.Text.RegularExpressions;
using Microsoft.Playwright;

namespace ParakeetRuntime.Net.Acceptance.Page;

internal static partial class PageChecks
{
    private const int PhoneWidth = 375;
    private const string Edge = "msedge";
    private static readonly TimeSpan WholeDownload = TimeSpan.FromMinutes(30);

    public static async Task<int> RunAsync(string browserName, string audioFolder, string[] check)
    {
        var report = new Report();
        using var playwright = await Playwright.CreateAsync();
        await using var browser = await LaunchAsync(playwright, browserName);
        try
        {
            await using var session = await PageSession.OpenAsync(browser, browserName == Edge, check is ["phone", ..] ? PhoneWidth : null);
            await RunCheckAsync(session, new Clips(audioFolder), check, report);
        }
        catch (PlaywrightException exception)
        {
            report.Fail(exception.Message.Split('\n')[0]);
        }
        return report.ExitCode;
    }

    private static Task<IBrowser> LaunchAsync(IPlaywright playwright, string browserName) => browserName switch
    {
        Edge => playwright.Chromium.LaunchAsync(new() { Channel = Edge }),
        "firefox" => playwright.Firefox.LaunchAsync(),
        _ => throw new ArgumentException($"Unknown browser {browserName}; use msedge or firefox.")
    };

    private static Task RunCheckAsync(PageSession session, Clips clips, string[] check, Report report) => check switch
    {
        ["ready", var version, var backend] => ReadyAsync(session, version, backend, report),
        ["drop", var file] => DropAsync(session, clips, file, report),
        ["keyboard", var file] => KeyboardAsync(session, clips, file, report),
        ["bad-files", var good, .. var bad] => BadFilesAsync(session, clips, good, bad, report),
        ["curl-line", var file] => CurlLineAsync(session, clips, file, report),
        ["model-missing", var folder] => ModelMissingAsync(session, folder, report),
        ["server-closed", var processId, var file] => ServerClosedAsync(session, int.Parse(processId), clips.PathOf(file), report),
        ["phone", var file] => PhoneAsync(session, clips, file, report),
        _ => throw new ArgumentException($"Unknown page check: {string.Join(' ', check)}")
    };

    private static async Task ReadyAsync(PageSession session, string version, string backend, Report report)
    {
        await session.WaitReadyAsync();
        var pill = await session.TextAsync("status");
        report.Check(pill.StartsWith($"Ready · {backend}", StringComparison.Ordinal), $"the pill reads \"{pill}\"");
        var shown = await session.TextAsync("version");
        report.Check(shown == version, $"the page shows version \"{shown}\"");
    }

    private static async Task DropAsync(PageSession session, Clips clips, string file, Report report)
    {
        await session.WaitReadyAsync();
        await session.DropAsync(clips.PathOf(file));
        await session.WaitTranscribedAsync(file);
        report.Check((await session.SeenAsync("drop")).Contains($"Transcribing {file}…"), $"the drop zone said \"Transcribing {file}…\"");
        var transcript = await CheckResultAsync(session, clips, file, report);
        await CheckCopyAsync(session, "copy-text", transcript, report);
    }

    private static async Task<string> CheckResultAsync(PageSession session, Clips clips, string file, Report report)
    {
        var name = await session.TextAsync("result-name");
        report.Check(await session.Page.Locator("#result").IsVisibleAsync() && name == file, $"the result card is shown for \"{name}\"");
        var transcript = await session.Page.Locator("#transcript").InputValueAsync();
        clips.CheckTranscript(report, file, transcript);
        var timing = await session.TextAsync("timing");
        report.Check(TimingLine().IsMatch(timing), $"the timing line reads \"{timing}\"");
        return transcript;
    }

    private static async Task CheckCopyAsync(PageSession session, string button, string copied, Report report)
    {
        await session.Page.ClickAsync($"#{button}");
        const string label = "id => { const b = document.getElementById(id); return b.getAttribute('aria-label') ?? b.textContent; }";
        await session.Page.WaitForFunctionAsync($"id => ({label})(id) !== document.getElementById(id).dataset.label", button);
        var shown = await session.Page.EvaluateAsync<string>(label, button);
        report.Check(shown == "Copied", $"{button} says \"{shown}\"");
        if (session.CanReadClipboard)
            report.Check(await session.ClipboardAsync() == copied, "the clipboard holds what the page showed");
    }

    private static async Task KeyboardAsync(PageSession session, Clips clips, string file, Report report)
    {
        await session.WaitReadyAsync();
        var presses = await TabToAsync(session, "choose");
        report.Check(presses > 0, presses > 0 ? $"Tab reached Choose file after {presses} press(es)" : "Tab never reached Choose file");
        if (presses <= 0)
            return;
        var chooser = await session.Page.RunAndWaitForFileChooserAsync(() => session.Page.Keyboard.PressAsync("Enter"));
        await chooser.SetFilesAsync(clips.PathOf(file));
        await session.WaitTranscribedAsync(file);
        await CheckResultAsync(session, clips, file, report);
    }

    private static async Task<int> TabToAsync(PageSession session, string id)
    {
        for (var presses = 1; presses <= 15; presses++)
        {
            await session.Page.Keyboard.PressAsync("Tab");
            if (await session.Page.EvaluateAsync<string?>("() => document.activeElement?.id") == id)
                return presses;
        }
        return -1;
    }

    private static async Task BadFilesAsync(PageSession session, Clips clips, string good, string[] badFilesAndMessages, Report report)
    {
        await session.WaitReadyAsync();
        foreach (var bad in badFilesAndMessages.Chunk(2))
        {
            await session.DropAsync(bad[0]);
            await session.WaitTranscribedAsync(Path.GetFileName(bad[0]));
            var error = await session.ErrorAsync();
            report.Check(error?.Contains(bad[1], StringComparison.Ordinal) == true, $"{Path.GetFileName(bad[0])}: red box \"{error}\"");
        }
        await session.DropAsync(clips.PathOf(good));
        await session.WaitTranscribedAsync(good);
        await CheckResultAsync(session, clips, good, report);
    }

    private static async Task CurlLineAsync(PageSession session, Clips clips, string file, Report report)
    {
        await session.WaitReadyAsync();
        var command = await session.TextAsync("command");
        await CheckCopyAsync(session, "copy-command", command, report);
        var (exit, reply) = RunInFolder(command.Replace("speech.wav", file, StringComparison.Ordinal), clips.Folder);
        report.Check(exit == 0, $"{command} exited with {exit}: {reply}");
        if (exit == 0)
            clips.CheckTranscript(report, file, JsonDocument.Parse(reply).RootElement.GetProperty("text").GetString() ?? "");
    }

    private static (int Exit, string Output) RunInFolder(string commandLine, string folder)
    {
        var words = commandLine.Split(' ');
        var start = new ProcessStartInfo(words[0], words[1..]) { WorkingDirectory = folder, RedirectStandardOutput = true, RedirectStandardError = true, UseShellExecute = false };
        using var process = Process.Start(start)!;
        var progressMeter = process.StandardError.ReadToEndAsync();
        var output = process.StandardOutput.ReadToEnd();
        _ = progressMeter.Result;
        process.WaitForExit();
        return (process.ExitCode, output);
    }

    private static async Task ModelMissingAsync(PageSession session, string folder, Report report)
    {
        await session.Page.WaitForFunctionAsync("() => !document.getElementById('model-box').hidden && document.getElementById('model-title').textContent !== ''");
        var title = await session.TextAsync("model-title");
        report.Check(title == "The speech model is not installed", $"the box says \"{title}\"");
        var source = await session.TextAsync("model-source");
        report.Check(ModelSourceLine().IsMatch(source), $"the source line reads \"{source}\"");
        var saved = await session.TextAsync("model-folder");
        report.Check(saved == $"Saved to {folder}", $"the folder line reads \"{saved}\"");
        report.Check(await session.TextAsync("status") == "No model", "the pill reads \"No model\"");
        await DownloadFromThePageAsync(session, report);
    }

    private static async Task DownloadFromThePageAsync(PageSession session, Report report)
    {
        await session.Page.ClickAsync("#download");
        var before = await ProgressAsync(session, 1);
        report.Check(before is >= 1 and <= 100, before <= 100 ? $"the bar moved to {before}%" : "the download finished before the bar was seen");
        await session.ReloadAsync();
        var after = await ProgressAsync(session, before);
        report.Check(after >= before, after > 100 ? "after a reload the download had already finished" : $"after a reload the bar shows {after}% (was {before}%)");
        await session.WaitReadyAsync(WholeDownload);
        report.Check(true, "the page reached Ready after the download");
        report.Note($"the pill showed: {string.Join(" -> ", await session.SeenAsync("status"))}");
    }

    private static async Task<int> ProgressAsync(PageSession session, int atLeast)
    {
        await session.Page.WaitForFunctionAsync("""
            least => {
              const bar = document.getElementById('model-bar');
              const status = document.getElementById('status').textContent;
              return (!bar.hidden && Number(bar.getAttribute('aria-valuenow')) >= least) || status.startsWith('Ready') || status.startsWith('Loading');
            }
            """, atLeast, new() { Timeout = (float)TimeSpan.FromMinutes(2).TotalMilliseconds });
        return await session.Page.EvaluateAsync<int>("""
            () => {
              const bar = document.getElementById('model-bar');
              return bar.hidden ? 101 : Number(bar.getAttribute('aria-valuenow'));
            }
            """);
    }

    private static async Task ServerClosedAsync(PageSession session, int processId, string wav, Report report)
    {
        await session.WaitReadyAsync();
        using (var server = Process.GetProcessById(processId))
            server.Kill(entireProcessTree: true);
        await session.DropAsync(wav);
        await session.Page.WaitForFunctionAsync("text => document.getElementById('error-text').textContent === text", PageSession.NotAnswering);
        report.Check(await session.ErrorAsync() == PageSession.NotAnswering, $"the red box shows \"{PageSession.NotAnswering}\"");
        await session.Page.WaitForFunctionAsync("() => document.getElementById('status').textContent === 'Not answering'");
        report.Check(true, "the pill reads \"Not answering\"");
    }

    private static async Task PhoneAsync(PageSession session, Clips clips, string file, Report report)
    {
        await session.WaitReadyAsync();
        await session.DropAsync(clips.PathOf(file));
        await session.WaitTranscribedAsync(file);
        await CheckResultAsync(session, clips, file, report);
        var layout = await session.Page.EvaluateAsync<JsonElement>("""
            () => {
              const view = document.documentElement.clientWidth;
              const shown = [...document.querySelectorAll('main *')].filter(e => e.getClientRects().length > 0 && !e.classList.contains('visually-hidden'));
              const command = document.getElementById('command');
              return {
                page: document.documentElement.scrollWidth,
                view,
                outside: shown.filter(e => e.getBoundingClientRect().right > view + 0.5).map(e => e.id || e.tagName),
                commandLines: command.getBoundingClientRect().height / parseFloat(getComputedStyle(command).lineHeight)
              };
            }
            """);
        report.Check(layout.GetProperty("page").GetInt32() <= layout.GetProperty("view").GetInt32(),
            $"no sideways scroll at {PhoneWidth} px: page {layout.GetProperty("page")} px, view {layout.GetProperty("view")} px");
        report.Check(layout.GetProperty("outside").GetArrayLength() == 0, $"nothing sticks out on the right: {layout.GetProperty("outside")}");
        report.Check(layout.GetProperty("commandLines").GetDouble() >= 1.9, $"the curl line wraps onto {layout.GetProperty("commandLines").GetDouble():0.#} lines");
    }

    [GeneratedRegex(@"^Audio \d+\.\d s · transcribed in \d+\.\d s$")]
    private static partial Regex TimingLine();

    [GeneratedRegex(@"^\d+ MB from \S+ \(\S+/\S+\)$")]
    private static partial Regex ModelSourceLine();
}
