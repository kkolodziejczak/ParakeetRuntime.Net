using System.Diagnostics;
using System.Text.Json;
using System.Text.RegularExpressions;
using Microsoft.Playwright;

namespace ParakeetRuntime.Net.Acceptance.Page;

internal static partial class PageChecks
{
    private const int PhoneWidth = 375;
    private const string Edge = "msedge";
    private const int DownloadDone = 101;
    private const int PageShowsAnError = -1;
    private static readonly TimeSpan WholeDownload = TimeSpan.FromMinutes(30);
    private static readonly TimeSpan BarMoves = TimeSpan.FromMinutes(2);
    private static readonly TimeSpan CurlLimit = TimeSpan.FromMinutes(2);

    private const string Progress = """
        starting => {
          const status = document.getElementById('status').textContent;
          const bar = document.getElementById('model-bar');
          if (status.startsWith('Ready') || status.startsWith('Loading')) return 101;
          if (!bar.hidden) return Number(bar.getAttribute('aria-valuenow'));
          return starting.includes(status) ? -2 : -1;
        }
        """;

    public static async Task<int> RunAsync(string browserName, string audioFolder, string[] check)
    {
        var report = new Report();
        using var playwright = await Playwright.CreateAsync();
        await using var browser = check is ["microphone"]
            ? await playwright.Chromium.LaunchAsync(new() { Channel = Edge, Args = ["--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream"] })
            : await LaunchAsync(playwright, browserName);
        try
        {
            await using var session = await PageSession.OpenAsync(browser, browserName == Edge, check is ["phone", ..] ? PhoneWidth : null);
            await RunCheckAsync(session, new Clips(audioFolder), check, report);
        }
        catch (Exception exception)
        {
            report.Fail($"the check stopped: {exception.Message.Split('\n')[0]}");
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
        ["microphone"] => MicrophoneAsync(session, report),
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

    private static async Task MicrophoneAsync(PageSession session, Report report)
    {
        await session.WaitReadyAsync();
        var page = session.Page;
        int uploads = 0;
        page.Request += (_, request) =>
        {
            if (request.Url == $"{PageSession.Origin}/v1/audio/transcriptions")
                Interlocked.Increment(ref uploads);
        };
        await page.Context.GrantPermissionsAsync(["microphone"], new() { Origin = PageSession.Origin });
        await page.ClickAsync("#mic-tab");
        await page.WaitForSelectorAsync("#device:enabled");
        await page.SelectOptionAsync("#device", new SelectOptionValue { Index = 1 });
        await page.ClickAsync("#record");
        await page.WaitForSelectorAsync("#live");
        await page.ClickAsync("#cancel");
        report.Check(await page.IsEnabledAsync("#record"), "cancelling releases the microphone");
        await page.CheckAsync("#timestamps");
        await page.ClickAsync("#record");
        await page.WaitForFunctionAsync("() => document.querySelector('#elapsed').textContent === '00:01'");
        var response = await page.RunAndWaitForResponseAsync(
            () => page.ClickAsync("#record"), $"{PageSession.Origin}/v1/audio/transcriptions");
        using var json = JsonDocument.Parse(await response.BodyAsync());
        report.Check(uploads == 1, "only Stop uploads audio");
        report.Check(json.RootElement.GetProperty("duration").GetDouble() >= 1, "stop sends recorded audio");
        report.Check(json.RootElement.TryGetProperty("segments", out _), "the timestamp setting reached the server");
        await page.WaitForSelectorAsync("#result");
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
        await session.Page.ClickAsync("summary");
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
        using var process = Process.Start(start) ?? throw new InvalidOperationException($"{words[0]} did not start.");
        var output = process.StandardOutput.ReadToEndAsync();
        _ = process.StandardError.ReadToEndAsync();
        if (process.WaitForExit(CurlLimit))
            return (process.ExitCode, output.Result);
        process.Kill(entireProcessTree: true);
        process.WaitForExit();
        return (-1, $"it did not finish within {CurlLimit.TotalMinutes:0} minutes");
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
        var before = await ProgressAsync(session, 1, ["Connecting…", "No model"]);
        report.Check(before is >= 1 and <= 100, $"before a reload the bar showed {await DescribeAsync(session, before)}");
        if (before == PageShowsAnError)
            return;
        await session.ReloadAsync();
        var after = await ProgressAsync(session, 0, ["Connecting…"]);
        report.Check(after >= before, $"right after the reload the bar showed {await DescribeAsync(session, after)} (was {before}%)");
        await session.Page.WaitForFunctionAsync("() => /^(Ready|Failed|Not answering)/.test(document.getElementById('status').textContent)", null,
            new() { Timeout = (float)WholeDownload.TotalMilliseconds });
        var status = await session.TextAsync("status");
        report.Check(status.StartsWith("Ready", StringComparison.Ordinal), $"after the download the pill reads \"{status}\" {await session.ErrorAsync()}");
        report.Note($"the pill showed: {string.Join(" -> ", await session.SeenAsync("status"))}");
    }

    private static async Task<int> ProgressAsync(PageSession session, int atLeast, string[] stillStarting)
    {
        await session.Page.WaitForFunctionAsync($"([least, starting]) => {{ const shown = ({Progress})(starting); return shown >= least || shown === {PageShowsAnError}; }}",
            new object[] { atLeast, stillStarting }, new() { Timeout = (float)BarMoves.TotalMilliseconds });
        return await session.Page.EvaluateAsync<int>(Progress, stillStarting);
    }

    private static async Task<string> DescribeAsync(PageSession session, int progress) => progress switch
    {
        DownloadDone => "nothing: the download had already finished",
        PageShowsAnError => $"nothing: the pill reads \"{await session.TextAsync("status")}\" {await session.ErrorAsync()}",
        _ => $"{progress}%"
    };

    private static async Task ServerClosedAsync(PageSession session, int processId, string wav, Report report)
    {
        await session.WaitReadyAsync();
        using (var server = Process.GetProcessById(processId))
            server.Kill(entireProcessTree: true);
        await session.DropAsync(wav);
        await session.Page.WaitForFunctionAsync("text => document.getElementById('error-text').textContent === text", PageSession.NotAnswering);
        var name = Path.GetFileName(wav);
        report.Check((await session.SeenAsync("drop")).Contains($"Transcribing {name}…"), $"the page sent {name} to the stopped server");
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
        await session.Page.ClickAsync("summary");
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
