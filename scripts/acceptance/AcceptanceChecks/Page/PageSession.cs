using System.Text.Json;
using Microsoft.Playwright;

namespace ParakeetRuntime.Net.Acceptance.Page;

internal sealed class PageSession(IBrowserContext context, IPage page, bool canReadClipboard) : IAsyncDisposable
{
    public const string Origin = "http://127.0.0.1:5092";
    public const string NotAnswering = "The server is not answering. Is parakeet-runtime still running?";
    private const int PhoneHeight = 740;
    private static readonly TimeSpan ModelLoad = TimeSpan.FromMinutes(2);

    public IPage Page => page;

    public bool CanReadClipboard => canReadClipboard;

    public static async Task<PageSession> OpenAsync(IBrowser browser, bool chromium, int? width)
    {
        var options = new BrowserNewContextOptions();
        if (width is { } phoneWidth)
            options.ViewportSize = new ViewportSize { Width = phoneWidth, Height = PhoneHeight };
        var context = await browser.NewContextAsync(options);
        if (chromium)
            await context.GrantPermissionsAsync(["clipboard-read", "clipboard-write"], new() { Origin = Origin });
        var page = await context.NewPageAsync();
        var session = new PageSession(context, page, chromium);
        await session.ReloadAsync();
        return session;
    }

    public async Task ReloadAsync()
    {
        await page.GotoAsync($"{Origin}/");
        await page.EvaluateAsync("""
            () => {
              window.seen = { drop: [], status: [] };
              const watch = (id, list) => new MutationObserver(() => list.push(document.getElementById(id).textContent))
                .observe(document.getElementById(id), { childList: true, characterData: true, subtree: true });
              watch('drop-title', seen.drop);
              watch('status', seen.status);
            }
            """);
    }

    public Task WaitReadyAsync() => WaitReadyAsync(ModelLoad);

    public Task WaitReadyAsync(TimeSpan timeout) =>
        page.WaitForFunctionAsync("() => document.getElementById('status').textContent.startsWith('Ready')", null,
            new() { Timeout = (float)timeout.TotalMilliseconds });

    public async Task<string> TextAsync(string id) => await page.Locator($"#{id}").TextContentAsync() ?? "";

    public async Task DropAsync(string path)
    {
        await page.EvaluateAsync("() => { seen.drop.length = 0; }");
        await page.EvaluateAsync("""
            ([name, data]) => {
              const bytes = Uint8Array.from(atob(data), c => c.charCodeAt(0));
              const transfer = new DataTransfer();
              transfer.items.add(new File([bytes], name, { type: 'audio/wav' }));
              const drop = document.getElementById('drop');
              for (const type of ['dragover', 'drop'])
                drop.dispatchEvent(new DragEvent(type, { dataTransfer: transfer, bubbles: true, cancelable: true }));
            }
            """, new object[] { Path.GetFileName(path), Convert.ToBase64String(await File.ReadAllBytesAsync(path)) });
    }

    public Task WaitTranscribedAsync(string name) => page.WaitForFunctionAsync("""
        name => {
          const at = seen.drop.lastIndexOf(`Transcribing ${name}…`);
          return at >= 0 && seen.drop.slice(at + 1).includes('Drop a WAV file here');
        }
        """, name);

    public async Task<string[]> SeenAsync(string what) =>
        (await page.EvaluateAsync<JsonElement>($"() => seen['{what}']")).EnumerateArray().Select(item => item.GetString() ?? "").ToArray();

    public async Task<string?> ErrorAsync() =>
        await page.Locator("#error-box").IsVisibleAsync() ? await TextAsync("error-text") : null;

    public Task<string> ClipboardAsync() => page.EvaluateAsync<string>("() => navigator.clipboard.readText()");

    public async ValueTask DisposeAsync() => await context.CloseAsync();
}
