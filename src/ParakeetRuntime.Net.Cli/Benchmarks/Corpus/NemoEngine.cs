using System.Diagnostics;
using System.Net.Sockets;
using System.Net;
using System.Text.Json;

namespace ParakeetRuntime.Net.Cli.Benchmarks.Corpus;

internal sealed class NemoEngine(Process process, HttpClient http, string device) : IBenchEngine
{
    public static async Task<NemoEngine> StartAsync(string executable, string model, string device, nint affinity)
    {
        var port = FreePort();
        var process = Process.Start(new ProcessStartInfo(executable,
            ["serve", "--host", "127.0.0.1", "--port", port.ToString(), "--threads", "1", "--no-ui", "--asr-model", model, "--device", device])
        {
            RedirectStandardOutput = true,
            RedirectStandardError = true,
        })!;
        process.ProcessorAffinity = affinity;
        process.OutputDataReceived += (_, _) => { };
        process.ErrorDataReceived += (_, _) => { };
        process.BeginOutputReadLine();
        process.BeginErrorReadLine();
        var http = new HttpClient { BaseAddress = new Uri($"http://127.0.0.1:{port}"), Timeout = TimeSpan.FromMinutes(5) };
        var engine = new NemoEngine(process, http, device);
        for (var watch = Stopwatch.StartNew(); watch.Elapsed < TimeSpan.FromMinutes(2) && !process.HasExited; await Task.Delay(50))
        {
            try
            {
                if ((await http.GetAsync("/ready")).IsSuccessStatusCode)
                    return engine;
            }
            catch (Exception exception) when (exception is HttpRequestException or TaskCanceledException)
            {
            }
        }
        await engine.DisposeAsync();
        throw new TimeoutException("NeMo-Speech.cpp did not get ready within 2 minutes.");
    }

    private static int FreePort()
    {
        using var listener = new TcpListener(IPAddress.Loopback, 0);
        listener.Start();
        return ((IPEndPoint)listener.LocalEndpoint).Port;
    }

    public string Product => "NeMo-Speech.cpp";

    public string Name => $"NeMo-Speech.cpp serve, {device}";

    public int ProcessId => process.Id;

    public long WorkingSetMegabytes { get { process.Refresh(); return process.WorkingSet64 >> 20; } }

    public long PeakWorkingSetMegabytes { get { process.Refresh(); return process.PeakWorkingSet64 >> 20; } }

    public async Task<string> TranscribeAsync(Clip clip, float[] samples)
    {
        using var form = new MultipartFormDataContent
        {
            { new ByteArrayContent(await File.ReadAllBytesAsync(clip.Path)) { Headers = { ContentType = new("audio/wav") } }, "file", "u.wav" },
            { new StringContent("json"), "response_format" },
            { new StringContent("true"), "automatic_punctuation" },
        };
        using var response = await http.PostAsync("/v1/audio/transcriptions", form);
        response.EnsureSuccessStatusCode();
        using var json = JsonDocument.Parse(await response.Content.ReadAsStringAsync());
        return json.RootElement.GetProperty("text").GetString()!.Trim();
    }

    public void ResetClock() { }

    public IEnumerable<string> StageReport() => [];

    public ValueTask DisposeAsync()
    {
        http.Dispose();
        process.Kill(entireProcessTree: true);
        process.WaitForExit(10_000);
        process.Dispose();
        return ValueTask.CompletedTask;
    }
}
