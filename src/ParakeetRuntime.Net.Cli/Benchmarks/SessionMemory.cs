using System.Diagnostics;
using System.Globalization;
using NAudio.Wave;
using ParakeetRuntime.Net.AudioConversion;
using ParakeetRuntime.Net.Models;
using ParakeetRuntime.Net.Transcription;

namespace ParakeetRuntime.Net.Cli.Benchmarks;

internal static class SessionMemory
{
    public static async Task<int> RunAsync(string[] args)
    {
        CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
        var arguments = new BenchmarkArguments(args);
        var samples = ReadClip(arguments.Value("--session-memory") ?? throw new ArgumentException("Missing clip after --session-memory."));
        var onCpu = (arguments.Value("--device") ?? "gpu") == "cpu";
        var sessions = int.Parse(arguments.Value("--sessions") ?? "3");
        var idleSeconds = int.Parse(arguments.Value("--idle-seconds") ?? "10");
        var model = SpeechModel.Default();

        Report("before the first session");
        var finished = new List<SpeechEngine>();
        for (var session = 1; session <= sessions; session++)
            finished.Add(await RunSessionAsync(session, samples, onCpu, model, idleSeconds));
        GC.KeepAlive(finished);
        return 0;
    }

    private static float[] ReadClip(string path)
    {
        using var reader = new WaveFileReader(path);
        if (reader.WaveFormat.SampleRate != Wav.SampleRate || reader.WaveFormat.Channels != 1)
            throw new InvalidDataException($"{path} is not 16 kHz mono.");
        var samples = new float[reader.SampleCount];
        var read = reader.ToSampleProvider().Read(samples, 0, samples.Length);
        return samples[..read];
    }

    private static void Report(string moment)
    {
        using var process = Process.GetCurrentProcess();
        var (dedicated, shared) = GpuMemory.Read(process.Id);
        var gc = GC.GetGCMemoryInfo();
        Console.WriteLine($"{moment,-28} private {process.PrivateMemorySize64 >> 20,6:N0} MB  working set {process.WorkingSet64 >> 20,6:N0} MB  " +
                          $"GC heap {gc.HeapSizeBytes >> 20,5:N0} MB (committed {gc.TotalCommittedBytes >> 20,5:N0} MB)  " +
                          $"GPU dedicated {dedicated >> 20,5:N0} MB, shared {shared >> 20,5:N0} MB  gen2 GCs {GC.CollectionCount(2)}");
    }

    private static async Task<SpeechEngine> RunSessionAsync(int session, float[] samples, bool onCpu, SpeechModel model, int idleSeconds)
    {
        var engine = onCpu
            ? new SpeechEngine(new ParakeetModel(model.Path, allowGpu: false))
            : await SpeechEngine.LoadAsync(model);
        await engine.TranscribeAsync(samples);
        Report($"session {session} running");
        var dispose = Stopwatch.StartNew();
        engine.Dispose();
        Console.WriteLine($"session {session} disposed in {dispose.Elapsed.TotalMilliseconds:N0} ms");
        await WatchIdleAsync(session, idleSeconds);
        return engine;
    }

    private static async Task WatchIdleAsync(int session, int idleSeconds)
    {
        for (var second = 0; second <= idleSeconds; second++)
        {
            if (second is 0 or 1 or 5 || second == idleSeconds)
                Report($"session {session} ended +{second,2} s");
            await Task.Delay(1000);
        }
    }
}
