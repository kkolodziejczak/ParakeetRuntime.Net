using System.Diagnostics;
using System.Runtime.Intrinsics.X86;
using ParakeetRuntime.Net.Transcription;
using ParakeetRuntime.Net.Transcription.Cpu.Kernels;
using ParakeetRuntime.Net.Transcription.Gpu.Direct3D;

namespace ParakeetRuntime.Net.Cli.Benchmarks.Corpus;

internal sealed class LocalEngine(ParakeetModel model, Int8Path int8Path, bool cutAtQuietestPoints, GpuOperationTimes? gpuOperationTimes = null) : IBenchEngine
{
    private double gpuEncoderMs, gpuDecoderMs;

    public static LocalEngine Load(string path, string device, Int8Path int8Path, bool cutAtQuietestPoints, bool timeGpuOperations) => device == "cpu"
        ? LoadOnCpu(path, int8Path, cutAtQuietestPoints, timeGpuOperations)
        : LoadOnGpu(path, device, int8Path, cutAtQuietestPoints, timeGpuOperations);

    private static LocalEngine LoadOnCpu(string path, Int8Path int8Path, bool cutAtQuietestPoints, bool timeGpuOperations)
    {
        if (timeGpuOperations)
            throw new ArgumentException("--gpu-operations needs --device gpu or gpu:<adapter>.");
        return new LocalEngine(new ParakeetModel(path, int8Path), int8Path, cutAtQuietestPoints);
    }

    private static LocalEngine LoadOnGpu(string path, string device, Int8Path int8Path, bool cutAtQuietestPoints, bool timeGpuOperations)
    {
        if (device != "gpu" && !device.StartsWith("gpu:", StringComparison.Ordinal))
            throw new ArgumentException($"ParakeetRuntime.Net's --device is cpu, gpu or gpu:<adapter>, not {device}.");
        var model = new ParakeetModel(path, allowGpu: true, device == "gpu" ? null : device["gpu:".Length..]);
        if (!model.IsUsingGpu)
        {
            model.Dispose();
            throw new InvalidOperationException($"No usable GPU matched {device}; see --list-gpus.");
        }
        return new LocalEngine(model, int8Path, cutAtQuietestPoints, timeGpuOperations ? TimestampsAfterEveryOperation(model) : null);
    }

    private static GpuOperationTimes TimestampsAfterEveryOperation(ParakeetModel model)
    {
        if (model.TimeEveryGpuOperation() is { } operationTimes)
            return operationTimes;
        model.Dispose();
        throw new InvalidOperationException($"{model.BackendName} has no GPU timestamps, so --gpu-operations can't time it.");
    }

    public string Product => "ParakeetRuntime.Net";

    public string Name => model.IsUsingGpu
        ? $"ParakeetRuntime.Net {model.BackendName}"
        : $"ParakeetRuntime.Net CPU, int8 path {int8Path} (AVX2 {Avx2.IsSupported}, AVX-VNNI {AvxVnni.IsSupported}, AVX-VNNI-INT8 {AvxVnniInt8.IsSupported}), {KernelThreads.Count} threads, {Environment.ProcessorCount} processors";

    public int ProcessId => Environment.ProcessId;

    public long WorkingSetMegabytes => Environment.WorkingSet >> 20;

    public long PeakWorkingSetMegabytes => Process.GetCurrentProcess().PeakWorkingSet64 >> 20;

    public Task<string> TranscribeAsync(Clip clip, float[] samples) => Task.FromResult(cutAtQuietestPoints
        ? QuietestPointCutter.TranscribeInPieces(samples, TranscribeInOneCall, CancellationToken.None)
        : TranscribeInOneCall(samples));

    private string TranscribeInOneCall(float[] samples)
    {
        var ranOnTheGpu = model.IsUsingGpu;
        var text = model.Transcribe(samples, out var profile);
        if (ranOnTheGpu && !model.IsUsingGpu)
            throw new InvalidOperationException("The GPU was lost during the run and the model went on on the CPU; the timings would mix both.");
        if (model.IsUsingGpu)
        {
            gpuEncoderMs += profile.EncoderMs;
            gpuDecoderMs += profile.DecodeMs;
        }
        return text;
    }

    public void ResetClock()
    {
        model.BenchmarkClock = new StageClock();
        gpuEncoderMs = gpuDecoderMs = 0;
        gpuOperationTimes?.Clear();
    }

    public IEnumerable<string> StageReport() => StageLines().Concat(GpuOperationLines());

    private IEnumerable<string> StageLines()
    {
        var totals = model.IsUsingGpu
            ? [("encoder", TimeSpan.FromMilliseconds(gpuEncoderMs)), ("decoder", TimeSpan.FromMilliseconds(gpuDecoderMs))]
            : model.BenchmarkClock!.Totals.ToList();
        var all = totals.Sum(stage => stage.Item2.TotalSeconds);
        return totals.Select(stage => $"  {stage.Item1,-14} {stage.Item2.TotalSeconds,7:0.00} s  {100 * stage.Item2.TotalSeconds / all,5:0.0}%");
    }

    private IEnumerable<string> GpuOperationLines()
    {
        if (gpuOperationTimes is null)
            return [];
        var timed = gpuOperationTimes.Totals.ToList();
        var gpuMs = timed.Sum(operation => operation.Milliseconds);
        if (gpuMs <= 0)
            return ["  GPU time per operation: nothing was timed."];
        var missed = gpuOperationTimes.MissedOperations > 0 ? $", {gpuOperationTimes.MissedOperations:N0} operations after the last timestamp slot not timed" : "";
        return timed.Select(operation => $"    {operation.Operation,-30} {operation.Milliseconds / 1000,7:0.00} s  {100 * operation.Milliseconds / gpuMs,5:0.0}%  {operation.Count,8:N0} times, {1000 * operation.Milliseconds / operation.Count,8:0.0} us each")
            .Prepend($"  GPU time per operation, all passes, {gpuMs / 1000:0.00} s{missed}:");
    }

    public ValueTask DisposeAsync()
    {
        model.Dispose();
        return ValueTask.CompletedTask;
    }
}
