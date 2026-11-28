using System.Runtime.CompilerServices;
using ParakeetRuntime.Net.Models;
using ParakeetRuntime.Net.Tests.Transcription.Gpu;
using ParakeetRuntime.Net.Transcription.Gpu.Direct3D;
using ParakeetRuntime.Net.Transcription;

namespace ParakeetRuntime.Net.Tests.Transcription;

internal sealed class InstalledModelFactAttribute : FactAttribute
{
    public InstalledModelFactAttribute()
    {
        if (!SpeechModel.Default().IsInstalled)
            Skip = "The speech model is not installed on this machine.";
    }
}

internal sealed class InstalledModelAndGpuFactAttribute : FactAttribute
{
    public InstalledModelAndGpuFactAttribute()
    {
        if (!SpeechModel.Default().IsInstalled)
            Skip = "The speech model is not installed on this machine.";
        else if (!GpuTestSupport.HasDiscreteGpu)
            Skip = "No eligible discrete D3D12 GPU available on this machine.";
    }
}

public sealed class SpeechEngineTests
{
    [InstalledModelFact]
    public async Task An_engine_told_not_to_use_the_GPU_runs_on_the_CPU_and_says_so()
    {
        using var engine = await SpeechEngine.LoadAsync(SpeechModel.Default(), new SpeechEngineOptions(UseGpu: false));

        Assert.False(engine.IsUsingGpu);
        Assert.StartsWith("CPU", engine.Backend);
    }

    [InstalledModelFact]
    public async Task An_engine_loaded_with_defaults_never_runs_on_an_integrated_gpu()
    {
        using var engine = await SpeechEngine.LoadAsync(SpeechModel.Default());

        if (engine.IsUsingGpu)
        {
            using var sameAdapter = D3D12Device.TryCreate(adapterNameFilter: engine.Backend["GPU: ".Length..].Split(" (")[0], integratedGpuAllowed: false);
            Assert.NotNull(sameAdapter);
        }
    }

    [InstalledModelFact]
    public async Task An_engine_runs_on_an_integrated_gpu_when_the_caller_names_it()
    {
        foreach (var adapter in GpuTestSupport.Adapters)
        {
            using var device = D3D12Device.TryCreate(adapterNameFilter: adapter.Name);
            if (device is not { IsIntegrated: true })
                continue;
            device.Dispose();
            using var engine = await SpeechEngine.LoadAsync(SpeechModel.Default(), new SpeechEngineOptions(GpuNameContains: adapter.Name));
            Assert.True(engine.IsUsingGpu);
            Assert.Contains(adapter.Name, engine.Backend);
        }
    }

    [InstalledModelAndGpuFact]
    public async Task An_engine_loaded_with_defaults_uses_a_GPU_and_names_it()
    {
        using var engine = await SpeechEngine.LoadAsync(SpeechModel.Default());

        Assert.True(engine.IsUsingGpu);
        Assert.StartsWith("GPU: ", engine.Backend);
    }

    [InstalledModelFact]
    public async Task An_engine_asked_for_a_GPU_no_adapter_matches_falls_back_to_the_CPU()
    {
        using var engine = await SpeechEngine.LoadAsync(SpeechModel.Default(), new SpeechEngineOptions(GpuNameContains: "no adapter is called this"));

        Assert.False(engine.IsUsingGpu);
        Assert.StartsWith("CPU", engine.Backend);
    }

    [InstalledModelFact]
    public void A_disposed_engine_no_longer_holds_the_model_even_while_the_engine_is_still_referenced()
    {
        var (engine, model) = LoadOnCpuInItsOwnFrameSoNoTestLocalKeepsTheModel();

        engine.Dispose();
        GC.Collect();
        GC.WaitForPendingFinalizers();
        GC.Collect();

        Assert.False(model.IsAlive);
        GC.KeepAlive(engine);
    }

    [InstalledModelFact]
    public async Task A_disposed_engine_refuses_to_transcribe()
    {
        var (engine, _) = LoadOnCpuInItsOwnFrameSoNoTestLocalKeepsTheModel();

        engine.Dispose();

        await Assert.ThrowsAsync<ObjectDisposedException>(() => engine.TranscribeAsync(new float[16_000]));
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static (SpeechEngine Engine, WeakReference Model) LoadOnCpuInItsOwnFrameSoNoTestLocalKeepsTheModel()
    {
        var model = new ParakeetModel(SpeechModel.Default().Path, allowGpu: false);
        return (new SpeechEngine(model), new WeakReference(model));
    }
}

[CollectionDefinition(nameof(AloneSoOtherTestsDoNotMoveTheManagedHeap), DisableParallelization = true)]
public sealed class AloneSoOtherTestsDoNotMoveTheManagedHeap;

[Collection(nameof(AloneSoOtherTestsDoNotMoveTheManagedHeap))]
public sealed class SpeechEngineMemoryTests
{
    private const long MoreThanHalfOfTheCpuWeights = 400L << 20;

    [InstalledModelFact]
    public async Task Disposing_returns_the_cpu_weights_even_while_something_still_references_the_model()
    {
        var model = new ParakeetModel(SpeechModel.Default().Path, allowGpu: false);
        var engine = new SpeechEngine(model);
        await engine.TranscribeAsync(new float[16_000]);
        var whileLoaded = GC.GetTotalMemory(forceFullCollection: true);

        engine.Dispose();

        Assert.True(whileLoaded - GC.GetTotalMemory(forceFullCollection: true) > MoreThanHalfOfTheCpuWeights);
        GC.KeepAlive(model);
    }

    [InstalledModelFact]
    public void A_cpu_transcription_after_the_first_reuses_its_buffers_instead_of_allocating_them()
    {
        using var model = new ParakeetModel(SpeechModel.Default().Path, allowGpu: false);
        var tenSeconds = Noise(seconds: 10, seed: 1);
        model.Transcribe(tenSeconds);

        var before = GC.GetTotalAllocatedBytes(precise: true);
        model.Transcribe(tenSeconds);

        Assert.True(GC.GetTotalAllocatedBytes(precise: true) - before < 8L << 20);
    }

    [InstalledModelFact]
    public void A_cpu_model_reused_across_lengths_writes_what_a_fresh_model_writes_for_each_clip()
    {
        float[][] clips = [Noise(seconds: 12, seed: 2), Noise(seconds: 3, seed: 3), Noise(seconds: 19.5, seed: 4), Noise(seconds: 3, seed: 5)];
        using var reused = new ParakeetModel(SpeechModel.Default().Path, allowGpu: false);

        var reusedTexts = clips.Select(reused.Transcribe).ToArray();

        var freshTexts = clips.Select(clip =>
        {
            using var fresh = new ParakeetModel(SpeechModel.Default().Path, allowGpu: false);
            return fresh.Transcribe(clip);
        }).ToArray();
        Assert.Equal(freshTexts, reusedTexts);
    }

    private static float[] Noise(double seconds, int seed)
    {
        var random = new Random(seed);
        var samples = new float[(int)(seconds * 16_000)];
        for (var i = 0; i < samples.Length; i++)
            samples[i] = (float)(random.NextDouble() - 0.5) * 0.2f;
        return samples;
    }

    [InstalledModelAndGpuFact]
    public async Task A_gpu_load_leaves_no_managed_arrays_behind_for_an_app_that_waits_for_speech()
    {
        var beforeLoad = GC.GetTotalMemory(forceFullCollection: true);

        using var engine = await SpeechEngine.LoadAsync(SpeechModel.Default());

        Assert.True(GC.GetTotalMemory(forceFullCollection: false) - beforeLoad < 16L << 20);
    }
}
