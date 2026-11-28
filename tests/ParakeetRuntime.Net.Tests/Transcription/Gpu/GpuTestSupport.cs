using ParakeetRuntime.Net.Transcription.Gpu.Direct3D;

namespace ParakeetRuntime.Net.Tests.Transcription.Gpu;

[CollectionDefinition(nameof(OneGpuTestAtATime), DisableParallelization = true)]
public sealed class OneGpuTestAtATime;

internal static class GpuTestSupport
{
    private static readonly Lazy<List<GpuAdapterInfo>> EligibleAdapters = new(() =>
        D3D12Device.EnumerateAdapters().Where(a => a.MeetsMinimumMemory).ToList());

    private static readonly Lazy<bool> AnyDiscreteGpu = new(() => EligibleAdapters.Value.Any(adapter =>
    {
        using var gpu = D3D12Device.TryCreate(adapterNameFilter: adapter.Name, integratedGpuAllowed: false);
        return gpu is not null;
    }));

    public static bool HasHardwareGpu => EligibleAdapters.Value.Count > 0;

    public static bool HasDiscreteGpu => AnyDiscreteGpu.Value;

    public static IReadOnlyList<GpuAdapterInfo> Adapters => EligibleAdapters.Value;

    public static void ForEachHardwareAdapter(Action<D3D12Device> run)
    {
        int ran = 0;
        foreach (var adapter in EligibleAdapters.Value)
        {
            using var gpu = D3D12Device.TryCreate(adapterNameFilter: adapter.Name);
            if (gpu is null)
                continue;
            ran++;
            run(gpu);
        }
        Assert.True(ran > 0, "Expected at least one eligible hardware D3D12 adapter.");
    }
}
