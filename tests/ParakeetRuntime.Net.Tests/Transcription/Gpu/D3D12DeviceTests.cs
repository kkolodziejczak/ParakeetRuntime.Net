using ParakeetRuntime.Net.Tests.Conditions;
using ParakeetRuntime.Net.Transcription.Gpu.Direct3D;
using static ParakeetRuntime.Net.Transcription.Gpu.Direct3D.D3D12Native;

namespace ParakeetRuntime.Net.Tests.Transcription.Gpu;

[Collection(nameof(OneGpuTestAtATime))]
public sealed class D3D12DeviceTests
{
    [Fact]
    public void Gpu_device_initialization_failure_returns_null_instead_of_throwing()
    {
        using var gpu = D3D12Device.TryCreate(minimumMemoryBytes: long.MaxValue);
        Assert.Null(gpu);
        using var missing = D3D12Device.TryCreate(adapterNameFilter: "__nonexistent_gpu_adapter__");
        Assert.Null(missing);
    }

    [GpuFact]
    public void An_integrated_gpu_is_used_only_when_allowed()
    {
        int checkedAdapters = 0;
        foreach (var adapter in GpuTestSupport.Adapters)
        {
            using var allowed = D3D12Device.TryCreate(adapterNameFilter: adapter.Name, integratedGpuAllowed: true);
            if (allowed is null)
                continue;
            checkedAdapters++;
            using var notAllowed = D3D12Device.TryCreate(adapterNameFilter: adapter.Name, integratedGpuAllowed: false);
            Assert.Equal(allowed.IsIntegrated, notAllowed is null);
            if (IsAnIntelIntegratedGpuName(adapter.Name))
                Assert.True(allowed.IsIntegrated, $"{adapter.Name} is an integrated GPU.");
        }
        Assert.True(checkedAdapters > 0, "Expected at least one D3D12 device.");
    }

    private static bool IsAnIntelIntegratedGpuName(string name) =>
        name.Contains("Intel", StringComparison.OrdinalIgnoreCase) &&
        (name.Contains("UHD", StringComparison.OrdinalIgnoreCase) || name.Contains("Iris", StringComparison.OrdinalIgnoreCase));

    [GpuFact]
    public void Timed_operations_add_up_per_operation_across_submits()
    {
        GpuTestSupport.ForEachHardwareAdapter(gpu =>
        {
            var times = gpu.TimeEveryOperation();
            if (times is null)
                return;
            const ulong SixtyFourMegabytes = 64UL << 20;
            using var source = gpu.CreateDefaultBuffer(SixtyFourMegabytes, allowUav: false);
            using var destination = gpu.CreateDefaultBuffer(SixtyFourMegabytes, allowUav: false);
            for (int submit = 0; submit < 2; submit++)
            {
                gpu.BeginCommands();
                gpu.MarkOperationEnd("nothing");
                gpu.Transition(source, D3D12_RESOURCE_STATE_COPY_SOURCE);
                gpu.Transition(destination, D3D12_RESOURCE_STATE_COPY_DEST);
                CopyBufferRegion(gpu.CommandList, destination.Resource, 0, source.Resource, 0, SixtyFourMegabytes);
                gpu.MarkOperationEnd("copy");
                gpu.ExecuteAndWait();
            }
            var totals = times.Totals.ToDictionary(t => t.Operation);
            Assert.Equal(["copy", "nothing"], totals.Keys.Order());
            Assert.All(totals.Values, t => Assert.Equal(2, t.Count));
            Assert.True(totals["copy"].Milliseconds > totals["nothing"].Milliseconds);
            times.Clear();
            Assert.Empty(times.Totals);
        });
    }
}
