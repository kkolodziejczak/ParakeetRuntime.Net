using System.Globalization;
using ParakeetRuntime.Net.Transcription.Gpu.Direct3D;

namespace ParakeetRuntime.Net.Cli.Benchmarks;

internal static class GpuList
{
    public static int Run()
    {
        CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
        var adapters = D3D12Device.EnumerateAdapters();
        if (adapters.Count == 0)
            Console.WriteLine("No DXGI adapters detected.");
        for (var i = 0; i < adapters.Count; i++)
        {
            var a = adapters[i];
            Console.WriteLine($"[{i}] {a.Name} | dedicated={a.DedicatedVideoMemoryBytes >> 20} MB | shared={a.SharedSystemMemoryBytes >> 20} MB | " +
                              $"budget={a.MemoryBudgetBytes >> 20} MB | software={a.IsSoftware} | eligible={a.MeetsMinimumMemory}");
        }
        return 0;
    }
}
