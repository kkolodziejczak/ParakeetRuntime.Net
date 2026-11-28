using static ParakeetRuntime.Net.Transcription.Gpu.Direct3D.D3D12Native;

namespace ParakeetRuntime.Net.Transcription.Gpu.Direct3D;

internal readonly record struct GpuAdapterInfo(
    string Name,
    long DedicatedVideoMemoryBytes,
    long SharedSystemMemoryBytes,
    long MemoryBudgetBytes,
    bool IsSoftware,
    bool MeetsMinimumMemory)
{
    public static GpuAdapterInfo? Of(nint adapter, long minimumMemoryBytes)
    {
        if (!AdapterDescription.TryRead(adapter, out var description))
            return null;
        nint adapter3 = AdapterDescription.Adapter3Of(adapter);
        long budget;
        try
        {
            budget = description.AvailableMemoryBytes(adapter3);
        }
        finally
        {
            SafeRelease(ref adapter3);
        }
        return new GpuAdapterInfo(
            description.Name, description.DedicatedVideoMemoryBytes, description.SharedSystemMemoryBytes, budget,
            description.IsSoftware, !description.IsSoftware && budget >= minimumMemoryBytes);
    }
}
