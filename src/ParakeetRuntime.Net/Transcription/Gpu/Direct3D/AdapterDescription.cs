using static ParakeetRuntime.Net.Transcription.Gpu.Direct3D.D3D12Native;

namespace ParakeetRuntime.Net.Transcription.Gpu.Direct3D;

internal readonly unsafe record struct AdapterDescription(string Name, long DedicatedVideoMemoryBytes, long SharedSystemMemoryBytes, bool IsSoftware)
{
    public static bool TryRead(nint adapter, out AdapterDescription description)
    {
        DXGI_ADAPTER_DESC1 desc;
        if (GetDesc1(adapter, &desc) < 0)
        {
            description = default;
            return false;
        }
        description = new AdapterDescription(
            desc.GetDescription().Trim(), (long)desc.DedicatedVideoMemory, (long)desc.SharedSystemMemory,
            (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0);
        return true;
    }

    public static nint Adapter3Of(nint adapter)
    {
        nint adapter3 = 0;
        var adapter3Iid = IID_IDXGIAdapter3;
        return QueryInterface(adapter, &adapter3Iid, &adapter3) >= 0 ? adapter3 : 0;
    }

    public long AvailableMemoryBytes(nint adapter3)
    {
        long estimateForDedicatedOrSharedMemory = Math.Max(DedicatedVideoMemoryBytes, SharedSystemMemoryBytes);
        if (adapter3 == 0)
            return estimateForDedicatedOrSharedMemory;
        DXGI_QUERY_VIDEO_MEMORY_INFO memInfo;
        return QueryVideoMemoryInfo(adapter3, 0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &memInfo) >= 0 && memInfo.Budget > 0
            ? (long)memInfo.Budget
            : estimateForDedicatedOrSharedMemory;
    }
}
