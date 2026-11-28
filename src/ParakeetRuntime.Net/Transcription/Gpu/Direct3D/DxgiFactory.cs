using static ParakeetRuntime.Net.Transcription.Gpu.Direct3D.D3D12Native;

namespace ParakeetRuntime.Net.Transcription.Gpu.Direct3D;

internal sealed unsafe class DxgiFactory : IDisposable
{
    private nint factory;
    private nint factory6;

    private DxgiFactory(nint factory, nint factory6)
    {
        this.factory = factory;
        this.factory6 = factory6;
    }

    public static DxgiFactory? TryCreate()
    {
        var factoryIid = IID_IDXGIFactory1;
        nint factory = 0;
        if (CreateDXGIFactory1(&factoryIid, &factory) < 0 || factory == 0)
            return null;
        nint factory6 = 0;
        var factory6Iid = IID_IDXGIFactory6;
        QueryInterface(factory, &factory6Iid, &factory6);
        return new DxgiFactory(factory, factory6);
    }

    public nint AdapterAt(uint index)
    {
        nint candidate = 0;
        int hr = factory6 != 0 ? HighPerformanceFirst(index, &candidate) : EnumAdapters1(factory, index, &candidate);
        return hr == DXGI_ERROR_NOT_FOUND || hr < 0 ? 0 : candidate;
    }

    private int HighPerformanceFirst(uint index, nint* candidate)
    {
        var adapter1Iid = IID_IDXGIAdapter1;
        return EnumAdapterByGpuPreference(factory6, index, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, &adapter1Iid, candidate);
    }

    public void Dispose()
    {
        SafeRelease(ref factory6);
        SafeRelease(ref factory);
    }
}
