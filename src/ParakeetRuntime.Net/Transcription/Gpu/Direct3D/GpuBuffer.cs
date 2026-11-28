using System.Runtime.InteropServices;
using static ParakeetRuntime.Net.Transcription.Gpu.Direct3D.D3D12Native;

namespace ParakeetRuntime.Net.Transcription.Gpu.Direct3D;

internal sealed unsafe class GpuBuffer : IDisposable
{
    public nint Resource { get; private set; }
    public ulong GpuAddress { get; }
    public ulong SizeBytes { get; }
    public uint CurrentState { get; set; }

    public GpuBuffer(nint resource, ulong sizeBytes, uint initialState)
    {
        Resource = resource;
        SizeBytes = sizeBytes;
        CurrentState = initialState;
        GpuAddress = GetGPUVirtualAddress(resource);
    }

    public void* Map(bool forRead = false)
    {
        void* ptr = null;
        D3D12_RANGE empty = default;
        var hr = D3D12Native.Map(Resource, 0, forRead ? null : &empty, &ptr);
        if (hr < 0)
            Marshal.ThrowExceptionForHR(hr);
        return ptr;
    }

    public void Unmap(bool wasWritten = true)
    {
        D3D12_RANGE empty = default;
        D3D12Native.Unmap(Resource, 0, wasWritten ? null : &empty);
    }

    public void Write(ReadOnlySpan<float> values)
    {
        values.CopyTo(new Span<float>((float*)Map(), values.Length));
        Unmap();
    }

    public void Dispose()
    {
        ReleaseResource();
        GC.SuppressFinalize(this);
    }

    ~GpuBuffer() => ReleaseResource();

    private void ReleaseResource()
    {
        if (Resource == 0)
            return;
        Release(Resource);
        Resource = 0;
    }
}
