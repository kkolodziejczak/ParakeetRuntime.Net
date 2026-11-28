namespace ParakeetRuntime.Net.Transcription.Gpu.Direct3D;

internal sealed class OwnedGpuBuffers : IDisposable
{
    private readonly List<GpuBuffer> buffers = [];

    public static T AllOrNone<T>(Func<OwnedGpuBuffers, T> create)
    {
        var owned = new OwnedGpuBuffers();
        try
        {
            return create(owned);
        }
        catch
        {
            owned.Dispose();
            throw;
        }
    }

    public GpuBuffer Add(GpuBuffer buffer)
    {
        buffers.Add(buffer);
        return buffer;
    }

    public void Dispose()
    {
        for (int i = buffers.Count - 1; i >= 0; i--)
            buffers[i].Dispose();
        buffers.Clear();
    }
}
