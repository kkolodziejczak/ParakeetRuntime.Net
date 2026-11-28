using ParakeetRuntime.Net.Transcription.Gpu.Direct3D;

namespace ParakeetRuntime.Net.Transcription.Gpu.Encoder;

internal sealed class AudioBuffers : IDisposable
{
    private readonly OwnedGpuBuffers owned;

    public int Capacity { get; }
    public GpuBuffer Samples { get; }
    public GpuBuffer Upload { get; }

    private AudioBuffers(OwnedGpuBuffers owned, D3D12Device gpu, int capacity)
    {
        this.owned = owned;
        Capacity = capacity;
        ulong bytes = (ulong)capacity * sizeof(float);
        Samples = owned.Add(gpu.CreateDefaultBuffer(bytes, allowUav: false));
        Upload = owned.Add(gpu.CreateUploadBuffer(bytes));
    }

    public static AudioBuffers Allocate(D3D12Device gpu, int capacity) =>
        OwnedGpuBuffers.AllOrNone(owned => new AudioBuffers(owned, gpu, capacity));

    public void Dispose() => owned.Dispose();
}
