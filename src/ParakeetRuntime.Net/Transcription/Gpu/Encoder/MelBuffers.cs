using ParakeetRuntime.Net.Transcription.Gpu.Direct3D;

namespace ParakeetRuntime.Net.Transcription.Gpu.Encoder;

internal sealed class MelBuffers : IDisposable
{
    private readonly OwnedGpuBuffers owned;

    public int Capacity { get; }
    public GpuBuffer Features { get; }
    public GpuBuffer FeaturesUpload { get; }
    public GpuBuffer SubsamplingA { get; }
    public GpuBuffer SubsamplingB { get; }

    private MelBuffers(OwnedGpuBuffers owned, D3D12Device gpu, int capacity, int melBins, int subsamplingChannels)
    {
        this.owned = owned;
        Capacity = capacity;
        var grid = SubsamplingGrid.Of(capacity, melBins);
        ulong featuresBytes = (ulong)capacity * (ulong)melBins * sizeof(float);
        Features = owned.Add(gpu.CreateDefaultBuffer(featuresBytes, allowUav: true));
        FeaturesUpload = owned.Add(gpu.CreateUploadBuffer(featuresBytes));
        SubsamplingA = owned.Add(gpu.CreateDefaultBuffer((ulong)grid.H1 * (ulong)grid.W1 * (ulong)subsamplingChannels * sizeof(float), allowUav: true));
        SubsamplingB = owned.Add(gpu.CreateDefaultBuffer((ulong)grid.H2 * (ulong)grid.W2 * (ulong)subsamplingChannels * sizeof(float), allowUav: true));
    }

    public static MelBuffers Allocate(D3D12Device gpu, int capacity, int melBins, int subsamplingChannels) =>
        OwnedGpuBuffers.AllOrNone(owned => new MelBuffers(owned, gpu, capacity, melBins, subsamplingChannels));

    public void Dispose() => owned.Dispose();
}
