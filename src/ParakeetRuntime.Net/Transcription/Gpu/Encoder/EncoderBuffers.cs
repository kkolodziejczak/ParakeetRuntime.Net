using ParakeetRuntime.Net.Transcription.Gpu.Direct3D;
using ParakeetRuntime.Net.Transcription.ModelFile;

namespace ParakeetRuntime.Net.Transcription.Gpu.Encoder;

internal sealed class EncoderBuffers : IDisposable
{
    private readonly OwnedGpuBuffers owned;

    public int Capacity { get; }
    public GpuBuffer X { get; }
    public GpuBuffer A { get; }
    public GpuBuffer B { get; }
    public GpuBuffer Wide { get; }
    public GpuBuffer EncoderProjection { get; }

    private EncoderBuffers(OwnedGpuBuffers owned, D3D12Device gpu, int capacity, ModelShape shape, int subsampledWidth, int jointWidth)
    {
        this.owned = owned;
        Capacity = capacity;
        ulong frameBytes = (ulong)capacity * (ulong)shape.Width * sizeof(float);
        ulong positionBytes = (ulong)(2 * capacity - 1) * (ulong)shape.Width * sizeof(float);
        int widest = Math.Max(Math.Max(shape.FeedForward, 3 * shape.Width), subsampledWidth);
        X = owned.Add(gpu.CreateDefaultBuffer(frameBytes, allowUav: true));
        A = owned.Add(gpu.CreateDefaultBuffer(frameBytes, allowUav: true));
        B = owned.Add(gpu.CreateDefaultBuffer(Math.Max(frameBytes, positionBytes), allowUav: true));
        Wide = owned.Add(gpu.CreateDefaultBuffer((ulong)capacity * (ulong)widest * sizeof(float), allowUav: true));
        EncoderProjection = owned.Add(gpu.CreateDefaultBuffer((ulong)capacity * (ulong)jointWidth * sizeof(float), allowUav: true));
    }

    public static EncoderBuffers Allocate(D3D12Device gpu, int capacity, ModelShape shape, int subsampledWidth, int jointWidth) =>
        OwnedGpuBuffers.AllOrNone(owned => new EncoderBuffers(owned, gpu, capacity, shape, subsampledWidth, jointWidth));

    public void Dispose() => owned.Dispose();
}
