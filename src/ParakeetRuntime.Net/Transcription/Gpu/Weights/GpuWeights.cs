using ParakeetRuntime.Net.Transcription.Gpu.Direct3D;

namespace ParakeetRuntime.Net.Transcription.Gpu.Weights;

internal sealed class GpuWeights : IDisposable
{
    private readonly OwnedGpuBuffers owned;

    public GpuBuffer Quants { get; }
    public GpuBuffer Scales { get; }
    public GpuBuffer Floats { get; }

    private GpuWeights(OwnedGpuBuffers owned, D3D12Device gpu, GpuWeightBytes bytes)
    {
        this.owned = owned;
        Quants = owned.Add(gpu.CreateDefaultBuffer(bytes.Quants, allowUav: false));
        Scales = owned.Add(gpu.CreateDefaultBuffer(bytes.Scales, allowUav: false));
        Floats = owned.Add(gpu.CreateDefaultBuffer(bytes.Floats, allowUav: false));
    }

    public static GpuWeights Allocate(D3D12Device gpu, GpuWeightBytes bytes) =>
        OwnedGpuBuffers.AllOrNone(owned => new GpuWeights(owned, gpu, bytes));

    public void BindQ8(D3D12Device gpu, in GpuQ8Weight weight)
    {
        gpu.SetSrv(1, Quants, weight.QByteOffset);
        gpu.SetSrv(2, Scales, weight.DByteOffset);
        gpu.SetSrv(3, Floats, weight.BiasByteOffset);
    }

    public void Dispose() => owned.Dispose();
}
