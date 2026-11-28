using ParakeetRuntime.Net.Transcription.Gpu.Direct3D;

namespace ParakeetRuntime.Net.Transcription.Gpu.Weights;

internal sealed unsafe class Q8StagingPair
{
    public GpuBuffer Quants { get; }
    public GpuBuffer Scales { get; }
    public byte* QuantsAt { get; }
    public byte* ScalesAt { get; }

    private Q8StagingPair(GpuBuffer quants, GpuBuffer scales)
    {
        Quants = quants;
        Scales = scales;
        QuantsAt = (byte*)quants.Map();
        ScalesAt = (byte*)scales.Map();
    }

    public static Q8StagingPair Create(D3D12Device gpu, OwnedGpuBuffers owner, ulong quantBytes, ulong scaleBytes)
    {
        var quants = owner.Add(gpu.CreateUploadBuffer(quantBytes));
        var scales = owner.Add(gpu.CreateUploadBuffer(scaleBytes));
        return new Q8StagingPair(quants, scales);
    }
}
