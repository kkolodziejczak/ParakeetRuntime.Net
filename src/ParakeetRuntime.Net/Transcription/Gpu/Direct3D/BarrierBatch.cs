using static ParakeetRuntime.Net.Transcription.Gpu.Direct3D.D3D12Native;

namespace ParakeetRuntime.Net.Transcription.Gpu.Direct3D;

internal ref struct BarrierBatch(Span<D3D12_RESOURCE_BARRIER> slots)
{
    private readonly Span<D3D12_RESOURCE_BARRIER> slots = slots;
    private int count;

    public readonly ReadOnlySpan<D3D12_RESOURCE_BARRIER> Recorded => slots[..count];

    public void ToRead(GpuBuffer buffer) => ToState(buffer, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    public void ToState(GpuBuffer buffer, uint state)
    {
        if (D3D12Device.TryTransition(buffer, state, out var barrier))
            slots[count++] = barrier;
    }

    public void ToWrite(GpuBuffer buffer) => slots[count++] = D3D12Device.MakeUavBarrierOrTransition(buffer);
}
