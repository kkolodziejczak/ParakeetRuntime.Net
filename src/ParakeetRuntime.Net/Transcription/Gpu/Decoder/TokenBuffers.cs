using ParakeetRuntime.Net.Transcription.Gpu.Direct3D;

namespace ParakeetRuntime.Net.Transcription.Gpu.Decoder;

internal sealed class TokenBuffers : IDisposable
{
    public const int WordsPerToken = 3;
    public const ulong BytesPerToken = WordsPerToken * sizeof(uint);

    private readonly OwnedGpuBuffers owned;

    public int Capacity { get; }
    public GpuBuffer Tokens { get; }
    public GpuBuffer Readback { get; }

    private TokenBuffers(OwnedGpuBuffers owned, D3D12Device gpu, int capacity)
    {
        this.owned = owned;
        Capacity = capacity;
        ulong bytes = (ulong)capacity * BytesPerToken;
        Tokens = owned.Add(gpu.CreateDefaultBuffer(bytes, allowUav: true));
        Readback = owned.Add(gpu.CreateReadbackBuffer(bytes));
    }

    public static TokenBuffers Allocate(D3D12Device gpu, int capacity) =>
        OwnedGpuBuffers.AllOrNone(owned => new TokenBuffers(owned, gpu, capacity));

    public void Dispose() => owned.Dispose();
}
