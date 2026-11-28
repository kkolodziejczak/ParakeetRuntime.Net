using ParakeetRuntime.Net.Transcription.Gpu.Direct3D;
using ParakeetRuntime.Net.Transcription.ModelFile;

namespace ParakeetRuntime.Net.Transcription.Gpu.Decoder;

internal sealed class DecoderStateBuffers : IDisposable
{
    public const int LstmHiddenPingPongSlots = 2;
    private const ulong SmallestBufferBytes = 256;

    private readonly OwnedGpuBuffers owned;

    public GpuBuffer[] Hidden { get; }
    public GpuBuffer[] Cell { get; }
    public GpuBuffer PredictionProjection { get; }
    public GpuBuffer Logits { get; }
    public GpuBuffer State { get; }
    public GpuBuffer StateReadback { get; }
    public GpuBuffer TimestampReadback { get; }

    private DecoderStateBuffers(OwnedGpuBuffers owned, D3D12Device gpu, ModelShape shape, int jointWidth)
    {
        this.owned = owned;
        ulong hiddenBytes = (ulong)shape.PredictionHidden * sizeof(float);
        Hidden = new GpuBuffer[shape.PredictionLayers];
        Cell = new GpuBuffer[shape.PredictionLayers];
        for (int i = 0; i < shape.PredictionLayers; i++)
        {
            Hidden[i] = owned.Add(gpu.CreateDefaultBuffer(hiddenBytes * LstmHiddenPingPongSlots, allowUav: true));
            Cell[i] = owned.Add(gpu.CreateDefaultBuffer(hiddenBytes, allowUav: true));
        }
        PredictionProjection = owned.Add(gpu.CreateDefaultBuffer((ulong)jointWidth * sizeof(float), allowUav: true));
        Logits = owned.Add(gpu.CreateDefaultBuffer((ulong)(shape.Vocabulary + shape.Durations.Length) * sizeof(float), allowUav: true));
        State = owned.Add(gpu.CreateDefaultBuffer(SmallestBufferBytes, allowUav: true));
        StateReadback = owned.Add(gpu.CreateReadbackBuffer(SmallestBufferBytes));
        TimestampReadback = owned.Add(gpu.CreateReadbackBuffer(SmallestBufferBytes));
    }

    public static DecoderStateBuffers Allocate(D3D12Device gpu, ModelShape shape, int jointWidth) =>
        OwnedGpuBuffers.AllOrNone(owned => new DecoderStateBuffers(owned, gpu, shape, jointWidth));

    public void Dispose() => owned.Dispose();
}
