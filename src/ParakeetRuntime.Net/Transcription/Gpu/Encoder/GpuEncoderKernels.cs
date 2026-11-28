using ParakeetRuntime.Net.Transcription.Gpu.Direct3D;
using ParakeetRuntime.Net.Transcription.Gpu.Weights;
using ParakeetRuntime.Net.Transcription.ModelFile;

namespace ParakeetRuntime.Net.Transcription.Gpu.Encoder;

internal sealed class GpuEncoderKernels(D3D12Device gpu, GpuPipelines pipelines, GpuBuffer floats, ModelShape shape)
{
    private const int ThreadsPerGroup = 256;
    private const int AttentionQueriesPerGroup = 32;

    private readonly int d = shape.Width;
    private readonly int headWidth = shape.Width / shape.Heads;
    private readonly uint attentionScaleBits = BitConverter.SingleToUInt32Bits(1f / MathF.Sqrt(shape.Width / shape.Heads));

    public void LayerNorm(GpuBuffer input, GpuBuffer output, GpuNormWeights norm, int frames)
    {
        Begin(input, output, pipelines.LayerNorm);
        Span<uint> c = [(uint)d];
        gpu.SetRootConstants(c);
        gpu.SetSrv(0, input);
        gpu.SetSrv(1, floats, norm.Gamma);
        gpu.SetSrv(2, floats, norm.Beta);
        gpu.SetUav(0, output);
        gpu.Dispatch((uint)frames);
    }

    public void RelPosAttention(GpuBuffer qkv, GpuBuffer positions, ulong positionsByteOffset, GpuBuffer context, GpuSelfAttentionWeights attention, int frames)
    {
        gpu.ReadyForReading(qkv);
        Begin(positions, context, pipelines.RelPosAttention);
        Span<uint> c = [(uint)frames, (uint)d, (uint)headWidth, attentionScaleBits];
        gpu.SetRootConstants(c);
        gpu.SetSrv(0, qkv);
        gpu.SetSrv(1, positions, positionsByteOffset);
        gpu.SetSrv(2, floats, attention.PositionBiasU);
        gpu.SetSrv(3, floats, attention.PositionBiasV);
        gpu.SetUav(0, context);
        gpu.Dispatch((uint)((frames + AttentionQueriesPerGroup - 1) / AttentionQueriesPerGroup), (uint)shape.Heads);
    }

    public void Glu(GpuBuffer pointwise1, GpuBuffer glu, int frames)
    {
        Begin(pointwise1, glu, pipelines.Glu);
        ulong elements = (ulong)frames * (ulong)d;
        Span<uint> c = [(uint)elements, (uint)d];
        gpu.SetRootConstants(c);
        gpu.SetSrv(0, pointwise1);
        gpu.SetUav(0, glu);
        DispatchPerElement(elements);
    }

    public void DepthwiseConvBnSilu(GpuBuffer glu, GpuBuffer output, GpuConvolutionModuleWeights convolution, int frames)
    {
        Begin(glu, output, pipelines.DepthwiseConvBnSilu);
        Span<uint> c = [(uint)frames, (uint)d, (uint)shape.ConvolutionKernel];
        gpu.SetRootConstants(c);
        gpu.SetSrv(0, glu);
        gpu.SetSrv(1, floats, convolution.Depthwise);
        gpu.SetSrv(2, floats, convolution.BatchNormScale);
        gpu.SetSrv(3, floats, convolution.BatchNormShift);
        gpu.SetUav(0, output);
        DispatchPerElement((ulong)frames * (ulong)d);
    }

    private void Begin(GpuBuffer input, GpuBuffer output, nint pipeline)
    {
        gpu.ReadyForReading(input);
        gpu.ReadyForWriting(output);
        gpu.SetPipeline(pipeline);
    }

    private void DispatchPerElement(ulong elements) => gpu.DispatchFlattened((elements + ThreadsPerGroup - 1) / ThreadsPerGroup);
}
