using ParakeetRuntime.Net.Transcription.Gpu.Direct3D;
using ParakeetRuntime.Net.Transcription.Gpu.Weights;

namespace ParakeetRuntime.Net.Transcription.Gpu.Encoder;

internal sealed class GpuConformerLayers(D3D12Device gpu, GpuEncoderKernels kernels, GpuQ8Gemm gemm, ProjectedPositions projectedPositions, ulong positionsOffset, int positionRows, int width, GpuConformerLayerWeights[] layers)
{
    public int Count => layers.Length;

    public void Record(int index, EncoderActivations x, int frames)
    {
        var layer = layers[index];
        RecordFeedForward(x, frames, layer.FeedForward1);
        RecordSelfAttention(index, x, frames, layer.Attention);
        RecordConvolution(x, frames, layer.Convolution);
        RecordFeedForward(x, frames, layer.FeedForward2);
        kernels.LayerNorm(x.X, x.A, layer.OutputNorm, frames);
        gpu.MarkOperationEnd("layer norm");
        x.SwapXAndA();
    }

    private void RecordFeedForward(EncoderActivations x, int frames, GpuFeedForwardWeights feedForward)
    {
        kernels.LayerNorm(x.X, x.A, feedForward.Norm, frames);
        gpu.MarkOperationEnd("layer norm");
        gemm.Record(x.A, x.Wide, frames, feedForward.In, GpuEpilogue.Silu);
        gpu.MarkOperationEnd("gemm feed-forward in");
        gemm.Record(x.Wide, x.X, frames, feedForward.Out, GpuEpilogue.AddHalfResidual);
        gpu.MarkOperationEnd("gemm feed-forward out");
    }

    private void RecordSelfAttention(int index, EncoderActivations x, int frames, GpuSelfAttentionWeights attention)
    {
        kernels.LayerNorm(x.X, x.A, attention.Norm, frames);
        gpu.MarkOperationEnd("layer norm");
        gemm.Record(x.A, x.Wide, frames, attention.QueryKeyValue, GpuEpilogue.Store);
        gpu.MarkOperationEnd("gemm q k v");
        if (projectedPositions.TryGetRows(index, frames, out var table, out ulong tableByteOffset))
            kernels.RelPosAttention(x.Wide, table, tableByteOffset, x.A, attention, frames);
        else
            RecordAttentionOverPositionsProjectedNow(x, frames, attention);
        gpu.MarkOperationEnd("attention");
        gemm.Record(x.A, x.X, frames, attention.Out, GpuEpilogue.AddResidual);
        gpu.MarkOperationEnd("gemm attention out");
    }

    private void RecordAttentionOverPositionsProjectedNow(EncoderActivations x, int frames, GpuSelfAttentionWeights attention)
    {
        int firstPositionRow = (positionRows + 1) / 2 - frames;
        uint firstPositionByteOffset = (uint)((long)firstPositionRow * width * sizeof(float));
        gemm.RecordFromFloatWeights(positionsOffset, firstPositionByteOffset, x.B, 2 * frames - 1, attention.Positions, GpuEpilogue.Store);
        gpu.MarkOperationEnd("gemm positions");
        kernels.RelPosAttention(x.Wide, x.B, 0, x.A, attention, frames);
    }

    private void RecordConvolution(EncoderActivations x, int frames, GpuConvolutionModuleWeights convolution)
    {
        kernels.LayerNorm(x.X, x.A, convolution.Norm, frames);
        gpu.MarkOperationEnd("layer norm");
        gemm.Record(x.A, x.Wide, frames, convolution.Pointwise1, GpuEpilogue.Store);
        gpu.MarkOperationEnd("gemm pointwise conv 1");
        kernels.Glu(x.Wide, x.A, frames);
        gpu.MarkOperationEnd("glu");
        kernels.DepthwiseConvBnSilu(x.A, x.B, convolution, frames);
        gpu.MarkOperationEnd("depthwise conv");
        gemm.Record(x.B, x.X, frames, convolution.Pointwise2, GpuEpilogue.AddResidual);
        gpu.MarkOperationEnd("gemm pointwise conv 2");
    }
}
