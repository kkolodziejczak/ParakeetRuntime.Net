using ParakeetRuntime.Net.Transcription.ModelFile;

namespace ParakeetRuntime.Net.Transcription.Gpu.Weights;

internal sealed record GpuConformerLayerWeights(
    GpuFeedForwardWeights FeedForward1, GpuSelfAttentionWeights Attention, GpuConvolutionModuleWeights Convolution,
    GpuFeedForwardWeights FeedForward2, GpuNormWeights OutputNorm)
{
    private const float BatchNormEpsilon = 1e-5f;

    public static GpuConformerLayerWeights Upload(GpuWeightUpload upload, Gguf g, int index, int width)
    {
        string p = $"encoder.layers.{index}.";
        var (batchNormScale, batchNormShift) = FoldedBatchNorm(g, p, width);
        var feedForward1Norm = GpuNormWeights.Upload(upload, g, p + "norm_feed_forward1");
        var attentionNorm = GpuNormWeights.Upload(upload, g, p + "norm_self_att");
        var convolutionNorm = GpuNormWeights.Upload(upload, g, p + "norm_conv");
        var feedForward2Norm = GpuNormWeights.Upload(upload, g, p + "norm_feed_forward2");
        var outputNorm = GpuNormWeights.Upload(upload, g, p + "norm_out");
        ulong depthwise = upload.AppendFloats(g.Floats(p + "conv.depthwise_conv.weight"));
        ulong scale = upload.AppendFloats(batchNormScale);
        ulong shift = upload.AppendFloats(batchNormShift);
        ulong positionBiasU = upload.AppendFloats(g.Floats(p + "self_attn.pos_bias_u"));
        ulong positionBiasV = upload.AppendFloats(g.Floats(p + "self_attn.pos_bias_v"));
        var feedForward1In = upload.StreamQ8(p + "feed_forward1.linear1.weight");
        var feedForward1Out = upload.StreamQ8(p + "feed_forward1.linear2.weight");
        var feedForward2In = upload.StreamQ8(p + "feed_forward2.linear1.weight");
        var feedForward2Out = upload.StreamQ8(p + "feed_forward2.linear2.weight");
        var pointwise1 = upload.StreamQ8(p + "conv.pointwise_conv1.weight");
        var pointwise2 = upload.StreamQ8(p + "conv.pointwise_conv2.weight");
        var queryKeyValue = upload.StreamQ8Concat(p + "self_attn.linear_q.weight", p + "self_attn.linear_k.weight", p + "self_attn.linear_v.weight");
        var attentionOut = upload.StreamQ8(p + "self_attn.linear_out.weight");
        var positions = upload.StreamQ8(p + "self_attn.linear_pos.weight");
        return new GpuConformerLayerWeights(
            new GpuFeedForwardWeights(feedForward1Norm, feedForward1In, feedForward1Out),
            new GpuSelfAttentionWeights(attentionNorm, queryKeyValue, positions, positionBiasU, positionBiasV, attentionOut),
            new GpuConvolutionModuleWeights(convolutionNorm, pointwise1, depthwise, scale, shift, pointwise2),
            new GpuFeedForwardWeights(feedForward2Norm, feedForward2In, feedForward2Out),
            outputNorm);
    }

    private static (float[] Scale, float[] Shift) FoldedBatchNorm(Gguf g, string layer, int width)
    {
        var w = g.Floats(layer + "conv.batch_norm.weight");
        var b = g.Floats(layer + "conv.batch_norm.bias");
        var mean = g.Floats(layer + "conv.batch_norm.running_mean");
        var variance = g.Floats(layer + "conv.batch_norm.running_var");
        Require.That(AllHaveLength(width, w, b, mean, variance), $"Invalid {layer}batch_norm shape.");
        var scale = new float[width];
        var shift = new float[width];
        for (int c = 0; c < width; c++)
        {
            scale[c] = w[c] / MathF.Sqrt(variance[c] + BatchNormEpsilon);
            shift[c] = b[c] - mean[c] * scale[c];
        }
        return (scale, shift);
    }

    private static bool AllHaveLength(int length, params float[][] tensors) => tensors.All(tensor => tensor.Length == length);
}
