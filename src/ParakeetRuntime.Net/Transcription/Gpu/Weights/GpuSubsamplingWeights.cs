namespace ParakeetRuntime.Net.Transcription.Gpu.Weights;

internal sealed record GpuSubsamplingWeights(
    GpuConvolutionWeights First, GpuConvolutionWeights Depthwise1, GpuConvolutionWeights Pointwise1,
    GpuConvolutionWeights Depthwise2, GpuConvolutionWeights Pointwise2, GpuQ8Weight Out)
{
    public static GpuSubsamplingWeights Upload(GpuWeightUpload upload, SubsamplingTensors tensors)
    {
        var first = GpuConvolutionWeights.Upload(upload, tensors.First);
        var depthwise1 = GpuConvolutionWeights.Upload(upload, tensors.Depthwise1);
        var pointwise1 = GpuConvolutionWeights.Upload(upload, tensors.Pointwise1);
        var depthwise2 = GpuConvolutionWeights.Upload(upload, tensors.Depthwise2);
        var pointwise2 = GpuConvolutionWeights.Upload(upload, tensors.Pointwise2);
        return new GpuSubsamplingWeights(first, depthwise1, pointwise1, depthwise2, pointwise2, upload.StreamQ8(tensors.Out));
    }
}
