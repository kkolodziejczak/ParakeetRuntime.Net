namespace ParakeetRuntime.Net.Transcription.Gpu.Weights;

internal readonly record struct GpuConvolutionWeights(ulong Weight, ulong Bias)
{
    public static GpuConvolutionWeights Upload(GpuWeightUpload upload, ConvolutionTensor tensor)
    {
        ulong weight = upload.AppendFloats(tensor.Weight);
        return new GpuConvolutionWeights(weight, upload.AppendFloats(tensor.Bias));
    }
}
