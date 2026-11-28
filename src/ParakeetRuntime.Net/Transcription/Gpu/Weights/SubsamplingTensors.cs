using ParakeetRuntime.Net.Transcription.Gpu.Encoder;
using ParakeetRuntime.Net.Transcription.ModelFile;

namespace ParakeetRuntime.Net.Transcription.Gpu.Weights;

internal sealed record SubsamplingTensors(
    ConvolutionTensor First, ConvolutionTensor Depthwise1, ConvolutionTensor Pointwise1,
    ConvolutionTensor Depthwise2, ConvolutionTensor Pointwise2, Q8Tensor Out)
{
    private const int ThreeByThreeKernel = 3 * 3;

    public static SubsamplingTensors Read(Gguf g) => new(
        ConvolutionTensor.Read(g, 0), ConvolutionTensor.Read(g, 2), ConvolutionTensor.Read(g, 3),
        ConvolutionTensor.Read(g, 5), ConvolutionTensor.Read(g, 6),
        Q8Tensor.Read(g, "encoder.pre_encode.out.weight", "encoder.pre_encode.out.bias"));

    public ConvolutionTensor[] Convolutions => [First, Depthwise1, Pointwise1, Depthwise2, Pointwise2];

    public void Check(ModelShape shape, int melBins)
    {
        int channels = shape.SubsamplingChannels;
        First.Check(channels, ThreeByThreeKernel);
        Depthwise1.Check(channels, ThreeByThreeKernel);
        Pointwise1.Check(channels, channels);
        Depthwise2.Check(channels, ThreeByThreeKernel);
        Pointwise2.Check(channels, channels);
        Require.That(Out.Is(shape.Width, channels * SubsamplingGrid.SubsampledMelBins(melBins)) && Out.K % GpuShaderLimits.WidthMultiple == 0,
            "Invalid subsampling out shape.");
    }
}
