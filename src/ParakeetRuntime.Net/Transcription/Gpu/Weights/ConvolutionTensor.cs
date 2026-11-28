using ParakeetRuntime.Net.Transcription.ModelFile;

namespace ParakeetRuntime.Net.Transcription.Gpu.Weights;

internal sealed record ConvolutionTensor(int Index, float[] Weight, float[] Bias)
{
    public static ConvolutionTensor Read(Gguf g, int index) =>
        new(index, g.Floats($"encoder.pre_encode.conv.{index}.weight"), g.Floats($"encoder.pre_encode.conv.{index}.bias"));

    public void Check(int channels, int weightsPerChannel) =>
        Require.That(Weight.Length == channels * weightsPerChannel && Bias.Length == channels, $"Invalid subsampling conv.{Index} shape.");
}
