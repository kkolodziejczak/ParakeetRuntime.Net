// Part of ParakeetRuntime.Net; a C# port of NeMo-Speech.cpp (Apache-2.0), see THIRD-PARTY-NOTICES.md.
namespace ParakeetRuntime.Net.Transcription.ModelFile;

internal readonly record struct FoldedBatchNorm(float[] Scale, float[] Shift)
{
    private const float Epsilon = 1e-5f;

    public static FoldedBatchNorm Read(Gguf g, string prefix, int width) =>
        Read(g, prefix, width, length => length >= width);

    public static FoldedBatchNorm ReadExactly(Gguf g, string prefix, int width) =>
        Read(g, prefix, width, length => length == width);

    private static FoldedBatchNorm Read(Gguf g, string prefix, int width, Func<int, bool> lengthFits)
    {
        var weight = g.Floats(prefix + "weight");
        var bias = g.Floats(prefix + "bias");
        var mean = g.Floats(prefix + "running_mean");
        var variance = g.Floats(prefix + "running_var");
        if (!new[] { weight, bias, mean, variance }.All(tensor => lengthFits(tensor.Length)))
            throw new InvalidDataException($"Invalid {prefix.TrimEnd('.')} shape.");
        return Fold(weight, bias, mean, variance, width);
    }

    private static FoldedBatchNorm Fold(float[] weight, float[] bias, float[] mean, float[] variance, int width)
    {
        var scale = new float[width];
        var shift = new float[width];
        for (int c = 0; c < width; c++)
        {
            scale[c] = weight[c] / MathF.Sqrt(variance[c] + Epsilon);
            shift[c] = bias[c] - mean[c] * scale[c];
        }
        return new FoldedBatchNorm(scale, shift);
    }
}
