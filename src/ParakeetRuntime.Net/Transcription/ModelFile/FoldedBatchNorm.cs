// Part of ParakeetRuntime.Net; a C# port of NeMo-Speech.cpp (Apache-2.0), see THIRD-PARTY-NOTICES.md.
namespace ParakeetRuntime.Net.Transcription.ModelFile;

internal readonly record struct FoldedBatchNorm(float[] Scale, float[] Shift)
{
    private const float Epsilon = 1e-5f;

    public static FoldedBatchNorm Read(Gguf g, string prefix, int width)
    {
        var weight = g.Floats(prefix + "weight");
        var bias = g.Floats(prefix + "bias");
        var mean = g.Floats(prefix + "running_mean");
        var variance = g.Floats(prefix + "running_var");
        if (!AllHaveLength(width, weight, bias, mean, variance))
            throw new InvalidDataException($"Invalid {prefix.TrimEnd('.')} shape.");
        return Fold(weight, bias, mean, variance);
    }

    private static bool AllHaveLength(int length, params float[][] tensors) => tensors.All(tensor => tensor.Length == length);

    private static FoldedBatchNorm Fold(float[] weight, float[] bias, float[] mean, float[] variance)
    {
        var scale = new float[weight.Length];
        var shift = new float[weight.Length];
        for (int c = 0; c < weight.Length; c++)
        {
            scale[c] = weight[c] / MathF.Sqrt(variance[c] + Epsilon);
            shift[c] = bias[c] - mean[c] * scale[c];
        }
        return new FoldedBatchNorm(scale, shift);
    }
}
