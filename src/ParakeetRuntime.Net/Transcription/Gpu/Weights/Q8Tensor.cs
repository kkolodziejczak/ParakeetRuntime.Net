using ParakeetRuntime.Net.Transcription.ModelFile;

namespace ParakeetRuntime.Net.Transcription.Gpu.Weights;

internal sealed record Q8Tensor(string Name, int Rows, int K, float[] Bias)
{
    public static Q8Tensor Read(Gguf g, string weightName, string biasName)
    {
        var (rows, k) = g.Q8Shape(weightName);
        return new Q8Tensor(weightName, rows, k, g.Floats(biasName));
    }

    public bool Is(int rows, int k) => Rows == rows && K == k && Bias.Length == rows;
}
