using ParakeetRuntime.Net.Transcription.ModelFile;

namespace ParakeetRuntime.Net.Transcription.Gpu.Weights;

internal sealed record LstmTensors(int Layer, Q8Tensor Input, Q8Tensor Hidden)
{
    private const int Gates = 4;

    public static LstmTensors Read(Gguf g, int layer)
    {
        string lstm = "decoder.prediction.dec_rnn.lstm.";
        return new LstmTensors(layer,
            Q8Tensor.Read(g, $"{lstm}ih_l{layer}.weight", $"{lstm}ih_l{layer}.bias"),
            Q8Tensor.Read(g, $"{lstm}hh_l{layer}.weight", $"{lstm}hh_l{layer}.bias"));
    }

    public void Check(int hidden)
    {
        Require.That(Input.Is(Gates * hidden, hidden), $"Invalid LSTM ih_l{Layer} shape.");
        Require.That(Hidden.Is(Gates * hidden, hidden), $"Invalid LSTM hh_l{Layer} shape.");
    }

    public float[] CombinedBias()
    {
        var combined = new float[Input.Bias.Length];
        for (int k = 0; k < combined.Length; k++)
            combined[k] = Input.Bias[k] + Hidden.Bias[k];
        return combined;
    }
}
