using ParakeetRuntime.Net.Transcription.ModelFile;

namespace ParakeetRuntime.Net.Transcription.Gpu.Weights;

internal static class ConformerLayerShapes
{
    public static void Check(Gguf g, ModelShape shape)
    {
        var expected = Q8TensorsInTheFile(shape);
        for (int i = 0; i < shape.Layers; i++)
            CheckLayer(g, $"encoder.layers.{i}.", expected);
    }

    private static void CheckLayer(Gguf g, string layer, (string Tensor, string Label, (int Rows, int K) Shape)[] expected)
    {
        foreach (var (tensor, label, shape) in expected)
            Require.That(g.Q8Shape(layer + tensor) == shape, $"Invalid {layer}{label} shape.");
    }

    private static (string Tensor, string Label, (int Rows, int K) Shape)[] Q8TensorsInTheFile(ModelShape s) =>
    [
        ("feed_forward1.linear1.weight", "ff1.linear1", (s.FeedForward, s.Width)),
        ("feed_forward1.linear2.weight", "ff1.linear2", (s.Width, s.FeedForward)),
        ("feed_forward2.linear1.weight", "ff2.linear1", (s.FeedForward, s.Width)),
        ("feed_forward2.linear2.weight", "ff2.linear2", (s.Width, s.FeedForward)),
        ("conv.pointwise_conv1.weight", "pw1", (2 * s.Width, s.Width)),
        ("conv.pointwise_conv2.weight", "pw2", (s.Width, s.Width)),
        ("self_attn.linear_q.weight", "linear_q", (s.Width, s.Width)),
        ("self_attn.linear_k.weight", "linear_k", (s.Width, s.Width)),
        ("self_attn.linear_v.weight", "linear_v", (s.Width, s.Width)),
        ("self_attn.linear_out.weight", "linear_out", (s.Width, s.Width)),
        ("self_attn.linear_pos.weight", "linear_pos", (s.Width, s.Width)),
    ];

    public static (int Rows, int K)[] Q8TensorsOnTheGpu(ModelShape s) =>
    [
        (s.FeedForward, s.Width), (s.Width, s.FeedForward), (s.FeedForward, s.Width), (s.Width, s.FeedForward),
        (2 * s.Width, s.Width), (s.Width, s.Width), (3 * s.Width, s.Width), (s.Width, s.Width), (s.Width, s.Width),
    ];
}
