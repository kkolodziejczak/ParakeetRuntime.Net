using ParakeetRuntime.Net.Transcription.ModelFile;

namespace ParakeetRuntime.Net.Transcription.Gpu.Weights;

internal sealed record GpuModelTensors(
    float[] Positions, float[] Embedding, float[] MelWindow, float[] MelFilterbank, float[] MelTwiddles,
    SubsamplingTensors Subsampling, Q8Tensor JointEncoder, Q8Tensor JointPrediction, Q8Tensor JointOutput, LstmTensors[] Lstm)
{
    public static GpuModelTensors ReadAndCheck(Gguf g, Mel mel, ModelShape shape)
    {
        var tensors = Read(g, mel, shape);
        tensors.Check(shape, mel.Mels);
        ConformerLayerShapes.Check(g, shape);
        return tensors;
    }

    private static GpuModelTensors Read(Gguf g, Mel mel, ModelShape shape) => new(
        g.Floats("encoder.pos_enc.pe"), g.Floats("decoder.prediction.embed.weight"),
        mel.Window, mel.Filterbank, mel.BuildTwiddlesF32(),
        SubsamplingTensors.Read(g),
        Q8Tensor.Read(g, "joint.enc.weight", "joint.enc.bias"),
        Q8Tensor.Read(g, "joint.pred.weight", "joint.pred.bias"),
        Q8Tensor.Read(g, "joint.joint_net.2.weight", "joint.joint_net.2.bias"),
        [.. Enumerable.Range(0, shape.PredictionLayers).Select(layer => LstmTensors.Read(g, layer))]);

    public int JointWidth => JointEncoder.Rows;

    private void Check(ModelShape shape, int melBins)
    {
        Require.That(Positions.Length >= shape.Width && Positions.Length % shape.Width == 0, "Invalid pos_enc.pe shape.");
        Require.That(Embedding.Length == shape.Vocabulary * shape.PredictionHidden, "Invalid decoder embed shape.");
        Subsampling.Check(shape, melBins);
        CheckJoint(shape);
        foreach (var lstm in Lstm)
            lstm.Check(shape.PredictionHidden);
    }

    private void CheckJoint(ModelShape shape)
    {
        Require.That(JointWidth is > 0 and <= GpuShaderLimits.MostJointWidth && JointWidth % GpuShaderLimits.WidthMultiple == 0 &&
            JointEncoder.Is(JointWidth, shape.Width), "Invalid joint.enc shape.");
        Require.That(JointPrediction.Is(JointWidth, shape.PredictionHidden), "Invalid joint.pred shape.");
        Require.That(JointOutput.Is(shape.Vocabulary + shape.Durations.Length, JointWidth), "Invalid joint.joint_net.2 shape.");
    }
}
