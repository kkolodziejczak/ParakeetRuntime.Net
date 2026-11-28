// Part of ParakeetRuntime.Net; a C# port of NeMo-Speech.cpp (Apache-2.0), see THIRD-PARTY-NOTICES.md.
using System.Runtime.CompilerServices;
using ParakeetRuntime.Net.Transcription.Cpu.Kernels;
using ParakeetRuntime.Net.Transcription.ModelFile;

namespace ParakeetRuntime.Net.Transcription.Cpu.Decoder;

internal sealed class JointNetwork(Gguf g, Int8Path path)
{
    readonly Q8Weights encoder = g.PackedQ8WithBias("joint.enc", path);
    readonly Q8Weights prediction = g.PackedQ8WithBias("joint.pred", path);
    readonly Q8Weights output = g.PackedQ8WithBias("joint.joint_net.2", path);

    public int Width => encoder.Rows;

    public int Outputs => output.Rows;

    public float[] ProjectEncoder(float[] encoded, int T) => Q8Linear.Apply(encoded, T, encoder);

    public float[] ProjectPrediction(float[] predicted) => Q8Linear.Apply(predicted, 1, prediction);

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public void Logits(float[] encoderProjection, int t, float[] predictionProjection, float[] hidden, float[] logits)
    {
        int J = Width;
        for (int k = 0; k < J; k++) hidden[k] = MathF.Max(0, encoderProjection[t * J + k] + predictionProjection[k]);
        Q8Linear.ApplyInto(hidden, 1, output, logits);
    }
}
