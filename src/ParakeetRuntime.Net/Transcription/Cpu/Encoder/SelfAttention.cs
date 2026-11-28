// Part of ParakeetRuntime.Net; a C# port of NeMo-Speech.cpp (Apache-2.0), see THIRD-PARTY-NOTICES.md.
using ParakeetRuntime.Net.Transcription.Cpu.Kernels;
using ParakeetRuntime.Net.Transcription.ModelFile;

namespace ParakeetRuntime.Net.Transcription.Cpu.Encoder;

internal sealed class SelfAttention
{
    readonly int width, heads;
    readonly LayerNormWeights norm;
    readonly Q8Weights queryKeyValue, output, positionProjection;
    readonly float[] contentBias, positionBias;
    readonly PositionEncoding positions;
    readonly (float[] Table, int Stride) projectedPositionsUpTo20s;

    public SelfAttention(Gguf g, string layer, ModelShape shape, PositionEncoding positions, Int8Path path)
    {
        (width, heads, this.positions) = (shape.Width, shape.Heads, positions);
        string attention = layer + "self_attn.";
        norm = LayerNormWeights.Load(g, layer + "norm_self_att");
        queryKeyValue = Q8Weights.Pack(g.Q8(attention + "linear_q.weight", attention + "linear_k.weight", attention + "linear_v.weight"), null, path);
        output = g.PackedQ8(attention + "linear_out.weight", path);
        positionProjection = g.PackedQ8(attention + "linear_pos.weight", path);
        contentBias = g.Floats(attention + "pos_bias_u");
        positionBias = g.Floats(attention + "pos_bias_v");
        projectedPositionsUpTo20s = ProjectPositions(PositionEncoding.TwentySecondsOfEncoderFrames);
    }

    (float[] Table, int Stride) ProjectPositions(int T)
    {
        var (slice, P) = positions.RelativePositionsOf(T);
        return RelativeAttention.TransposePositions(Q8Linear.Apply(slice, P, positionProjection), P, width);
    }

    public void Add(float[] x, int T)
    {
        var qkv = Q8Linear.Apply(norm.Apply(x, T), T, queryKeyValue);
        var ((table, stride), columnOfPositionTMinus1) = T <= PositionEncoding.TwentySecondsOfEncoderFrames
            ? (projectedPositionsUpTo20s, PositionEncoding.TwentySecondsOfEncoderFrames - T)
            : (ProjectPositions(T), 0);
        var ctx = EncoderScratch.Rent(T * width);
        RelativeAttention.Apply(qkv, T, width, heads, contentBias, positionBias, table, stride, columnOfPositionTMinus1, ctx);
        Q8Linear.AddScaled(ctx, T, output, 1f, x);
    }
}
