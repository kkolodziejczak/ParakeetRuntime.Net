using ParakeetRuntime.Net.Tests.Conditions;
using ParakeetRuntime.Net.Transcription.Cpu.Kernels;

namespace ParakeetRuntime.Net.Tests.Transcription.Gpu;

[Collection(nameof(OneGpuTestAtATime))]
public sealed class EncoderKernelTests
{
    [GpuFact]
    public void Gpu_encoder_ops_match_cpu_reference()
    {
        var random = new Random(12345);
        const int T = 17, D = 1024, heads = 8, kernel = 9;
        var x = RandomTensors.Floats(random, T * D);
        var g = RandomTensors.Floats(random, D);
        var b = RandomTensors.Floats(random, D);
        var attention = new AttentionReference(
            RandomTensors.Floats(random, T * 3 * D), RandomTensors.Floats(random, (2 * T - 1) * D),
            RandomTensors.Floats(random, D), RandomTensors.Floats(random, D), T, D, heads);
        var pw1 = RandomTensors.Floats(random, T * 2 * D);
        var dw = RandomTensors.Floats(random, D * kernel);
        var bnScale = RandomTensors.Floats(random, D);
        var bnShift = RandomTensors.Floats(random, D);

        var expectedLn = LayerNorm.Apply(x, T, D, g, b);
        var expectedAtt = attention.AccumulatedInFloats();
        var expectedGlu = CpuReference.Glu(pw1, T, D);
        var expectedDw = CpuReference.DepthwiseConvBnSilu(expectedGlu, dw, bnScale, bnShift, T, D, kernel);

        GpuTestSupport.ForEachHardwareAdapter(gpu =>
        {
            using var probe = new EncoderOpsGpuProbe(gpu);
            GpuAssert.Close(expectedLn, probe.LayerNorm(x, T, D, g, b), 1e-4f);
            GpuAssert.Close(expectedAtt, probe.RelPosAttention(attention.Qkv, attention.PosP, attention.U, attention.V, T, D, heads), 1e-4f);
            GpuAssert.Close(expectedGlu, probe.Glu(pw1, T, D), 1e-5f);
            GpuAssert.Close(expectedDw, probe.DepthwiseConvBnSilu(expectedGlu, dw, bnScale, bnShift, T, D, kernel), 1e-4f);
        });
    }

    [GpuTheory]
    [InlineData(1, 256, 4)]
    [InlineData(32, 512, 4)]
    [InlineData(65, 512, 4)]
    [InlineData(71, 256, 4)]
    [InlineData(37, 288, 3)]
    public void Gpu_rel_pos_attention_tiles_match_cpu_reference(int t, int d, int heads)
    {
        var random = new Random(t * 10000 + d * 10 + heads);
        var attention = new AttentionReference(
            RandomTensors.Floats(random, t * 3 * d), RandomTensors.Floats(random, (2 * t - 1) * d),
            RandomTensors.Floats(random, d), RandomTensors.Floats(random, d), t, d, heads);
        var expected = attention.AccumulatedInDoubles();

        GpuTestSupport.ForEachHardwareAdapter(gpu =>
        {
            using var probe = new EncoderOpsGpuProbe(gpu);
            var actual = probe.RelPosAttention(attention.Qkv, attention.PosP, attention.U, attention.V, t, d, heads);
            GpuAssert.Close(expected, actual, 1e-4f);
        });
    }

    [GpuFact]
    public void Gpu_attention_over_one_frame_returns_its_value_even_when_the_score_overflows()
    {
        const int d = 64, heads = 2;
        const int queryStart = 0, keyStart = d, valueStart = 2 * d;
        var qkv = new float[3 * d];
        qkv[queryStart] = float.PositiveInfinity;
        qkv[keyStart] = 1;
        for (int e = 0; e < d; e++) qkv[valueStart + e] = e + 1;
        var posP = new float[d];
        posP[0] = 1;
        var zero = new float[d];

        GpuTestSupport.ForEachHardwareAdapter(gpu =>
        {
            using var probe = new EncoderOpsGpuProbe(gpu);
            var actual = probe.RelPosAttention(qkv, posP, zero, zero, 1, d, heads);
            Assert.Equal(qkv[valueStart..], actual);
        });
    }
}
