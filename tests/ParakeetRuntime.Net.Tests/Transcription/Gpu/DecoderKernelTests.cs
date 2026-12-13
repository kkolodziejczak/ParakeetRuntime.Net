using ParakeetRuntime.Net.Tests.Conditions;
using ParakeetRuntime.Net.Transcription.Cpu.Kernels;
using ParakeetRuntime.Net.Transcription.Gpu.Direct3D;
using ParakeetRuntime.Net.Transcription.ModelFile;

namespace ParakeetRuntime.Net.Tests.Transcription.Gpu;

[Collection(nameof(OneGpuTestAtATime))]
public sealed unsafe class DecoderKernelTests
{
    [GpuFact]
    public void Gpu_decoder_ops_match_cpu_reference()
    {
        var random = new Random(999);

        const int k = 640, n = 130;
        var x = RandomTensors.Floats(random, k);
        var w = RandomTensors.Q8(random, n, k);
        var bias = RandomTensors.Floats(random, n);
        var expected = CpuReference.Q8Linear(x, 1, w, bias);

        const int vocab = 8193, blank = 8192;
        int[] durations = [0, 1, 2, 3, 4];
        var logits = RandomTensors.Floats(random, vocab + durations.Length, range: 10);
        logits[42] = 999f;
        logits[500] = 999f;
        logits[vocab + 2] = 100f;

        GpuTestSupport.ForEachHardwareAdapter(gpu =>
        {
            using var probe = new DecoderOpsGpuProbe(gpu);
            GpuAssert.Close(expected, probe.Q8Gemv(x, w, bias), 1e-3f);

            var (tok, frame, conf, tNew, syms, needPred, slot) = probe.ArgMaxStepDetailed(logits, vocab, blank, durations, maxSymbols: 10, initialFrame: 5u, initialNeedPred: 1u, initialSlot: 0u);
            Assert.Equal(42u, tok);
            Assert.Equal(5u, frame);
            Assert.InRange(conf, 0.499f, 0.501f);
            Assert.Equal(7u, tNew);
            Assert.Equal(0u, syms);
            Assert.Equal(1u, needPred);
            Assert.Equal(1u, slot);
        });
    }

    [GpuFact]
    public void Gpu_fused_lstm_and_joint_relu_match_cpu_reference()
    {
        var random = new Random(1337);
        const int h = 64, vocab = 8, label = 3, tFrame = 2, nOut = 35;

        var embed = RandomTensors.Floats(random, vocab * h);
        var hPrev = RandomTensors.Floats(random, h);
        var cPrev = RandomTensors.Floats(random, h);
        var ih = RandomTensors.Q8(random, 4 * h, h);
        var hh = RandomTensors.Q8(random, 4 * h, h);
        var bias = RandomTensors.Floats(random, 4 * h);
        var encProj = RandomTensors.Floats(random, 4 * h);
        var predProj = RandomTensors.Floats(random, h);
        var jointOut = RandomTensors.Q8(random, nOut, h);
        var outBias = RandomTensors.Floats(random, nOut);

        var xIn = embed.AsSpan(label * h, h).ToArray();
        var (expectedH, expectedC) = CpuReference.LstmStep(CpuReference.Q8Vector(xIn, ih), CpuReference.Q8Vector(hPrev, hh), bias, cPrev);
        var expectedLogits = JointWithFusedRelu(encProj, predProj, jointOut, outBias, tFrame, h);

        GpuTestSupport.ForEachHardwareAdapter(gpu =>
        {
            using var probe = new DecoderOpsGpuProbe(gpu);
            var (actualH, actualC) = probe.FusedLstmEmbed(embed, hPrev, cPrev, ih, hh, bias, label, srcSlot: 0u);
            AssertLstmClose(expectedH, expectedC, actualH, actualC);

            var actualLogits = probe.Q8GemvFusedJointRelu(encProj, predProj, jointOut, outBias, tFrame, totalT: 4);
            GpuAssert.Close(expectedLogits, actualLogits, 1e-3f);

            AssertTimestampsAreMonotonic(gpu);
        });
    }

    private static float[] JointWithFusedRelu(float[] encProj, float[] predProj, Q8Matrix jointOut, float[] outBias, int tFrame, int h)
    {
        var jointIn = new float[h];
        for (int k = 0; k < h; k++)
            jointIn[k] = MathF.Max(0f, encProj[tFrame * h + k] + predProj[k]);
        var logits = CpuReference.Q8Vector(jointIn, jointOut);
        for (int i = 0; i < logits.Length; i++)
            logits[i] += outBias[i];
        return logits;
    }

    private static void AssertLstmClose(float[] expectedH, float[] expectedC, float[] actualH, float[] actualC)
    {
        for (int k = 0; k < expectedH.Length; k++)
        {
            Assert.Equal(expectedH[k], actualH[k], tolerance: 1e-3f * Math.Max(1f, Math.Abs(expectedH[k])));
            Assert.Equal(expectedC[k], actualC[k], tolerance: 1e-3f * Math.Max(1f, Math.Abs(expectedC[k])));
        }
    }

    private static void AssertTimestampsAreMonotonic(D3D12Device gpu)
    {
        if (!gpu.HasTimestamps)
            return;
        using var tsRb = gpu.CreateReadbackBuffer(256);
        gpu.BeginCommands();
        gpu.WriteTimestamp(0);
        gpu.WriteTimestamp(1);
        gpu.ResolveTimestamps(0, 2, tsRb, 0);
        gpu.ExecuteAndWait();
        var pTs = (ulong*)tsRb.Map(forRead: true);
        ulong t0 = pTs[0], t1 = pTs[1];
        tsRb.Unmap(wasWritten: false);
        Assert.True(t1 >= t0, $"Expected monotonic GPU timestamps, got t0={t0}, t1={t1}.");
    }

    [GpuFact]
    public void Gpu_lstm_saturates_instead_of_overflowing_when_cell_or_gate_values_pass_88()
    {
        const int h = 64, saturating = 30;
        var (cPrev, bias) = SaturatingCellsAndGates(h, saturating);
        var expectedH = HiddenFromTheBiasAlone(cPrev, bias);

        GpuTestSupport.ForEachHardwareAdapter(gpu =>
        {
            using var probe = new DecoderOpsGpuProbe(gpu);
            var (actualH, _) = probe.FusedLstmEmbed(new float[4 * h], new float[h], cPrev, new Q8Matrix(4 * h, h), new Q8Matrix(4 * h, h), bias, label: 1, srcSlot: 0u);
            var wrong = Enumerable.Range(0, h)
                .Where(k => !float.IsFinite(actualH[k]) || Math.Abs(expectedH[k] - actualH[k]) > 1e-4f)
                .Select(k => $"unit {k}: input {SaturatingInput(k, h, cPrev, bias)}, expected {expectedH[k]}, got {actualH[k]}");
            Assert.Empty(wrong);
        });
    }

    private const int UnitsWhoseCellCarriesTheValue = 32;

    private static (float[] CPrev, float[] Bias) SaturatingCellsAndGates(int h, float saturating)
    {
        var cPrev = new float[h];
        var bias = new float[4 * h];
        for (int k = 0; k < h; k++)
        {
            float value = Sign(k) * Magnitude(k);
            if (k < UnitsWhoseCellCarriesTheValue)
                (bias[k], bias[h + k], bias[2 * h + k], cPrev[k]) = (-saturating, saturating, 0f, value);
            else
                (bias[k], bias[h + k], bias[2 * h + k], cPrev[k]) = (saturating, -saturating, value, 0f);
            bias[3 * h + k] = saturating;
        }
        return (cPrev, bias);
    }

    private static float Magnitude(int k) => 88f + k % 32 * (k < UnitsWhoseCellCarriesTheValue ? 0.4f : 4f);

    private static float Sign(int k) => k % 2 == 0 ? 1f : -1f;

    private static float SaturatingInput(int k, int h, float[] cPrev, float[] bias) =>
        k < UnitsWhoseCellCarriesTheValue ? cPrev[k] : bias[2 * h + k];

    private static float[] HiddenFromTheBiasAlone(float[] cPrev, float[] bias)
    {
        int h = cPrev.Length;
        var expectedH = new float[h];
        for (int k = 0; k < h; k++)
        {
            float ig = ScalarActivation.Sigmoid(bias[k]), fg = ScalarActivation.Sigmoid(bias[h + k]), og = ScalarActivation.Sigmoid(bias[3 * h + k]);
            float c = fg * cPrev[k] + ig * MathF.Tanh(bias[2 * h + k]);
            expectedH[k] = og * MathF.Tanh(c);
        }
        return expectedH;
    }
}
