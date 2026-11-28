using ParakeetRuntime.Net.Tests.Conditions;

namespace ParakeetRuntime.Net.Tests.Transcription.Gpu;

[Collection(nameof(OneGpuTestAtATime))]
public sealed class SubsamplingKernelTests
{
    [GpuFact]
    public void Gpu_f32_gemm_relu_with_unaligned_dimensions_matches_cpu_reference()
    {
        const int m = 35, k = 64, n = 70;
        var random = new Random(314);
        var x = RandomTensors.Floats(random, m * k);
        var w = RandomTensors.Floats(random, n * k);
        var bias = RandomTensors.Floats(random, n);
        var expected = new float[m * n];
        for (int r = 0; r < m; r++)
            for (int c = 0; c < n; c++)
            {
                double sum = bias[c];
                for (int j = 0; j < k; j++) sum += x[r * k + j] * w[c * k + j];
                expected[r * n + c] = MathF.Max(0f, (float)sum);
            }

        GpuTestSupport.ForEachHardwareAdapter(gpu =>
        {
            using var probe = new SubsampleOpsGpuProbe(gpu);
            GpuAssert.Close(expected, probe.F32GemmRelu(x, w, bias, m, n, k), 1e-3f);
        });
    }
}
