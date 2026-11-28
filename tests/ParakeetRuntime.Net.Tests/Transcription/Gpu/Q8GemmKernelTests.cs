using ParakeetRuntime.Net.Tests.Conditions;
using ParakeetRuntime.Net.Transcription.Cpu.Kernels;
using ParakeetRuntime.Net.Transcription.Gpu.Direct3D;
using ParakeetRuntime.Net.Transcription.Gpu;
using ParakeetRuntime.Net.Transcription.ModelFile;

namespace ParakeetRuntime.Net.Tests.Transcription.Gpu;

[Collection(nameof(OneGpuTestAtATime))]
public sealed class Q8GemmKernelTests
{
    private static readonly (string Entry, int Tile)[] Q8Kernels =
        [("Q8GemmMain", GpuQ8Gemm.LargeTile), ("Q8GemmSmallMain", GpuQ8Gemm.SmallTile)];

    [GpuTheory]
    [InlineData(1, 32, 3, false)]
    [InlineData(7, 64, 19, true)]
    [InlineData(32, 128, 64, false)]
    [InlineData(65, 256, 130, true)]
    [InlineData(455, 128, 131, true)]
    [InlineData(97, 96, 200, false)]
    public void Gpu_q8_linear_matches_cpu_reference(int m, int k, int n, bool withBias)
    {
        foreach (var (entry, tile) in Q8Kernels)
            Q8LinearMatchesCpuReference(m, k, n, withBias, entry, tile);
    }

    private static void Q8LinearMatchesCpuReference(int m, int k, int n, bool withBias, string entry, int tile)
    {
        var random = new Random(m * 10000 + k * 100 + n + (withBias ? 1 : 0));
        var x = RandomTensors.Floats(random, m * k, range: 4);
        var w = RandomTensors.Q8(random, n, k);
        float[]? bias = withBias ? RandomTensors.Floats(random, n) : null;
        var expected = CpuReference.Q8Linear(x, m, w, bias);

        GpuTestSupport.ForEachHardwareAdapter(gpu =>
        {
            using var runner = new Q8GpuLinearProbe(gpu, w, bias, entry, tile);
            var actual = runner.Linear(x, m);

            for (var i = 0; i < expected.Length; i++)
                Assert.True(Math.Abs(expected[i] - actual[i]) <= 1e-3f * Math.Max(1f, Math.Abs(expected[i])), $"{entry} on {gpu.AdapterName}: element {i} (row {i / n}, column {i % n}) is {actual[i]}, expected {expected[i]}");
        });
    }

    private static (float[] X, Q8Matrix W, float[] Bias) RandomQ8Linear(int seed, int m, int k, int n)
    {
        var random = new Random(seed);
        var x = RandomTensors.Floats(random, m * k);
        var w = RandomTensors.Q8(random, n, k);
        var bias = RandomTensors.Floats(random, n);
        return (x, w, bias);
    }

    private static int[] Bits(float[] values) => values.Select(BitConverter.SingleToInt32Bits).ToArray();

    [GpuTheory]
    [InlineData(150, true)]
    [InlineData(170, false)]
    [InlineData(128, false)]
    public void Gpu_q8_linear_kernels_give_the_same_bits(int m, bool withBias)
    {
        const int k = 1024, n = 203;
        var (x, w, randomBias) = RandomQ8Linear(7, m, k, n);
        var bias = withBias ? randomBias : null;
        var residual = RandomQ8Linear(8, m, n, 32).X;

        GpuTestSupport.ForEachHardwareAdapter(gpu =>
        {
            using var large = new Q8GpuLinearProbe(gpu, w, bias, Q8Kernels[0].Entry, Q8Kernels[0].Tile);
            using var small = new Q8GpuLinearProbe(gpu, w, bias, Q8Kernels[1].Entry, Q8Kernels[1].Tile);

            foreach (var epilogue in Enum.GetValues<GpuEpilogue>())
                Assert.Equal(Bits(small.Linear(x, m, epilogue, residual)), Bits(large.Linear(x, m, epilogue, residual)));
        });
    }

    [GpuFact]
    public void Gpu_q8_linear_reads_its_input_at_an_srv_and_byte_offset()
    {
        const int m = 97, k = 64, n = 96;
        var (x, w, bias) = RandomQ8Linear(9, m, k, n);

        GpuTestSupport.ForEachHardwareAdapter(gpu =>
        {
            foreach (var (entry, tile) in Q8Kernels)
            {
                using var probe = new Q8GpuLinearProbe(gpu, w, bias, entry, tile);
                Assert.Equal(Bits(probe.Linear(x, m)), Bits(probe.Linear(x, m, inputOffset: (256, 3 * k * 4))));
            }
        });
    }

    [GpuFact]
    public void Gpu_q8_linear_epilogues_match_cpu_reference()
    {
        const int m = 67, k = 64, n = 67;
        var random = new Random(42);
        var x = RandomTensors.Floats(random, m * k);
        var residual = RandomTensors.Floats(random, m * n);
        var w = RandomTensors.Q8(random, n, k, scaleDivisor: 100f);
        var bias = RandomTensors.Floats(random, n);

        GpuTestSupport.ForEachHardwareAdapter(gpu =>
        {
            foreach (var (entry, tile) in Q8Kernels)
                EpiloguesMatchThePlainResult(gpu, w, bias, entry, tile, x, m, residual);
        });
    }

    private static void EpiloguesMatchThePlainResult(D3D12Device gpu, Q8Matrix w, float[] bias, string entry, int tile, float[] x, int m, float[] residual)
    {
        using var runner = new Q8GpuLinearProbe(gpu, w, bias, entry, tile);
        var plain = runner.Linear(x, m);
        var silu = runner.Linear(x, m, GpuEpilogue.Silu);
        var addRes = runner.Linear(x, m, GpuEpilogue.AddResidual, residual);
        var addHalf = runner.Linear(x, m, GpuEpilogue.AddHalfResidual, residual);

        for (var i = 0; i < plain.Length; i++)
        {
            Assert.Equal(ScalarActivation.Silu(plain[i]), silu[i], tolerance: 1e-4f * Math.Max(1f, Math.Abs(plain[i])));
            Assert.Equal(residual[i] + plain[i], addRes[i], tolerance: 1e-4f * Math.Max(1f, Math.Abs(residual[i] + plain[i])));
            Assert.Equal(residual[i] + 0.5f * plain[i], addHalf[i], tolerance: 1e-4f * Math.Max(1f, Math.Abs(residual[i] + 0.5f * plain[i])));
        }
    }
}
