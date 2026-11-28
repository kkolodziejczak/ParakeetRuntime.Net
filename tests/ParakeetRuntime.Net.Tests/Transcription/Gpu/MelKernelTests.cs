using ParakeetRuntime.Net.Tests.Conditions;
using ParakeetRuntime.Net.Transcription.ModelFile;
using ParakeetRuntime.Net.Transcription;

namespace ParakeetRuntime.Net.Tests.Transcription.Gpu;

[Collection(nameof(OneGpuTestAtATime))]
public sealed class MelKernelTests
{
    [GpuTheory]
    [InlineData(8000)]
    [InlineData(10)]
    public void Gpu_mel_matches_cpu_reference(int sampleCount)
    {
        var path = Path.Combine(Path.GetTempPath(), $"mel-test-{Guid.NewGuid():N}.gguf");
        try
        {
            var random = new Random(77);
            WriteMelOnlyModel(path, random);

            using var g = new Gguf(path);
            var mel = new Mel(g);
            var audio = Enumerable.Range(0, sampleCount).Select(i => MathF.Sin(i * 0.05f) * 0.3f + (float)(random.NextDouble() - 0.5) * 0.1f).ToArray();
            var expected = mel.Compute(audio, out int expectedFrames);

            GpuTestSupport.ForEachHardwareAdapter(gpu =>
            {
                using var probe = new MelOpsGpuProbe(gpu);
                var actual = probe.Compute(audio, mel, out int actualFrames);

                Assert.Equal(expectedFrames, actualFrames);
                GpuAssert.Close(expected, actual, 1e-3f);
            });
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }

    private static void WriteMelOnlyModel(string path, Random random)
    {
        var fb = Enumerable.Range(0, 128 * 257).Select(_ => (float)random.NextDouble() * 0.1f).ToArray();
        using var ms = new MemoryStream();
        using var bw = new BinaryWriter(ms);
        void WriteStr(string s) { var b = System.Text.Encoding.UTF8.GetBytes(s); bw.Write((long)b.Length); bw.Write(b); }
        bw.Write(0x46554747u); bw.Write(3u);
        bw.Write(1L);
        bw.Write(6L);
        WriteStr("asr.preprocessor.n_fft"); bw.Write(5); bw.Write(512);
        WriteStr("asr.preprocessor.sample_rate"); bw.Write(5); bw.Write(16000);
        WriteStr("asr.preprocessor.window_stride"); bw.Write(6); bw.Write(0.01f);
        WriteStr("asr.preprocessor.window_size"); bw.Write(6); bw.Write(0.025f);
        WriteStr("asr.preprocessor.features"); bw.Write(5); bw.Write(128);
        WriteStr("asr.preprocessor.preemph"); bw.Write(6); bw.Write(0.97f);
        WriteStr("preprocessor.fb"); bw.Write(2); bw.Write(257L); bw.Write(128L); bw.Write(0); bw.Write(0L);
        long pad = ((ms.Length + 31) / 32 * 32) - ms.Length;
        bw.Write(new byte[pad]);
        foreach (var v in fb) bw.Write(v);
        File.WriteAllBytes(path, ms.ToArray());
    }
}
