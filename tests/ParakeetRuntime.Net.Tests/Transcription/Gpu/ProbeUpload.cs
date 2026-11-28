using ParakeetRuntime.Net.Transcription.Gpu.Direct3D;
using ParakeetRuntime.Net.Transcription.ModelFile;

namespace ParakeetRuntime.Net.Tests.Transcription.Gpu;

internal static unsafe class ProbeUpload
{
    public static ulong ScaleBytes(Q8Matrix w) => (ulong)((w.D.Length + 1) / 2 * 4);

    public static ulong BiasBytes(float[]? bias) => (ulong)((bias?.Length ?? 1) * 4);

    public static void Quants(GpuBuffer upload, Q8Matrix w)
    {
        w.Q.AsSpan().CopyTo(new Span<sbyte>((sbyte*)upload.Map(), w.Q.Length));
        upload.Unmap();
    }

    public static void Scales(GpuBuffer upload, Q8Matrix w)
    {
        var pD = (ushort*)upload.Map();
        for (int i = 0; i < w.D.Length; i++) pD[i] = BitConverter.HalfToUInt16Bits((Half)w.D[i]);
        if ((w.D.Length & 1) != 0) pD[w.D.Length] = 0;
        upload.Unmap();
    }

    public static void Bias(GpuBuffer upload, float[]? bias)
    {
        var pB = (float*)upload.Map();
        if (bias is not null) bias.AsSpan().CopyTo(new Span<float>(pB, bias.Length)); else pB[0] = 0f;
        upload.Unmap();
    }
}
