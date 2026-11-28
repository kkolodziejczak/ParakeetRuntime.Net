// Part of ParakeetRuntime.Net; a C# port of NeMo-Speech.cpp (Apache-2.0), see THIRD-PARTY-NOTICES.md.
namespace ParakeetRuntime.Net.Transcription.Cpu.Kernels;

internal static class Q8Linear
{
    public static float[] Apply(float[] x, int m, Q8Weights w, Activation activation = Activation.None)
    {
        var y = EncoderScratch.Rent(checked(m * w.Rows));
        ApplyInto(x, m, w, y, activation);
        return y;
    }

    public static void ApplyInto(float[] x, int m, Q8Weights w, float[] y, Activation activation = Activation.None) =>
        Product(ActivationQuantizer.Quantize(x, m, w.K), w, y, new Epilogue(activation, Add: false, Scale: 1));

    public static void AddScaled(float[] x, int m, Q8Weights w, float scale, float[] target) =>
        Product(ActivationQuantizer.Quantize(x, m, w.K), w, target, new Epilogue(Activation.None, Add: true, Scale: scale));

    static void Product(Q8Activations xq, Q8Weights w, float[] y, Epilogue e)
    {
        switch (w.Path)
        {
            case Int8Path.AvxVnniInt8: PackedQ8Gemm.Multiply<VnniInt8Dot>(xq, w, y, e); break;
            case Int8Path.AvxVnni: PackedQ8Gemm.Multiply<VnniDot>(xq, w, y, e); break;
            case Int8Path.Avx2: PackedQ8Gemm.Multiply<Avx2Dot>(xq, w, y, e); break;
            default: PortableQ8Gemm.Multiply(xq, w, y, e); break;
        }
    }
}
