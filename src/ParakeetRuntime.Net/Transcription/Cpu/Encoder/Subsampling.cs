// Part of ParakeetRuntime.Net; a C# port of NeMo-Speech.cpp (Apache-2.0), see THIRD-PARTY-NOTICES.md.
using System.Numerics;
using System.Runtime.CompilerServices;
using ParakeetRuntime.Net.Transcription.Cpu.Kernels;
using ParakeetRuntime.Net.Transcription.ModelFile;

namespace ParakeetRuntime.Net.Transcription.Cpu.Encoder;

internal sealed unsafe class Subsampling
{
    const int Taps = 3;
    readonly int mels, channels;
    readonly float[] conv0ByTap, conv0Bias, depthwise2ByTap, depthwise2Bias, pointwise3Transposed, pointwise3Bias;
    readonly float[] depthwise5ByTap, depthwise5Bias, pointwise6Transposed, pointwise6Bias;
    readonly Q8Weights output;
    readonly EncoderScratch scratch = new();

    public Subsampling(Gguf g, int mels, int channels, Int8Path path)
    {
        (this.mels, this.channels) = (mels, channels);
        const string conv = "encoder.pre_encode.conv.";
        conv0ByTap = g.TransposedFloats(conv + "0.weight", channels); conv0Bias = g.Floats(conv + "0.bias");
        depthwise2ByTap = g.TransposedFloats(conv + "2.weight", channels); depthwise2Bias = g.Floats(conv + "2.bias");
        pointwise3Transposed = g.TransposedFloats(conv + "3.weight", channels); pointwise3Bias = g.Floats(conv + "3.bias");
        depthwise5ByTap = g.TransposedFloats(conv + "5.weight", channels); depthwise5Bias = g.Floats(conv + "5.bias");
        pointwise6Transposed = g.TransposedFloats(conv + "6.weight", channels); pointwise6Bias = g.Floats(conv + "6.bias");
        output = g.PackedQ8WithBias("encoder.pre_encode.out", path);
    }

    public (float[] Frames, int Count) Run(float[] feats, int frames, int validFrames)
    {
        using (scratch.BeginUtterance())
            return Subsample(feats, frames, validFrames);
    }

    public void ReleaseScratch() => scratch.Release();

    static int Halved(int length) => (length - 1) / 2 + 1;

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    (float[] Frames, int Count) Subsample(float[] feats, int frames, int validFrames)
    {
        int C = channels;
        int H1 = Halved(frames), W1 = Halved(mels), H2 = Halved(H1), W2 = Halved(W1);
        var y = EncoderScratch.Rent(H2 * W2 * C);
        KernelThreads.ForRanges(H2, (start, end) => Conv0ThenDepthwiseRows(feats, frames, H1, W1, W2, y, start, end));
        var z = EncoderScratch.Rent(H2 * W2 * C);
        FloatGemm.GemmReluInto(y, H2 * W2, pointwise3Transposed, C, C, pointwise3Bias, z);
        int H3 = Halved(H2), W3 = Halved(W2);
        var y2 = EncoderScratch.Rent(H3 * W3 * C);
        KernelThreads.For(H3, h => SecondDepthwiseRow(z, H2, W2, W3, y2, h));
        var a = EncoderScratch.Rent(H3 * W3 * C);
        FloatGemm.GemmReluInto(y2, H3 * W3, pointwise6Transposed, C, C, pointwise6Bias, a);
        int T = EncoderFrames.OfValidMelFrames(H3, validFrames);
        return (Q8Linear.Apply(ChannelMajorFrames(a, T, W3), T, output), T);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    void Conv0ThenDepthwiseRows(float[] feats, int frames, int H1, int W1, int W2, float[] y, int start, int end)
    {
        int C = channels;
        var conv0RowsOneDepthwiseRowReads = new float[Taps * W1 * C];
        float** input = stackalloc float*[Taps];
        fixed (float* fp = feats, rp = conv0RowsOneDepthwiseRowReads, yp = y, w0 = conv0ByTap, b0 = conv0Bias, w2 = depthwise2ByTap, b2 = depthwise2Bias)
            for (int h = start; h < end; h++)
            {
                for (int kh = 0; kh < Taps; kh++)
                    input[kh] = Conv0RowOrPadding(fp, frames, H1, 2 * h - 1 + kh, w0, b0, rp + kh * W1 * C, W1);
                DepthwiseRow(input, W1, W2, w2, b2, yp + h * W2 * C);
            }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    float* Conv0RowOrPadding(float* feats, int frames, int H1, int r, float* taps, float* bias, float* output, int W1)
    {
        if (r < 0 || r >= H1)
            return null;
        Conv0Row(feats, frames, mels, r, taps, bias, output, W1);
        return output;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    void Conv0Row(float* feats, int H, int W, int r, float* taps, float* bias, float* output, int W1)
    {
        int C = channels;
        int khFrom = Math.Max(0, 1 - 2 * r), khTo = Math.Min(Taps, H + 1 - 2 * r);
        for (int w = 0; w < W1; w++)
        {
            int kwFrom = Math.Max(0, 1 - 2 * w), kwTo = Math.Min(Taps, W + 1 - 2 * w);
            for (int c = 0; c < C; c += Vector<float>.Count)
            {
                var s = Vector.Load(bias + c);
                for (int kh = khFrom; kh < khTo; kh++)
                    for (int kw = kwFrom; kw < kwTo; kw++)
                        s += new Vector<float>(feats[(2 * r - 1 + kh) * W + 2 * w - 1 + kw]) * Vector.Load(taps + (kh * Taps + kw) * C + c);
                Vector.Max(s, Vector<float>.Zero).Store(output + w * C + c);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    void SecondDepthwiseRow(float[] z, int H2, int W2, int W3, float[] y2, int h)
    {
        int C = channels;
        float** input = stackalloc float*[Taps];
        fixed (float* zp = z, yp = y2, w5 = depthwise5ByTap, b5 = depthwise5Bias)
        {
            for (int kh = 0; kh < Taps; kh++) { int r = 2 * h - 1 + kh; input[kh] = r >= 0 && r < H2 ? zp + r * W2 * C : null; }
            DepthwiseRow(input, W2, W3, w5, b5, yp + h * W3 * C);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    void DepthwiseRow(float** inputRowsNullForPadding, int W, int Wout, float* taps, float* bias, float* output)
    {
        int C = channels;
        for (int w = 0; w < Wout; w++)
        {
            int kwFrom = Math.Max(0, 1 - 2 * w), kwTo = Math.Min(Taps, W + 1 - 2 * w);
            for (int c = 0; c < C; c += Vector<float>.Count)
            {
                var s = Vector.Load(bias + c);
                for (int kh = 0; kh < Taps; kh++)
                {
                    if (inputRowsNullForPadding[kh] == null) continue;
                    for (int kw = kwFrom; kw < kwTo; kw++)
                        s += Vector.Load(inputRowsNullForPadding[kh] + (2 * w - 1 + kw) * C + c) * Vector.Load(taps + (kh * Taps + kw) * C + c);
                }
                s.Store(output + w * C + c);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    float[] ChannelMajorFrames(float[] a, int T, int W3)
    {
        int C = channels;
        var channelMajorFrames = EncoderScratch.Rent(T * C * W3);
        for (int t = 0; t < T; t++) for (int w = 0; w < W3; w++) for (int c = 0; c < C; c++) channelMajorFrames[t * C * W3 + c * W3 + w] = a[(t * W3 + w) * C + c];
        return channelMajorFrames;
    }
}
