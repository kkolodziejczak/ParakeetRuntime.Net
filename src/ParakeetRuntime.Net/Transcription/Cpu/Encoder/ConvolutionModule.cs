// Part of ParakeetRuntime.Net; a C# port of NeMo-Speech.cpp (Apache-2.0), see THIRD-PARTY-NOTICES.md.
using System.Numerics;
using System.Runtime.CompilerServices;
using ParakeetRuntime.Net.Transcription.Cpu.Kernels;
using ParakeetRuntime.Net.Transcription.ModelFile;

namespace ParakeetRuntime.Net.Transcription.Cpu.Encoder;

internal sealed unsafe class ConvolutionModule
{
    const float BatchNormEpsilon = 1e-5f;
    readonly int d, kernel;
    readonly LayerNormWeights norm;
    readonly Q8Weights pointwise1, pointwise2;
    readonly float[] depthwiseByTap, batchNormScale, batchNormShift;

    public ConvolutionModule(Gguf g, string layer, ModelShape shape, Int8Path path)
    {
        (d, kernel) = (shape.Width, shape.ConvolutionKernel);
        string conv = layer + "conv.";
        norm = LayerNormWeights.Load(g, layer + "norm_conv");
        pointwise1 = g.PackedQ8(conv + "pointwise_conv1.weight", path);
        pointwise2 = g.PackedQ8(conv + "pointwise_conv2.weight", path);
        depthwiseByTap = g.TransposedFloats(conv + "depthwise_conv.weight", d);
        (batchNormScale, batchNormShift) = FoldedBatchNorm(
            g.Floats(conv + "batch_norm.weight"), g.Floats(conv + "batch_norm.bias"),
            g.Floats(conv + "batch_norm.running_mean"), g.Floats(conv + "batch_norm.running_var"));
    }

    (float[] Scale, float[] Shift) FoldedBatchNorm(float[] w, float[] b, float[] mean, float[] var)
    {
        var scale = new float[d]; var shift = new float[d];
        for (int c = 0; c < d; c++) { scale[c] = w[c] / MathF.Sqrt(var[c] + BatchNormEpsilon); shift[c] = b[c] - mean[c] * scale[c]; }
        return (scale, shift);
    }

    public void Add(float[] x, int T)
    {
        var c = Q8Linear.Apply(norm.Apply(x, T), T, pointwise1);
        var dwo = DepthwiseConvolutionBatchNormSilu(Glu(c, T), T);
        Q8Linear.AddScaled(dwo, T, pointwise2, 1f, x);
    }

    float[] Glu(float[] c, int T)
    {
        var glu = EncoderScratch.Rent(T * d);
        KernelThreads.For(T, [MethodImpl(MethodImplOptions.AggressiveOptimization)] (t) =>
        {
            fixed (float* cp = c, gp = glu)
                for (int ch = 0; ch < d; ch += Vector<float>.Count)
                {
                    var a = Vector.Load(cp + t * 2 * d + ch); var gate = Vector.Load(cp + t * 2 * d + d + ch);
                    (a / (Vector<float>.One + Vector.Exp(-gate))).Store(gp + t * d + ch);
                }
        });
        return glu;
    }

    float[] DepthwiseConvolutionBatchNormSilu(float[] glu, int T)
    {
        var dwo = EncoderScratch.Rent(T * d); int pad = (kernel - 1) / 2;
        KernelThreads.For(T, [MethodImpl(MethodImplOptions.AggressiveOptimization)] (t) =>
        {
            fixed (float* gp = glu, op = dwo, wp = depthwiseByTap, sp = batchNormScale, hp = batchNormShift)
                for (int ch = 0; ch < d; ch += Vector<float>.Count)
                {
                    var s = Vector<float>.Zero;
                    for (int k = Math.Max(0, pad - t); k < Math.Min(kernel, T + pad - t); k++)
                        s += Vector.Load(gp + (t + k - pad) * d + ch) * Vector.Load(wp + k * d + ch);
                    var y = s * Vector.Load(sp + ch) + Vector.Load(hp + ch);
                    (y / (Vector<float>.One + Vector.Exp(-y))).Store(op + t * d + ch);
                }
        });
        return dwo;
    }
}
