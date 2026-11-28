using ParakeetRuntime.Net.Transcription.Cpu.Kernels;
using ParakeetRuntime.Net.Transcription.ModelFile;

namespace ParakeetRuntime.Net.Tests.Transcription.Gpu;

internal static class CpuReference
{
    private const int Q8BlockValues = 32;

    public static double Q8Dot(float[] x, int xOffset, Q8Matrix w, int row)
    {
        double sum = 0;
        for (var b = 0; b < w.Blocks; b++)
        {
            double blockSum = 0;
            for (var i = 0; i < Q8BlockValues; i++)
                blockSum += x[xOffset + b * Q8BlockValues + i] * w.Q[row * w.K + b * Q8BlockValues + i];
            sum += blockSum * w.D[row * w.Blocks + b];
        }
        return sum;
    }

    public static float[] Q8Linear(float[] x, int m, Q8Matrix w, float[]? bias)
    {
        var y = new float[m * w.Rows];
        for (var row = 0; row < m; row++)
            for (var col = 0; col < w.Rows; col++)
                y[row * w.Rows + col] = (float)Q8Dot(x, row * w.K, w, col) + (bias?[col] ?? 0f);
        return y;
    }

    public static float[] Q8Vector(float[] x, Q8Matrix w)
    {
        var y = new float[w.Rows];
        for (int r = 0; r < w.Rows; r++)
            y[r] = (float)Q8Dot(x, 0, w, r);
        return y;
    }

    public static float[] Glu(float[] pointwise1, int t, int d)
    {
        var glu = new float[t * d];
        for (int frame = 0; frame < t; frame++)
            for (int ch = 0; ch < d; ch++)
                glu[frame * d + ch] = pointwise1[frame * 2 * d + ch] * ScalarActivation.Sigmoid(pointwise1[frame * 2 * d + d + ch]);
        return glu;
    }

    public static float[] DepthwiseConvBnSilu(float[] glu, float[] dw, float[] bnScale, float[] bnShift, int t, int d, int kernel)
    {
        var output = new float[t * d];
        for (int frame = 0; frame < t; frame++)
            for (int ch = 0; ch < d; ch++)
                output[frame * d + ch] = ScalarActivation.Silu(DepthwiseSum(glu, dw, frame, ch, t, d, kernel) * bnScale[ch] + bnShift[ch]);
        return output;
    }

    private static float DepthwiseSum(float[] glu, float[] dw, int frame, int ch, int t, int d, int kernel)
    {
        int pad = (kernel - 1) / 2;
        float s = 0;
        for (int k = 0; k < kernel; k++)
        {
            int ti = frame + k - pad;
            if (ti >= 0 && ti < t) s += glu[ti * d + ch] * dw[ch * kernel + k];
        }
        return s;
    }

    public static (float[] H, float[] C) LstmStep(float[] gatesFromInput, float[] gatesFromHidden, float[] bias, float[] cPrev)
    {
        int h = cPrev.Length;
        var hNew = new float[h];
        var cNew = new float[h];
        for (int k = 0; k < h; k++)
        {
            float ig = ScalarActivation.Sigmoid(gatesFromInput[k] + gatesFromHidden[k] + bias[k]);
            float fg = ScalarActivation.Sigmoid(gatesFromInput[h + k] + gatesFromHidden[h + k] + bias[h + k]);
            float gg = MathF.Tanh(gatesFromInput[2 * h + k] + gatesFromHidden[2 * h + k] + bias[2 * h + k]);
            float og = ScalarActivation.Sigmoid(gatesFromInput[3 * h + k] + gatesFromHidden[3 * h + k] + bias[3 * h + k]);
            cNew[k] = fg * cPrev[k] + ig * gg;
            hNew[k] = og * MathF.Tanh(cNew[k]);
        }
        return (hNew, cNew);
    }
}
