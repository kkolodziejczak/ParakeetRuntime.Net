using System.Runtime.CompilerServices;
using ParakeetRuntime.Net.AudioConversion;

namespace ParakeetRuntime.Net.Transcription;

internal static class WpeDereverberator
{
    private const int FftSize = 512;
    private const int HopSize = 128;
    private const int Bins = FftSize / 2 + 1;
    private const int Taps = 10;
    private const int Delay = 3;
    private const int Iterations = 3;
    private const int BlockSamples = 60 * Wav.SampleRate;
    private const int OverlapSamples = 2 * Wav.SampleRate;
    private const int MinTailSamples = 15 * Wav.SampleRate;
    private const int SingleBlockLimitSamples = BlockSamples + MinTailSamples;
    private const float FloorPower = 1e-6f;
    private const double Ridge = 1e-4;

    private static readonly float[] HannWindow = BuildHannWindow(FftSize);
    private static readonly float[] TwiddleCos = BuildTwiddle(FftSize, cos: true);
    private static readonly float[] TwiddleSin = BuildTwiddle(FftSize, cos: false);

    public static float[] Process(float[] samples, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(samples);
        cancellationToken.ThrowIfCancellationRequested();
        if (samples.Length <= SingleBlockLimitSamples)
            return ProcessBlock(SanitizeCopy(samples, 0, samples.Length), cancellationToken);
        return ProcessOverlappingBlocks(samples, cancellationToken);
    }

    private static float[] ProcessOverlappingBlocks(float[] samples, CancellationToken ct)
    {
        var output = new float[samples.Length];
        int step = BlockSamples - OverlapSamples;
        int pos = 0;
        while (pos < samples.Length)
        {
            ct.ThrowIfCancellationRequested();
            int len = NextBlockLength(samples.Length, pos);
            var derev = ProcessBlock(SanitizeCopy(samples, pos, len), ct);
            BlendBlock(output, derev, pos, hasPriorOverlap: pos > 0);
            if (pos + len >= samples.Length)
                break;
            pos += step;
        }
        return output;
    }

    private static int NextBlockLength(int totalLength, int pos)
    {
        int remaining = totalLength - pos;
        if (remaining <= SingleBlockLimitSamples)
            return remaining;
        return BlockSamples;
    }

    private static void BlendBlock(float[] output, float[] block, int pos, bool hasPriorOverlap)
    {
        if (!hasPriorOverlap)
        {
            Array.Copy(block, 0, output, pos, block.Length);
            return;
        }
        int fade = Math.Min(OverlapSamples, block.Length);
        for (int i = 0; i < fade; i++)
        {
            float alpha = (float)(0.5 - 0.5 * Math.Cos(Math.PI * i / Math.Max(fade - 1, 1)));
            output[pos + i] = output[pos + i] * (1f - alpha) + block[i] * alpha;
        }
        if (block.Length > fade)
            Array.Copy(block, fade, output, pos + fade, block.Length - fade);
    }

    private static float[] SanitizeCopy(float[] source, int offset, int length)
    {
        var copy = new float[length];
        for (int i = 0; i < length; i++)
        {
            float v = source[offset + i];
            copy[i] = float.IsFinite(v) ? v : 0f;
        }
        return copy;
    }

    private static float[] ProcessBlock(float[] block, CancellationToken ct)
    {
        int frames = FrameCount(block.Length);
        if (frames <= Taps + Delay + 2)
            return block;
        var (re, im) = ForwardStft(block, frames, ct);
        DereverberateAllBins(re, im, frames, ct);
        var reconstructed = InverseStft(re, im, frames, block.Length, ct);
        return MatchRms(block, reconstructed);
    }

    private static int FrameCount(int sampleCount) => sampleCount / HopSize + 1;

    private static (float[] Re, float[] Im) ForwardStft(float[] block, int frames, CancellationToken ct)
    {
        var re = new float[Bins * frames];
        var im = new float[Bins * frames];
        var parallel = new ParallelOptions { CancellationToken = ct };
        Parallel.For(0, frames, parallel, frame => AnalyzeFrame(block, frame, frames, re, im));
        return (re, im);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void AnalyzeFrame(float[] block, int frame, int frames, float[] reOut, float[] imOut)
    {
        var fftRe = new float[FftSize];
        var fftIm = new float[FftSize];
        int centerStart = frame * HopSize - FftSize / 2;
        for (int i = 0; i < FftSize; i++)
        {
            int idx = centerStart + i;
            if ((uint)idx < (uint)block.Length)
                fftRe[i] = block[idx] * HannWindow[i];
        }
        RunFft(fftRe, fftIm, inverse: false);
        for (int bin = 0; bin < Bins; bin++)
        {
            int offset = bin * frames + frame;
            reOut[offset] = fftRe[bin];
            imOut[offset] = fftIm[bin];
        }
    }

    private static void DereverberateAllBins(float[] re, float[] im, int frames, CancellationToken ct)
    {
        var parallel = new ParallelOptions { CancellationToken = ct };
        Parallel.For(0, Bins, parallel, bin => DereverberateBin(re, im, bin * frames, frames, ct));
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void DereverberateBin(float[] yRe, float[] yIm, int binOffset, int frames, CancellationToken ct)
    {
        var xRe = new float[frames];
        var xIm = new float[frames];
        Array.Copy(yRe, binOffset, xRe, 0, frames);
        Array.Copy(yIm, binOffset, xIm, 0, frames);
        var invVar = new float[frames];
        var rMatRe = new double[Taps * Taps];
        var rMatIm = new double[Taps * Taps];
        var rhsRe = new double[Taps];
        var rhsIm = new double[Taps];
        var gRe = new double[Taps];
        var gIm = new double[Taps];

        for (int iter = 0; iter < Iterations; iter++)
        {
            ct.ThrowIfCancellationRequested();
            ComputeInverseVariance(xRe, xIm, invVar);
            AccumulateNormalEquations(yRe, yIm, binOffset, frames, invVar, rMatRe, rMatIm, rhsRe, rhsIm);
            SolveComplexLinearSystem(rMatRe, rMatIm, rhsRe, rhsIm, gRe, gIm);
            SubtractReverb(yRe, yIm, binOffset, frames, gRe, gIm, xRe, xIm);
        }

        Array.Copy(xRe, 0, yRe, binOffset, frames);
        Array.Copy(xIm, 0, yIm, binOffset, frames);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ComputeInverseVariance(float[] xRe, float[] xIm, float[] invVar)
    {
        for (int t = 0; t < xRe.Length; t++)
        {
            float p = xRe[t] * xRe[t] + xIm[t] * xIm[t];
            invVar[t] = float.IsFinite(p) ? 1f / MathF.Max(p, FloorPower) : 1f / FloorPower;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void AccumulateNormalEquations(
        float[] yRe,
        float[] yIm,
        int o,
        int frames,
        float[] invVar,
        double[] matRe,
        double[] matIm,
        double[] rhsRe,
        double[] rhsIm)
    {
        Array.Clear(matRe);
        Array.Clear(matIm);
        Array.Clear(rhsRe);
        Array.Clear(rhsIm);
        for (int k = 0; k < Taps; k++)
            AccumulateRow(yRe, yIm, o, frames, invVar, k, matRe, matIm, rhsRe, rhsIm);
        MirrorLowerTriangleAndAddRidge(matRe, matIm);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void AccumulateRow(
        float[] yRe,
        float[] yIm,
        int o,
        int frames,
        float[] invVar,
        int k,
        double[] matRe,
        double[] matIm,
        double[] rhsRe,
        double[] rhsIm)
    {
        int lagK = Delay + k;
        AccumulateCrossCorrelation(yRe, yIm, o, frames, invVar, lagK, out rhsRe[k], out rhsIm[k]);
        for (int j = k; j < Taps; j++)
            AccumulateCovarianceEntry(yRe, yIm, o, frames, invVar, lagK, Delay + j, out matRe[k * Taps + j], out matIm[k * Taps + j]);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void AccumulateCrossCorrelation(
        float[] yRe,
        float[] yIm,
        int o,
        int frames,
        float[] invVar,
        int lagK,
        out double sumRe,
        out double sumIm)
    {
        double sr = 0.0, si = 0.0;
        for (int t = lagK; t < frames; t++)
        {
            double w = invVar[t];
            double kr = yRe[o + t - lagK], ki = yIm[o + t - lagK];
            double yr = yRe[o + t], yi = yIm[o + t];
            sr += w * (kr * yr + ki * yi);
            si += w * (kr * yi - ki * yr);
        }
        sumRe = sr;
        sumIm = si;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void AccumulateCovarianceEntry(
        float[] yRe,
        float[] yIm,
        int o,
        int frames,
        float[] invVar,
        int lagK,
        int lagJ,
        out double sumRe,
        out double sumIm)
    {
        double sr = 0.0, si = 0.0;
        int start = Math.Max(lagK, lagJ);
        for (int t = start; t < frames; t++)
        {
            double w = invVar[t];
            double kr = yRe[o + t - lagK], ki = yIm[o + t - lagK];
            double jr = yRe[o + t - lagJ], ji = yIm[o + t - lagJ];
            sr += w * (kr * jr + ki * ji);
            si += w * (kr * ji - ki * jr);
        }
        sumRe = sr;
        sumIm = si;
    }

    private static void MirrorLowerTriangleAndAddRidge(double[] matRe, double[] matIm)
    {
        for (int k = 0; k < Taps; k++)
        {
            matRe[k * Taps + k] += Ridge;
            matIm[k * Taps + k] = 0.0;
            for (int j = k + 1; j < Taps; j++)
            {
                matRe[j * Taps + k] = matRe[k * Taps + j];
                matIm[j * Taps + k] = -matIm[k * Taps + j];
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void SolveComplexLinearSystem(
        double[] aRe,
        double[] aIm,
        double[] bRe,
        double[] bIm,
        double[] xRe,
        double[] xIm)
    {
        Array.Copy(bRe, xRe, Taps);
        Array.Copy(bIm, xIm, Taps);
        for (int col = 0; col < Taps; col++)
        {
            int pivot = PivotRow(aRe, aIm, col);
            SwapRows(aRe, aIm, xRe, xIm, col, pivot);
            EliminateColumn(aRe, aIm, xRe, xIm, col);
        }
        BackSubstitute(aRe, aIm, xRe, xIm);
    }

    private static int PivotRow(double[] aRe, double[] aIm, int col)
    {
        int best = col;
        double bestNorm = ComplexNormSq(aRe[col * Taps + col], aIm[col * Taps + col]);
        for (int r = col + 1; r < Taps; r++)
        {
            double norm = ComplexNormSq(aRe[r * Taps + col], aIm[r * Taps + col]);
            if (norm > bestNorm)
                (best, bestNorm) = (r, norm);
        }
        return best;
    }

    private static void SwapRows(double[] aRe, double[] aIm, double[] xRe, double[] xIm, int r1, int r2)
    {
        if (r1 == r2)
            return;
        for (int c = 0; c < Taps; c++)
        {
            (aRe[r1 * Taps + c], aRe[r2 * Taps + c]) = (aRe[r2 * Taps + c], aRe[r1 * Taps + c]);
            (aIm[r1 * Taps + c], aIm[r2 * Taps + c]) = (aIm[r2 * Taps + c], aIm[r1 * Taps + c]);
        }
        (xRe[r1], xRe[r2]) = (xRe[r2], xRe[r1]);
        (xIm[r1], xIm[r2]) = (xIm[r2], xIm[r1]);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void EliminateColumn(double[] aRe, double[] aIm, double[] xRe, double[] xIm, int col)
    {
        double pr = aRe[col * Taps + col], pi = aIm[col * Taps + col];
        double denom = Math.Max(ComplexNormSq(pr, pi), 1e-24);
        for (int r = col + 1; r < Taps; r++)
            EliminateRow(aRe, aIm, xRe, xIm, col, r, pr, pi, denom);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void EliminateRow(
        double[] aRe,
        double[] aIm,
        double[] xRe,
        double[] xIm,
        int col,
        int row,
        double pr,
        double pi,
        double denom)
    {
        double ar = aRe[row * Taps + col], ai = aIm[row * Taps + col];
        double fr = (ar * pr + ai * pi) / denom;
        double fi = (ai * pr - ar * pi) / denom;
        for (int c = col + 1; c < Taps; c++)
        {
            double cr = aRe[col * Taps + c], ci = aIm[col * Taps + c];
            aRe[row * Taps + c] -= fr * cr - fi * ci;
            aIm[row * Taps + c] -= fr * ci + fi * cr;
        }
        xRe[row] -= fr * xRe[col] - fi * xIm[col];
        xIm[row] -= fr * xIm[col] + fi * xRe[col];
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void BackSubstitute(double[] aRe, double[] aIm, double[] xRe, double[] xIm)
    {
        for (int r = Taps - 1; r >= 0; r--)
        {
            double sr = xRe[r], si = xIm[r];
            for (int c = r + 1; c < Taps; c++)
            {
                double ar = aRe[r * Taps + c], ai = aIm[r * Taps + c];
                sr -= ar * xRe[c] - ai * xIm[c];
                si -= ar * xIm[c] + ai * xRe[c];
            }
            double pr = aRe[r * Taps + r], pi = aIm[r * Taps + r];
            double denom = Math.Max(ComplexNormSq(pr, pi), 1e-24);
            xRe[r] = (sr * pr + si * pi) / denom;
            xIm[r] = (si * pr - sr * pi) / denom;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void SubtractReverb(
        float[] yRe,
        float[] yIm,
        int o,
        int frames,
        double[] gRe,
        double[] gIm,
        float[] xRe,
        float[] xIm)
    {
        for (int t = 0; t < frames; t++)
        {
            double revRe = 0.0, revIm = 0.0;
            int maxK = Math.Min(Taps, t - Delay + 1);
            for (int k = 0; k < maxK; k++)
            {
                int idx = o + t - Delay - k;
                double yr = yRe[idx], yi = yIm[idx];
                revRe += yr * gRe[k] - yi * gIm[k];
                revIm += yr * gIm[k] + yi * gRe[k];
            }
            xRe[t] = (float)(yRe[o + t] - revRe);
            xIm[t] = (float)(yIm[o + t] - revIm);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static float[] InverseStft(float[] re, float[] im, int frames, int sampleCount, CancellationToken ct)
    {
        var output = new float[sampleCount];
        var windowSum = new float[sampleCount];
        var fftRe = new float[FftSize];
        var fftIm = new float[FftSize];
        for (int frame = 0; frame < frames; frame++)
        {
            if ((frame & 255) == 0)
                ct.ThrowIfCancellationRequested();
            FillConjugateSymmetricSpectrum(re, im, frame, frames, fftRe, fftIm);
            RunFft(fftRe, fftIm, inverse: true);
            OverlapAddFrame(fftRe, frame, output, windowSum);
        }
        NormalizeOverlapAdd(output, windowSum);
        return output;
    }

    private static void FillConjugateSymmetricSpectrum(float[] re, float[] im, int frame, int frames, float[] fftRe, float[] fftIm)
    {
        for (int bin = 0; bin < Bins; bin++)
        {
            int idx = bin * frames + frame;
            fftRe[bin] = re[idx];
            fftIm[bin] = im[idx];
        }
        for (int bin = 1; bin < Bins - 1; bin++)
        {
            fftRe[FftSize - bin] = fftRe[bin];
            fftIm[FftSize - bin] = -fftIm[bin];
        }
    }

    private static void OverlapAddFrame(float[] fftRe, int frame, float[] output, float[] windowSum)
    {
        int centerStart = frame * HopSize - FftSize / 2;
        for (int i = 0; i < FftSize; i++)
        {
            int idx = centerStart + i;
            if ((uint)idx >= (uint)output.Length)
                continue;
            float w = HannWindow[i];
            output[idx] += fftRe[i] * w;
            windowSum[idx] += w * w;
        }
    }

    private static void NormalizeOverlapAdd(float[] output, float[] windowSum)
    {
        for (int i = 0; i < output.Length; i++)
            if (windowSum[i] > 1e-6f)
                output[i] /= windowSum[i];
    }

    internal static float[] MatchRms(float[] source, float[] processed)
    {
        ArgumentNullException.ThrowIfNull(source);
        ArgumentNullException.ThrowIfNull(processed);
        double inRms = Rms(source), outRms = Rms(processed);
        double scale = ValidScaleInputs(inRms, outRms) ? inRms / outRms : double.NaN;
        if (!double.IsFinite(scale))
            return SanitizeCopy(source, 0, source.Length);
        for (int i = 0; i < processed.Length; i++)
            processed[i] = float.IsFinite(processed[i]) ? (float)Math.Clamp(processed[i] * scale, -1.0, 1.0) : 0f;
        return processed;
    }

    private static bool ValidScaleInputs(double inRms, double outRms) =>
        double.IsFinite(inRms) && double.IsFinite(outRms) && inRms >= 1e-8 && outRms >= 1e-8;

    private static double Rms(float[] x)
    {
        double sum = 0.0;
        for (int i = 0; i < x.Length; i++)
            sum += (double)x[i] * x[i];
        return Math.Sqrt(sum / Math.Max(x.Length, 1));
    }

    private static double ComplexNormSq(double r, double i) => r * r + i * i;

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void RunFft(float[] re, float[] im, bool inverse)
    {
        BitReverse(re, im);
        float sign = inverse ? -1f : 1f;
        for (int len = 2, at = 0; len <= FftSize; at += len / 2, len <<= 1)
            ButterflyStage(re, im, len, at, sign);
        if (inverse)
            ScaleByInverseLength(re, im);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ButterflyStage(float[] re, float[] im, int len, int at, float sign)
    {
        int half = len >> 1;
        for (int i = 0; i < FftSize; i += len)
        {
            for (int k = 0; k < half; k++)
            {
                float wr = TwiddleCos[at + k], wi = sign * TwiddleSin[at + k];
                int a = i + k, b = a + half;
                float xr = re[b] * wr - im[b] * wi, xi = re[b] * wi + im[b] * wr;
                re[b] = re[a] - xr;
                im[b] = im[a] - xi;
                re[a] += xr;
                im[a] += xi;
            }
        }
    }

    private static void ScaleByInverseLength(float[] re, float[] im)
    {
        const float inv = 1f / FftSize;
        for (int i = 0; i < FftSize; i++)
        {
            re[i] *= inv;
            im[i] *= inv;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void BitReverse(float[] re, float[] im)
    {
        for (int i = 1, j = 0; i < FftSize; i++)
        {
            int bit = FftSize >> 1;
            for (; (j & bit) != 0; bit >>= 1)
                j ^= bit;
            j ^= bit;
            if (i < j)
            {
                (re[i], re[j]) = (re[j], re[i]);
                (im[i], im[j]) = (im[j], im[i]);
            }
        }
    }

    private static float[] BuildHannWindow(int n)
    {
        var w = new float[n];
        for (int i = 0; i < n; i++)
            w[i] = (float)(0.5 - 0.5 * Math.Cos(2.0 * Math.PI * i / n));
        return w;
    }

    private static float[] BuildTwiddle(int n, bool cos)
    {
        var table = new float[n];
        for (int len = 2, at = 0; len <= n; at += len / 2, len <<= 1)
        {
            double ang = -2.0 * Math.PI / len;
            for (int k = 0; k < len / 2; k++)
                table[at + k] = (float)(cos ? Math.Cos(ang * k) : Math.Sin(ang * k));
        }
        return table;
    }
}
