namespace ParakeetRuntime.Net.AudioConversion;

internal static class PolyphaseKaiserFilter
{
    private const double KaiserBeta = 8.6;
    private const int BesselSeriesTerms = 30;

    public static float[] Design(int phases, int taps, int halfTaps, double cutoff)
    {
        var filters = new float[phases * taps];
        var i0Beta = BesselI0(KaiserBeta);
        for (var phase = 0; phase < phases; phase++)
            for (var k = 0; k < taps; k++)
                filters[phase * taps + k] = Tap(k - halfTaps + 1 - (double)phase / phases, halfTaps, cutoff, i0Beta);
        return filters;
    }

    private static float Tap(double x, int halfTaps, double cutoff, double i0Beta)
    {
        var ratio = x / halfTaps;
        if (Math.Abs(ratio) >= 1)
            return 0;
        var window = BesselI0(KaiserBeta * Math.Sqrt(1 - ratio * ratio)) / i0Beta;
        var arg = Math.PI * x * cutoff;
        return (float)(cutoff * (arg == 0 ? 1 : Math.Sin(arg) / arg) * window);
    }

    private static double BesselI0(double x)
    {
        double sum = 1, term = 1, half = x / 2;
        for (var k = 1; k < BesselSeriesTerms; k++)
        {
            term *= half / k;
            sum += term * term;
        }
        return sum;
    }
}
