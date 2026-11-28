namespace ParakeetRuntime.Net.Transcription.Gpu;

internal static class GpuSubmitBudget
{
    public const double MillisecondsUnderGpuTimeout = 350.0;

    public static double TrackSlowerAtOnceFasterGradually(double previous, double sample) =>
        Math.Max(previous * 0.7 + sample * 0.3, sample * 0.85);
}
