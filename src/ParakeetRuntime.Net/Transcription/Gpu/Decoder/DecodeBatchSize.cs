namespace ParakeetRuntime.Net.Transcription.Gpu.Decoder;

internal static class DecodeBatchSize
{
    internal const int MinSteps = 4;
    private const int UncalibratedSteps = 64;
    private const int MaxSteps = 512;
    private const int ExtraSteps = 16;

    internal static int Steps(int remainingFrames, double budgetMs, double msPerStep)
    {
        int stepsForFramesLeft = remainingFrames * 3 / 5 + ExtraSteps;
        int stepsFittingBudget = msPerStep > 0 ? (int)Math.Min(budgetMs / msPerStep, MaxSteps) : UncalibratedSteps;
        return Math.Clamp(Math.Min(stepsForFramesLeft, stepsFittingBudget), MinSteps, MaxSteps);
    }

    internal static double LearnedMsPerStep(double msPerStep, double submitMs, int steps)
    {
        double sample = submitMs / steps;
        return msPerStep <= 0 ? sample : GpuSubmitBudget.TrackSlowerAtOnceFasterGradually(msPerStep, sample);
    }
}
