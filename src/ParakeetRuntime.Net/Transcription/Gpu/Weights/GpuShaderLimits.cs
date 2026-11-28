using ParakeetRuntime.Net.Transcription.ModelFile;

namespace ParakeetRuntime.Net.Transcription.Gpu.Weights;

internal static class GpuShaderLimits
{
    public const int WidthMultiple = 32;
    private const int MostPredictionHidden = 1024;
    public const int MostJointWidth = 1024;
    private const int MostAttentionHeadWidth = 128;
    private const int AttentionHeadWidthMultiple = 4;
    private const int MostDurations = 8;

    public static bool Fit(ModelShape shape) =>
        AttentionFits(shape) && WidthsFit(shape) && ConvolutionFits(shape) && PredictionFits(shape) && VocabularyFits(shape);

    private static bool AttentionFits(ModelShape s) =>
        s.Width > 0 && s.Heads > 0 && s.Width % s.Heads == 0 &&
        s.Width / s.Heads <= MostAttentionHeadWidth && s.Width / s.Heads % AttentionHeadWidthMultiple == 0;

    private static bool WidthsFit(ModelShape s) =>
        IsPositiveMultiple(s.Width) && IsPositiveMultiple(s.FeedForward) && IsPositiveMultiple(s.SubsamplingChannels);

    private static bool IsPositiveMultiple(int width) => width > 0 && width % WidthMultiple == 0;

    private static bool ConvolutionFits(ModelShape s) =>
        s.ConvolutionKernel > 0 && (s.ConvolutionKernel & 1) != 0 && s.Layers > 0;

    private static bool PredictionFits(ModelShape s) =>
        IsPositiveMultiple(s.PredictionHidden) && s.PredictionHidden <= MostPredictionHidden && s.PredictionLayers > 0;

    private static bool VocabularyFits(ModelShape s) =>
        s.Vocabulary > 0 && s.Blank >= 0 && s.Blank < s.Vocabulary &&
        s.Durations.Length is > 0 and <= MostDurations && s.MaxSymbolsPerStep > 0;
}
