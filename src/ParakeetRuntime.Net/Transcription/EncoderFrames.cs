// Part of ParakeetRuntime.Net; a C# port of NeMo-Speech.cpp (Apache-2.0), see THIRD-PARTY-NOTICES.md.
namespace ParakeetRuntime.Net.Transcription;

internal static class EncoderFrames
{
    const int SubsamplingFactor = 8;
    const double MelFramesPerSecond = 100.0;

    public static int OfValidMelFrames(int subsampledFrames, int validMelFrames) =>
        Math.Max(1, Math.Min(subsampledFrames, (validMelFrames + SubsamplingFactor - 1) / SubsamplingFactor));

    public static TimeSpan LongestAudio(int positionTableRows) =>
        TimeSpan.FromSeconds((positionTableRows + 1) / 2 * SubsamplingFactor / MelFramesPerSecond - 1);
}
