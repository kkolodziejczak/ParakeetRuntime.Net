namespace ParakeetRuntime.Net.Transcription;

internal readonly record struct TimedWord(
    string Text,
    long StartSample,
    long EndSample,
    float Confidence,
    int SupportingPasses = 1)
{
    public double MidpointSeconds(int sampleRate) => (StartSample + EndSample) * 0.5 / sampleRate;
}
