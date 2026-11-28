namespace ParakeetRuntime.Net.AudioConversion;

internal static class WavAudio
{
    public static readonly TimeSpan LongestAudio = TimeSpan.FromMinutes(10);

    public static float[] Read16KhzMono(Stream wav, TimeSpan longest)
    {
        var (format, declaredBytes) = RiffWaveChunks.FindAudioData(wav);
        return WavDataReader.Read16KhzMono(wav, format, declaredBytes, longest);
    }

    public static WavProblem ProblemOf(InvalidDataException rejection) => WavRejection.ProblemOf(rejection);
}
