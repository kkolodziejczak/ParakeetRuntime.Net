namespace ParakeetRuntime.Net.AudioConversion;

internal static class WavAudio
{
    /// <summary>Reads the whole audio, however long; the engine cuts long audio into pieces itself.</summary>
    public static float[] Read16KhzMono(Stream wav) => Read16KhzMono(wav, TimeSpan.MaxValue);

    public static float[] Read16KhzMono(Stream wav, TimeSpan longest)
    {
        var (format, declaredBytes) = RiffWaveChunks.FindAudioData(wav);
        return WavDataReader.Read16KhzMono(wav, format, declaredBytes, longest);
    }

    public static WavProblem ProblemOf(InvalidDataException rejection) => WavRejection.ProblemOf(rejection);
}
