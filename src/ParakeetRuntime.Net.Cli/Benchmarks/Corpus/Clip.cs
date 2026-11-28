using NAudio.Wave;
using ParakeetRuntime.Net.AudioConversion;

namespace ParakeetRuntime.Net.Cli.Benchmarks.Corpus;

internal sealed record Clip(string Path, string Name, double Seconds)
{
    public static Clip Read(string path)
    {
        using var reader = Open(path);
        return new Clip(path, System.IO.Path.GetFileName(path), reader.SampleCount / (double)Wav.SampleRate);
    }

    public float[] ReadSamplesAgain()
    {
        using var reader = Open(Path);
        var samples = new float[reader.SampleCount];
        var read = reader.ToSampleProvider().Read(samples, 0, samples.Length);
        return samples[..read];
    }

    private static WaveFileReader Open(string path)
    {
        var reader = new WaveFileReader(path);
        if (reader.WaveFormat.SampleRate == Wav.SampleRate && reader.WaveFormat.Channels == 1)
            return reader;
        reader.Dispose();
        throw new InvalidDataException($"{path} is not 16 kHz mono.");
    }
}
