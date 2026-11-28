using ParakeetRuntime.Net.Recording;

namespace ParakeetRuntime.Net.Testing;

/// <summary>
/// A recording from <see cref="FakeMicrophone"/>. It holds all of its audio from the start, cut to the longest
/// duration asked for. Like a real recording, it records until it is stopped or disposed, and stops on its own when
/// the audio fills the longest duration or the microphone was unplugged.
/// </summary>
public sealed class FakeMicrophoneRecording : IMicrophoneRecording
{
    private const int SampleRate = 16000;
    private const int SamplesPerPacket = SampleRate / 50;

    private readonly Lock gate = new();
    private readonly Exception? failure;
    private readonly int keptSamples;
    private float[] samples;
    private bool recording;
    private bool disposed;

    internal FakeMicrophoneRecording(float[] recorded, TimeSpan longest, Exception? failure)
    {
        var longestSamples = (long)(longest.TotalSeconds * SampleRate);
        keptSamples = (int)Math.Min(recorded.Length, longestSamples);
        samples = recorded[..keptSamples];
        this.failure = failure;
        recording = failure is null && keptSamples < longestSamples;
        Level = Loudness(samples.AsSpan(Math.Max(0, keptSamples - SamplesPerPacket)));
    }

    private static float Loudness(ReadOnlySpan<float> packet)
    {
        if (packet.IsEmpty)
            return 0;
        double sumOfSquares = 0;
        foreach (var sample in packet)
            sumOfSquares += sample * sample;
        return (float)Math.Min(1, Math.Sqrt(sumOfSquares / packet.Length));
    }

    /// <inheritdoc />
    public TimeSpan Duration => TimeSpan.FromTicks(keptSamples * TimeSpan.TicksPerSecond / SampleRate);

    /// <summary>The loudness (RMS) of the last 20 ms of the audio.</summary>
    public float Level { get; }

    /// <inheritdoc />
    public bool IsRecording
    {
        get
        {
            lock (gate)
                return recording;
        }
    }

    /// <summary>Whether <see cref="Dispose"/> has been called.</summary>
    public bool IsDisposed
    {
        get
        {
            lock (gate)
                return disposed;
        }
    }

    /// <summary>
    /// Stops recording and returns a copy of the audio. Fails as the real recording does when the microphone was unplugged.
    /// </summary>
    public float[] Stop()
    {
        lock (gate)
        {
            ObjectDisposedException.ThrowIf(disposed, this);
            recording = false;
            if (failure is not null)
                throw new IOException($"The microphone stopped working: {failure.Message}", failure);
            return [.. samples];
        }
    }

    /// <summary>Stops recording and drops the audio.</summary>
    public void Dispose()
    {
        lock (gate)
        {
            recording = false;
            disposed = true;
            samples = [];
        }
    }
}
