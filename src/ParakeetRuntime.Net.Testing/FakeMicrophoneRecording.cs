using ParakeetRuntime.Net.Recording;

namespace ParakeetRuntime.Net.Testing;

/// <summary>
/// A recording from <see cref="FakeMicrophone"/>. It holds all of its audio from the start, cut to the longest
/// duration asked for, and records until it is stopped or disposed.
/// </summary>
public sealed class FakeMicrophoneRecording : IMicrophoneRecording
{
    private const int SampleRate = 16000;
    private const int SamplesPerPacket = SampleRate / 50;

    private readonly Lock gate = new();
    private readonly Exception? failure;
    private float[] samples;
    private bool recording = true;
    private bool disposed;

    internal FakeMicrophoneRecording(float[] recorded, TimeSpan longest, Exception? failure)
    {
        var kept = (int)Math.Min(recorded.Length, (long)(longest.TotalSeconds * SampleRate));
        samples = recorded[..kept];
        this.failure = failure;
        Level = Loudness(samples.AsSpan(Math.Max(0, kept - SamplesPerPacket)));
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
    public TimeSpan Duration => TimeSpan.FromTicks(samples.Length * TimeSpan.TicksPerSecond / SampleRate);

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
    /// <inheritdoc />
    public float[] Stop()
    {
        lock (gate)
        {
            ObjectDisposedException.ThrowIf(disposed, this);
            recording = false;
        }
        if (failure is not null)
            throw new IOException($"The microphone stopped working: {failure.Message}", failure);
        return [.. samples];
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
