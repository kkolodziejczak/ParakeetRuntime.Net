namespace ParakeetRuntime.Net.Recording;

/// <summary>
/// A recording from <see cref="IMicrophone.StartRecording"/>, kept in memory as 16 kHz mono samples.
/// </summary>
public interface IMicrophoneRecording : IDisposable
{
    /// <summary>How much audio has been kept so far.</summary>
    TimeSpan Duration { get; }

    /// <summary>The loudness (RMS) of the latest audio, from 0 for silence to 1 for full scale, for a level meter.</summary>
    float Level { get; }

    /// <summary>Whether the microphone is still being recorded.</summary>
    bool IsRecording { get; }

    /// <summary>
    /// Stops recording and returns everything kept; see <see cref="MicrophoneRecording.Stop"/>.
    /// </summary>
    /// <returns>16 kHz mono samples.</returns>
    float[] Stop();
}
