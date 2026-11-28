using ParakeetRuntime.Net.Transcription;

namespace ParakeetRuntime.Net.Recording;

/// <summary>
/// Records from the computer's microphones into memory, as 16 kHz mono samples ready for
/// <see cref="ISpeechEngine.TranscribeAsync"/>. Windows converts the microphone's own format; nothing is
/// written to disk. It holds no state, so one instance can serve the whole app.
/// </summary>
public sealed class Microphone : IMicrophone
{
    private static readonly TimeSpan DefaultLongest = TimeSpan.FromMinutes(10);
    private static readonly TimeSpan StartAndStopPatience = TimeSpan.FromSeconds(5);

    /// <summary>
    /// Lists the microphones that are connected and turned on.
    /// </summary>
    /// <returns>The microphones; empty when there are none.</returns>
    /// <exception cref="IOException">Windows' audio service could not be asked.</exception>
    public IReadOnlyList<MicrophoneDevice> Devices() => WasapiInterop.OnItsOwnComThread(CaptureDevices.Active);

    /// <summary>
    /// Starts recording. Recording runs on its own thread until <see cref="IMicrophoneRecording.Stop"/>, until
    /// <paramref name="longest"/> is reached, or until the microphone fails.
    /// </summary>
    /// <param name="device">The microphone, from <see cref="Devices"/>; Windows' default microphone when omitted.</param>
    /// <param name="longest">The most audio to keep; 10 minutes when omitted. Recording ends on its own there.</param>
    /// <returns>The running recording.</returns>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="longest"/> is zero or negative.</exception>
    /// <exception cref="IOException">There is no microphone, the chosen one is no longer connected, or it did not start within 5 seconds. The message says which.</exception>
    /// <exception cref="UnauthorizedAccessException">Windows' privacy settings do not let this app use the microphone.</exception>
    public IMicrophoneRecording StartRecording(MicrophoneDevice? device = null, TimeSpan? longest = null)
    {
        var cap = longest ?? DefaultLongest;
        ArgumentOutOfRangeException.ThrowIfLessThanOrEqual(cap, TimeSpan.Zero, nameof(longest));
        return new MicrophoneRecording(() => WasapiCapture.Open(device?.Id), cap, StartAndStopPatience);
    }
}
