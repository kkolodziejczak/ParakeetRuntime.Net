namespace ParakeetRuntime.Net.Recording;

/// <summary>
/// The microphones a recording can come from. Depend on this interface rather than on <see cref="Microphone"/>
/// to replace the microphone in tests, for example with <c>FakeMicrophone</c> from the ParakeetRuntime.Net.Testing
/// package.
/// </summary>
public interface IMicrophone
{
    /// <summary>
    /// Lists the microphones that are connected and turned on.
    /// </summary>
    /// <returns>The microphones; empty when there are none.</returns>
    IReadOnlyList<MicrophoneDevice> Devices();

    /// <summary>
    /// Starts recording; see <see cref="Microphone.StartRecording"/>.
    /// </summary>
    /// <param name="device">The microphone, from <see cref="Devices"/>; the default microphone when omitted.</param>
    /// <param name="longest">The most audio to keep; 10 minutes when omitted.</param>
    /// <returns>The running recording.</returns>
    IMicrophoneRecording StartRecording(MicrophoneDevice? device = null, TimeSpan? longest = null);
}
