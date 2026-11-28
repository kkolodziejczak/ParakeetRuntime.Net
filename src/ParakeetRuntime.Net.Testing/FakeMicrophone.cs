using ParakeetRuntime.Net.Recording;

namespace ParakeetRuntime.Net.Testing;

/// <summary>
/// An <see cref="IMicrophone"/> whose recordings hold audio given up front instead of sound from a device.
/// </summary>
/// <example>
/// <code>
/// var microphone = new FakeMicrophone(recorded: samples16KhzMono);
/// using var recording = microphone.StartRecording();
/// float[] audio = recording.Stop();
/// </code>
/// </example>
public sealed class FakeMicrophone : IMicrophone
{
    private static readonly TimeSpan DefaultLongest = TimeSpan.FromMinutes(10);

    private readonly float[] recorded;
    private readonly IReadOnlyList<MicrophoneDevice> devices;
    private readonly Exception? startFailure;
    private readonly Exception? recordingFailure;
    private readonly Lock gate = new();
    private readonly List<FakeMicrophoneRecording> recordings = [];

    /// <summary>
    /// Creates a microphone with one device, <see cref="Device"/>, whose recordings hold <paramref name="recorded"/>.
    /// </summary>
    /// <param name="recorded">The 16 kHz mono samples every recording returns; silence of no length when omitted.</param>
    public FakeMicrophone(float[]? recorded = null)
        : this(recorded ?? [], [Device], startFailure: null, recordingFailure: null)
    {
    }

    private FakeMicrophone(float[] recorded, IReadOnlyList<MicrophoneDevice> devices, Exception? startFailure, Exception? recordingFailure)
    {
        this.recorded = recorded;
        this.devices = devices;
        this.startFailure = startFailure;
        this.recordingFailure = recordingFailure;
    }

    /// <summary>The one device a fake microphone lists.</summary>
    public static MicrophoneDevice Device { get; } = new("fake-microphone", "Fake microphone");

    /// <summary>A computer without a microphone: no devices, and recording fails as it does on Windows.</summary>
    public static FakeMicrophone NoDevice() =>
        new([], [], startFailure: null, recordingFailure: null);

    /// <summary>A microphone that cannot start, for example <see cref="UnauthorizedAccessException"/> when the privacy settings block it.</summary>
    /// <param name="failure">The exception <see cref="StartRecording"/> throws.</param>
    public static FakeMicrophone Failing(Exception failure) => new([], [Device], failure, recordingFailure: null);

    /// <summary>A microphone that is unplugged while it records: the recording's <see cref="IMicrophoneRecording.Stop"/> fails as it does on Windows.</summary>
    public static FakeMicrophone UnpluggedWhileRecording() =>
        new([], [Device], startFailure: null, new IOException("The microphone was unplugged or turned off."));

    /// <summary>The recordings started so far, oldest first.</summary>
    public IReadOnlyList<FakeMicrophoneRecording> Recordings
    {
        get
        {
            lock (gate)
                return [.. recordings];
        }
    }

    /// <inheritdoc />
    public IReadOnlyList<MicrophoneDevice> Devices() => devices;

    /// <inheritdoc />
    public IMicrophoneRecording StartRecording(MicrophoneDevice? device = null, TimeSpan? longest = null)
    {
        var cap = longest ?? DefaultLongest;
        ArgumentOutOfRangeException.ThrowIfLessThanOrEqual(cap, TimeSpan.Zero, nameof(longest));
        if (startFailure is not null)
            throw startFailure;
        RequireConnected(device);
        var recording = new FakeMicrophoneRecording(recorded, cap, recordingFailure);
        lock (gate)
            recordings.Add(recording);
        return recording;
    }

    private void RequireConnected(MicrophoneDevice? device)
    {
        if (device is null && devices.Count == 0)
            throw new IOException("Windows has no microphone to record from.");
        if (device is not null && !devices.Any(listed => listed.Id == device.Id))
            throw new IOException("That microphone is no longer connected.");
    }
}
