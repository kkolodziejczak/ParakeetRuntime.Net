namespace ParakeetRuntime.Net.Recording;

/// <summary>
/// A microphone Windows can record from.
/// </summary>
/// <param name="Id">Windows' id for the device, which stays the same while it is connected.</param>
/// <param name="Name">The name Windows shows for it, for example "Microphone (USB Audio Device)".</param>
public sealed record MicrophoneDevice(string Id, string Name);
