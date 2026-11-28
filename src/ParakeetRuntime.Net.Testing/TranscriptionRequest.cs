namespace ParakeetRuntime.Net.Testing;

/// <summary>
/// One transcription a <see cref="FakeSpeechEngine"/> was asked for.
/// </summary>
/// <param name="WavPath">The WAV file's path, or a file stream's name; null for samples and other streams.</param>
/// <param name="Samples16KhzMono">The audio as the real engine would have received it: 16 kHz mono samples.</param>
public sealed record TranscriptionRequest(string? WavPath, float[] Samples16KhzMono);
