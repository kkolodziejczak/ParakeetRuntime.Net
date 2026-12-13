namespace ParakeetRuntime.Net.Transcription;

/// <summary>
/// Controls how many recognition passes the engine runs for detailed transcription.
/// </summary>
public enum TranscriptionQuality
{
    /// <summary>Single quiet-cut pass (10–20 s pieces). Fastest; matches <see cref="ISpeechEngine.TranscribeAsync"/>.</summary>
    Fast,

    /// <summary>Runs one pass first, then retries only low-confidence or suspect regions with two shifted passes.</summary>
    Balanced,

    /// <summary>Votes across three frame offsets, using one cut schedule per offset or up to three per offset with persistent background sound.</summary>
    Maximum,
}

/// <summary>
/// Controls blind single-channel WPE dereverberation before recognition.
/// </summary>
public enum Dereverberation
{
    /// <summary>Transcribed directly from the caller's audio.</summary>
    Off,

    /// <summary>Applies single-channel WPE dereverberation (mixing raw audio on the second pass in multi-pass modes for diversity).</summary>
    Enabled,
}

/// <summary>
/// Settings for <see cref="ISpeechEngine.TranscribeDetailedAsync"/>.
/// </summary>
/// <param name="Quality">How many passes to run.</param>
/// <param name="Dereverberation">Whether to apply WPE dereverberation before recognition.</param>
public sealed record TranscriptionOptions(
    TranscriptionQuality Quality = TranscriptionQuality.Fast,
    Dereverberation Dereverberation = Dereverberation.Off)
{
    /// <summary>Single pass with no dereverberation.</summary>
    public static readonly TranscriptionOptions Default = new();

    internal void Validate()
    {
        if (!Enum.IsDefined(Quality))
            throw new ArgumentOutOfRangeException(nameof(Quality), Quality, "Unknown transcription quality.");
        if (!Enum.IsDefined(Dereverberation))
            throw new ArgumentOutOfRangeException(nameof(Dereverberation), Dereverberation, "Unknown dereverberation setting.");
    }
}

/// <summary>
/// One recognized word with its estimated audio span from the 80 ms encoder frame grid and decoder confidence.
/// </summary>
/// <param name="Text">The word as written by the model, including attached punctuation.</param>
/// <param name="Start">Start time from the beginning of the audio.</param>
/// <param name="End">End time from the beginning of the audio.</param>
/// <param name="Confidence">Mean token softmax probability in (0, 1] across the tokens that formed the word.</param>
/// <param name="SupportingPasses">How many passes agreed in the final vote. Maximum counts frame offsets, up to three.</param>
public sealed record SpeechWord(
    string Text,
    TimeSpan Start,
    TimeSpan End,
    float Confidence,
    int SupportingPasses);

/// <summary>
/// A contiguous span of recognized words.
/// </summary>
/// <param name="Text">The segment's words joined with spaces.</param>
/// <param name="Start">Segment start time.</param>
/// <param name="End">Segment end time.</param>
/// <param name="Words">The timed words in this segment, in monotonic order.</param>
public sealed record SpeechSegment(
    string Text,
    TimeSpan Start,
    TimeSpan End,
    IReadOnlyList<SpeechWord> Words);

/// <summary>
/// The full output of <see cref="ISpeechEngine.TranscribeDetailedAsync"/>: joined text, audio duration, and timed segments.
/// </summary>
/// <param name="Text">All segments' text joined with spaces; empty for empty or silent audio.</param>
/// <param name="Duration">Total duration of the input audio.</param>
/// <param name="Segments">Non-empty segments in chronological order.</param>
public sealed record TranscriptionResult(
    string Text,
    TimeSpan Duration,
    IReadOnlyList<SpeechSegment> Segments);
