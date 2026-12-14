using Microsoft.AspNetCore.Http;
using ParakeetRuntime.Net.AudioConversion;
using ParakeetRuntime.Net.Transcription;

namespace ParakeetRuntime.Net.Cli.Server.Transcriptions;

internal sealed class UploadedWav(CancellationToken aborted) : MemoryStream
{
    private const int BlockSeconds = 300;

    public override int Read(byte[] buffer, int offset, int count)
    {
        aborted.ThrowIfCancellationRequested();
        return base.Read(buffer, offset, count);
    }

    public async Task<TranscriptionResult> TranscribeAsync(ISpeechEngine engine, TranscriptionOptions options)
    {
        try
        {
            return await TranscribeBlocksAsync(engine, options);
        }
        catch (InvalidDataException rejected)
        {
            var (status, code) = StatusAndCodeOf(WavAudio.ProblemOf(rejected));
            throw new RefusedRequest(status, code, rejected.Message);
        }
    }

    private async Task<TranscriptionResult> TranscribeBlocksAsync(ISpeechEngine engine, TranscriptionOptions options)
    {
        var (format, declared) = RiffWaveChunks.FindAudioData(this);
        long remaining = declared == uint.MaxValue ? Length - Position : declared;
        if (remaining > Length - Position || remaining % format.BytesPerFrame != 0)
            throw WavRejection.Because(WavProblem.Damaged, "The WAV data is incomplete.");
        long blockBytes = (long)BlockSeconds * format.SampleRate * format.BytesPerFrame;
        var segments = new List<SpeechSegment>();
        float[] tail = [];
        long samples = 0;
        while (remaining > 0)
        {
            uint size = (uint)Math.Min(remaining, blockBytes);
            remaining -= size;
            var block = await Task.Run(() => WavDataReader.Read16KhzMono(this, format, size, TimeSpan.MaxValue), aborted);
            var audio = tail.Length == 0 ? block : [.. tail, .. block];
            (audio, tail) = SplitAtPause(audio, remaining);
            var result = await engine.TranscribeDetailedAsync(audio, options, aborted);
            var offset = TimeSpan.FromSeconds(samples / (double)Wav.SampleRate);
            segments.AddRange(result.Segments.Select(segment => Shift(segment, offset)));
            samples += audio.Length;
        }
        var duration = TimeSpan.FromSeconds(samples / (double)Wav.SampleRate);
        return new TranscriptionResult(string.Join(' ', segments.Select(s => s.Text)), duration, segments);
    }

    private static (float[] Audio, float[] Tail) SplitAtPause(float[] audio, long remaining)
    {
        if (remaining == 0)
            return (audio, []);
        var last = QuietestPointCutter.Pieces(audio)[^1];
        int cut = last.Start.GetOffset(audio.Length);
        return (audio[..cut], audio[cut..]);
    }

    private static SpeechSegment Shift(SpeechSegment segment, TimeSpan offset) =>
        offset == TimeSpan.Zero ? segment : segment with
        {
            Start = segment.Start + offset,
            End = segment.End + offset,
            Words = segment.Words.Select(w => w with { Start = w.Start + offset, End = w.End + offset }).ToArray()
        };

    private static (int Status, string Code) StatusAndCodeOf(WavProblem problem) => problem switch
    {
        WavProblem.NotWav => (StatusCodes.Status415UnsupportedMediaType, "not-wav"),
        WavProblem.Unsupported => (StatusCodes.Status415UnsupportedMediaType, "unsupported-wav"),
        _ => (StatusCodes.Status400BadRequest, "damaged-wav")
    };
}
