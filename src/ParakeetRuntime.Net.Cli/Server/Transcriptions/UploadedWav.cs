using Microsoft.AspNetCore.Http;
using ParakeetRuntime.Net.AudioConversion;

namespace ParakeetRuntime.Net.Cli.Server.Transcriptions;

internal static class UploadedWav
{
    /// <summary>The page and its uploads stay bounded, unlike the library, so one request cannot hold hours of audio in memory.</summary>
    private static readonly TimeSpan LongestAudio = TimeSpan.FromMinutes(10);

    public static async Task<float[]> DecodeAsync(MemoryStream wav, CancellationToken aborted)
    {
        try
        {
            return await Task.Run(() => WavAudio.Read16KhzMono(wav, LongestAudio), aborted);
        }
        catch (InvalidDataException rejected)
        {
            var (status, code) = StatusAndCodeOf(WavAudio.ProblemOf(rejected));
            throw new RefusedRequest(status, code, rejected.Message);
        }
    }

    private static (int Status, string Code) StatusAndCodeOf(WavProblem problem) => problem switch
    {
        WavProblem.NotWav => (StatusCodes.Status415UnsupportedMediaType, "not-wav"),
        WavProblem.Unsupported => (StatusCodes.Status415UnsupportedMediaType, "unsupported-wav"),
        WavProblem.TooLong => (StatusCodes.Status422UnprocessableEntity, "too-long"),
        _ => (StatusCodes.Status400BadRequest, "damaged-wav")
    };
}
