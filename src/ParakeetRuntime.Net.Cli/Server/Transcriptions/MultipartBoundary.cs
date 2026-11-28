using Microsoft.AspNetCore.Http;
using Microsoft.Net.Http.Headers;

namespace ParakeetRuntime.Net.Cli.Server.Transcriptions;

internal static class MultipartBoundary
{
    private const int LongestMultipartBoundary = 70;

    public static string Of(string? contentType)
    {
        if (!MediaTypeHeaderValue.TryParse(contentType, out var type)
            || !type.MediaType.Equals("multipart/form-data", StringComparison.OrdinalIgnoreCase)
            || HeaderUtilities.RemoveQuotes(type.Boundary).Value is not { Length: > 0 } boundary)
            throw new RefusedRequest(StatusCodes.Status415UnsupportedMediaType, "not-multipart", "Send multipart/form-data with one 'file' part holding a WAV.");
        if (boundary.Length > LongestMultipartBoundary)
            throw new RefusedRequest(StatusCodes.Status400BadRequest, "bad-request", $"The multipart boundary is longer than {LongestMultipartBoundary} characters.");
        return boundary;
    }
}
