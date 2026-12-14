using System.Globalization;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.WebUtilities;
using Microsoft.Net.Http.Headers;
using ParakeetRuntime.Net.Transcription;

namespace ParakeetRuntime.Net.Cli.Server.Transcriptions;

internal sealed class TranscriptionFormReader(UploadLimits limits, CancellationToken aborted)
{
    private const int LongestFieldValue = 64;
    private readonly UploadedWav wav = new(aborted);
    private int files;
    private readonly Dictionary<string, string?> fields = new();

    public async Task<TranscriptionForm> ReadAsync(string boundary, Stream body)
    {
        try
        {
            await ReadWithinLimitsAsync(boundary, body);
            var chosenFormat = ChosenFormat();
            bool timestamps = Flag("timestamps");
            if (timestamps && chosenFormat == ReplyFormat.Text)
                throw new RefusedRequest(400, "bad-format", "Timestamps require a JSON response.");
            var echo = Flag("dereverberation") ? Dereverberation.Enabled : Dereverberation.Off;
            return new TranscriptionForm(OnlyWav(), chosenFormat, new TranscriptionOptions(Quality(), echo), timestamps);
        }
        catch
        {
            wav.Dispose();
            throw;
        }
    }

    private async Task ReadWithinLimitsAsync(string boundary, Stream body)
    {
        using var uploading = CancellationTokenSource.CreateLinkedTokenSource(aborted);
        uploading.CancelAfter(limits.Deadline);
        try
        {
            await ReadPartsAsync(new MultipartReader(boundary, body), uploading.Token);
        }
        catch (OperationCanceledException) when (!aborted.IsCancellationRequested)
        {
            throw new RefusedRequest(StatusCodes.Status408RequestTimeout, "upload-too-slow", $"The upload did not arrive within {limits.Deadline.TotalSeconds:0} seconds.");
        }
        catch (BadHttpRequestException tooLarge) when (tooLarge.StatusCode == StatusCodes.Status413PayloadTooLarge)
        {
            throw new RefusedRequest(StatusCodes.Status413PayloadTooLarge, "too-large", string.Create(CultureInfo.InvariantCulture, $"Uploads are limited to {limits.ByteLimit:N0} bytes."));
        }
        catch (Exception malformed) when (IsMalformedBody(malformed))
        {
            throw new RefusedRequest(StatusCodes.Status400BadRequest, "bad-request", "The multipart body is malformed.");
        }
    }

    private bool IsMalformedBody(Exception exception) =>
        exception is IOException or InvalidDataException && !aborted.IsCancellationRequested;

    private async Task ReadPartsAsync(MultipartReader reader, CancellationToken uploading)
    {
        while (await reader.ReadNextSectionAsync(uploading) is { } section)
            await ReadPartAsync(section, uploading);
    }

    private async Task ReadPartAsync(MultipartSection section, CancellationToken uploading)
    {
        var name = PartName(section);
        if (name == "file" && ++files == 1)
            await section.Body.CopyToAsync(wav, uploading);
        else if (IsSetting(name))
            fields[name!] = await ShortValueAsync(section.Body, uploading);
        else
            await section.Body.DrainAsync(uploading);
    }

    private static string? PartName(MultipartSection section) =>
        ContentDispositionHeaderValue.TryParse(section.ContentDisposition, out var disposition) ? HeaderUtilities.RemoveQuotes(disposition.Name).Value : null;

    private static async Task<string?> ShortValueAsync(Stream body, CancellationToken uploading)
    {
        var buffer = new char[LongestFieldValue + 1];
        using var reader = new StreamReader(body, leaveOpen: true);
        var read = await reader.ReadBlockAsync(buffer, uploading);
        await body.DrainAsync(uploading);
        return read > LongestFieldValue ? null : new string(buffer, 0, read).Trim();
    }

    private static bool IsSetting(string? name) =>
        name is "response_format" or "quality" or "dereverberation" or "timestamps";

    private bool Flag(string name) => fields.GetValueOrDefault(name, "false") switch
    {
        "true" => true,
        "false" => false,
        _ => throw new RefusedRequest(400, "bad-option", $"{name} must be true or false.")
    };

    private TranscriptionQuality Quality() => fields.GetValueOrDefault("quality", "fast") switch
    {
        "fast" => TranscriptionQuality.Fast,
        "balanced" => TranscriptionQuality.Balanced,
        "maximum" => TranscriptionQuality.Maximum,
        _ => throw new RefusedRequest(400, "bad-quality", "quality must be fast, balanced or maximum.")
    };

    private ReplyFormat ChosenFormat() => fields.GetValueOrDefault("response_format", "json") switch
    {
        "json" => ReplyFormat.Json,
        "text" => ReplyFormat.Text,
        _ => throw new RefusedRequest(StatusCodes.Status400BadRequest, "bad-format", "response_format is json or text.")
    };

    private UploadedWav OnlyWav()
    {
        if (files != 1)
            throw new RefusedRequest(StatusCodes.Status400BadRequest, files == 0 ? "no-file" : "two-files", "Send exactly one 'file' part holding a WAV.");
        wav.Position = 0;
        return wav;
    }
}
