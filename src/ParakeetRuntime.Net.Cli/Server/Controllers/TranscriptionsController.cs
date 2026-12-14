using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Routing;
using ParakeetRuntime.Net.Cli.Server.Models;
using ParakeetRuntime.Net.Cli.Server.Transcriptions;
using ParakeetRuntime.Net.Transcription;

namespace ParakeetRuntime.Net.Cli.Server.Controllers;

internal sealed class TranscriptionsController(ModelState state, UploadLimits limits)
{
    private readonly TranscriptionAdmission admission = new();

    public void Map(IEndpointRouteBuilder routes) => routes.MapPost("/v1/audio/transcriptions", TranscribeAsync);

    private async Task TranscribeAsync(HttpContext context)
    {
        if (state.Engine is not { } engine)
        {
            await HttpReplies.ErrorAsync(context, StatusCodes.Status503ServiceUnavailable, "not-ready", $"The model is {state.Snapshot().Status}; see /health.");
            return;
        }
        if (!admission.TryAdmit())
        {
            await HttpReplies.ErrorAsync(context, StatusCodes.Status503ServiceUnavailable, "busy", "One transcription is running and one is waiting. Try again shortly.");
            return;
        }
        try
        {
            await admission.RunInTurnAsync(() => TranscribeUploadAsync(context, engine), context.RequestAborted);
        }
        catch (OperationCanceledException) when (context.RequestAborted.IsCancellationRequested)
        {
        }
    }

    private async Task TranscribeUploadAsync(HttpContext context, ISpeechEngine engine)
    {
        try
        {
            var aborted = context.RequestAborted;
            var boundary = MultipartBoundary.Of(context.Request.ContentType);
            using var form = await new TranscriptionFormReader(limits, aborted).ReadAsync(boundary, context.Request.Body);
            var result = await form.Wav.TranscribeAsync(engine, form.Options);
            await ReplyAsync(context, form, result, aborted);
        }
        catch (RefusedRequest refused)
        {
            await HttpReplies.ErrorAsync(context, refused);
        }
        catch (ObjectDisposedException)
        {
            await HttpReplies.ErrorAsync(context, StatusCodes.Status503ServiceUnavailable, "stopping", "The server is stopping.");
        }
    }

    private static Task ReplyAsync(HttpContext context, TranscriptionForm form, TranscriptionResult result, CancellationToken aborted)
    {
        var text = result.Text;
        var duration = Math.Round(result.Duration.TotalSeconds, 3);
        if (form.Timestamps)
            return context.Response.WriteAsJsonAsync(new { text, duration, segments = result.Segments.Select(TimedSegment) }, HttpReplies.Json, aborted);
        if (form.Format == ReplyFormat.Json)
            return context.Response.WriteAsJsonAsync(new { text, duration }, HttpReplies.Json, aborted);
        context.Response.ContentType = "text/plain; charset=utf-8";
        return context.Response.WriteAsync(text, aborted);
    }

    private static object TimedSegment(SpeechSegment segment) => new
    {
        segment.Text,
        start = segment.Start.TotalSeconds,
        end = segment.End.TotalSeconds,
        words = segment.Words.Select(word => new
        {
            word.Text,
            start = word.Start.TotalSeconds,
            end = word.End.TotalSeconds,
            word.Confidence,
            word.SupportingPasses
        })
    };
}
