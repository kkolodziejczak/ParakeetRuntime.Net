using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Routing;
using ParakeetRuntime.Net.AudioConversion;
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
            var samples = await UploadedWav.DecodeAsync(form.Wav, aborted);
            var text = await TranscribeUnlessStoppingAsync(engine, samples, aborted);
            await ReplyAsync(context, form.Format, text, samples, aborted);
        }
        catch (RefusedRequest refused)
        {
            await HttpReplies.ErrorAsync(context, refused);
        }
    }

    private static async Task<string> TranscribeUnlessStoppingAsync(ISpeechEngine engine, float[] samples, CancellationToken aborted)
    {
        try
        {
            return await engine.TranscribeAsync(samples, aborted);
        }
        catch (ObjectDisposedException)
        {
            throw new RefusedRequest(StatusCodes.Status503ServiceUnavailable, "stopping", "The server is stopping.");
        }
    }

    private static Task ReplyAsync(HttpContext context, ReplyFormat format, string text, float[] samples, CancellationToken aborted)
    {
        if (format == ReplyFormat.Json)
            return context.Response.WriteAsJsonAsync(new { text, duration = Math.Round(samples.Length / (double)Wav.SampleRate, 3) }, HttpReplies.Json, aborted);
        context.Response.ContentType = "text/plain; charset=utf-8";
        return context.Response.WriteAsync(text, aborted);
    }
}
