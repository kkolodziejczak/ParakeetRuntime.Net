using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Routing;
using ParakeetRuntime.Net.Cli.Server.Models;

namespace ParakeetRuntime.Net.Cli.Server.Controllers;

internal sealed class ModelController(ModelState state, string origin)
{
    public void Map(IEndpointRouteBuilder routes) => routes.MapPost("/model/download", DownloadAsync);

    private async Task DownloadAsync(HttpContext context)
    {
        if (context.Request.Headers["X-Parakeet-Request"] != "1" || context.Request.Headers.Origin != origin)
        {
            await HttpReplies.ErrorAsync(context, StatusCodes.Status403Forbidden, "page-only", "Only this server's page can start the download (its Origin and X-Parakeet-Request: 1).");
            return;
        }
        if (!state.TryStartInstall())
        {
            await HttpReplies.ErrorAsync(context, StatusCodes.Status409Conflict, "not-now", $"The model is {state.Snapshot().Status}.");
            return;
        }
        context.Response.StatusCode = StatusCodes.Status202Accepted;
        await context.Response.WriteAsJsonAsync(state.Snapshot(), HttpReplies.Json);
    }
}
