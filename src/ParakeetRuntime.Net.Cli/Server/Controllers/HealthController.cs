using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Routing;
using ParakeetRuntime.Net.Cli.Server.Models;

namespace ParakeetRuntime.Net.Cli.Server.Controllers;

internal sealed class HealthController(ModelState state)
{
    public void Map(IEndpointRouteBuilder routes) => routes.MapGet("/health", HealthAsync);

    private async Task HealthAsync(HttpContext context)
    {
        var health = state.Snapshot();
        context.Response.StatusCode = health.Status == "ready" ? StatusCodes.Status200OK : StatusCodes.Status503ServiceUnavailable;
        await context.Response.WriteAsJsonAsync(health, HttpReplies.Json);
    }
}
