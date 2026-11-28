using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Routing;
using ParakeetRuntime.Net.Cli.Server.Views;

namespace ParakeetRuntime.Net.Cli.Server.Controllers;

internal static class PageController
{
    public static void Map(IEndpointRouteBuilder routes) => routes.MapGet("/", PageAsync);

    private static async Task PageAsync(HttpContext context)
    {
        var headers = context.Response.Headers;
        headers.ContentType = "text/html; charset=utf-8";
        headers.ContentSecurityPolicy = Page.Policy;
        headers.XContentTypeOptions = "nosniff";
        headers.CacheControl = "no-store";
        headers["Referrer-Policy"] = "no-referrer";
        await context.Response.Body.WriteAsync(Page.Html, context.RequestAborted);
    }
}
