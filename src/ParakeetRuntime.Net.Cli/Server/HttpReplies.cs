using System.Text.Encodings.Web;
using System.Text.Json;
using Microsoft.AspNetCore.Http;

namespace ParakeetRuntime.Net.Cli.Server;

internal static class HttpReplies
{
    public static readonly JsonSerializerOptions Json = new(JsonSerializerDefaults.Web) { Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping };

    public static Task ErrorAsync(HttpContext context, int status, string code, string message)
    {
        context.Response.StatusCode = status;
        return context.Response.WriteAsJsonAsync(new { error = new { code, message } }, Json);
    }

    public static Task ErrorAsync(HttpContext context, RefusedRequest refused) =>
        ErrorAsync(context, refused.Status, refused.Code, refused.Message);
}
