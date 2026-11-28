using System.Net;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Connections;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Http;
using Microsoft.Extensions.DependencyInjection;
using ParakeetRuntime.Net.Cli.Server.Controllers;
using ParakeetRuntime.Net.Cli.Server.Models;
using ParakeetRuntime.Net.Cli.Server.Transcriptions;

namespace ParakeetRuntime.Net.Cli.Server;

internal sealed class LocalServer : IAsyncDisposable
{
    private readonly WebApplication app;
    private readonly ModelState state;
    private readonly string authority;

    private LocalServer(ServerSettings settings)
    {
        authority = $"127.0.0.1:{settings.Port}";
        Origin = $"http://{authority}";
        state = new ModelState(settings, AppVersion.Informational);
        app = BuildLoopbackApp(settings);
        app.Use(RefuseOtherHostsAndPages);
        PageController.Map(app);
        new HealthController(state).Map(app);
        new ModelController(state, Origin).Map(app);
        new TranscriptionsController(state, new UploadLimits(settings.UploadByteLimit, settings.UploadDeadline)).Map(app);
    }

    public string Origin { get; }

    private static WebApplication BuildLoopbackApp(ServerSettings settings)
    {
        var builder = WebApplication.CreateEmptyBuilder(new WebApplicationOptions());
        builder.WebHost.UseKestrelCore().ConfigureKestrel(kestrel =>
        {
            kestrel.Listen(IPAddress.Loopback, settings.Port);
            kestrel.Limits.MaxRequestBodySize = settings.UploadByteLimit;
            kestrel.AddServerHeader = false;
        });
        builder.Services.AddRoutingCore();
        return builder.Build();
    }

    public static async Task<LocalServer> StartAsync(ServerSettings settings, CancellationToken cancellationToken)
    {
        var server = new LocalServer(settings);
        try
        {
            await server.app.StartAsync(cancellationToken);
        }
        catch (Exception bindFailure) when (bindFailure is AddressInUseException || bindFailure.InnerException is AddressInUseException)
        {
            await server.DisposeAsync();
            throw new IOException($"Port {settings.Port} is already in use. Choose another with --port.");
        }
        server.state.LoadIfInstalled();
        return server;
    }

    private async Task RefuseOtherHostsAndPages(HttpContext context, RequestDelegate next)
    {
        if (context.Request.Host.Value != authority)
        {
            await HttpReplies.ErrorAsync(context, StatusCodes.Status421MisdirectedRequest, "wrong-host", $"Use {Origin}/.");
            return;
        }
        if (HttpMethods.IsPost(context.Request.Method) && !FromThisServersPageOrNoPage(context.Request))
        {
            await HttpReplies.ErrorAsync(context, StatusCodes.Status403Forbidden, "cross-origin", "Requests from other web pages are refused.");
            return;
        }
        await next(context);
    }

    private bool FromThisServersPageOrNoPage(HttpRequest request) =>
        AbsentOrExactly(request, "Origin", Origin) && AbsentOrExactly(request, "Sec-Fetch-Site", "same-origin");

    private static bool AbsentOrExactly(HttpRequest request, string header, string allowed) =>
        !request.Headers.TryGetValue(header, out var values) || values == allowed;

    public async ValueTask DisposeAsync()
    {
        await app.StopAsync();
        await app.DisposeAsync();
        await state.DisposeAsync();
    }
}
