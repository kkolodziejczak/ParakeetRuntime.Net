namespace ParakeetRuntime.Net.Cli.Server;

internal sealed class RefusedRequest(int status, string code, string message) : Exception(message)
{
    public int Status { get; } = status;

    public string Code { get; } = code;
}
