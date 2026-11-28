namespace ParakeetRuntime.Net.Tests.Conditions;

internal sealed class DefaultPortFreeFactAttribute : FactAttribute
{
    public DefaultPortFreeFactAttribute()
    {
        try
        {
            using var probe = new System.Net.Sockets.TcpListener(System.Net.IPAddress.Loopback, 5092);
            probe.Start();
        }
        catch (System.Net.Sockets.SocketException)
        {
            Skip = "Port 5092 is in use on this machine.";
        }
    }
}
