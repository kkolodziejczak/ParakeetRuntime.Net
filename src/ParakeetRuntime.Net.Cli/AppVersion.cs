using System.Reflection;

namespace ParakeetRuntime.Net.Cli;

internal static class AppVersion
{
    public static string Informational =>
        Assembly.GetEntryAssembly()?.GetCustomAttribute<AssemblyInformationalVersionAttribute>()?.InformationalVersion ?? "unknown";
}
