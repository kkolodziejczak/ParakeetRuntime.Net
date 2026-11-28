using ParakeetRuntime.Net.Cli.Benchmarks;
using ParakeetRuntime.Net.Cli.Commands;
using ParakeetRuntime.Net.Cli;

if (args is ["--version"])
{
    Console.WriteLine(AppVersion.Informational);
    return 0;
}
if (!ConsoleCommands.IsUserCommand(args) && BenchmarkSwitches.Chosen(args) is { } benchmark)
    return await benchmark(args);
return await ConsoleSession.RunAsync(args);
