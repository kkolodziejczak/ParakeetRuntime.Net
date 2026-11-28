namespace ParakeetRuntime.Net.Cli.Server.Models;

internal sealed record HealthReply(string Status, double Progress, string Version, string? Backend, ModelSource Model, string? Error);
