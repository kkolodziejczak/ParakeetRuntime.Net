namespace ParakeetRuntime.Net.Cli.Server.Transcriptions;

internal sealed record UploadLimits(long ByteLimit, TimeSpan Deadline);
