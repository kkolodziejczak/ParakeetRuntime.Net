namespace ParakeetRuntime.Net.Models;

/// <summary>
/// Where a model file comes from and what it must be, byte for byte.
/// </summary>
/// <param name="Source">The URL to download the file from.</param>
/// <param name="FileName">The file's name in the model folder.</param>
/// <param name="Bytes">The file's exact size in bytes.</param>
/// <param name="Sha256">The file's SHA-256 hash, as hexadecimal text in either case.</param>
public sealed record SpeechModelFile(Uri Source, string FileName, long Bytes, string Sha256);
