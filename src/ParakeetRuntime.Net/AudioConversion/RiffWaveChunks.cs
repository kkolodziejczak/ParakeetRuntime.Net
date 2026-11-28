using System.Buffers.Binary;

namespace ParakeetRuntime.Net.AudioConversion;

internal static class RiffWaveChunks
{
    private const int SmallestFmtChunk = 16;
    private const int LargestFmtChunk = 1024;
    private const int LargestSkipRead = 81920;

    public static (WavFormat Format, uint DeclaredBytes) FindAudioData(Stream wav)
    {
        RequireRiffWaveHeader(wav);
        WavFormat? format = null;
        while (true)
        {
            var chunk = NextChunkHeader(wav);
            if (chunk.Is("data"u8))
                return (format ?? throw WavRejection.Because(WavProblem.Damaged, "The WAV audio data comes before its format."), chunk.Size);
            if (chunk.Is("fmt "u8))
                format = ReadFormat(wav, chunk.Size);
            else
                Skip(wav, (long)chunk.Size + PaddingAfter(chunk.Size));
        }
    }

    private static void RequireRiffWaveHeader(Stream wav)
    {
        var header = TryReadExactly(wav, 12);
        if (header is null || !header.AsSpan(0, 4).SequenceEqual("RIFF"u8) || !header.AsSpan(8, 4).SequenceEqual("WAVE"u8))
            throw WavRejection.Because(WavProblem.NotWav, "This is not a WAV file (no RIFF/WAVE header). Only WAV audio is supported.");
    }

    private static ChunkHeader NextChunkHeader(Stream wav) =>
        new(TryReadExactly(wav, 8) ?? throw WavRejection.Because(WavProblem.Damaged, "The WAV file has no audio data."));

    private readonly record struct ChunkHeader(byte[] Bytes)
    {
        public uint Size => BinaryPrimitives.ReadUInt32LittleEndian(Bytes.AsSpan(4));

        public bool Is(ReadOnlySpan<byte> id) => Bytes.AsSpan(0, 4).SequenceEqual(id);
    }

    private static WavFormat ReadFormat(Stream wav, uint size)
    {
        if (size is < SmallestFmtChunk or > LargestFmtChunk)
            throw WavRejection.Because(WavProblem.Damaged, "The WAV format chunk has an invalid size.");
        var format = WavFormat.Parse(ReadExactly(wav, (int)size, "the format chunk"));
        Skip(wav, PaddingAfter(size));
        return format;
    }

    private static uint PaddingAfter(uint chunkSize) => chunkSize & 1;

    private static byte[] ReadExactly(Stream stream, int count, string what) =>
        TryReadExactly(stream, count) ?? throw WavRejection.Because(WavProblem.Damaged, $"The WAV file ends inside {what}.");

    private static byte[]? TryReadExactly(Stream stream, int count)
    {
        var buffer = new byte[count];
        return stream.ReadAtLeast(buffer, count, throwOnEndOfStream: false) == count ? buffer : null;
    }

    private static void Skip(Stream stream, long count)
    {
        if (count == 0)
            return;
        if (stream.CanSeek)
            SkipBySeeking(stream, count);
        else
            SkipByReading(stream, count);
    }

    private static void SkipBySeeking(Stream stream, long count)
    {
        if (stream.Position + count > stream.Length)
            throw EndsInsideAChunk();
        stream.Seek(count, SeekOrigin.Current);
    }

    private static void SkipByReading(Stream stream, long count)
    {
        var scratch = new byte[(int)Math.Min(LargestSkipRead, count)];
        while (count > 0)
        {
            var read = stream.Read(scratch, 0, (int)Math.Min(scratch.Length, count));
            if (read == 0)
                throw EndsInsideAChunk();
            count -= read;
        }
    }

    private static InvalidDataException EndsInsideAChunk() =>
        WavRejection.Because(WavProblem.Damaged, "The WAV file ends inside a chunk.");
}
