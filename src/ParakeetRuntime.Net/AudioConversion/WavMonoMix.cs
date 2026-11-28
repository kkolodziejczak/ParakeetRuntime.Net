using System.Buffers.Binary;

namespace ParakeetRuntime.Net.AudioConversion;

internal static class WavMonoMix
{
    public static void Mix(ReadOnlySpan<byte> frames, WavFormat format, Span<float> mono)
    {
        for (int frame = 0, offset = 0; offset < frames.Length; frame++, offset += format.BytesPerFrame)
            mono[frame] = AverageOfChannels(frames.Slice(offset, format.BytesPerFrame), format);
    }

    private static float AverageOfChannels(ReadOnlySpan<byte> frame, WavFormat format)
    {
        float sum = 0;
        for (var channel = 0; channel < format.Channels; channel++)
            sum += Sample(frame.Slice(channel * format.BytesPerSample, format.BytesPerSample), format.Encoding);
        var average = sum / format.Channels;
        if (!float.IsFinite(average))
            throw WavRejection.Because(WavProblem.Damaged, "The WAV file holds samples that are not finite numbers.");
        return average;
    }

    private static float Sample(ReadOnlySpan<byte> s, WavSampleEncoding encoding) => encoding switch
    {
        WavSampleEncoding.Pcm8 => (s[0] - 128) / 128f,
        WavSampleEncoding.Pcm16 => BinaryPrimitives.ReadInt16LittleEndian(s) / 32768f,
        WavSampleEncoding.Pcm24 => ((s[0] << 8 | s[1] << 16 | s[2] << 24) >> 8) / 8388608f,
        WavSampleEncoding.Pcm32 => BinaryPrimitives.ReadInt32LittleEndian(s) / 2147483648f,
        WavSampleEncoding.Float32 => BinaryPrimitives.ReadSingleLittleEndian(s),
        _ => (float)BinaryPrimitives.ReadDoubleLittleEndian(s)
    };
}
