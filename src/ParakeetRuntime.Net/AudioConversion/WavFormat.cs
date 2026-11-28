using System.Buffers.Binary;

namespace ParakeetRuntime.Net.AudioConversion;

internal sealed class WavFormat
{
    private const ushort PcmTag = 1;
    private const ushort IeeeFloatTag = 3;
    private const ushort ExtensibleTag = 0xFFFE;
    private const int SmallestExtensibleFmt = 40;
    private static readonly byte[] KsDataFormatGuidTail = Convert.FromHexString("000000001000800000AA00389B71");

    private static readonly Dictionary<(ushort Tag, int Bits), WavSampleEncoding> SupportedEncodings = new()
    {
        [(PcmTag, 8)] = WavSampleEncoding.Pcm8,
        [(PcmTag, 16)] = WavSampleEncoding.Pcm16,
        [(PcmTag, 24)] = WavSampleEncoding.Pcm24,
        [(PcmTag, 32)] = WavSampleEncoding.Pcm32,
        [(IeeeFloatTag, 32)] = WavSampleEncoding.Float32,
        [(IeeeFloatTag, 64)] = WavSampleEncoding.Float64,
    };

    private WavFormat(WavSampleEncoding encoding, int channels, int sampleRate, int bytesPerSample)
    {
        Encoding = encoding;
        Channels = channels;
        SampleRate = sampleRate;
        BytesPerSample = bytesPerSample;
    }

    public WavSampleEncoding Encoding { get; }

    public int Channels { get; }

    public int SampleRate { get; }

    public int BytesPerSample { get; }

    public int BytesPerFrame => Channels * BytesPerSample;

    public static WavFormat Parse(byte[] fmt)
    {
        var channels = BinaryPrimitives.ReadUInt16LittleEndian(fmt.AsSpan(2));
        var rate = BinaryPrimitives.ReadInt32LittleEndian(fmt.AsSpan(4));
        var blockAlign = BinaryPrimitives.ReadUInt16LittleEndian(fmt.AsSpan(12));
        var bits = BinaryPrimitives.ReadUInt16LittleEndian(fmt.AsSpan(14));
        var encoding = SupportedEncoding(EncodingTag(fmt), bits);
        RequireSupportedLayout(channels, rate);
        if (blockAlign != channels * bits / 8)
            throw WavRejection.Because(WavProblem.Damaged, "The WAV format has an invalid block size.");
        return new WavFormat(encoding, channels, rate, bits / 8);
    }

    private static ushort EncodingTag(byte[] fmt)
    {
        var tag = BinaryPrimitives.ReadUInt16LittleEndian(fmt);
        if (tag != ExtensibleTag)
            return tag;
        if (fmt.Length < SmallestExtensibleFmt || !fmt.AsSpan(26, 14).SequenceEqual(KsDataFormatGuidTail))
            throw WavRejection.Because(WavProblem.Unsupported, "The WAV file's extensible format is not supported. Use PCM or float audio.");
        return BinaryPrimitives.ReadUInt16LittleEndian(fmt.AsSpan(24));
    }

    private static WavSampleEncoding SupportedEncoding(ushort tag, int bits) =>
        SupportedEncodings.TryGetValue((tag, bits), out var encoding)
            ? encoding
            : throw WavRejection.Because(WavProblem.Unsupported, $"The WAV encoding is not supported (format {tag}, {bits} bits). Use PCM at 8, 16, 24 or 32 bits, or float at 32 or 64 bits.");

    private static void RequireSupportedLayout(int channels, int rate)
    {
        if (channels is < 1 or > 8 || rate is < 8_000 or > 192_000)
            throw WavRejection.Because(WavProblem.Unsupported, $"WAV audio with {channels} channels at {rate} Hz is not supported. Use 1 to 8 channels at 8,000 to 192,000 Hz.");
    }
}
