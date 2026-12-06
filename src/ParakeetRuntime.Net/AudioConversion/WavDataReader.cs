using System.Globalization;

namespace ParakeetRuntime.Net.AudioConversion;

internal sealed class WavDataReader
{
    private const uint UnknownLengthMarker = 0xFFFFFFFF;
    private const int FramesPerBlock = 8192;

    private readonly Stream wav;
    private readonly WavFormat format;
    private readonly TimeSpan longest;
    private readonly long mostFrames;
    private readonly ResamplerTo16Khz resampler;
    private readonly byte[] block;
    private readonly float[] mono = new float[FramesPerBlock];
    private long framesRead;
    private int carry;

    private WavDataReader(Stream wav, WavFormat format, TimeSpan longest, long mostFrames, long? declaredFrames)
    {
        this.wav = wav;
        this.format = format;
        this.longest = longest;
        this.mostFrames = mostFrames;
        resampler = new ResamplerTo16Khz(format.SampleRate, declaredFrames);
        block = new byte[format.BytesPerFrame * FramesPerBlock];
    }

    public static float[] Read16KhzMono(Stream wav, WavFormat format, uint declaredBytes, TimeSpan longest)
    {
        var mostFrames = (long)Math.Ceiling(longest.TotalSeconds * format.SampleRate);
        long? declaredFrames = declaredBytes == UnknownLengthMarker ? null : DeclaredFrames(declaredBytes, format, mostFrames, longest);
        return new WavDataReader(wav, format, longest, mostFrames, declaredFrames).Read(declaredFrames);
    }

    private static long DeclaredFrames(uint declaredBytes, WavFormat format, long mostFrames, TimeSpan longest)
    {
        if (declaredBytes % format.BytesPerFrame != 0)
            throw EndsInsideASampleFrame();
        var frames = declaredBytes / format.BytesPerFrame;
        if (frames > mostFrames)
            throw WavRejection.TooLong(longest);
        return frames;
    }

    private float[] Read(long? declaredFrames)
    {
        var bytesLeft = ReadBlocksUntilEndOr(declaredFrames * format.BytesPerFrame ?? long.MaxValue);
        if (declaredFrames is { } frames && bytesLeft > 0)
            throw EndsEarly(frames);
        if (carry != 0)
            throw EndsInsideASampleFrame();
        return resampler.Finish();
    }

    private long ReadBlocksUntilEndOr(long bytesLeft)
    {
        int read;
        while (bytesLeft > 0 && (read = ReadBlock(bytesLeft)) > 0)
            bytesLeft -= read;
        return bytesLeft;
    }

    private int ReadBlock(long bytesLeft)
    {
        var read = wav.Read(block, carry, (int)Math.Min(block.Length - carry, bytesLeft));
        if (read > 0)
            ResampleWholeFrames(carry + read);
        return read;
    }

    private void ResampleWholeFrames(int filled)
    {
        var whole = filled / format.BytesPerFrame;
        framesRead += whole;
        if (framesRead > mostFrames)
            throw WavRejection.TooLong(longest);
        var wholeBytes = whole * format.BytesPerFrame;
        WavMonoMix.Mix(block.AsSpan(0, wholeBytes), format, mono);
        resampler.Push(mono.AsSpan(0, whole));
        carry = filled - wholeBytes;
        block.AsSpan(wholeBytes, carry).CopyTo(block);
    }

    private InvalidDataException EndsEarly(long declaredFrames) =>
        WavRejection.Because(WavProblem.Damaged, string.Create(CultureInfo.InvariantCulture, $"The WAV file ends after {framesRead / (double)format.SampleRate:0.0} of {declaredFrames / (double)format.SampleRate:0.0} seconds of audio."));

    private static InvalidDataException EndsInsideASampleFrame() =>
        WavRejection.Because(WavProblem.Damaged, "The WAV audio ends inside a sample frame.");
}
