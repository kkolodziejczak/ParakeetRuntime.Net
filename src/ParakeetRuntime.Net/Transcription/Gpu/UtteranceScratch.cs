using System.Diagnostics.CodeAnalysis;
using ParakeetRuntime.Net.Transcription.Gpu.Direct3D;
using ParakeetRuntime.Net.Transcription.Gpu.Encoder;
using ParakeetRuntime.Net.Transcription.ModelFile;

namespace ParakeetRuntime.Net.Transcription.Gpu;

internal sealed class UtteranceScratch(D3D12Device gpu, Mel mel, ModelShape shape, int subsampledWidth, int jointWidth) : IDisposable
{
    private const int SamplesOfTheSmallestAudioScratch = 160000;
    private const int MelFramesOfTheSmallestSubsamplingScratch = 1024;
    private const int FramesOfTheSmallestEncoderScratch = 256;

    private readonly int melFramesOfTheLongestPiece = QuietestPointCutter.LongestPiece / mel.Hop + 1;
    private AudioBuffers? audio;
    private MelBuffers? melFrames;
    private EncoderBuffers? encoder;

    public AudioBuffers AudioFor(int samples)
    {
        if (audio is null || samples > audio.Capacity)
            Regrow(ref audio, Math.Max(samples, Math.Max(SamplesOfTheSmallestAudioScratch, 2 * (audio?.Capacity ?? 0))), capacity => AudioBuffers.Allocate(gpu, capacity));
        return audio;
    }

    public MelBuffers MelFor(int frames)
    {
        if (melFrames is null || frames > melFrames.Capacity)
            Regrow(ref melFrames, MelCapacityFor(frames, melFrames?.Capacity ?? 0),
                capacity => MelBuffers.Allocate(gpu, capacity, mel.Mels, shape.SubsamplingChannels));
        return melFrames;
    }

    private int MelCapacityFor(int frames, int capacity) =>
        Math.Max(frames, Math.Min(Math.Max(MelFramesOfTheSmallestSubsamplingScratch, 2 * capacity), melFramesOfTheLongestPiece));

    public EncoderBuffers EncoderFor(int frames)
    {
        if (encoder is null || frames > encoder.Capacity)
            Regrow(ref encoder, Math.Max(frames, Math.Max(FramesOfTheSmallestEncoderScratch, 2 * (encoder?.Capacity ?? 0))),
                capacity => EncoderBuffers.Allocate(gpu, capacity, shape, subsampledWidth, jointWidth));
        return encoder;
    }

    private static void Regrow<T>([NotNull] ref T? buffers, int capacity, Func<int, T> allocate) where T : class, IDisposable
    {
        buffers?.Dispose();
        buffers = null;
        buffers = allocate(capacity);
    }

    public void Dispose()
    {
        audio?.Dispose();
        melFrames?.Dispose();
        encoder?.Dispose();
    }
}
