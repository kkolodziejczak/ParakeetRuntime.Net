using ParakeetRuntime.Net.Transcription.Gpu.Direct3D;
using ParakeetRuntime.Net.Transcription.Gpu.Weights;

namespace ParakeetRuntime.Net.Transcription.Gpu.Encoder;

internal sealed class GpuMelSpectrogram(D3D12Device gpu, GpuPipelines pipelines, GpuBuffer floats, GpuMelWeights weights, Mel mel)
{
    private const int FftSizeTheShaderComputes = 512;
    private const int MostMelBinsTheShaderComputes = 256;

    public bool CanRun => mel.NFft == FftSizeTheShaderComputes && mel.Mels <= MostMelBinsTheShaderComputes;

    public void Record(GpuBuffer audio, int samples, GpuBuffer features, int frames, int validFrames)
    {
        gpu.ReadyForWriting(features);
        if (validFrames > 0)
            RecordFftLog(audio, samples, features, validFrames);
        RecordNormalize(features, frames, validFrames);
    }

    private void RecordFftLog(GpuBuffer audio, int samples, GpuBuffer features, int validFrames)
    {
        gpu.SetPipeline(pipelines.MelFftLog);
        int windowOffset = (mel.NFft - mel.Win) / 2;
        Span<uint> c = [(uint)samples, (uint)mel.Hop, (uint)mel.Win, (uint)windowOffset, (uint)mel.Mels, BitConverter.SingleToUInt32Bits(mel.Preemph), (uint)validFrames];
        gpu.SetRootConstants(c);
        gpu.SetSrv(0, audio);
        gpu.SetSrv(1, floats, weights.Window);
        gpu.SetSrv(2, floats, weights.Filterbank);
        gpu.SetSrv(3, floats, weights.Twiddles);
        gpu.SetUav(0, features);
        gpu.DispatchFlattened((ulong)validFrames);
        gpu.UavBarrier(features);
    }

    private void RecordNormalize(GpuBuffer features, int frames, int validFrames)
    {
        gpu.SetPipeline(pipelines.MelNormalize);
        Span<uint> c = [(uint)frames, (uint)validFrames, (uint)mel.Mels];
        gpu.SetRootConstants(c);
        gpu.SetUav(0, features);
        gpu.Dispatch((uint)mel.Mels);
    }
}
