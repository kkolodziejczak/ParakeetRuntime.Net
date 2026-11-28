using ParakeetRuntime.Net.Transcription.Gpu.Direct3D;
using ParakeetRuntime.Net.Transcription;
using static ParakeetRuntime.Net.Transcription.Gpu.Direct3D.D3D12Native;

namespace ParakeetRuntime.Net.Tests.Transcription.Gpu;

internal sealed unsafe class MelOpsGpuProbe : IDisposable
{
    private readonly D3D12Device gpu;
    private nint psoFftLog, psoNorm;

    public MelOpsGpuProbe(D3D12Device gpu)
    {
        this.gpu = gpu;
        psoFftLog = gpu.EmbeddedPipeline("MelOps.hlsl", "MelFftLogMain");
        psoNorm = gpu.EmbeddedPipeline("MelOps.hlsl", "MelNormalizeMain");
    }

    public float[] Compute(float[] audio, Mel mel, out int frames)
    {
        int n = audio.Length;
        frames = n / mel.Hop + 1;
        int valid = Math.Min(n / mel.Hop, frames);
        int nMels = mel.Mels;
        var twid = mel.BuildTwiddlesF32();

        ulong aBytes = (ulong)n * 4, wBytes = (ulong)mel.Window.Length * 4, fbBytes = (ulong)mel.Filterbank.Length * 4, tBytes = (ulong)twid.Length * 4;
        ulong fBytes = (ulong)(frames * nMels) * 4;
        using var aGpu = gpu.CreateDefaultBuffer(aBytes, allowUav: false);
        using var wGpu = gpu.CreateDefaultBuffer(wBytes, allowUav: false);
        using var fbGpu = gpu.CreateDefaultBuffer(fbBytes, allowUav: false);
        using var tGpu = gpu.CreateDefaultBuffer(tBytes, allowUav: false);
        using var fGpu = gpu.CreateDefaultBuffer(fBytes, allowUav: true);
        using var upA = gpu.CreateUploadBuffer(aBytes);
        using var upW = gpu.CreateUploadBuffer(wBytes);
        using var upFb = gpu.CreateUploadBuffer(fbBytes);
        using var upT = gpu.CreateUploadBuffer(tBytes);
        using var rbF = gpu.CreateReadbackBuffer(fBytes);

        audio.AsSpan().CopyTo(new Span<float>((float*)upA.Map(), n)); upA.Unmap();
        mel.Window.AsSpan().CopyTo(new Span<float>((float*)upW.Map(), mel.Window.Length)); upW.Unmap();
        mel.Filterbank.AsSpan().CopyTo(new Span<float>((float*)upFb.Map(), mel.Filterbank.Length)); upFb.Unmap();
        twid.AsSpan().CopyTo(new Span<float>((float*)upT.Map(), twid.Length)); upT.Unmap();

        gpu.BeginCommands();
        gpu.Transition(aGpu, D3D12_RESOURCE_STATE_COPY_DEST); gpu.Transition(wGpu, D3D12_RESOURCE_STATE_COPY_DEST);
        gpu.Transition(fbGpu, D3D12_RESOURCE_STATE_COPY_DEST); gpu.Transition(tGpu, D3D12_RESOURCE_STATE_COPY_DEST);
        CopyBufferRegion(gpu.CommandList, aGpu.Resource, 0, upA.Resource, 0, aBytes);
        CopyBufferRegion(gpu.CommandList, wGpu.Resource, 0, upW.Resource, 0, wBytes);
        CopyBufferRegion(gpu.CommandList, fbGpu.Resource, 0, upFb.Resource, 0, fbBytes);
        CopyBufferRegion(gpu.CommandList, tGpu.Resource, 0, upT.Resource, 0, tBytes);
        gpu.Transition(aGpu, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE); gpu.Transition(wGpu, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        gpu.Transition(fbGpu, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE); gpu.Transition(tGpu, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        gpu.Transition(fGpu, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

        if (valid > 0)
        {
            SetPipelineState(gpu.CommandList, psoFftLog);
            int woff = (mel.NFft - mel.Win) / 2;
            Span<uint> cm = [(uint)n, (uint)mel.Hop, (uint)mel.Win, (uint)woff, (uint)nMels, BitConverter.SingleToUInt32Bits(mel.Preemph), (uint)valid];
            gpu.SetRootConstants(cm);
            gpu.SetSrv(0, aGpu); gpu.SetSrv(1, wGpu); gpu.SetSrv(2, fbGpu); gpu.SetSrv(3, tGpu);
            gpu.SetUav(0, fGpu);
            Dispatch(gpu.CommandList, (uint)valid, 1, 1);
            gpu.UavBarrier(fGpu);
        }
        SetPipelineState(gpu.CommandList, psoNorm);
        Span<uint> cn = [(uint)frames, (uint)valid, (uint)nMels];
        gpu.SetRootConstants(cn);
        gpu.SetUav(0, fGpu);
        Dispatch(gpu.CommandList, (uint)nMels, 1, 1);

        gpu.Transition(fGpu, D3D12_RESOURCE_STATE_COPY_SOURCE);
        CopyBufferRegion(gpu.CommandList, rbF.Resource, 0, fGpu.Resource, 0, fBytes);
        gpu.ExecuteAndWait();

        var result = new float[frames * nMels];
        new ReadOnlySpan<float>((float*)rbF.Map(forRead: true), result.Length).CopyTo(result);
        rbF.Unmap(wasWritten: false);
        return result;
    }

    public void Dispose() { SafeRelease(ref psoFftLog); SafeRelease(ref psoNorm); }
}
