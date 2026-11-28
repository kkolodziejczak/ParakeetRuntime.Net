using ParakeetRuntime.Net.Transcription.Gpu.Direct3D;
using static ParakeetRuntime.Net.Transcription.Gpu.Direct3D.D3D12Native;

namespace ParakeetRuntime.Net.Tests.Transcription.Gpu;

internal sealed unsafe class SubsampleOpsGpuProbe : IDisposable
{
    private readonly D3D12Device gpu;
    private nint psoF32GemmRelu;

    public SubsampleOpsGpuProbe(D3D12Device gpu)
    {
        this.gpu = gpu;
        psoF32GemmRelu = gpu.EmbeddedPipeline("SubsampleOps.hlsl", "F32GemmReluMain");
    }

    public float[] F32GemmRelu(float[] x, float[] w, float[] bias, int m, int n, int k)
    {
        ulong xBytes = (ulong)(m * k) * 4, wBytes = (ulong)(n * k) * 4, bBytes = (ulong)n * 4, yBytes = (ulong)(m * n) * 4;
        using var xGpu = gpu.CreateDefaultBuffer(xBytes, allowUav: false);
        using var wGpu = gpu.CreateDefaultBuffer(wBytes, allowUav: false);
        using var bGpu = gpu.CreateDefaultBuffer(bBytes, allowUav: false);
        using var yGpu = gpu.CreateDefaultBuffer(yBytes, allowUav: true);
        using var upX = gpu.CreateUploadBuffer(xBytes);
        using var upW = gpu.CreateUploadBuffer(wBytes);
        using var upB = gpu.CreateUploadBuffer(bBytes);
        using var rbY = gpu.CreateReadbackBuffer(yBytes);

        x.AsSpan().CopyTo(new Span<float>((float*)upX.Map(), x.Length)); upX.Unmap();
        w.AsSpan().CopyTo(new Span<float>((float*)upW.Map(), w.Length)); upW.Unmap();
        bias.AsSpan().CopyTo(new Span<float>((float*)upB.Map(), bias.Length)); upB.Unmap();

        gpu.BeginCommands();
        gpu.Transition(xGpu, D3D12_RESOURCE_STATE_COPY_DEST); gpu.Transition(wGpu, D3D12_RESOURCE_STATE_COPY_DEST); gpu.Transition(bGpu, D3D12_RESOURCE_STATE_COPY_DEST);
        CopyBufferRegion(gpu.CommandList, xGpu.Resource, 0, upX.Resource, 0, xBytes);
        CopyBufferRegion(gpu.CommandList, wGpu.Resource, 0, upW.Resource, 0, wBytes);
        CopyBufferRegion(gpu.CommandList, bGpu.Resource, 0, upB.Resource, 0, bBytes);
        gpu.Transition(xGpu, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE); gpu.Transition(wGpu, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE); gpu.Transition(bGpu, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        gpu.Transition(yGpu, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

        SetPipelineState(gpu.CommandList, psoF32GemmRelu);
        Span<uint> c = [(uint)m, (uint)n, (uint)k];
        gpu.SetRootConstants(c);
        gpu.SetSrv(0, xGpu); gpu.SetSrv(1, wGpu); gpu.SetSrv(2, bGpu);
        gpu.SetUav(0, yGpu);
        Dispatch(gpu.CommandList, (uint)((n + 63) / 64), (uint)((m + 31) / 32), 1);

        gpu.Transition(yGpu, D3D12_RESOURCE_STATE_COPY_SOURCE);
        CopyBufferRegion(gpu.CommandList, rbY.Resource, 0, yGpu.Resource, 0, yBytes);
        gpu.ExecuteAndWait();

        var result = new float[m * n];
        new ReadOnlySpan<float>((float*)rbY.Map(forRead: true), result.Length).CopyTo(result);
        rbY.Unmap(wasWritten: false);
        return result;
    }

    public void Dispose() => SafeRelease(ref psoF32GemmRelu);
}
