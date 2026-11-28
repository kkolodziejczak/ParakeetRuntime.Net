using ParakeetRuntime.Net.Transcription.Gpu.Direct3D;
using ParakeetRuntime.Net.Transcription.Gpu;
using ParakeetRuntime.Net.Transcription.ModelFile;
using static ParakeetRuntime.Net.Transcription.Gpu.Direct3D.D3D12Native;

namespace ParakeetRuntime.Net.Tests.Transcription.Gpu;

internal sealed unsafe class Q8GpuLinearProbe : IDisposable
{
    private readonly D3D12Device gpu;
    private readonly Q8Matrix weight;
    private readonly float[]? bias;
    private readonly GpuBuffer wqBuf, wdBuf, biasBuf;
    private readonly int tile;
    private nint pso;

    public Q8GpuLinearProbe(D3D12Device gpu, Q8Matrix weight, float[]? bias = null, string entry = "Q8GemmMain", int tile = GpuQ8Gemm.LargeTile)
    {
        this.gpu = gpu;
        this.weight = weight;
        this.bias = bias;
        this.tile = tile;
        pso = gpu.EmbeddedPipeline("Q8Gemm.hlsl", entry);

        ulong qBytes = (ulong)weight.Q.Length;
        ulong dBytes = ProbeUpload.ScaleBytes(weight);
        ulong bBytes = ProbeUpload.BiasBytes(bias);

        wqBuf = gpu.CreateDefaultBuffer(qBytes, allowUav: false);
        wdBuf = gpu.CreateDefaultBuffer(dBytes, allowUav: false);
        biasBuf = gpu.CreateDefaultBuffer(bBytes, allowUav: false);

        using var upQ = gpu.CreateUploadBuffer(qBytes);
        using var upD = gpu.CreateUploadBuffer(dBytes);
        using var upB = gpu.CreateUploadBuffer(bBytes);

        ProbeUpload.Quants(upQ, weight);
        ProbeUpload.Scales(upD, weight);
        ProbeUpload.Bias(upB, bias);

        gpu.BeginCommands();
        gpu.Transition(wqBuf, D3D12_RESOURCE_STATE_COPY_DEST);
        gpu.Transition(wdBuf, D3D12_RESOURCE_STATE_COPY_DEST);
        gpu.Transition(biasBuf, D3D12_RESOURCE_STATE_COPY_DEST);
        CopyBufferRegion(gpu.CommandList, wqBuf.Resource, 0, upQ.Resource, 0, qBytes);
        CopyBufferRegion(gpu.CommandList, wdBuf.Resource, 0, upD.Resource, 0, dBytes);
        CopyBufferRegion(gpu.CommandList, biasBuf.Resource, 0, upB.Resource, 0, bBytes);
        gpu.Transition(wqBuf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        gpu.Transition(wdBuf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        gpu.Transition(biasBuf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        gpu.ExecuteAndWait();
    }

    public float[] Linear(float[] x, int m, GpuEpilogue epilogue = GpuEpilogue.Store, float[]? initialY = null, (ulong SrvStart, uint ShaderByteOffset) inputOffset = default)
    {
        int n = weight.Rows, k = weight.K;
        ulong nanPrefixBytes = inputOffset.SrvStart + inputOffset.ShaderByteOffset;
        ulong xBytes = nanPrefixBytes + (ulong)(m * k) * 4, yBytes = (ulong)(m * n) * 4;
        using var xGpu = gpu.CreateDefaultBuffer(xBytes, allowUav: false);
        using var yGpu = gpu.CreateDefaultBuffer(yBytes, allowUav: true);
        using var upX = gpu.CreateUploadBuffer(xBytes);
        using var upY = initialY is not null ? gpu.CreateUploadBuffer(yBytes) : null;
        using var rbY = gpu.CreateReadbackBuffer(yBytes);

        var pX = (float*)upX.Map();
        new Span<float>(pX, (int)(nanPrefixBytes / 4)).Fill(float.NaN);
        x.AsSpan(0, m * k).CopyTo(new Span<float>(pX + nanPrefixBytes / 4, m * k)); upX.Unmap();
        if (initialY is not null && upY is not null)
        {
            initialY.AsSpan(0, m * n).CopyTo(new Span<float>((float*)upY.Map(), m * n)); upY.Unmap();
        }

        gpu.BeginCommands();
        gpu.Transition(xGpu, D3D12_RESOURCE_STATE_COPY_DEST);
        CopyBufferRegion(gpu.CommandList, xGpu.Resource, 0, upX.Resource, 0, xBytes);
        gpu.Transition(xGpu, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        if (upY is not null)
        {
            gpu.Transition(yGpu, D3D12_RESOURCE_STATE_COPY_DEST);
            CopyBufferRegion(gpu.CommandList, yGpu.Resource, 0, upY.Resource, 0, yBytes);
        }
        gpu.Transition(yGpu, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

        SetPipelineState(gpu.CommandList, pso);
        Span<uint> constants = [(uint)m, (uint)n, (uint)k, bias is not null ? 1u : 0u, (uint)epilogue, inputOffset.ShaderByteOffset, 0u, 0u];
        gpu.SetRootConstants(constants);
        gpu.SetSrv(0, xGpu, inputOffset.SrvStart); gpu.SetSrv(1, wqBuf); gpu.SetSrv(2, wdBuf); gpu.SetSrv(3, biasBuf);
        gpu.SetUav(0, yGpu);
        Dispatch(gpu.CommandList, (uint)((n + tile - 1) / tile), (uint)((m + tile - 1) / tile), 1);

        gpu.Transition(yGpu, D3D12_RESOURCE_STATE_COPY_SOURCE);
        CopyBufferRegion(gpu.CommandList, rbY.Resource, 0, yGpu.Resource, 0, yBytes);
        gpu.ExecuteAndWait();

        var result = new float[m * n];
        new ReadOnlySpan<float>((float*)rbY.Map(forRead: true), result.Length).CopyTo(result);
        rbY.Unmap(wasWritten: false);
        return result;
    }

    public void Dispose() { SafeRelease(ref pso); biasBuf.Dispose(); wdBuf.Dispose(); wqBuf.Dispose(); }
}
