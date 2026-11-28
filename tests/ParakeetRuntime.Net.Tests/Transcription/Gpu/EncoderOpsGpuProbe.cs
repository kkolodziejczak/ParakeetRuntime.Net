using ParakeetRuntime.Net.Transcription.Gpu.Direct3D;
using static ParakeetRuntime.Net.Transcription.Gpu.Direct3D.D3D12Native;

namespace ParakeetRuntime.Net.Tests.Transcription.Gpu;

internal sealed unsafe class EncoderOpsGpuProbe : IDisposable
{
    private readonly D3D12Device gpu;
    private nint psoLn, psoAtt, psoGlu, psoDw;

    public EncoderOpsGpuProbe(D3D12Device gpu)
    {
        this.gpu = gpu;
        psoLn = gpu.EmbeddedPipeline("EncoderOps.hlsl", "LayerNormMain");
        psoAtt = gpu.EmbeddedPipeline("EncoderOps.hlsl", "RelPosAttentionMain");
        psoGlu = gpu.EmbeddedPipeline("EncoderOps.hlsl", "GluMain");
        psoDw = gpu.EmbeddedPipeline("EncoderOps.hlsl", "DepthwiseConvBnSiluMain");
    }

    public float[] LayerNorm(float[] x, int rows, int d, float[] g, float[] b) => Run(psoLn, [(uint)d], (uint)rows, 1, rows * d, x, g, b);
    public float[] RelPosAttention(float[] qkv, float[] posP, float[] u, float[] v, int t, int d, int heads)
    {
        int dk = d / heads;
        return Run(psoAtt, [(uint)t, (uint)d, (uint)dk, BitConverter.SingleToUInt32Bits(1f / MathF.Sqrt(dk))], (uint)((t + 31) / 32), (uint)heads, t * d, qkv, posP, u, v);
    }
    public float[] Glu(float[] c, int t, int d) => Run(psoGlu, [(uint)(t * d), (uint)d], (uint)((t * d + 255) / 256), 1, t * d, c);
    public float[] DepthwiseConvBnSilu(float[] glu, float[] dw, float[] bnScale, float[] bnShift, int t, int d, int kernel) =>
        Run(psoDw, [(uint)t, (uint)d, (uint)kernel], (uint)((t * d + 255) / 256), 1, t * d, glu, dw, bnScale, bnShift);

    private float[] Run(nint pso, ReadOnlySpan<uint> constants, uint gx, uint gy, int outLen, params float[][] inputs)
    {
        var gpuIns = new GpuBuffer[inputs.Length];
        var upIns = new GpuBuffer[inputs.Length];
        ulong outBytes = (ulong)outLen * 4;
        using var outGpu = gpu.CreateDefaultBuffer(outBytes, allowUav: true);
        using var rbOut = gpu.CreateReadbackBuffer(outBytes);
        try
        {
            StageInputs(inputs, gpuIns, upIns);

            gpu.BeginCommands();
            RecordInputCopies(inputs, gpuIns, upIns);
            gpu.Transition(outGpu, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

            SetPipelineState(gpu.CommandList, pso);
            gpu.SetRootConstants(constants);
            for (int i = 0; i < inputs.Length; i++) gpu.SetSrv(i, gpuIns[i]);
            gpu.SetUav(0, outGpu);
            Dispatch(gpu.CommandList, gx, gy, 1);

            gpu.Transition(outGpu, D3D12_RESOURCE_STATE_COPY_SOURCE);
            CopyBufferRegion(gpu.CommandList, rbOut.Resource, 0, outGpu.Resource, 0, outBytes);
            gpu.ExecuteAndWait();

            var result = new float[outLen];
            new ReadOnlySpan<float>((float*)rbOut.Map(forRead: true), outLen).CopyTo(result);
            rbOut.Unmap(wasWritten: false);
            return result;
        }
        finally
        {
            DisposeAll(upIns);
            DisposeAll(gpuIns);
        }
    }

    private void StageInputs(float[][] inputs, GpuBuffer[] gpuIns, GpuBuffer[] upIns)
    {
        for (int i = 0; i < inputs.Length; i++)
        {
            ulong bytes = (ulong)inputs[i].Length * 4;
            gpuIns[i] = gpu.CreateDefaultBuffer(bytes, allowUav: false);
            upIns[i] = gpu.CreateUploadBuffer(bytes);
            inputs[i].AsSpan().CopyTo(new Span<float>((float*)upIns[i].Map(), inputs[i].Length));
            upIns[i].Unmap();
        }
    }

    private void RecordInputCopies(float[][] inputs, GpuBuffer[] gpuIns, GpuBuffer[] upIns)
    {
        for (int i = 0; i < inputs.Length; i++)
        {
            gpu.Transition(gpuIns[i], D3D12_RESOURCE_STATE_COPY_DEST);
            CopyBufferRegion(gpu.CommandList, gpuIns[i].Resource, 0, upIns[i].Resource, 0, (ulong)inputs[i].Length * 4);
            gpu.Transition(gpuIns[i], D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        }
    }

    private static void DisposeAll(GpuBuffer?[] buffers)
    {
        foreach (var b in buffers) b?.Dispose();
    }

    public void Dispose() { SafeRelease(ref psoLn); SafeRelease(ref psoAtt); SafeRelease(ref psoGlu); SafeRelease(ref psoDw); }
}
