using ParakeetRuntime.Net.Transcription.Gpu.Direct3D;
using ParakeetRuntime.Net.Transcription.ModelFile;
using static ParakeetRuntime.Net.Transcription.Gpu.Direct3D.D3D12Native;

namespace ParakeetRuntime.Net.Tests.Transcription.Gpu;

internal sealed unsafe class DecoderOpsGpuProbe : IDisposable
{
    private readonly D3D12Device gpu;
    private nint psoLstm, psoGemv, psoArgMax;

    public DecoderOpsGpuProbe(D3D12Device gpu)
    {
        this.gpu = gpu;
        psoLstm = gpu.EmbeddedPipeline("DecoderOps.hlsl", "LstmLayerCondMain");
        psoGemv = gpu.EmbeddedPipeline("DecoderOps.hlsl", "Q8GemvCondMain");
        psoArgMax = gpu.EmbeddedPipeline("DecoderOps.hlsl", "ArgMaxAndStepMain");
    }

    public float[] Q8Gemv(float[] x, Q8Matrix w, float[]? bias = null)
    {
        int n = w.Rows, k = w.K;
        ulong xBytes = (ulong)k * 4, qBytes = (ulong)w.Q.Length, dBytes = ProbeUpload.ScaleBytes(w), bBytes = ProbeUpload.BiasBytes(bias), yBytes = (ulong)n * 4;
        using var xGpu = gpu.CreateDefaultBuffer(xBytes, allowUav: false);
        using var qGpu = gpu.CreateDefaultBuffer(qBytes, allowUav: false);
        using var dGpu = gpu.CreateDefaultBuffer(dBytes, allowUav: false);
        using var bGpu = gpu.CreateDefaultBuffer(bBytes, allowUav: false);
        using var yGpu = gpu.CreateDefaultBuffer(yBytes, allowUav: true);
        using var upX = gpu.CreateUploadBuffer(xBytes);
        using var upQ = gpu.CreateUploadBuffer(qBytes);
        using var upD = gpu.CreateUploadBuffer(dBytes);
        using var upB = gpu.CreateUploadBuffer(bBytes);
        using var rbY = gpu.CreateReadbackBuffer(yBytes);

        x.AsSpan(0, k).CopyTo(new Span<float>((float*)upX.Map(), k)); upX.Unmap();
        ProbeUpload.Quants(upQ, w);
        ProbeUpload.Scales(upD, w);
        ProbeUpload.Bias(upB, bias);

        gpu.BeginCommands();
        gpu.Transition(xGpu, D3D12_RESOURCE_STATE_COPY_DEST); gpu.Transition(qGpu, D3D12_RESOURCE_STATE_COPY_DEST);
        gpu.Transition(dGpu, D3D12_RESOURCE_STATE_COPY_DEST); gpu.Transition(bGpu, D3D12_RESOURCE_STATE_COPY_DEST);
        CopyBufferRegion(gpu.CommandList, xGpu.Resource, 0, upX.Resource, 0, xBytes);
        CopyBufferRegion(gpu.CommandList, qGpu.Resource, 0, upQ.Resource, 0, qBytes);
        CopyBufferRegion(gpu.CommandList, dGpu.Resource, 0, upD.Resource, 0, dBytes);
        CopyBufferRegion(gpu.CommandList, bGpu.Resource, 0, upB.Resource, 0, bBytes);
        gpu.Transition(xGpu, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE); gpu.Transition(qGpu, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        gpu.Transition(dGpu, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE); gpu.Transition(bGpu, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        gpu.Transition(yGpu, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

        SetPipelineState(gpu.CommandList, psoGemv);
        Span<uint> c = [(uint)n, (uint)k, bias is not null ? 1u : 0u, 1u, 0u];
        gpu.SetRootConstants(c);
        gpu.SetSrv(0, xGpu); gpu.SetSrv(1, qGpu); gpu.SetSrv(2, dGpu); gpu.SetSrv(3, bGpu); gpu.SetSrv(4, bGpu);
        gpu.SetUav(0, yGpu);
        Dispatch(gpu.CommandList, (uint)((n + 15) / 16), 1, 1);

        gpu.Transition(yGpu, D3D12_RESOURCE_STATE_COPY_SOURCE);
        CopyBufferRegion(gpu.CommandList, rbY.Resource, 0, yGpu.Resource, 0, yBytes);
        gpu.ExecuteAndWait();

        var result = new float[n];
        new ReadOnlySpan<float>((float*)rbY.Map(forRead: true), result.Length).CopyTo(result);
        rbY.Unmap(wasWritten: false);
        return result;
    }

    public (float[] hNew, float[] cNew) FusedLstmEmbed(float[] embed, float[] hPrev, float[] cPrev, Q8Matrix ih, Q8Matrix hh, float[] bias, int label, uint srcSlot)
    {
        int h = hPrev.Length;
        ulong qSingle = D3D12Device.Align256((ulong)ih.Q.Length);
        ulong dSingle = D3D12Device.Align256((ulong)((ih.D.Length + 1) / 2 * 4));
        ulong eBytes = (ulong)embed.Length * 4, qBytes = qSingle * 2, dBytes = dSingle * 2, bBytes = (ulong)bias.Length * 4;
        ulong hBytes = (ulong)(2 * h) * 4, cBytes = (ulong)h * 4;

        using var eGpu = gpu.CreateDefaultBuffer(eBytes, allowUav: false);
        using var qGpu = gpu.CreateDefaultBuffer(qBytes, allowUav: false);
        using var dGpu = gpu.CreateDefaultBuffer(dBytes, allowUav: false);
        using var bGpu = gpu.CreateDefaultBuffer(bBytes, allowUav: false);
        using var stGpu = gpu.CreateDefaultBuffer(256, allowUav: false);
        using var hGpu = gpu.CreateDefaultBuffer(hBytes, allowUav: true);
        using var cGpu = gpu.CreateDefaultBuffer(cBytes, allowUav: true);
        using var upE = gpu.CreateUploadBuffer(eBytes);
        using var upQ = gpu.CreateUploadBuffer(qBytes);
        using var upD = gpu.CreateUploadBuffer(dBytes);
        using var upB = gpu.CreateUploadBuffer(bBytes);
        using var upSt = gpu.CreateUploadBuffer(256);
        using var upH = gpu.CreateUploadBuffer(hBytes);
        using var upC = gpu.CreateUploadBuffer(cBytes);
        using var rbH = gpu.CreateReadbackBuffer(hBytes);
        using var rbC = gpu.CreateReadbackBuffer(cBytes);

        embed.AsSpan().CopyTo(new Span<float>((float*)upE.Map(), embed.Length)); upE.Unmap();
        var pQ = (byte*)upQ.Map();
        ih.Q.AsSpan().CopyTo(new Span<sbyte>((sbyte*)pQ, ih.Q.Length));
        hh.Q.AsSpan().CopyTo(new Span<sbyte>((sbyte*)(pQ + qSingle), hh.Q.Length));
        upQ.Unmap();
        var pD = (byte*)upD.Map();
        var pDi = (ushort*)pD;
        for (int i = 0; i < ih.D.Length; i++) pDi[i] = BitConverter.HalfToUInt16Bits((Half)ih.D[i]);
        var pDh = (ushort*)(pD + dSingle);
        for (int i = 0; i < hh.D.Length; i++) pDh[i] = BitConverter.HalfToUInt16Bits((Half)hh.D[i]);
        upD.Unmap();
        bias.AsSpan().CopyTo(new Span<float>((float*)upB.Map(), bias.Length)); upB.Unmap();
        var st = (uint*)upSt.Map();
        st[0] = 0; st[1] = 0; st[2] = 0; st[3] = (uint)label; st[4] = 1u; st[5] = srcSlot;
        upSt.Unmap();
        var pH = (float*)upH.Map();
        new Span<float>(pH, 2 * h).Clear();
        hPrev.AsSpan().CopyTo(new Span<float>(pH + (int)srcSlot * h, h));
        upH.Unmap();
        cPrev.AsSpan().CopyTo(new Span<float>((float*)upC.Map(), h)); upC.Unmap();

        gpu.BeginCommands();
        gpu.Transition(eGpu, D3D12_RESOURCE_STATE_COPY_DEST); gpu.Transition(qGpu, D3D12_RESOURCE_STATE_COPY_DEST);
        gpu.Transition(dGpu, D3D12_RESOURCE_STATE_COPY_DEST); gpu.Transition(bGpu, D3D12_RESOURCE_STATE_COPY_DEST);
        gpu.Transition(stGpu, D3D12_RESOURCE_STATE_COPY_DEST); gpu.Transition(hGpu, D3D12_RESOURCE_STATE_COPY_DEST);
        gpu.Transition(cGpu, D3D12_RESOURCE_STATE_COPY_DEST);
        CopyBufferRegion(gpu.CommandList, eGpu.Resource, 0, upE.Resource, 0, eBytes);
        CopyBufferRegion(gpu.CommandList, qGpu.Resource, 0, upQ.Resource, 0, qBytes);
        CopyBufferRegion(gpu.CommandList, dGpu.Resource, 0, upD.Resource, 0, dBytes);
        CopyBufferRegion(gpu.CommandList, bGpu.Resource, 0, upB.Resource, 0, bBytes);
        CopyBufferRegion(gpu.CommandList, stGpu.Resource, 0, upSt.Resource, 0, 32);
        CopyBufferRegion(gpu.CommandList, hGpu.Resource, 0, upH.Resource, 0, hBytes);
        CopyBufferRegion(gpu.CommandList, cGpu.Resource, 0, upC.Resource, 0, cBytes);
        gpu.Transition(eGpu, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE); gpu.Transition(qGpu, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        gpu.Transition(dGpu, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE); gpu.Transition(bGpu, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        gpu.Transition(stGpu, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        gpu.Transition(hGpu, D3D12_RESOURCE_STATE_UNORDERED_ACCESS); gpu.Transition(cGpu, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

        SetPipelineState(gpu.CommandList, psoLstm);
        Span<uint> c = [(uint)h, 4u, 1u, (uint)qSingle, (uint)dSingle];
        gpu.SetRootConstants(c);
        gpu.SetSrv(0, eGpu); gpu.SetSrv(1, qGpu); gpu.SetSrv(2, dGpu); gpu.SetSrv(3, bGpu); gpu.SetSrv(4, stGpu);
        gpu.SetUav(0, hGpu); gpu.SetUav(1, cGpu);
        Dispatch(gpu.CommandList, (uint)((h + 7) / 8), 1, 1);

        gpu.Transition(hGpu, D3D12_RESOURCE_STATE_COPY_SOURCE); gpu.Transition(cGpu, D3D12_RESOURCE_STATE_COPY_SOURCE);
        CopyBufferRegion(gpu.CommandList, rbH.Resource, 0, hGpu.Resource, 0, hBytes);
        CopyBufferRegion(gpu.CommandList, rbC.Resource, 0, cGpu.Resource, 0, cBytes);
        gpu.ExecuteAndWait();

        uint dstSlot = 1u - srcSlot;
        var hOut = new float[h];
        new ReadOnlySpan<float>((float*)rbH.Map(forRead: true) + (int)dstSlot * h, h).CopyTo(hOut);
        rbH.Unmap(wasWritten: false);
        var cOut = new float[h];
        new ReadOnlySpan<float>((float*)rbC.Map(forRead: true), h).CopyTo(cOut);
        rbC.Unmap(wasWritten: false);
        return (hOut, cOut);
    }

    public float[] Q8GemvFusedJointRelu(float[] encProj, float[] predProj, Q8Matrix w, float[] bias, int tFrame, int totalT)
    {
        int n = w.Rows, k = w.K;
        ulong eBytes = (ulong)encProj.Length * 4, pBytes = (ulong)predProj.Length * 4;
        ulong qBytes = (ulong)w.Q.Length, dBytes = ProbeUpload.ScaleBytes(w), bBytes = (ulong)bias.Length * 4, yBytes = (ulong)n * 4;
        using var eGpu = gpu.CreateDefaultBuffer(eBytes, allowUav: false);
        using var pGpu = gpu.CreateDefaultBuffer(pBytes, allowUav: false);
        using var qGpu = gpu.CreateDefaultBuffer(qBytes, allowUav: false);
        using var dGpu = gpu.CreateDefaultBuffer(dBytes, allowUav: false);
        using var bGpu = gpu.CreateDefaultBuffer(bBytes, allowUav: false);
        using var stGpu = gpu.CreateDefaultBuffer(256, allowUav: false);
        using var yGpu = gpu.CreateDefaultBuffer(yBytes, allowUav: true);
        using var upE = gpu.CreateUploadBuffer(eBytes);
        using var upP = gpu.CreateUploadBuffer(pBytes);
        using var upQ = gpu.CreateUploadBuffer(qBytes);
        using var upD = gpu.CreateUploadBuffer(dBytes);
        using var upB = gpu.CreateUploadBuffer(bBytes);
        using var upSt = gpu.CreateUploadBuffer(256);
        using var rbY = gpu.CreateReadbackBuffer(yBytes);

        encProj.AsSpan().CopyTo(new Span<float>((float*)upE.Map(), encProj.Length)); upE.Unmap();
        predProj.AsSpan().CopyTo(new Span<float>((float*)upP.Map(), predProj.Length)); upP.Unmap();
        ProbeUpload.Quants(upQ, w);
        ProbeUpload.Scales(upD, w);
        bias.AsSpan().CopyTo(new Span<float>((float*)upB.Map(), bias.Length)); upB.Unmap();
        var st = (uint*)upSt.Map();
        st[0] = (uint)tFrame; st[1] = 0; st[2] = 0; st[3] = 0; st[4] = 0; st[5] = 0;
        upSt.Unmap();

        gpu.BeginCommands();
        gpu.Transition(eGpu, D3D12_RESOURCE_STATE_COPY_DEST); gpu.Transition(pGpu, D3D12_RESOURCE_STATE_COPY_DEST);
        gpu.Transition(qGpu, D3D12_RESOURCE_STATE_COPY_DEST); gpu.Transition(dGpu, D3D12_RESOURCE_STATE_COPY_DEST);
        gpu.Transition(bGpu, D3D12_RESOURCE_STATE_COPY_DEST); gpu.Transition(stGpu, D3D12_RESOURCE_STATE_COPY_DEST);
        CopyBufferRegion(gpu.CommandList, eGpu.Resource, 0, upE.Resource, 0, eBytes);
        CopyBufferRegion(gpu.CommandList, pGpu.Resource, 0, upP.Resource, 0, pBytes);
        CopyBufferRegion(gpu.CommandList, qGpu.Resource, 0, upQ.Resource, 0, qBytes);
        CopyBufferRegion(gpu.CommandList, dGpu.Resource, 0, upD.Resource, 0, dBytes);
        CopyBufferRegion(gpu.CommandList, bGpu.Resource, 0, upB.Resource, 0, bBytes);
        CopyBufferRegion(gpu.CommandList, stGpu.Resource, 0, upSt.Resource, 0, 32);
        gpu.Transition(eGpu, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE); gpu.Transition(pGpu, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        gpu.Transition(qGpu, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE); gpu.Transition(dGpu, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        gpu.Transition(bGpu, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE); gpu.Transition(stGpu, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        gpu.Transition(yGpu, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

        SetPipelineState(gpu.CommandList, psoGemv);
        Span<uint> c = [(uint)n, (uint)k, 1u, (uint)totalT, 4u];
        gpu.SetRootConstants(c);
        gpu.SetSrv(0, eGpu); gpu.SetSrv(1, qGpu); gpu.SetSrv(2, dGpu); gpu.SetSrv(3, bGpu); gpu.SetSrv(4, stGpu); gpu.SetSrv(5, pGpu);
        gpu.SetUav(0, yGpu);
        Dispatch(gpu.CommandList, (uint)((n + 15) / 16), 1, 1);

        gpu.Transition(yGpu, D3D12_RESOURCE_STATE_COPY_SOURCE);
        CopyBufferRegion(gpu.CommandList, rbY.Resource, 0, yGpu.Resource, 0, yBytes);
        gpu.ExecuteAndWait();

        var result = new float[n];
        new ReadOnlySpan<float>((float*)rbY.Map(forRead: true), result.Length).CopyTo(result);
        rbY.Unmap(wasWritten: false);
        return result;
    }

    public (uint tok, uint tNew, uint syms, uint needPred, uint slot) ArgMaxStep(
        float[] logits, int vocab, int blank, int[] durations, int maxSymbols, uint initialNeedPred = 0u, uint initialSlot = 0u)
    {
        var r = ArgMaxStepDetailed(logits, vocab, blank, durations, maxSymbols, initialFrame: 0u, initialNeedPred, initialSlot);
        return (r.tok, r.tNew, r.syms, r.needPred, r.slot);
    }

    public (uint tok, uint frame, float confidence, uint tNew, uint syms, uint needPred, uint slot) ArgMaxStepDetailed(
        float[] logits, int vocab, int blank, int[] durations, int maxSymbols, uint initialFrame = 0u, uint initialNeedPred = 0u, uint initialSlot = 0u)
    {
        ulong inBytes = (ulong)logits.Length * 4;
        using var inGpu = gpu.CreateDefaultBuffer(inBytes, allowUav: false);
        using var stateGpu = gpu.CreateDefaultBuffer(256, allowUav: true);
        using var tokGpu = gpu.CreateDefaultBuffer(256, allowUav: true);
        using var upIn = gpu.CreateUploadBuffer(inBytes);
        using var upSt = gpu.CreateUploadBuffer(256);
        using var rbSt = gpu.CreateReadbackBuffer(256);
        using var rbTok = gpu.CreateReadbackBuffer(256);

        logits.AsSpan().CopyTo(new Span<float>((float*)upIn.Map(), logits.Length)); upIn.Unmap();
        var st = (uint*)upSt.Map();
        st[0] = initialFrame; st[1] = 0; st[2] = 0; st[3] = 0xFFFFFFFFu; st[4] = initialNeedPred; st[5] = initialSlot;
        upSt.Unmap();

        var (durLo, durHi) = PackedDurations(durations);

        gpu.BeginCommands();
        gpu.Transition(inGpu, D3D12_RESOURCE_STATE_COPY_DEST);
        gpu.Transition(stateGpu, D3D12_RESOURCE_STATE_COPY_DEST);
        CopyBufferRegion(gpu.CommandList, inGpu.Resource, 0, upIn.Resource, 0, inBytes);
        CopyBufferRegion(gpu.CommandList, stateGpu.Resource, 0, upSt.Resource, 0, 32);
        gpu.Transition(inGpu, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        gpu.Transition(stateGpu, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        gpu.Transition(tokGpu, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

        SetPipelineState(gpu.CommandList, psoArgMax);
        Span<uint> c = [(uint)vocab, (uint)blank, (uint)durations.Length, initialFrame + 10u, (uint)maxSymbols, 16u, durLo, durHi];
        gpu.SetRootConstants(c);
        gpu.SetSrv(0, inGpu); gpu.SetUav(0, stateGpu); gpu.SetUav(1, tokGpu);
        Dispatch(gpu.CommandList, 1, 1, 1);

        gpu.Transition(stateGpu, D3D12_RESOURCE_STATE_COPY_SOURCE);
        gpu.Transition(tokGpu, D3D12_RESOURCE_STATE_COPY_SOURCE);
        CopyBufferRegion(gpu.CommandList, rbSt.Resource, 0, stateGpu.Resource, 0, 32);
        CopyBufferRegion(gpu.CommandList, rbTok.Resource, 0, tokGpu.Resource, 0, 16);
        gpu.ExecuteAndWait();

        var rSt = (uint*)rbSt.Map(forRead: true);
        uint tNew = rSt[0], syms = rSt[1], count = rSt[2], needPred = rSt[4], slot = rSt[5];
        rbSt.Unmap(wasWritten: false);
        var rTok = (uint*)rbTok.Map(forRead: true);
        uint tok = count > 0 ? rTok[0] : (uint)blank;
        uint frame = count > 0 ? rTok[1] : 0u;
        float conf = count > 0 ? BitConverter.UInt32BitsToSingle(rTok[2]) : 0f;
        rbTok.Unmap(wasWritten: false);
        return (tok, frame, conf, tNew, syms, needPred, slot);
    }

    private static (uint Low, uint High) PackedDurations(int[] durations)
    {
        uint durLo = 0, durHi = 0;
        for (int i = 0; i < durations.Length && i < 8; i++)
        {
            if (i < 4) durLo |= ((uint)durations[i] & 0xFFu) << (i * 8);
            else durHi |= ((uint)durations[i] & 0xFFu) << ((i - 4) * 8);
        }
        return (durLo, durHi);
    }

    public void Dispose() { SafeRelease(ref psoLstm); SafeRelease(ref psoGemv); SafeRelease(ref psoArgMax); }
}
