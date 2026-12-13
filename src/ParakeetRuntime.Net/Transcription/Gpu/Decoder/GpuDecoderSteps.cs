using ParakeetRuntime.Net.Transcription.Gpu.Direct3D;
using ParakeetRuntime.Net.Transcription.Gpu.Weights;
using ParakeetRuntime.Net.Transcription.ModelFile;
using static ParakeetRuntime.Net.Transcription.Gpu.Direct3D.D3D12Native;

namespace ParakeetRuntime.Net.Transcription.Gpu.Decoder;

internal sealed class GpuDecoderSteps(D3D12Device gpu, GpuPipelines pipelines, GpuWeights weights, GpuDecoderWeights decoder, DecoderStateBuffers state, ModelShape shape)
{
    public const int InlineTokenCopyCount = 1024;
    private const uint GemvModeJointPredFromPingPongSlot = 3u;
    private const uint GemvModeJointOutWithFusedRelu = 4u;
    private const int LstmUnitsPerGroup = 8;
    private const int GemvRowsPerGroup = 16;
    private const int ZeroedFloatsPerGroup = 256;
    private const int MostBarriersBeforeADispatch = 4;
    private const ulong DecoderStateBytes = 32;
    private const int DurationsPerPackedUint = 4;
    private const int BitsPerPackedDuration = 8;

    private readonly int hidden = shape.PredictionHidden;
    private readonly uint lstmGroups = (uint)((shape.PredictionHidden + LstmUnitsPerGroup - 1) / LstmUnitsPerGroup);
    private readonly uint predictionGroups = (uint)((decoder.JointPrediction.Rows + GemvRowsPerGroup - 1) / GemvRowsPerGroup);
    private readonly uint outputGroups = (uint)((decoder.JointOutput.Rows + GemvRowsPerGroup - 1) / GemvRowsPerGroup);
    private readonly (uint Low, uint High) packedDurations = Packed(shape.Durations);

    private static (uint Low, uint High) Packed(int[] durations)
    {
        uint low = 0, high = 0;
        for (int i = 0; i < durations.Length && i < 2 * DurationsPerPackedUint; i++)
        {
            uint packed = ((uint)durations[i] & 0xFFu) << (i % DurationsPerPackedUint * BitsPerPackedDuration);
            if (i < DurationsPerPackedUint) low |= packed;
            else high |= packed;
        }
        return (low, high);
    }

    public void RecordReset()
    {
        gpu.ReadyForWriting(state.State);
        gpu.SetPipeline(pipelines.InitDecState);
        gpu.SetUav(0, state.State);
        gpu.Dispatch(1);
        for (int i = 0; i < shape.PredictionLayers; i++)
        {
            RecordZero(state.Hidden[i], hidden * DecoderStateBuffers.LstmHiddenPingPongSlots);
            RecordZero(state.Cell[i], hidden);
        }
    }

    private void RecordZero(GpuBuffer buffer, int floatCount)
    {
        gpu.ReadyForWriting(buffer);
        gpu.SetPipeline(pipelines.ZeroBuffer);
        Span<uint> c = [(uint)floatCount];
        gpu.SetRootConstants(c);
        gpu.SetUav(0, buffer);
        gpu.Dispatch((uint)((floatCount + ZeroedFloatsPerGroup - 1) / ZeroedFloatsPerGroup));
    }

    public void RecordSteps(int frames, int steps, GpuBuffer encoderProjection, TokenBuffers tokens)
    {
        uint frameLimit = (uint)frames;
        Span<D3D12_RESOURCE_BARRIER> barriers = stackalloc D3D12_RESOURCE_BARRIER[MostBarriersBeforeADispatch];
        for (int step = 0; step < steps; step++)
        {
            for (int i = 0; i < shape.PredictionLayers; i++)
                RecordLstmLayer(i, frameLimit, barriers);
            gpu.MarkOperationEnd("decoder lstm");
            RecordJointPrediction(frameLimit, barriers);
            gpu.MarkOperationEnd("decoder joint prediction");
            RecordJointOutputWithFusedRelu(frameLimit, encoderProjection, barriers);
            gpu.MarkOperationEnd("decoder joint output");
            RecordArgMaxAndStep(frameLimit, tokens, barriers);
            gpu.MarkOperationEnd("decoder argmax and step");
        }
    }

    private void RecordLstmLayer(int i, uint frameLimit, Span<D3D12_RESOURCE_BARRIER> barriers)
    {
        var batch = new BarrierBatch(barriers);
        batch.ToRead(i == 0 ? state.State : state.Hidden[i - 1]);
        batch.ToWrite(state.Hidden[i]);
        batch.ToWrite(state.Cell[i]);
        gpu.Barriers(batch.Recorded);

        var layer = decoder.Lstm[i];
        gpu.SetPipeline(pipelines.LstmLayerCond);
        Span<uint> c = [(uint)hidden, frameLimit, i == 0 ? 1u : 0u, layer.HiddenQuantsAfterInput, layer.HiddenScalesAfterInput];
        gpu.SetRootConstants(c);
        BindLstmInput(i);
        gpu.SetSrv(1, weights.Quants, layer.InputQuants);
        gpu.SetSrv(2, weights.Scales, layer.InputScales);
        gpu.SetSrv(3, weights.Floats, layer.CombinedBias);
        gpu.SetSrv(4, state.State);
        gpu.SetUav(0, state.Hidden[i]);
        gpu.SetUav(1, state.Cell[i]);
        gpu.Dispatch(lstmGroups);
    }

    private void BindLstmInput(int i)
    {
        if (i == 0)
            gpu.SetSrv(0, weights.Floats, decoder.Embedding);
        else
            gpu.SetSrv(0, state.Hidden[i - 1]);
    }

    private void RecordJointPrediction(uint frameLimit, Span<D3D12_RESOURCE_BARRIER> barriers)
    {
        var lastHidden = state.Hidden[shape.PredictionLayers - 1];
        var batch = new BarrierBatch(barriers);
        batch.ToRead(lastHidden);
        batch.ToWrite(state.PredictionProjection);
        gpu.Barriers(batch.Recorded);

        var weight = decoder.JointPrediction;
        gpu.SetPipeline(pipelines.Q8GemvCond);
        Span<uint> c = [(uint)weight.Rows, (uint)weight.K, weight.HasBias ? 1u : 0u, frameLimit, GemvModeJointPredFromPingPongSlot];
        gpu.SetRootConstants(c);
        gpu.SetSrv(0, lastHidden);
        weights.BindQ8(gpu, weight);
        gpu.SetSrv(4, state.State);
        gpu.SetUav(0, state.PredictionProjection);
        gpu.Dispatch(predictionGroups);
    }

    private void RecordJointOutputWithFusedRelu(uint frameLimit, GpuBuffer encoderProjection, Span<D3D12_RESOURCE_BARRIER> barriers)
    {
        var batch = new BarrierBatch(barriers);
        batch.ToRead(state.PredictionProjection);
        batch.ToWrite(state.Logits);
        gpu.Barriers(batch.Recorded);

        var weight = decoder.JointOutput;
        gpu.SetPipeline(pipelines.Q8GemvCond);
        Span<uint> c = [(uint)weight.Rows, (uint)weight.K, weight.HasBias ? 1u : 0u, frameLimit, GemvModeJointOutWithFusedRelu];
        gpu.SetRootConstants(c);
        gpu.SetSrv(0, encoderProjection);
        weights.BindQ8(gpu, weight);
        gpu.SetSrv(4, state.State);
        gpu.SetSrv(5, state.PredictionProjection);
        gpu.SetUav(0, state.Logits);
        gpu.Dispatch(outputGroups);
    }

    private void RecordArgMaxAndStep(uint frameLimit, TokenBuffers tokens, Span<D3D12_RESOURCE_BARRIER> barriers)
    {
        var batch = new BarrierBatch(barriers);
        batch.ToRead(state.Logits);
        batch.ToWrite(state.State);
        batch.ToWrite(tokens.Tokens);
        gpu.Barriers(batch.Recorded);

        gpu.SetPipeline(pipelines.ArgMaxAndStep);
        Span<uint> c = [(uint)shape.Vocabulary, (uint)shape.Blank, (uint)shape.Durations.Length, frameLimit, (uint)shape.MaxSymbolsPerStep, (uint)tokens.Capacity, packedDurations.Low, packedDurations.High];
        gpu.SetRootConstants(c);
        gpu.SetSrv(0, state.Logits);
        gpu.SetUav(0, state.State);
        gpu.SetUav(1, tokens.Tokens);
        gpu.Dispatch(1);
    }

    public void RecordStateReadback(TokenBuffers tokens, bool resolveTimestamps)
    {
        Span<D3D12_RESOURCE_BARRIER> barriers = stackalloc D3D12_RESOURCE_BARRIER[2];
        var batch = new BarrierBatch(barriers);
        batch.ToState(state.State, D3D12_RESOURCE_STATE_COPY_SOURCE);
        batch.ToState(tokens.Tokens, D3D12_RESOURCE_STATE_COPY_SOURCE);
        gpu.Barriers(batch.Recorded);
        gpu.CopyBuffer(state.StateReadback, state.State, DecoderStateBytes);
        gpu.CopyBuffer(tokens.Readback, tokens.Tokens, (ulong)InlineTokenCopyCount * TokenBuffers.BytesPerToken);
        if (resolveTimestamps)
            gpu.ResolveTimestamps(GpuTdtDecoder.FirstBatchStartSlot, 2, state.TimestampReadback, 0);
    }
}
