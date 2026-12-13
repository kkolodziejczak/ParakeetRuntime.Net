using System.Diagnostics;
using ParakeetRuntime.Net.Transcription.Gpu.Direct3D;
using ParakeetRuntime.Net.Transcription.Gpu.Weights;
using ParakeetRuntime.Net.Transcription.ModelFile;
using static ParakeetRuntime.Net.Transcription.Gpu.Direct3D.D3D12Native;

namespace ParakeetRuntime.Net.Transcription.Gpu.Decoder;

internal sealed unsafe class GpuTdtDecoder : IDisposable
{
    public const uint FirstBatchStartSlot = 0;
    private const uint FirstBatchEndSlot = 1;
    private const int MinDecodedTokensCapacity = 4096;
    private const int StepLimitSlack = 256;
    private const int SmallestStepLimit = 512;
    private const int FrameSlotInState = 0;
    private const int TokenCountSlotInState = 2;

    private readonly D3D12Device gpu;
    private readonly ModelShape shape;
    private readonly DecoderStateBuffers state;
    private readonly GpuDecoderSteps steps;
    private TokenBuffers? tokens;
    private double msPerDecodeStep;

    public GpuTdtDecoder(D3D12Device gpu, GpuPipelines pipelines, GpuWeights weights, GpuDecoderWeights decoder, ModelShape shape, int jointWidth)
    {
        (this.gpu, this.shape) = (gpu, shape);
        state = DecoderStateBuffers.Allocate(gpu, shape, jointWidth);
        steps = new GpuDecoderSteps(gpu, pipelines, weights, decoder, state, shape);
    }

    public TokenBuffers TokensFor(int frames)
    {
        int neededTokens = Math.Max(MinDecodedTokensCapacity, checked(frames * Math.Max(shape.MaxSymbolsPerStep, 1)));
        if (tokens is null || neededTokens > tokens.Capacity)
        {
            tokens?.Dispose();
            tokens = null;
            tokens = TokenBuffers.Allocate(gpu, neededTokens);
        }
        return tokens;
    }

    public int RecordFirstBatch(int frames, double budgetMs, bool timeOnTheGpu, GpuBuffer encoderProjection, TokenBuffers tokens)
    {
        if (timeOnTheGpu)
            gpu.WriteTimestamp(FirstBatchStartSlot);
        steps.RecordReset();
        gpu.MarkOperationEnd("decoder state reset");
        int batchSteps = DecodeBatchSize.Steps(frames, budgetMs, msPerDecodeStep);
        steps.RecordSteps(frames, batchSteps, encoderProjection, tokens);
        if (timeOnTheGpu)
            gpu.WriteTimestamp(FirstBatchEndSlot);
        steps.RecordStateReadback(tokens, resolveTimestamps: timeOnTheGpu);
        return batchSteps;
    }

    public void LearnStepTime(double submitMs, int batchSteps) =>
        msPerDecodeStep = DecodeBatchSize.LearnedMsPerStep(msPerDecodeStep, submitMs, batchSteps);

    public List<DecodedToken> FinishDecoding(int frames, int stepsSoFar, GpuBuffer encoderProjection, TokenBuffers tokens)
    {
        var (frame, tokenCount) = ReadState();
        int stepLimit = Math.Max(frames * (shape.MaxSymbolsPerStep + 1) + StepLimitSlack, SmallestStepLimit);
        while (frame < (uint)frames)
        {
            if (stepsSoFar >= stepLimit)
                throw new InvalidOperationException("GPU decoder exceeded maximum step limit without advancing.");
            stepsSoFar += RunBatch(frames, frames - (int)frame, encoderProjection, tokens);
            (frame, tokenCount) = ReadState();
        }
        return ReadTokens(tokenCount, tokens);
    }

    private int RunBatch(int frames, int remainingFrames, GpuBuffer encoderProjection, TokenBuffers tokens)
    {
        int batchSteps = DecodeBatchSize.Steps(remainingFrames, GpuSubmitBudget.MillisecondsUnderGpuTimeout, msPerDecodeStep);
        long started = Stopwatch.GetTimestamp();
        gpu.BeginCommands();
        steps.RecordSteps(frames, batchSteps, encoderProjection, tokens);
        steps.RecordStateReadback(tokens, resolveTimestamps: false);
        gpu.ExecuteAndWait();
        LearnStepTime(TranscribeProfile.Milliseconds(started, Stopwatch.GetTimestamp()), batchSteps);
        return batchSteps;
    }

    private (uint Frame, uint TokenCount) ReadState()
    {
        var p = (uint*)state.StateReadback.Map(forRead: true);
        var read = (p[FrameSlotInState], p[TokenCountSlotInState]);
        state.StateReadback.Unmap(wasWritten: false);
        return read;
    }

    private List<DecodedToken> ReadTokens(uint tokenCount, TokenBuffers tokens)
    {
        if (tokenCount > (uint)tokens.Capacity)
            throw new InvalidOperationException($"GPU decoded {tokenCount} tokens, exceeding buffer capacity {tokens.Capacity}.");
        int count = (int)tokenCount;
        var read = new List<DecodedToken>(count);
        if (count == 0)
            return read;
        if (count > GpuDecoderSteps.InlineTokenCopyCount)
            CopyAllTokensToTheReadback(tokens, count);
        var p = (uint*)tokens.Readback.Map(forRead: true);
        for (int i = 0; i < count; i++)
        {
            int o = i * TokenBuffers.WordsPerToken;
            read.Add(new DecodedToken((int)p[o], (int)p[o + 1], BitConverter.UInt32BitsToSingle(p[o + 2])));
        }
        tokens.Readback.Unmap(wasWritten: false);
        return read;
    }

    private void CopyAllTokensToTheReadback(TokenBuffers tokens, int count)
    {
        gpu.BeginCommands();
        gpu.Transition(tokens.Tokens, D3D12_RESOURCE_STATE_COPY_SOURCE);
        gpu.CopyBuffer(tokens.Readback, tokens.Tokens, (ulong)count * TokenBuffers.BytesPerToken);
        gpu.ExecuteAndWait();
    }

    public double FirstBatchGpuMilliseconds(double firstSubmitMs)
    {
        var p = (ulong*)state.TimestampReadback.Map(forRead: true);
        ulong started = p[FirstBatchStartSlot], ended = p[FirstBatchEndSlot];
        state.TimestampReadback.Unmap(wasWritten: false);
        return ended > started ? Math.Clamp((ended - started) * 1000.0 / gpu.TimestampFrequency, 0.0, firstSubmitMs) : 0.0;
    }

    public void Dispose()
    {
        tokens?.Dispose();
        state.Dispose();
    }
}
