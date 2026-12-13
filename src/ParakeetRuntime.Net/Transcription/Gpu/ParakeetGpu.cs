using System.Diagnostics;
using ParakeetRuntime.Net.Transcription.Gpu.Decoder;
using ParakeetRuntime.Net.Transcription.Gpu.Direct3D;
using ParakeetRuntime.Net.Transcription.Gpu.Encoder;
using ParakeetRuntime.Net.Transcription.Gpu.Weights;
using ParakeetRuntime.Net.Transcription.ModelFile;
using static ParakeetRuntime.Net.Transcription.Gpu.Direct3D.D3D12Native;

namespace ParakeetRuntime.Net.Transcription.Gpu;

internal sealed class ParakeetGpu : IDisposable
{
    private readonly D3D12Device gpu;
    private readonly Mel mel;
    private readonly GpuPipelines pipelines;
    private readonly GpuWeights weights;
    private readonly GpuQ8Weight jointEncoder;
    private readonly GpuMelSpectrogram melSpectrogram;
    private readonly GpuSubsampling subsampling;
    private readonly ProjectedPositions projectedPositions;
    private readonly GpuConformerEncoder encoder;
    private readonly GpuQ8Gemm gemm;
    private readonly UtteranceScratch scratch;
    private readonly GpuTdtDecoder decoder;
    private bool disposed;

    public string AdapterName => gpu.AdapterName;
    public int PeRows { get; }
    public long GpuMemoryUsedBytes => gpu.QueryVideoMemoryUsageBytes();
    public bool CanRunGpuMel => melSpectrogram.CanRun;

    private ParakeetGpu(D3D12Device gpu, Mel mel, ModelShape shape, GpuModelTensors tensors, GpuPipelines pipelines, GpuWeights weights, GpuModelWeights layout)
    {
        (this.gpu, this.mel, this.pipelines, this.weights) = (gpu, mel, pipelines, weights);
        PeRows = tensors.Positions.Length / shape.Width;
        jointEncoder = layout.JointEncoder;
        gemm = new GpuQ8Gemm(gpu, pipelines, weights);
        melSpectrogram = new GpuMelSpectrogram(gpu, pipelines, weights.Floats, layout.Mel, mel);
        subsampling = new GpuSubsampling(gpu, pipelines, weights.Floats, layout.Subsampling, shape.SubsamplingChannels, gemm);
        projectedPositions = new ProjectedPositions(gpu, gemm, weights.Floats, layout.Positions, PeRows, shape.Width, layout.Layers);
        var kernels = new GpuEncoderKernels(gpu, pipelines, weights.Floats, shape);
        encoder = new GpuConformerEncoder(gpu, new GpuConformerLayers(gpu, kernels, gemm, projectedPositions, layout.Positions, PeRows, shape.Width, layout.Layers));
        scratch = new UtteranceScratch(gpu, mel, shape, tensors.Subsampling.Out.K, tensors.JointWidth);
        decoder = new GpuTdtDecoder(gpu, pipelines, weights, layout.Decoder, shape, tensors.JointWidth);
    }

    internal GpuOperationTimes? TimeEveryOperation() => gpu.TimeEveryOperation();

    public static ParakeetGpu? TryCreate(Gguf g, Mel mel, ModelShape shape, string? adapterNameFilter = null)
    {
        if (!GpuShaderLimits.Fit(shape))
            return null;
        var gpu = D3D12Device.TryCreate(adapterNameFilter: adapterNameFilter, integratedGpuAllowed: IntegratedGpuIsUsedOnlyWhenNamed(adapterNameFilter));
        return gpu is null ? null : TryLoad(gpu, g, mel, shape);
    }

    private static bool IntegratedGpuIsUsedOnlyWhenNamed(string? adapterNameFilter) => !string.IsNullOrWhiteSpace(adapterNameFilter);

    private static ParakeetGpu? TryLoad(D3D12Device gpu, Gguf g, Mel mel, ModelShape shape)
    {
        GpuPipelines? pipelines = null;
        GpuWeights? weights = null;
        try
        {
            var tensors = GpuModelTensors.ReadAndCheck(g, mel, shape);
            pipelines = GpuPipelines.StartCompiling(gpu);
            var bytes = GpuWeightBytes.Of(tensors, shape);
            weights = GpuWeights.Allocate(gpu, bytes);
            var layout = GpuWeightUpload.UploadAll(gpu, g, shape, tensors, weights, bytes);
            pipelines.WaitForAllButTheLargeGemm();
            return new ParakeetGpu(gpu, mel, shape, tensors, pipelines, weights, layout);
        }
        catch
        {
            pipelines?.Dispose();
            weights?.Dispose();
            gpu.Dispose();
            return null;
        }
    }

    public List<DecodedToken> TranscribeAudio(float[] audio, out double encMs, out double decMs)
    {
        var t0 = Stopwatch.GetTimestamp();
        int frames = audio.Length / mel.Hop + 1;
        int valid = Math.Min(audio.Length / mel.Hop, frames);
        var grid = SubsamplingGrid.Of(frames, mel.Mels);
        int T = EncoderFrames.OfValidMelFrames(grid.H3, valid);

        var samples = scratch.AudioFor(audio.Length);
        var melBuffers = scratch.MelFor(frames);
        var encoderBuffers = scratch.EncoderFor(T);
        var tokens = decoder.TokensFor(T);
        samples.Upload.Write(audio);

        gpu.BeginCommands();
        gpu.Transition(samples.Samples, D3D12_RESOURCE_STATE_COPY_DEST);
        gpu.CopyBuffer(samples.Samples, samples.Upload, (ulong)audio.Length * sizeof(float));
        gpu.ReadyForReading(samples.Samples);
        melSpectrogram.Record(samples.Samples, audio.Length, melBuffers.Features, frames, valid);
        gpu.MarkOperationEnd("mel");

        return RunFromFeatsInOpenCommandList(t0, new Utterance(grid, T, melBuffers, encoderBuffers, tokens), out encMs, out decMs);
    }

    public List<DecodedToken> TranscribeFromMel(float[] feats, int frames, out double encMs, out double decMs)
    {
        var t0 = Stopwatch.GetTimestamp();
        var grid = SubsamplingGrid.Of(frames, mel.Mels);
        int T = EncoderFrames.OfValidMelFrames(grid.H3, frames - Mel.ZeroedLastFrames);

        var melBuffers = scratch.MelFor(frames);
        var encoderBuffers = scratch.EncoderFor(T);
        var tokens = decoder.TokensFor(T);
        melBuffers.FeaturesUpload.Write(feats.AsSpan(0, frames * mel.Mels));

        gpu.BeginCommands();
        gpu.Transition(melBuffers.Features, D3D12_RESOURCE_STATE_COPY_DEST);
        gpu.CopyBuffer(melBuffers.Features, melBuffers.FeaturesUpload, (ulong)(frames * mel.Mels) * sizeof(float));
        return RunFromFeatsInOpenCommandList(t0, new Utterance(grid, T, melBuffers, encoderBuffers, tokens), out encMs, out decMs);
    }

    private readonly record struct Utterance(SubsamplingGrid Grid, int Frames, MelBuffers Mel, EncoderBuffers Encoder, TokenBuffers Tokens);

    private List<DecodedToken> RunFromFeatsInOpenCommandList(long t0, Utterance utterance, out double encMs, out double decMs)
    {
        var x = new EncoderActivations(utterance.Encoder);
        subsampling.Record(utterance.Grid, utterance.Frames, utterance.Mel, x.Wide, x.X);
        gpu.MarkOperationEnd("subsampling");
        projectedPositions.FillWhenUseful(utterance.Frames);
        bool splitSubmits = encoder.RecordInSubmitsUnderTheGpuTimeout(x, utterance.Frames);

        var encoderProjection = utterance.Encoder.EncoderProjection;
        gemm.Record(x.X, encoderProjection, utterance.Frames, jointEncoder, GpuEpilogue.Store);
        gpu.ReadyForReading(encoderProjection);
        gpu.MarkOperationEnd("gemm joint encoder projection");

        return splitSubmits
            ? DecodeInSubmitsOfItsOwn(t0, utterance, out encMs, out decMs)
            : DecodeInTheEncoderSubmit(t0, utterance, out encMs, out decMs);
    }

    private List<DecodedToken> DecodeInSubmitsOfItsOwn(long t0, Utterance utterance, out double encMs, out double decMs)
    {
        var encoderProjection = utterance.Encoder.EncoderProjection;
        gpu.ExecuteAndWait();
        long encoderDone = Stopwatch.GetTimestamp();
        gpu.BeginCommands();
        int firstBatchSteps = decoder.RecordFirstBatch(utterance.Frames, GpuSubmitBudget.MillisecondsUnderGpuTimeout, timeOnTheGpu: false, encoderProjection, utterance.Tokens);
        gpu.ExecuteAndWait();
        decoder.LearnStepTime(TranscribeProfile.Milliseconds(encoderDone, Stopwatch.GetTimestamp()), firstBatchSteps);

        var tokens = decoder.FinishDecoding(utterance.Frames, firstBatchSteps, encoderProjection, utterance.Tokens);
        long decoderDone = Stopwatch.GetTimestamp();
        encMs = TranscribeProfile.Milliseconds(t0, encoderDone);
        decMs = TranscribeProfile.Milliseconds(encoderDone, decoderDone);
        return tokens;
    }

    private List<DecodedToken> DecodeInTheEncoderSubmit(long t0, Utterance utterance, out double encMs, out double decMs)
    {
        var encoderProjection = utterance.Encoder.EncoderProjection;
        bool timeOnTheGpu = gpu.HasTimestamps;
        double budgetMs = encoder.BudgetLeftAfterTheEncoderInOneSubmit(utterance.Frames);
        int firstBatchSteps = decoder.RecordFirstBatch(utterance.Frames, budgetMs, timeOnTheGpu, encoderProjection, utterance.Tokens);
        gpu.ExecuteAndWait();
        long firstSubmitDone = Stopwatch.GetTimestamp();

        var tokens = decoder.FinishDecoding(utterance.Frames, firstBatchSteps, encoderProjection, utterance.Tokens);
        long decoderDone = Stopwatch.GetTimestamp();
        double firstSubmitMs = TranscribeProfile.Milliseconds(t0, firstSubmitDone);
        double firstBatchMs = timeOnTheGpu ? decoder.FirstBatchGpuMilliseconds(firstSubmitMs) : 0.0;
        encMs = firstSubmitMs - firstBatchMs;
        decMs = firstBatchMs + TranscribeProfile.Milliseconds(firstSubmitDone, decoderDone);
        return tokens;
    }

    public void Dispose()
    {
        if (disposed)
            return;
        disposed = true;
        pipelines.Dispose();
        decoder.Dispose();
        scratch.Dispose();
        projectedPositions.Dispose();
        weights.Dispose();
        gpu.Dispose();
    }
}
