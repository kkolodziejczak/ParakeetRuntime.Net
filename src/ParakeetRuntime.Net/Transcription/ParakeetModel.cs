// Part of ParakeetRuntime.Net; a C# port of NeMo-Speech.cpp (Apache-2.0), see THIRD-PARTY-NOTICES.md.
using System.Diagnostics;
using System.Runtime.InteropServices;
using ParakeetRuntime.Net.AudioConversion;
using ParakeetRuntime.Net.Transcription.Cpu;
using ParakeetRuntime.Net.Transcription.Gpu;
using ParakeetRuntime.Net.Transcription.ModelFile;

namespace ParakeetRuntime.Net.Transcription;

internal sealed class ParakeetModel : IUtteranceRecognizer
{
    readonly string modelPath;
    readonly Int8Path int8Path;
    readonly ModelShape shape;
    readonly Mel mel;
    readonly Vocabulary vocabulary;
    readonly int positionTableRows;
    ParakeetGpu? gpu;
    CpuRecognizer? cpu;
    bool disposed;

    public ParakeetModel(string path, bool allowGpu = true, string? adapterNameFilter = null)
        : this(path, CpuInstructions.BestInt8Path, allowGpu, adapterNameFilter) { }

    internal ParakeetModel(string path, Int8Path int8Path)
        : this(path, int8Path, allowGpu: false, adapterNameFilter: null) { }

    private ParakeetModel(string path, Int8Path int8Path, bool allowGpu, string? adapterNameFilter)
    {
        modelPath = Path.GetFullPath(path);
        this.int8Path = int8Path;
        using var g = new Gguf(modelPath);
        mel = new Mel(g);
        shape = ModelShape.Read(g);
        vocabulary = Vocabulary.Read(g);
        gpu = allowGpu ? TryCreateGpu(g, adapterNameFilter) : null;
        cpu = gpu is null ? LoadCpu(g) : null;
        positionTableRows = gpu?.PeRows ?? cpu!.PositionRows;
    }

    ParakeetGpu? TryCreateGpu(Gguf g, string? adapterNameFilter) => ParakeetGpu.TryCreate(
        g, mel, shape.Layers, shape.Width, shape.Heads, shape.FeedForward, shape.ConvolutionKernel, shape.SubsamplingChannels,
        shape.PredictionHidden, shape.PredictionLayers, shape.Vocabulary, shape.Blank, shape.MaxSymbolsPerStep, shape.Durations, adapterNameFilter);

    CpuRecognizer LoadCpu(Gguf g) => new(g, modelPath, shape, int8Path, mel, vocabulary);

    public TimeSpan MaxAudio => EncoderFrames.LongestAudio(positionTableRows);

    public bool IsUsingGpu => gpu is not null;

    public string BackendName => gpu is not null ? $"GPU: {gpu.AdapterName} (D3D12)" : $"CPU ({int8Path})";

    public long GpuMemoryUsedBytes => gpu?.GpuMemoryUsedBytes ?? 0;

    internal StageClock? BenchmarkClock { get; set; }

    internal GpuOperationTimes? TimeEveryGpuOperation() => gpu?.TimeEveryOperation();

    public void Dispose()
    {
        disposed = true;
        RetireGpu();
        cpu = null;
    }

    private void RetireGpu()
    {
        gpu?.Dispose();
        gpu = null;
    }

    public string Transcribe(float[] audio16KhzMono) => Transcribe(audio16KhzMono, out _);

    public string Transcribe(float[] audio16KhzMono, out TranscribeProfile profile)
    {
        ObjectDisposedException.ThrowIf(disposed, this);
        if (audio16KhzMono.Length == 0)
        {
            profile = default;
            return string.Empty;
        }
        if (audio16KhzMono.Length > MaxAudio.TotalSeconds * Wav.SampleRate)
            throw new ArgumentException($"Audio longer than {MaxAudio.TotalSeconds:F0} s cannot be transcribed in one piece.", nameof(audio16KhzMono));
        if (gpu is { } running && TryTranscribeOnGpu(running, audio16KhzMono, out var text, out profile))
            return text;
        return TranscribeOnCpu(audio16KhzMono, out profile);
    }

    private bool TryTranscribeOnGpu(ParakeetGpu running, float[] audio16KhzMono, out string text, out TranscribeProfile profile)
    {
        try
        {
            text = vocabulary.TextOf(TokensOnGpu(running, audio16KhzMono, out profile));
            return true;
        }
        catch (Exception ex) when (IsGpuDeviceLost(ex))
        {
            RetireGpu();
            (text, profile) = (string.Empty, default);
            return false;
        }
    }

    private List<int> TokensOnGpu(ParakeetGpu running, float[] audio16KhzMono, out TranscribeProfile profile)
    {
        if (running.CanRunGpuMel)
        {
            var tokens = running.TranscribeAudio(audio16KhzMono, out double encoderMs, out double decoderMs);
            profile = new TranscribeProfile(0, 0, encoderMs, decoderMs);
            return tokens;
        }
        var started = Stopwatch.GetTimestamp();
        var feats = mel.Compute(audio16KhzMono, out int frames);
        var melDone = Stopwatch.GetTimestamp();
        var tokensFromCpuMel = running.TranscribeFromMel(feats, frames, out double encMs, out double decMs);
        profile = new TranscribeProfile(TranscribeProfile.Milliseconds(started, melDone), 0, encMs, decMs);
        return tokensFromCpuMel;
    }

    static bool IsGpuDeviceLost(Exception ex) => ex is COMException or InvalidOperationException or OutOfMemoryException;

    private string TranscribeOnCpu(float[] audio16KhzMono, out TranscribeProfile profile)
    {
        cpu ??= LoadCpuFromTheModelFile();
        return cpu.Transcribe(audio16KhzMono, BenchmarkClock, out profile);
    }

    private CpuRecognizer LoadCpuFromTheModelFile()
    {
        using var g = new Gguf(modelPath);
        return LoadCpu(g);
    }
}
