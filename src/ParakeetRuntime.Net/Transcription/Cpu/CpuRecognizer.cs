// Part of ParakeetRuntime.Net; a C# port of NeMo-Speech.cpp (Apache-2.0), see THIRD-PARTY-NOTICES.md.
using System.Diagnostics;
using ParakeetRuntime.Net.Transcription.Cpu.Decoder;
using ParakeetRuntime.Net.Transcription.Cpu.Encoder;
using ParakeetRuntime.Net.Transcription.Cpu.Kernels;
using ParakeetRuntime.Net.Transcription.ModelFile;

namespace ParakeetRuntime.Net.Transcription.Cpu;

internal sealed class CpuRecognizer
{
    readonly Mel mel;
    readonly Vocabulary vocabulary;
    readonly PositionEncoding positions;
    readonly Subsampling subsampling;
    readonly ConformerEncoder encoder;
    readonly TdtGreedyDecoder decoder;

    public CpuRecognizer(Gguf g, string modelPath, ModelShape shape, Int8Path path, Mel mel, Vocabulary vocabulary)
    {
        (this.mel, this.vocabulary) = (mel, vocabulary);
        positions = new PositionEncoding(g.Floats("encoder.pos_enc.pe"), shape.Width);
        subsampling = new Subsampling(g, mel.Mels, shape.SubsamplingChannels, path);
        var joint = new JointNetwork(g, path);
        encoder = ConformerEncoder.LoadLayersInParallel(modelPath, shape, positions, path);
        decoder = new TdtGreedyDecoder(new PredictionNetwork(g, shape, path), joint, shape);
    }

    public int PositionRows => positions.Rows;

    public string Transcribe(float[] audio16KhzMono, StageClock? clock, out TranscribeProfile profile)
    {
        var tokens = DecodeTokens(audio16KhzMono, clock, out profile);
        return vocabulary.TextOf([.. tokens.Select(token => token.Id)]);
    }

    public List<TimedWord> TranscribeWords(float[] audio16KhzMono, long baseSampleOffset, StageClock? clock, out TranscribeProfile profile)
    {
        var tokens = DecodeTokens(audio16KhzMono, clock, out profile);
        return vocabulary.TimedWordsOf(tokens, baseSampleOffset, baseSampleOffset + audio16KhzMono.Length);
    }

    private List<DecodedToken> DecodeTokens(float[] audio16KhzMono, StageClock? clock, out TranscribeProfile profile)
    {
        var started = Stopwatch.GetTimestamp();
        clock?.Start();
        var feats = mel.Compute(audio16KhzMono, out int frames);
        clock?.Lap("mel");
        var melDone = Stopwatch.GetTimestamp();
        var (x, T) = subsampling.Run(feats, frames, frames - Mel.ZeroedLastFrames);
        clock?.Lap("subsampling");
        var subsamplingDone = Stopwatch.GetTimestamp();
        encoder.Encode(x, T, clock);
        var encoderDone = Stopwatch.GetTimestamp();
        var tokens = decoder.DecodeWithTimings(x, T);
        clock?.Lap("decoder");
        profile = new TranscribeProfile(
            TranscribeProfile.Milliseconds(started, melDone), TranscribeProfile.Milliseconds(melDone, subsamplingDone),
            TranscribeProfile.Milliseconds(subsamplingDone, encoderDone), TranscribeProfile.Milliseconds(encoderDone, Stopwatch.GetTimestamp()));
        ReleaseScratchAfterLongUtterances(T);
        return tokens;
    }

    void ReleaseScratchAfterLongUtterances(int T)
    {
        if (T <= PositionEncoding.TwentySecondsOfEncoderFrames)
            return;
        subsampling.ReleaseScratch();
        encoder.ReleaseScratch();
    }
}
