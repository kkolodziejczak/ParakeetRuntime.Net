using ParakeetRuntime.Net.AudioConversion;
using ParakeetRuntime.Net.Models;
using ParakeetRuntime.Net.Testing;
using ParakeetRuntime.Net.Tests.Conditions;
using ParakeetRuntime.Net.Transcription;

namespace ParakeetRuntime.Net.Tests.Transcription;

public sealed class DetailedTranscriptionTests
{
    [Fact]
    public void Wpe_dereverberation_preserves_length_finite_values_and_handles_short_or_silent_audio()
    {
        var silence = new float[Wav.SampleRate * 2];
        var outSilence = WpeDereverberator.Process(silence);
        Assert.Equal(silence.Length, outSilence.Length);
        Assert.All(outSilence, v => Assert.Equal(0f, v));

        var tiny = new float[100];
        Assert.Equal(100, WpeDereverberator.Process(tiny).Length);

        var reverb = SyntheticReverb(seconds: 3);
        var derev = WpeDereverberator.Process(reverb);
        Assert.Equal(reverb.Length, derev.Length);
        Assert.All(derev, v => Assert.True(float.IsFinite(v) && MathF.Abs(v) <= 1f));
    }

    [Fact]
    public void Anti_correlated_cuts_avoid_earlier_pass_boundaries()
    {
        var audio = AlternatingSpeechAndPauses(totalSeconds: 60);
        var pass1 = QuietestPointCutter.Pieces(audio, CutPolicy.Default, []);
        var cuts1 = pass1[..^1].Select(p => p.End).ToArray();
        var pass2 = QuietestPointCutter.Pieces(audio, CutPolicy.ShortShifted, cuts1);
        var cuts2 = pass2[..^1].Select(p => p.End).ToArray();

        int collisions = cuts2.Count(c2 => cuts1.Any(c1 => Math.Abs(c2 - c1) <= (int)(0.32 * Wav.SampleRate)));

        Assert.Equal(0, collisions);
        Assert.Equal(audio.Length, pass2[^1].End);
    }

    [Fact]
    public void Time_banded_consensus_prefers_higher_confidence_and_merges_compound_splits()
    {
        var pass1 = new TimedWord[]
        {
            new("dwa", 0, 12800, 0.99f),
            new("wloczki", 12800, 25600, 0.45f),
            new("prosto", 25600, 32000, 0.70f),
            new("padle", 32000, 40000, 0.70f),
        };
        var pass2 = new TimedWord[]
        {
            new("dwa", 0, 12800, 0.99f),
            new("bloczki", 12800, 25600, 0.95f),
            new("prostopadle", 25600, 40000, 0.96f),
        };
        var pass3 = new TimedWord[]
        {
            new("dwa", 0, 12800, 0.98f),
            new("bloczki", 12800, 25600, 0.92f),
            new("prostopadle", 25600, 40000, 0.94f),
        };

        var merged = TimeBandedConsensus.Merge([pass1, pass2, pass3]);

        Assert.Equal(["dwa", "bloczki", "prostopadle"], merged.Select(w => w.Text).ToArray());
        Assert.Equal(3, merged[0].SupportingPasses);
        Assert.Equal(2, merged[1].SupportingPasses);
    }

    [Fact]
    public void Time_banded_consensus_preserves_genuine_spoken_repetitions_with_monotonic_times()
    {
        var pass = new TimedWord[]
        {
            new("chwila", 0, 8000, 0.95f),
            new("chwila", 9000, 17000, 0.94f),
            new("chwila", 18000, 26000, 0.96f),
        };

        var merged = TimeBandedConsensus.Merge([pass, pass, pass]);

        Assert.Equal(["chwila", "chwila", "chwila"], merged.Select(w => w.Text).ToArray());
        Assert.True(merged[0].StartSample <= merged[1].StartSample && merged[1].StartSample <= merged[2].StartSample);
    }

    [Fact]
    public async Task Balanced_retries_only_low_confidence_pieces_while_maximum_runs_all_three_passes()
    {
        var audio = AlternatingSpeechAndPauses(totalSeconds: 45);
        var modelHigh = new ScriptedTimedModel(confidence: 0.99f);
        using var engineHigh = new SpeechEngine(modelHigh);
        await engineHigh.TranscribeDetailedAsync(audio, new TranscriptionOptions(TranscriptionQuality.Balanced));

        var modelLow = new ScriptedTimedModel(confidence: 0.70f);
        using var engineLow = new SpeechEngine(modelLow);
        await engineLow.TranscribeDetailedAsync(audio, new TranscriptionOptions(TranscriptionQuality.Balanced));

        var modelMax = new ScriptedTimedModel(confidence: 0.99f);
        using var engineMax = new SpeechEngine(modelMax);
        var maxResult = await engineMax.TranscribeDetailedAsync(audio, new TranscriptionOptions(TranscriptionQuality.Maximum));

        Assert.True(modelLow.Calls > modelHigh.Calls);
        Assert.True(modelMax.Calls > modelHigh.Calls);
        Assert.NotEmpty(maxResult.Segments);
        Assert.Equal(TimeSpan.FromSeconds(45), maxResult.Duration);
        for (int i = 1; i < maxResult.Segments.Count; i++)
            Assert.True(maxResult.Segments[i].Start >= maxResult.Segments[i - 1].End);
    }

    [Fact]
    public async Task Fake_speech_engine_returns_detailed_segments_and_words()
    {
        using var fake = new FakeSpeechEngine { Otherwise = "Dwa bloczki" };
        var result = await fake.TranscribeDetailedAsync(new float[Wav.SampleRate * 4], new TranscriptionOptions(TranscriptionQuality.Maximum));

        Assert.Equal("Dwa bloczki", result.Text);
        Assert.Equal(TimeSpan.FromSeconds(4), result.Duration);
        Assert.Single(result.Segments);
        Assert.Equal(2, result.Segments[0].Words.Count);
        Assert.Equal(3, result.Segments[0].Words[0].SupportingPasses);
    }

    [InstalledModelAndGpuFact]
    public async Task Detailed_fast_mode_matches_text_api_with_valid_timestamps_and_confidences()
    {
        var clipPath = Path.Combine(AppContext.BaseDirectory, "TestData", "en_01.wav");
        if (!File.Exists(clipPath))
            return;
        using var engine = await SpeechModel.Default().LoadAsync();

        var plain = await engine.TranscribeWavAsync(clipPath);
        var detailed = await engine.TranscribeWavDetailedAsync(clipPath, new TranscriptionOptions(TranscriptionQuality.Fast));

        Assert.Equal(plain, detailed.Text);
        Assert.NotEmpty(detailed.Segments);
        var words = detailed.Segments.SelectMany(s => s.Words).ToList();
        Assert.All(words, w => Assert.True(w.Confidence > 0f && w.Confidence <= 1.0001f));
        Assert.All(words, w => Assert.True(w.Start >= TimeSpan.Zero && w.End >= w.Start && w.End <= detailed.Duration));
    }

    private static float[] SyntheticReverb(int seconds)
    {
        var rng = new Random(7);
        var dry = new float[seconds * Wav.SampleRate];
        for (int i = 0; i < dry.Length; i++)
            dry[i] = MathF.Sin(2f * MathF.PI * 220f * i / Wav.SampleRate) * (float)(0.2 + 0.1 * rng.NextDouble());
        var wet = (float[])dry.Clone();
        int delay = 640;
        for (int i = delay; i < wet.Length; i++)
            wet[i] += 0.4f * dry[i - delay];
        return wet;
    }

    private static float[] AlternatingSpeechAndPauses(int totalSeconds)
    {
        var samples = new float[totalSeconds * Wav.SampleRate];
        var rng = new Random(42);
        for (int i = 0; i < samples.Length; i++)
        {
            double sec = i / (double)Wav.SampleRate;
            bool quiet = sec % 2.0 > 1.6;
            samples[i] = quiet ? 0.0005f : (float)((rng.NextDouble() - 0.5) * 0.2);
        }
        return samples;
    }

    private sealed class ScriptedTimedModel(float confidence) : IUtteranceRecognizer
    {
        public int Calls { get; private set; }
        public string BackendName => "Fake";
        public bool IsUsingGpu => false;
        public string Transcribe(float[] samples16KhzMono) => "ok";

        public IReadOnlyList<TimedWord> TranscribeWords(float[] samples16KhzMono, long baseSampleOffset)
        {
            Calls++;
            int count = Math.Max(1, samples16KhzMono.Length / Wav.SampleRate);
            var list = new List<TimedWord>(count);
            for (int i = 0; i < count; i++)
            {
                long start = baseSampleOffset + i * (long)Wav.SampleRate;
                long end = Math.Min(baseSampleOffset + samples16KhzMono.Length, start + Wav.SampleRate);
                list.Add(new TimedWord("hello", start, end, confidence));
            }
            return list;
        }

        public void Dispose() { }
    }
}
