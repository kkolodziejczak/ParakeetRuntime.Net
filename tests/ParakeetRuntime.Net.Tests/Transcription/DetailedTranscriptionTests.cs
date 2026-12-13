using ParakeetRuntime.Net.AudioConversion;
using ParakeetRuntime.Net.Models;
using ParakeetRuntime.Net.Testing;
using ParakeetRuntime.Net.Tests.Conditions;
using ParakeetRuntime.Net.Transcription;

namespace ParakeetRuntime.Net.Tests.Transcription;

public sealed class DetailedTranscriptionTests
{
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task Maximum_recovers_piece_onsets_without_shifting_the_recording(bool quietPauses)
    {
        var audio = quietPauses ? AlternatingSpeechAndPauses(45) : Enumerable.Repeat(0.1f, Wav.SampleRate * 45).ToArray();
        using var engine = new SpeechEngine(new OnsetRecognizer());
        var result = await engine.TranscribeDetailedAsync(audio, new(TranscriptionQuality.Maximum));

        Assert.All(result.Segments.SelectMany(s => s.Words), word => Assert.Equal("word", word.Text));
        Assert.Equal(TimeSpan.Zero, result.Segments[0].Start);
        Assert.Equal(TimeSpan.FromSeconds(45), result.Segments[^1].End);
        AssertValidSegments(result);
    }

    [Theory]
    [InlineData(true, 5)]
    [InlineData(false, 15)]
    public async Task Maximum_retries_each_schedule_only_over_persistent_background(bool quietPauses, int expectedCalls)
    {
        var audio = quietPauses ? AlternatingSpeechAndPauses(16) : Enumerable.Repeat(0.1f, 16 * Wav.SampleRate).ToArray();
        var model = new ScriptedTimedModel(1f);
        using var engine = new SpeechEngine(model);
        await engine.TranscribeDetailedAsync(audio, new(TranscriptionQuality.Maximum));
        Assert.Equal(expectedCalls, model.Calls);
    }

    [Fact]
    public async Task Maximum_votes_across_frame_offsets_even_when_the_audio_fits_one_piece()
    {
        var audio = Enumerable.Repeat(0.1f, Wav.SampleRate * 5).ToArray();
        using var engine = new SpeechEngine(new OnsetRecognizer());
        var fast = await engine.TranscribeDetailedAsync(audio, new(TranscriptionQuality.Fast));
        var maximum = await engine.TranscribeDetailedAsync(audio, new(TranscriptionQuality.Maximum));

        Assert.Equal("unmodified", fast.Text);
        Assert.Equal("word word word word word", maximum.Text);
        var segment = Assert.Single(maximum.Segments);
        Assert.All(segment.Words, word => Assert.Equal(2, word.SupportingPasses));
        Assert.Equal(TimeSpan.FromSeconds(5), segment.End);
    }

    private sealed class OnsetRecognizer : IUtteranceRecognizer
    {
        public string BackendName => "Onset";
        public bool IsUsingGpu => false;
        public string Transcribe(float[] samples16KhzMono) => throw new NotSupportedException();

        public IReadOnlyList<TimedWord> TranscribeWords(float[] audio, long offset)
        {
            int onset = Array.FindIndex(audio, v => v != 0);
            if (onset <= 0)
                return [new("unmodified", offset, offset + audio.Length, 1f)];
            var words = new List<TimedWord>();
            for (int i = onset; i < audio.Length; i += Wav.SampleRate)
                words.Add(new("word", offset + i, offset + Math.Min(audio.Length, i + Wav.SampleRate), 1f));
            return words;
        }

        public void Dispose() { }
    }

    [Fact]
    public void Wpe_dereverberation_handles_silence_short_nan_and_overlapping_long_audio()
    {
        var silence = new float[Wav.SampleRate * 2];
        Assert.All(WpeDereverberator.Process(silence), v => Assert.Equal(0f, v));
        Assert.Equal(100, WpeDereverberator.Process(new float[100]).Length);

        var withNan = SyntheticReverb(seconds: 3);
        withNan[500] = float.NaN;
        withNan[900] = float.PositiveInfinity;
        var cleanNan = WpeDereverberator.Process(withNan);
        Assert.All(cleanNan, v => Assert.True(float.IsFinite(v) && MathF.Abs(v) <= 1f));

        var longWithShortTail = SyntheticReverb(seconds: 76);
        var derevLong = WpeDereverberator.Process(longWithShortTail);
        Assert.Equal(longWithShortTail.Length, derevLong.Length);
        Assert.All(derevLong, v => Assert.True(float.IsFinite(v) && MathF.Abs(v) <= 1f));
    }

    [Fact]
    public void Wpe_dereverberation_honors_cancellation_and_rejects_null()
    {
        Assert.Throws<ArgumentNullException>(() => WpeDereverberator.Process(null!));
        using var cts = new CancellationTokenSource();
        cts.Cancel();
        Assert.Throws<OperationCanceledException>(() => WpeDereverberator.Process(new float[Wav.SampleRate * 2], cts.Token));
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
    public void Time_banded_consensus_prefers_higher_confidence_and_couples_compound_merges()
    {
        var pass1 = new TimedWord[]
        {
            new("dwa", 0, 12800, 0.99f),
            new("wloczki", 12800, 25600, 0.45f),
            new("prosto", 25600, 32000, 0.90f),
            new("padle", 32000, 40000, 0.40f),
        };
        var pass2 = new TimedWord[]
        {
            new("dwa", 0, 12800, 0.99f),
            new("bloczki", 12800, 25600, 0.95f),
            new("prostopadle", 25600, 40000, 0.80f),
        };
        var pass3 = new TimedWord[]
        {
            new("dwa", 0, 12800, 0.98f),
            new("bloczki", 12800, 25600, 0.92f),
            new("prostopadle", 25600, 40000, 0.80f),
        };

        var merged = TimeBandedConsensus.Merge([pass1, pass2, pass3]);

        Assert.Equal(["dwa", "bloczki", "prostopadle"], merged.Select(w => w.Text).ToArray());
    }

    [Fact]
    public void Time_banded_consensus_recovers_long_dropped_phrase_and_gap_compounds_and_symbols()
    {
        var anchor = new TimedWord[]
        {
            new("start", 0, 8000, 0.99f),
            new("—", 8000, 10000, 0.95f),
            new("end", 160_000, 168_000, 0.99f),
        };
        var pass2 = new TimedWord[]
        {
            new("start", 0, 8000, 0.99f),
            new("—", 8000, 10000, 0.95f),
            new("w1", 20_000, 30_000, 0.95f),
            new("w2", 40_000, 50_000, 0.95f),
            new("w3", 60_000, 70_000, 0.95f),
            new("w4", 80_000, 90_000, 0.95f),
            new("w5", 100_000, 110_000, 0.95f),
            new("prosto", 120_000, 130_000, 0.90f),
            new("padle", 130_000, 140_000, 0.90f),
            new("end", 160_000, 168_000, 0.99f),
        };
        var pass3 = new TimedWord[]
        {
            new("start", 0, 8000, 0.99f),
            new("—", 8000, 10000, 0.95f),
            new("w1", 20_000, 30_000, 0.95f),
            new("w2", 40_000, 50_000, 0.95f),
            new("w3", 60_000, 70_000, 0.95f),
            new("w4", 80_000, 90_000, 0.95f),
            new("w5", 100_000, 110_000, 0.95f),
            new("prostopadle", 120_000, 140_000, 0.95f),
            new("end", 160_000, 168_000, 0.99f),
        };

        var merged = TimeBandedConsensus.Merge([anchor, pass2, pass3]);

        Assert.Equal(["start", "—", "w1", "w2", "w3", "w4", "w5", "prostopadle", "end"], merged.Select(w => w.Text).ToArray());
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
    public async Task Maximum_on_16s_audio_runs_distinct_passes_and_segments_contain_every_word()
    {
        var audio = AlternatingSpeechAndPauses(totalSeconds: 16);
        var model = new ScriptedTimedModel(confidence: 0.95f);
        using var engine = new SpeechEngine(model);

        var result = await engine.TranscribeDetailedAsync(audio, new TranscriptionOptions(TranscriptionQuality.Maximum));

        Assert.True(model.Calls >= 5);
        AssertValidSegments(result);
    }

    [Fact]
    public async Task Balanced_retries_only_low_confidence_pieces_and_keeps_segments_non_overlapping()
    {
        var audio = AlternatingSpeechAndPauses(totalSeconds: 45);
        var modelHigh = new ScriptedTimedModel(confidence: 0.99f);
        using var engineHigh = new SpeechEngine(modelHigh);
        await engineHigh.TranscribeDetailedAsync(audio, new TranscriptionOptions(TranscriptionQuality.Balanced));

        var modelLow = new ScriptedTimedModel(confidence: 0.70f);
        using var engineLow = new SpeechEngine(modelLow);
        var lowResult = await engineLow.TranscribeDetailedAsync(audio, new TranscriptionOptions(TranscriptionQuality.Balanced));

        Assert.True(modelLow.Calls > modelHigh.Calls);
        AssertValidSegments(lowResult);
    }

    [Fact]
    public async Task Detailed_apis_validate_null_samples_and_undefined_enums_and_fake_paths()
    {
        using var engine = new SpeechEngine(new ScriptedTimedModel(0.95f));
        await Assert.ThrowsAsync<ArgumentNullException>(() => engine.TranscribeDetailedAsync(null!));
        await Assert.ThrowsAsync<ArgumentOutOfRangeException>(() => engine.TranscribeDetailedAsync([], new TranscriptionOptions((TranscriptionQuality)99)));
        await Assert.ThrowsAsync<ArgumentOutOfRangeException>(() => engine.TranscribeDetailedAsync([], new TranscriptionOptions(Dereverberation: (Dereverberation)99)));

        using var fake = new FakeSpeechEngine { Otherwise = "  Dwa\t\tbloczki  " };
        await Assert.ThrowsAsync<ArgumentNullException>(() => fake.TranscribeDetailedAsync(null!));
        await Assert.ThrowsAsync<ArgumentOutOfRangeException>(() => fake.TranscribeDetailedAsync([], new TranscriptionOptions((TranscriptionQuality)99)));
        var res = await fake.TranscribeDetailedAsync(new float[Wav.SampleRate], new TranscriptionOptions(TranscriptionQuality.Maximum));
        Assert.Equal("Dwa bloczki", res.Text);
        Assert.Equal("Dwa bloczki", res.Segments[0].Text);
        Assert.Equal(3, res.Segments[0].Words[0].SupportingPasses);
    }

    [Fact]
    public async Task Fake_detailed_wav_path_records_the_caller_path_verbatim()
    {
        var relative = Path.Combine("scripts", "acceptance", "audio", "en-01.wav");
        var root = FindRepoRoot();
        var originalDir = Environment.CurrentDirectory;
        Environment.CurrentDirectory = root;
        try
        {
            using var fake = new FakeSpeechEngine(new Dictionary<string, string> { ["en-01.wav"] = "hello world" });
            var result = await fake.TranscribeWavDetailedAsync(relative, new TranscriptionOptions(TranscriptionQuality.Fast));
            Assert.Equal("hello world", result.Text);
            Assert.Equal(relative, fake.Requests[0].WavPath);
        }
        finally
        {
            Environment.CurrentDirectory = originalDir;
        }
    }

    [InstalledModelAndGpuFact]
    public async Task Real_model_detailed_fast_and_maximum_produce_valid_segments_on_polish_and_english()
    {
        var audioDir = Path.Combine(FindRepoRoot(), "scripts", "acceptance", "audio");
        using var engine = await SpeechModel.Default().LoadAsync();
        foreach (var clip in new[] { "en-01.wav", "pl-01.wav" })
        {
            var path = Path.Combine(audioDir, clip);
            var plain = await engine.TranscribeWavAsync(path);
            var fast = await engine.TranscribeWavDetailedAsync(path, new TranscriptionOptions(TranscriptionQuality.Fast));
            var max = await engine.TranscribeWavDetailedAsync(path, new TranscriptionOptions(TranscriptionQuality.Maximum, Dereverberation.Enabled));

            Assert.Equal(plain, fast.Text);
            AssertValidSegments(fast);
            AssertValidSegments(max);
            Assert.NotEmpty(max.Text);
        }
    }

    private static void AssertValidSegments(TranscriptionResult result)
    {
        Assert.NotEmpty(result.Segments);
        for (int i = 0; i < result.Segments.Count; i++)
        {
            var seg = result.Segments[i];
            if (i > 0)
                Assert.True(seg.Start >= result.Segments[i - 1].End);
            Assert.All(seg.Words, w => Assert.True(w.Start >= seg.Start && w.End >= w.Start && w.End <= seg.End));
            Assert.All(seg.Words, w => Assert.True(w.Confidence > 0f && w.Confidence <= 1.0001f));
        }
    }

    private static string FindRepoRoot()
    {
        for (var dir = new DirectoryInfo(AppContext.BaseDirectory); dir is not null; dir = dir.Parent)
            if (File.Exists(Path.Combine(dir.FullName, "scripts", "acceptance", "audio", "clips.tsv")))
                return dir.FullName;
        throw new DirectoryNotFoundException("Repository root not found above test assembly.");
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
