// Part of ParakeetRuntime.Net; a C# port of NeMo-Speech.cpp (Apache-2.0), see THIRD-PARTY-NOTICES.md.
namespace ParakeetRuntime.Net.Transcription.ModelFile;

internal sealed record ModelShape(
    int Width, int Heads, int FeedForward, int ConvolutionKernel, int SubsamplingChannels, int Layers,
    int PredictionHidden, int PredictionLayers, int Vocabulary, int Blank, int MaxSymbolsPerStep, int[] Durations)
{
    public static ModelShape Read(Gguf g) => WithAttentionHeads(new(
        g.Int("asr.encoder.d_model"), g.Int("asr.encoder.n_heads"), g.Int("asr.encoder.d_ff"),
        g.Int("asr.encoder.conv_kernel_size"), g.Int("asr.encoder.subsampling_conv_channels"), g.Int("asr.encoder.n_layers"),
        g.Int("asr.rnnt.pred_hidden"), g.Int("asr.rnnt.pred_num_layers"), g.Int("asr.rnnt.vocab_size"), g.Int("asr.rnnt.blank_id"),
        g.Int("asr.rnnt.max_symbols_per_step"), g.Ints("asr.tdt.durations")));

    private static ModelShape WithAttentionHeads(ModelShape shape) =>
        shape.Heads > 0 ? shape : throw new InvalidDataException("The model's asr.encoder.n_heads must be at least 1.");
}
