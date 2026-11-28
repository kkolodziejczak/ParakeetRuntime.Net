namespace ParakeetRuntime.Net.Transcription.Gpu.Encoder;

internal readonly record struct SubsamplingGrid(int H0, int W0, int H1, int W1, int H2, int W2, int H3, int W3)
{
    public static SubsamplingGrid Of(int melFrames, int melBins)
    {
        int h1 = Halved(melFrames), w1 = Halved(melBins);
        int h2 = Halved(h1), w2 = Halved(w1);
        return new SubsamplingGrid(melFrames, melBins, h1, w1, h2, w2, Halved(h2), Halved(w2));
    }

    public static int SubsampledMelBins(int melBins) => Halved(Halved(Halved(melBins)));

    private static int Halved(int length) => (length - 1) / 2 + 1;
}
