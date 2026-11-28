namespace ParakeetRuntime.Net.Cli.Benchmarks.GpuGemm;

internal sealed class VariantMeasurement(GemmVariant variant)
{
    public GemmVariant Variant { get; } = variant;

    public double LayerMs { get; private set; }

    public double WorstDifference { get; private set; }

    public long Unwritten { get; private set; }

    public void AddDispatches(double msPerDispatch, int count) => LayerMs += msPerDispatch * count;

    public void CompareWith(float[] output, float[] reference)
    {
        for (var i = 0; i < output.Length; i++)
        {
            if (StillNaNSoNeverWritten(output[i]))
                Unwritten++;
            else
                WorstDifference = Math.Max(WorstDifference, Math.Abs(output[i] - reference[i]) / Math.Max(1, Math.Abs(reference[i])));
        }
    }

    private static bool StillNaNSoNeverWritten(float output) => float.IsNaN(output);
}
