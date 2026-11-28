using System.Diagnostics;
using ParakeetRuntime.Net.Transcription.Gpu.Direct3D;

namespace ParakeetRuntime.Net.Transcription.Gpu.Encoder;

internal sealed class GpuConformerEncoder(D3D12Device gpu, GpuConformerLayers layers)
{
    private const int FewestFramesALayerTimeIsSpreadOver = 32;
    private const double FewestMillisecondsPerLayerFrame = 1e-5;

    private double msPerLayerFrame;

    public double BudgetLeftAfterTheEncoderInOneSubmit(int frames) =>
        Math.Max(GpuSubmitBudget.MillisecondsUnderGpuTimeout - msPerLayerFrame * frames * layers.Count, 0);

    public bool RecordInSubmitsUnderTheGpuTimeout(EncoderActivations x, int frames)
    {
        int firstLayer = msPerLayerFrame <= 0 && layers.Count > 0 ? TimeTheFirstLayerAlone(x, frames) : 0;
        int layersPerSubmit = LayersPerSubmit(frames);
        int layersInSubmit = 0;
        for (int i = firstLayer; i < layers.Count; i++)
        {
            layers.Record(i, x, frames);
            layersInSubmit++;
            if (EndsASubmit(i, layersInSubmit, layersPerSubmit))
            {
                layersPerSubmit = SubmitAndRelearn(layersInSubmit, frames);
                layersInSubmit = 0;
            }
        }
        return layersPerSubmit < layers.Count;
    }

    private int TimeTheFirstLayerAlone(EncoderActivations x, int frames)
    {
        gpu.ExecuteAndWait();
        gpu.BeginCommands();
        layers.Record(0, x, frames);
        long started = Stopwatch.GetTimestamp();
        gpu.ExecuteAndWait();
        double layerMs = TranscribeProfile.Milliseconds(started, Stopwatch.GetTimestamp());
        msPerLayerFrame = Math.Max(layerMs / Math.Max(frames, FewestFramesALayerTimeIsSpreadOver), FewestMillisecondsPerLayerFrame);
        gpu.BeginCommands();
        return 1;
    }

    private int LayersPerSubmit(int frames) => msPerLayerFrame > 0
        ? Math.Clamp((int)(GpuSubmitBudget.MillisecondsUnderGpuTimeout / (msPerLayerFrame * Math.Max(frames, 1))), 1, layers.Count)
        : layers.Count;

    private bool EndsASubmit(int layer, int layersInSubmit, int layersPerSubmit) =>
        layersPerSubmit < layers.Count && layersInSubmit >= layersPerSubmit && layer + 1 < layers.Count;

    private int SubmitAndRelearn(int layersInSubmit, int frames)
    {
        long started = Stopwatch.GetTimestamp();
        gpu.ExecuteAndWait();
        double submitMs = TranscribeProfile.Milliseconds(started, Stopwatch.GetTimestamp());
        msPerLayerFrame = GpuSubmitBudget.TrackSlowerAtOnceFasterGradually(msPerLayerFrame, submitMs / Math.Max(layersInSubmit * frames, 1));
        gpu.BeginCommands();
        return LayersPerSubmit(frames);
    }
}
