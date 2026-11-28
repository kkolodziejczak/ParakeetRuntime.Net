using ParakeetRuntime.Net.Transcription.ModelFile;

namespace ParakeetRuntime.Net.Transcription.Gpu.Weights;

internal readonly record struct GpuNormWeights(ulong Gamma, ulong Beta)
{
    public static GpuNormWeights Upload(GpuWeightUpload upload, Gguf g, string norm)
    {
        ulong gamma = upload.AppendFloats(g.Floats(norm + ".weight"));
        return new GpuNormWeights(gamma, upload.AppendFloats(g.Floats(norm + ".bias")));
    }
}
