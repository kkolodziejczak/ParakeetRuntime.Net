using ParakeetRuntime.Net.Transcription.ModelFile;

namespace ParakeetRuntime.Net.Transcription.Gpu.Weights;

internal sealed record GpuModelWeights(
    ulong Positions, GpuMelWeights Mel, GpuSubsamplingWeights Subsampling, GpuConformerLayerWeights[] Layers,
    GpuQ8Weight JointEncoder, GpuDecoderWeights Decoder)
{
    public static GpuModelWeights Upload(GpuWeightUpload upload, Gguf g, ModelShape shape, GpuModelTensors tensors)
    {
        ulong positions = upload.AppendFloats(tensors.Positions);
        ulong embedding = upload.AppendFloats(tensors.Embedding);
        var mel = GpuMelWeights.Upload(upload, tensors);
        var subsampling = GpuSubsamplingWeights.Upload(upload, tensors.Subsampling);
        var jointEncoder = upload.StreamQ8(tensors.JointEncoder);
        var jointPrediction = upload.StreamQ8(tensors.JointPrediction);
        var jointOutput = upload.StreamQ8(tensors.JointOutput);
        GpuLstmLayerWeights[] lstm = [.. tensors.Lstm.Select(layer => GpuLstmLayerWeights.Upload(upload, layer))];
        GpuConformerLayerWeights[] layers = [.. Enumerable.Range(0, shape.Layers).Select(i => GpuConformerLayerWeights.Upload(upload, g, i, shape.Width))];
        return new GpuModelWeights(positions, mel, subsampling, layers, jointEncoder, new GpuDecoderWeights(embedding, lstm, jointPrediction, jointOutput));
    }
}
