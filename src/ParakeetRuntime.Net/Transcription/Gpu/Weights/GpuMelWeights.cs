namespace ParakeetRuntime.Net.Transcription.Gpu.Weights;

internal readonly record struct GpuMelWeights(ulong Window, ulong Filterbank, ulong Twiddles)
{
    public static GpuMelWeights Upload(GpuWeightUpload upload, GpuModelTensors tensors)
    {
        ulong window = upload.AppendFloats(tensors.MelWindow);
        ulong filterbank = upload.AppendFloats(tensors.MelFilterbank);
        return new GpuMelWeights(window, filterbank, upload.AppendFloats(tensors.MelTwiddles));
    }
}
