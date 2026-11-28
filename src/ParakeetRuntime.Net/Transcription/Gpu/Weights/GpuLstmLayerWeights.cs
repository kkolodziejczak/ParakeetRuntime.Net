namespace ParakeetRuntime.Net.Transcription.Gpu.Weights;

internal readonly record struct GpuLstmLayerWeights(ulong InputQuants, ulong InputScales, uint HiddenQuantsAfterInput, uint HiddenScalesAfterInput, ulong CombinedBias)
{
    public static GpuLstmLayerWeights Upload(GpuWeightUpload upload, LstmTensors tensors)
    {
        var input = upload.StreamQ8(tensors.Input.Name);
        var hidden = upload.StreamQ8(tensors.Hidden.Name);
        ulong combinedBias = upload.AppendFloats(tensors.CombinedBias());
        Require.That(HiddenFollowsInputWithinAUint(input, hidden), $"Invalid LSTM weight layout for layer {tensors.Layer}.");
        return new GpuLstmLayerWeights(
            input.QByteOffset, input.DByteOffset,
            (uint)(hidden.QByteOffset - input.QByteOffset), (uint)(hidden.DByteOffset - input.DByteOffset), combinedBias);
    }

    private static bool HiddenFollowsInputWithinAUint(GpuQ8Weight input, GpuQ8Weight hidden) =>
        hidden.QByteOffset > input.QByteOffset && hidden.QByteOffset - input.QByteOffset <= uint.MaxValue &&
        hidden.DByteOffset > input.DByteOffset && hidden.DByteOffset - input.DByteOffset <= uint.MaxValue;
}
