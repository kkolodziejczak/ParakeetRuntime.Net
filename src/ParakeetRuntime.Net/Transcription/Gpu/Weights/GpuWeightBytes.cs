using ParakeetRuntime.Net.Transcription.Gpu.Direct3D;
using ParakeetRuntime.Net.Transcription.ModelFile;

namespace ParakeetRuntime.Net.Transcription.Gpu.Weights;

internal sealed class GpuWeightBytes
{
    public const ulong ZeroedFloatBytesAtTheStart = 256;
    private const int Q8BlockValues = 32;
    private const int ScalesPerUint = 2;
    private const int WidthVectorsPerConformerLayer = 14;

    public ulong Quants { get; private set; }
    public ulong Scales { get; private set; }
    public ulong Floats { get; private set; } = ZeroedFloatBytesAtTheStart;
    public ulong LargestStagedQuants { get; private set; }

    public static GpuWeightBytes Of(GpuModelTensors tensors, ModelShape shape)
    {
        var bytes = new GpuWeightBytes();
        bytes.CountQ8(tensors, shape);
        bytes.CountFloats(tensors, shape);
        return bytes;
    }

    public static ulong AlignedQuantBytes(int rows, int k) => D3D12Device.Align256((ulong)rows * (ulong)k);

    public static ulong ScaleCount(int rows, int k) => (ulong)rows * (ulong)(k / Q8BlockValues);

    public static ulong AlignedScaleBytes(int rows, int k) => D3D12Device.Align256((ScaleCount(rows, k) + 1) / ScalesPerUint * sizeof(uint));

    private void CountQ8(GpuModelTensors tensors, ModelShape shape)
    {
        AddQ8(tensors.Subsampling.Out);
        var layer = ConformerLayerShapes.Q8TensorsOnTheGpu(shape);
        for (int i = 0; i < shape.Layers; i++)
            foreach (var (rows, k) in layer)
                AddQ8(rows, k);
        AddQ8(tensors.JointEncoder);
        AddQ8(tensors.JointPrediction);
        AddQ8(tensors.JointOutput);
        foreach (var lstm in tensors.Lstm)
        {
            AddQ8(lstm.Input);
            AddQ8(lstm.Hidden);
        }
    }

    private void AddQ8(Q8Tensor tensor) => AddQ8(tensor.Rows, tensor.K);

    private void AddQ8(int rows, int k)
    {
        LargestStagedQuants = Math.Max(LargestStagedQuants, AlignedQuantBytes(rows, k));
        Quants += AlignedQuantBytes(rows, k);
        Scales += AlignedScaleBytes(rows, k);
    }

    private void CountFloats(GpuModelTensors tensors, ModelShape shape)
    {
        AddFloats(tensors.Positions, tensors.Embedding, tensors.MelWindow, tensors.MelFilterbank, tensors.MelTwiddles);
        foreach (var convolution in tensors.Subsampling.Convolutions)
            AddFloats(convolution.Weight, convolution.Bias);
        AddFloats(tensors.Subsampling.Out.Bias, tensors.JointEncoder.Bias, tensors.JointPrediction.Bias, tensors.JointOutput.Bias);
        foreach (var lstm in tensors.Lstm)
            AddFloats(lstm.Input.Bias);
        Floats += (ulong)shape.Layers * ConformerLayerFloatBytes(shape);
    }

    private void AddFloats(params float[][] tensors)
    {
        foreach (var tensor in tensors)
            Floats += D3D12Device.Align256((ulong)tensor.Length * sizeof(float));
    }

    private static ulong ConformerLayerFloatBytes(ModelShape shape) =>
        WidthVectorsPerConformerLayer * D3D12Device.Align256((ulong)shape.Width * sizeof(float)) +
        D3D12Device.Align256((ulong)(shape.Width * shape.ConvolutionKernel) * sizeof(float));
}
