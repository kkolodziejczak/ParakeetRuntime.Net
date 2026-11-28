using ParakeetRuntime.Net.Transcription.Gpu.Direct3D;
using ParakeetRuntime.Net.Transcription.ModelFile;
using static ParakeetRuntime.Net.Transcription.Gpu.Direct3D.D3D12Native;

namespace ParakeetRuntime.Net.Transcription.Gpu.Weights;

internal sealed unsafe class GpuWeightUpload
{
    private const ulong SmallStagingQuantBytes = 16UL * 1024 * 1024;
    private const ulong QuantBytesPerScaleByte = 8;

    private readonly D3D12Device gpu;
    private readonly Gguf g;
    private readonly GpuWeights weights;
    private readonly GpuWeightBytes bytes;
    private readonly ulong stagingQuantBytes;
    private readonly ulong stagingScaleBytes;
    private readonly GpuBuffer floatStaging;
    private readonly byte* floatsAt;
    private Q8StagingPair filling;
    private Q8StagingPair copying;
    private ulong copyingStageFreeAt;
    private ulong quantCursor, scaleCursor, floatCursor = GpuWeightBytes.ZeroedFloatBytesAtTheStart;
    private ulong batchQuantStart, batchQuantUsed;
    private ulong batchScaleStart, batchScaleUsed;

    private GpuWeightUpload(D3D12Device gpu, Gguf g, GpuWeights weights, GpuWeightBytes bytes, OwnedGpuBuffers staging)
    {
        (this.gpu, this.g, this.weights, this.bytes) = (gpu, g, weights, bytes);
        stagingQuantBytes = Math.Max(SmallStagingQuantBytes, bytes.LargestStagedQuants);
        stagingScaleBytes = stagingQuantBytes / QuantBytesPerScaleByte;
        filling = Q8StagingPair.Create(gpu, staging, stagingQuantBytes, stagingScaleBytes);
        copying = Q8StagingPair.Create(gpu, staging, stagingQuantBytes, stagingScaleBytes);
        floatStaging = staging.Add(gpu.CreateUploadBuffer(bytes.Floats));
        floatsAt = (byte*)floatStaging.Map();
        new Span<byte>(floatsAt, (int)GpuWeightBytes.ZeroedFloatBytesAtTheStart).Clear();
    }

    public static GpuModelWeights UploadAll(D3D12Device gpu, Gguf g, ModelShape shape, GpuModelTensors tensors, GpuWeights weights, GpuWeightBytes bytes)
    {
        using var staging = new OwnedGpuBuffers();
        var upload = new GpuWeightUpload(gpu, g, weights, bytes, staging);
        try
        {
            var layout = GpuModelWeights.Upload(upload, g, shape, tensors);
            upload.Finish();
            return layout;
        }
        finally
        {
            gpu.WaitUntilIdle();
        }
    }

    private void Finish()
    {
        FlushQ8Batch();
        floatStaging.Unmap();
        gpu.BeginCommands();
        gpu.Transition(weights.Floats, D3D12_RESOURCE_STATE_COPY_DEST);
        gpu.CopyBuffer(weights.Floats, floatStaging, floatCursor);
        gpu.ReadyForReading(weights.Quants);
        gpu.ReadyForReading(weights.Scales);
        gpu.ReadyForReading(weights.Floats);
        gpu.ExecuteAndWait();
    }

    public ulong AppendFloats(float[] values)
    {
        ulong offset = floatCursor;
        ulong aligned = D3D12Device.Align256((ulong)values.Length * sizeof(float));
        if (offset + aligned > bytes.Floats)
            throw new InvalidDataException("Float tensor exceeds preallocated GPU buffer.");
        values.AsSpan().CopyTo(new Span<float>(floatsAt + offset, values.Length));
        floatCursor += aligned;
        return offset;
    }

    public GpuQ8Weight StreamQ8(Q8Tensor tensor) => StreamQ8(tensor.Name, tensor.Bias);

    public GpuQ8Weight StreamQ8(string tensorName, float[]? bias = null)
    {
        var (rows, k) = g.Q8Shape(tensorName);
        var slot = Reserve(rows, k, $"Q8 tensor {tensorName}");
        g.CopyQ8Raw(tensorName, BatchQuantsAt, BatchScalesAt);
        Commit(slot);
        ulong biasOffset = bias is not null ? AppendFloats(bias) : 0;
        return new GpuQ8Weight(rows, k, slot.QuantOffset, slot.ScaleOffset, biasOffset, bias is not null);
    }

    public GpuQ8Weight StreamQ8Concat(params string[] names)
    {
        var (rows, k) = ConcatenatedShape(names);
        var slot = Reserve(rows, k, "Concatenated Q8 tensor");
        var quantsAt = BatchQuantsAt;
        var scalesAt = BatchScalesAt;
        foreach (var name in names)
        {
            var (tensorRows, tensorK) = g.CopyQ8Raw(name, quantsAt, scalesAt);
            quantsAt += (ulong)tensorRows * (ulong)tensorK;
            scalesAt += GpuWeightBytes.ScaleCount(tensorRows, tensorK);
        }
        Commit(slot);
        return new GpuQ8Weight(rows, k, slot.QuantOffset, slot.ScaleOffset, 0, false);
    }

    private (int Rows, int K) ConcatenatedShape(string[] names)
    {
        int rows = 0, k = -1;
        foreach (var name in names)
        {
            var shape = g.Q8Shape(name);
            if (k >= 0 && shape.K != k)
                throw new InvalidDataException($"Mismatched K across concatenated tensors ({name}).");
            k = shape.K;
            rows += shape.Rows;
        }
        return (rows, k);
    }

    private readonly record struct Q8Slot(ulong QuantOffset, ulong ScaleOffset, ulong QuantBytes, ulong ScaleBytes, ulong ScaleCount);

    private Q8Slot Reserve(int rows, int k, string tensor)
    {
        var slot = new Q8Slot(quantCursor, scaleCursor, GpuWeightBytes.AlignedQuantBytes(rows, k), GpuWeightBytes.AlignedScaleBytes(rows, k), GpuWeightBytes.ScaleCount(rows, k));
        RequireRoomFor(slot, tensor);
        if (batchQuantUsed + slot.QuantBytes > stagingQuantBytes || batchScaleUsed + slot.ScaleBytes > stagingScaleBytes)
            FlushQ8Batch();
        return slot;
    }

    private void RequireRoomFor(in Q8Slot slot, string tensor)
    {
        if (slot.QuantBytes > stagingQuantBytes || slot.ScaleBytes > stagingScaleBytes)
            throw new InvalidDataException($"{tensor} exceeds GPU staging buffer capacity.");
        if (quantCursor + slot.QuantBytes > bytes.Quants || scaleCursor + slot.ScaleBytes > bytes.Scales)
            throw new InvalidDataException($"{tensor} exceeds preallocated GPU buffer.");
    }

    private byte* BatchQuantsAt => filling.QuantsAt + batchQuantUsed;

    private ushort* BatchScalesAt => (ushort*)(filling.ScalesAt + batchScaleUsed);

    private void Commit(in Q8Slot slot)
    {
        if ((slot.ScaleCount & 1) != 0)
            BatchScalesAt[slot.ScaleCount] = 0;
        batchQuantUsed += slot.QuantBytes;
        batchScaleUsed += slot.ScaleBytes;
        quantCursor += slot.QuantBytes;
        scaleCursor += slot.ScaleBytes;
    }

    private void FlushQ8Batch()
    {
        if (batchQuantUsed == 0 && batchScaleUsed == 0)
            return;
        gpu.BeginCommands();
        gpu.Transition(weights.Quants, D3D12_RESOURCE_STATE_COPY_DEST);
        gpu.Transition(weights.Scales, D3D12_RESOURCE_STATE_COPY_DEST);
        if (batchQuantUsed > 0)
            gpu.CopyBuffer(weights.Quants, filling.Quants, batchQuantUsed, batchQuantStart);
        if (batchScaleUsed > 0)
            gpu.CopyBuffer(weights.Scales, filling.Scales, batchScaleUsed, batchScaleStart);
        var filledStageFreeAt = gpu.Submit();
        gpu.WaitFor(copyingStageFreeAt);
        (filling, copying) = (copying, filling);
        copyingStageFreeAt = filledStageFreeAt;
        batchQuantStart = quantCursor;
        batchScaleStart = scaleCursor;
        batchQuantUsed = 0;
        batchScaleUsed = 0;
    }
}
