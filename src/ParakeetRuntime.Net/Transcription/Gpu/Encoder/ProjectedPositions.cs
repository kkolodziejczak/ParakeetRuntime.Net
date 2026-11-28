using System.Diagnostics.CodeAnalysis;
using System.Runtime.InteropServices;
using ParakeetRuntime.Net.Transcription.Gpu.Direct3D;
using ParakeetRuntime.Net.Transcription.Gpu.Weights;
using static ParakeetRuntime.Net.Transcription.Gpu.Direct3D.D3D12Native;

namespace ParakeetRuntime.Net.Transcription.Gpu.Encoder;

internal sealed class ProjectedPositions(D3D12Device gpu, GpuQ8Gemm gemm, GpuBuffer floats, ulong positionsOffset, int positionRows, int width, GpuConformerLayerWeights[] layers) : IDisposable
{
    private const int MostFramesReadingTheTable = 251;
    private const int TableRows = 2 * MostFramesReadingTheTable - 1;

    private GpuBuffer? table;
    private bool canBeCached = (positionRows + 1) / 2 >= MostFramesReadingTheTable;

    private ulong BytesPerLayer => (ulong)TableRows * (ulong)width * sizeof(float);

    public void FillWhenUseful(int frames)
    {
        if (frames <= MostFramesReadingTheTable && table is null && canBeCached)
            FillInItsOwnSubmit();
    }

    private void FillInItsOwnSubmit()
    {
        GpuBuffer filling;
        try
        {
            filling = gpu.CreateDefaultBuffer((ulong)layers.Length * BytesPerLayer, allowUav: true);
        }
        catch (Exception ex) when (ex is OutOfMemoryException or COMException)
        {
            canBeCached = false;
            return;
        }
        try
        {
            RecordAndWaitForTheTable(filling);
        }
        catch
        {
            filling.Dispose();
            throw;
        }
        table = filling;
        gpu.BeginCommands();
    }

    private void RecordAndWaitForTheTable(GpuBuffer filling)
    {
        gpu.ExecuteAndWait();
        gpu.BeginCommands();
        uint firstRowByteOffset = (uint)((long)((positionRows + 1) / 2 - MostFramesReadingTheTable) * width * sizeof(float));
        gpu.Transition(filling, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        for (int i = 0; i < layers.Length; i++)
            gemm.Dispatch(floats, positionsOffset, firstRowByteOffset, filling, TableRows, layers[i].Attention.Positions, GpuEpilogue.Store, (ulong)i * BytesPerLayer);
        gpu.ReadyForReading(filling);
        gpu.MarkOperationEnd("positions table, once");
        gpu.ExecuteAndWait();
    }

    public bool TryGetRows(int layerIndex, int frames, [NotNullWhen(true)] out GpuBuffer? cached, out ulong byteOffset)
    {
        cached = frames <= MostFramesReadingTheTable ? table : null;
        ulong rowOfPositionTMinus1 = (ulong)(MostFramesReadingTheTable - frames);
        byteOffset = (ulong)layerIndex * BytesPerLayer + rowOfPositionTMinus1 * (ulong)width * sizeof(float);
        return cached is not null;
    }

    public void Dispose() => table?.Dispose();
}
