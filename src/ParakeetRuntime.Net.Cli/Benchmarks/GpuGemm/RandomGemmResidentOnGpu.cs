using System.Diagnostics;
using ParakeetRuntime.Net.Transcription.Gpu.Direct3D;
using static ParakeetRuntime.Net.Transcription.Gpu.Direct3D.D3D12Native;

namespace ParakeetRuntime.Net.Cli.Benchmarks.GpuGemm;

internal sealed unsafe class RandomGemmResidentOnGpu : IDisposable
{
    private const int DispatchesPerTimedSubmit = 30;
    private const int OneWarmupAndThreeTimedSubmits = 4;
    private const int NaNFillingWarmupSubmit = 0;
    private readonly D3D12Device gpu;
    private readonly int m, n, k;
    private readonly GpuBuffer x, wq, wd, bias, y, readback, nan;

    public RandomGemmResidentOnGpu(D3D12Device gpu, int m, int n, int k)
    {
        this.gpu = gpu;
        (this.m, this.n, this.k) = (m, n, k);
        var random = new Random(m + n + k);
        nan = Upload(checked(m * n * 4), p => new Span<float>((void*)p, m * n).Fill(float.NaN));
        x = Upload(checked(m * k * 4), p => { var f = (float*)p; for (var i = 0; i < m * k; i++) f[i] = (float)(random.NextDouble() * 2 - 1); });
        wq = Upload(n * k, p => random.NextBytes(new Span<byte>((void*)p, n * k)));
        wd = Upload((n * k / 32 + 1) / 2 * 4, p => { var h = (ushort*)p; for (var i = 0; i < n * k / 32; i++) h[i] = BitConverter.HalfToUInt16Bits((Half)(random.NextDouble() / 50)); });
        bias = Upload(n * 4, p => { var f = (float*)p; for (var i = 0; i < n; i++) f[i] = (float)(random.NextDouble() - 0.5); });
        y = gpu.CreateDefaultBuffer((ulong)m * (ulong)n * 4, allowUav: true);
        readback = gpu.CreateReadbackBuffer((ulong)m * (ulong)n * 4);
    }

    private GpuBuffer Upload(int bytes, Action<nint> fill)
    {
        var buffer = gpu.CreateDefaultBuffer((ulong)bytes, allowUav: false);
        using var staging = gpu.CreateUploadBuffer((ulong)bytes);
        fill((nint)staging.Map());
        staging.Unmap();
        gpu.BeginCommands();
        gpu.Transition(buffer, D3D12_RESOURCE_STATE_COPY_DEST);
        CopyBufferRegion(gpu.CommandList, buffer.Resource, 0, staging.Resource, 0, (ulong)bytes);
        gpu.Transition(buffer, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        gpu.ExecuteAndWait();
        return buffer;
    }

    public double BestMsPerDispatch(nint pipeline, GemmVariant variant)
    {
        var best = double.MaxValue;
        for (var attempt = 0; attempt < OneWarmupAndThreeTimedSubmits; attempt++)
        {
            gpu.BeginCommands();
            if (attempt == NaNFillingWarmupSubmit)
            {
                gpu.Transition(y, D3D12_RESOURCE_STATE_COPY_DEST);
                CopyBufferRegion(gpu.CommandList, y.Resource, 0, nan.Resource, 0, (ulong)m * (ulong)n * 4);
            }
            gpu.Transition(y, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            for (var r = 0; r < (attempt == NaNFillingWarmupSubmit ? 1 : DispatchesPerTimedSubmit); r++)
            {
                SetPipelineState(gpu.CommandList, pipeline);
                Span<uint> constants = [(uint)m, (uint)n, (uint)k, 1u, 0u, 0u, 0u, 0u];
                gpu.SetRootConstants(constants);
                gpu.SetSrv(0, x); gpu.SetSrv(1, wq); gpu.SetSrv(2, wd); gpu.SetSrv(3, bias);
                gpu.SetUav(0, y);
                Dispatch(gpu.CommandList, (uint)((n + variant.Tile - 1) / variant.Tile), (uint)((m + variant.Tile - 1) / variant.Tile), 1);
                gpu.UavBarrier(y);
            }
            var clock = Stopwatch.StartNew();
            gpu.ExecuteAndWait();
            if (attempt > NaNFillingWarmupSubmit)
                best = Math.Min(best, clock.Elapsed.TotalMilliseconds / DispatchesPerTimedSubmit);
        }
        return best;
    }

    public float[] Read()
    {
        gpu.BeginCommands();
        gpu.Transition(y, D3D12_RESOURCE_STATE_COPY_SOURCE);
        CopyBufferRegion(gpu.CommandList, readback.Resource, 0, y.Resource, 0, (ulong)m * (ulong)n * 4);
        gpu.ExecuteAndWait();
        var result = new float[m * n];
        new ReadOnlySpan<float>((float*)readback.Map(forRead: true), result.Length).CopyTo(result);
        readback.Unmap(wasWritten: false);
        return result;
    }

    public void Dispose()
    {
        readback.Dispose(); y.Dispose(); bias.Dispose(); wd.Dispose(); wq.Dispose(); x.Dispose(); nan.Dispose();
    }
}
