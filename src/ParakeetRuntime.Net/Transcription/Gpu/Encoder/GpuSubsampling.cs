using ParakeetRuntime.Net.Transcription.Gpu.Direct3D;
using ParakeetRuntime.Net.Transcription.Gpu.Weights;

namespace ParakeetRuntime.Net.Transcription.Gpu.Encoder;

internal sealed class GpuSubsampling(D3D12Device gpu, GpuPipelines pipelines, GpuBuffer floats, GpuSubsamplingWeights weights, int channels, GpuQ8Gemm gemm)
{
    private const int ThreadsPerGroup = 256;
    private const int GemmColumnsPerGroup = 64;
    private const int GemmRowsPerGroup = 32;

    public void Record(SubsamplingGrid grid, int encoderFrames, MelBuffers mel, GpuBuffer subsampledWide, GpuBuffer encoderInput)
    {
        RecordFirstConvolutionRelu(mel.Features, mel.SubsamplingA, grid);
        RecordDepthwise(mel.SubsamplingA, mel.SubsamplingB, weights.Depthwise1, grid.H1, grid.W1, grid.H2, grid.W2);
        RecordPointwiseRelu(mel.SubsamplingB, mel.SubsamplingA, weights.Pointwise1, grid.H2 * grid.W2);
        RecordDepthwise(mel.SubsamplingA, mel.SubsamplingB, weights.Depthwise2, grid.H2, grid.W2, grid.H3, grid.W3);
        RecordPointwiseRelu(mel.SubsamplingB, mel.SubsamplingA, weights.Pointwise2, grid.H3 * grid.W3);
        RecordTranspose(mel.SubsamplingA, subsampledWide, encoderFrames, grid.W3);
        gemm.Record(subsampledWide, encoderInput, encoderFrames, weights.Out, GpuEpilogue.Store);
    }

    private void RecordFirstConvolutionRelu(GpuBuffer input, GpuBuffer output, SubsamplingGrid grid)
    {
        Begin(input, output, pipelines.SubConv0Relu);
        Span<uint> c = [(uint)grid.H0, (uint)grid.W0, (uint)grid.H1, (uint)grid.W1, (uint)channels];
        gpu.SetRootConstants(c);
        BindConvolution(input, output, weights.First);
        DispatchPerElement((ulong)grid.H1 * (ulong)grid.W1 * (ulong)channels);
    }

    private void RecordDepthwise(GpuBuffer input, GpuBuffer output, GpuConvolutionWeights convolution, int inH, int inW, int outH, int outW)
    {
        Begin(input, output, pipelines.SubDwConv);
        Span<uint> c = [(uint)inH, (uint)inW, (uint)outH, (uint)outW, (uint)channels];
        gpu.SetRootConstants(c);
        BindConvolution(input, output, convolution);
        DispatchPerElement((ulong)outH * (ulong)outW * (ulong)channels);
    }

    private void RecordPointwiseRelu(GpuBuffer input, GpuBuffer output, GpuConvolutionWeights convolution, int positions)
    {
        Begin(input, output, pipelines.F32GemmRelu);
        Span<uint> c = [(uint)positions, (uint)channels, (uint)channels];
        gpu.SetRootConstants(c);
        BindConvolution(input, output, convolution);
        gpu.Dispatch((uint)((channels + GemmColumnsPerGroup - 1) / GemmColumnsPerGroup), (uint)((positions + GemmRowsPerGroup - 1) / GemmRowsPerGroup));
    }

    private void RecordTranspose(GpuBuffer input, GpuBuffer output, int encoderFrames, int width)
    {
        Begin(input, output, pipelines.SubTranspose);
        Span<uint> c = [(uint)encoderFrames, (uint)width, (uint)channels];
        gpu.SetRootConstants(c);
        gpu.SetSrv(0, input);
        gpu.SetUav(0, output);
        DispatchPerElement((ulong)encoderFrames * (ulong)width * (ulong)channels);
    }

    private void Begin(GpuBuffer input, GpuBuffer output, nint pipeline)
    {
        gpu.ReadyForReading(input);
        gpu.ReadyForWriting(output);
        gpu.SetPipeline(pipeline);
    }

    private void BindConvolution(GpuBuffer input, GpuBuffer output, GpuConvolutionWeights convolution)
    {
        gpu.SetSrv(0, input);
        gpu.SetSrv(1, floats, convolution.Weight);
        gpu.SetSrv(2, floats, convolution.Bias);
        gpu.SetUav(0, output);
    }

    private void DispatchPerElement(ulong elements) => gpu.DispatchFlattened((elements + ThreadsPerGroup - 1) / ThreadsPerGroup);
}
