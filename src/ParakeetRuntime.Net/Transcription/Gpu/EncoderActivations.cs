namespace ParakeetRuntime.Net.Transcription.Gpu;

internal sealed class EncoderActivations(EncoderBuffers buffers)
{
    public GpuBuffer X { get; private set; } = buffers.X;
    public GpuBuffer A { get; private set; } = buffers.A;
    public GpuBuffer B { get; } = buffers.B;
    public GpuBuffer Wide { get; } = buffers.Wide;

    public void SwapXAndA() => (X, A) = (A, X);
}
