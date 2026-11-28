using ParakeetRuntime.Net.Transcription.Gpu.Direct3D;
using static ParakeetRuntime.Net.Transcription.Gpu.Direct3D.D3D12Native;

namespace ParakeetRuntime.Net.Transcription.Gpu;

internal sealed class GpuPipelines : IDisposable
{
    internal static readonly (string File, string Entry)[] Pipelines =
    [
        ("EncoderOps.hlsl", "LayerNormMain"),
        ("EncoderOps.hlsl", "RelPosAttentionMain"),
        ("EncoderOps.hlsl", "GluMain"),
        ("EncoderOps.hlsl", "DepthwiseConvBnSiluMain"),
        ("SubsampleOps.hlsl", "SubConv0ReluMain"),
        ("SubsampleOps.hlsl", "SubDwConvMain"),
        ("SubsampleOps.hlsl", "F32GemmReluMain"),
        ("SubsampleOps.hlsl", "SubTransposeMain"),
        ("DecoderOps.hlsl", "InitDecStateMain"),
        ("DecoderOps.hlsl", "ZeroBufferMain"),
        ("DecoderOps.hlsl", "LstmLayerCondMain"),
        ("DecoderOps.hlsl", "Q8GemvCondMain"),
        ("DecoderOps.hlsl", "ArgMaxAndStepMain"),
        ("MelOps.hlsl", "MelFftLogMain"),
        ("MelOps.hlsl", "MelNormalizeMain"),
        ("Q8Gemm.hlsl", "Q8GemmSmallMain"),
    ];

    public nint LayerNorm => compiled[0];
    public nint RelPosAttention => compiled[1];
    public nint Glu => compiled[2];
    public nint DepthwiseConvBnSilu => compiled[3];
    public nint SubConv0Relu => compiled[4];
    public nint SubDwConv => compiled[5];
    public nint F32GemmRelu => compiled[6];
    public nint SubTranspose => compiled[7];
    public nint InitDecState => compiled[8];
    public nint ZeroBuffer => compiled[9];
    public nint LstmLayerCond => compiled[10];
    public nint Q8GemvCond => compiled[11];
    public nint ArgMaxAndStep => compiled[12];
    public nint MelFftLog => compiled[13];
    public nint MelNormalize => compiled[14];
    public nint Q8GemmSmall => compiled[15];

    internal static readonly (string File, string Entry) LargeGemmPipeline = ("Q8Gemm.hlsl", "Q8GemmMain");

    private readonly nint[] compiled = new nint[Pipelines.Length];
    private readonly Task<nint> largeGemmCompile;
    private readonly Task compiling;

    private GpuPipelines(D3D12Device gpu)
    {
        largeGemmCompile = Task.Run(() => gpu.EmbeddedPipeline(LargeGemmPipeline.File, LargeGemmPipeline.Entry));
        compiling = Task.Run(() => Parallel.For(0, Pipelines.Length, index =>
            compiled[index] = gpu.EmbeddedPipeline(Pipelines[index].File, Pipelines[index].Entry)));
    }

    public static GpuPipelines StartCompiling(D3D12Device gpu) => new(gpu);

    public void WaitForAllButTheLargeGemm() => compiling.GetAwaiter().GetResult();

    public bool TryGetLargeGemm(out nint pipeline)
    {
        pipeline = largeGemmCompile.IsCompletedSuccessfully ? largeGemmCompile.Result : 0;
        return pipeline != 0;
    }

    public void Dispose()
    {
        WaitUntilNoCompileCanStoreAPipeline();
        for (int i = 0; i < compiled.Length; i++)
            SafeRelease(ref compiled[i]);
        var largeGemm = WaitForLargeGemmPipelineOrZero();
        SafeRelease(ref largeGemm);
    }

    private void WaitUntilNoCompileCanStoreAPipeline()
    {
        try { compiling.Wait(); } catch (AggregateException) { }
    }

    private nint WaitForLargeGemmPipelineOrZero()
    {
        try { return largeGemmCompile.GetAwaiter().GetResult(); }
        catch (Exception) { return 0; }
    }
}
