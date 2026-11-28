using ParakeetRuntime.Net.Transcription.Gpu.Direct3D;
using ParakeetRuntime.Net.Transcription.Gpu;

namespace ParakeetRuntime.Net.Tests.Transcription.Gpu;

public sealed class ShaderBytecodeTests
{
    public static TheoryData<string, string> PipelinesTheEngineCreates()
    {
        var pipelines = new TheoryData<string, string>();
        foreach (var (file, entry) in GpuPipelines.Pipelines.Append(GpuPipelines.LargeGemmPipeline))
            pipelines.Add(file, entry);
        return pipelines;
    }

    [Theory]
    [MemberData(nameof(PipelinesTheEngineCreates))]
    public void Every_pipeline_the_engine_creates_is_embedded_as_the_bytecode_its_current_source_compiles_to(string file, string entryPoint)
    {
        using var embedded = typeof(EmbeddedShaders).Assembly.GetManifestResourceStream(EmbeddedShaders.EmbeddedBytecodeName(file, entryPoint));
        Assert.NotNull(embedded);
        var bytes = new byte[embedded.Length];
        embedded.ReadExactly(bytes);

        Assert.Equal(EmbeddedShaders.CompileToBytecode(EmbeddedShaders.EmbeddedSource(file), file, entryPoint), bytes);
    }
}
