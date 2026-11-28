using ParakeetRuntime.Net.Models;
using ParakeetRuntime.Net.Transcription.Cpu.Kernels;

namespace ParakeetRuntime.Net.Cli.Benchmarks.Corpus;

internal sealed record CorpusRunOptions(
    int Passes, bool Cut, bool TimeGpuOperations, string? Nemo, string ModelPath, string Device, string? Int8PathName, string? OutPath, string? ResultsPath)
{
    public Int8Path Int8Path => Int8PathName is { } name ? Enum.Parse<Int8Path>(name) : CpuInstructions.BestInt8Path;

    public static CorpusRunOptions Read(BenchmarkArguments arguments)
    {
        var passes = int.Parse(arguments.Value("--passes") ?? "1");
        var nemo = arguments.Value("--nemo");
        var cut = OnlyWithoutNemo(arguments.Has("--cut"), nemo, "--cut runs only on ParakeetRuntime.Net, not with --nemo.");
        var timeGpuOperations = OnlyWithoutNemo(arguments.Has("--gpu-operations"), nemo, "--gpu-operations runs only on ParakeetRuntime.Net, not with --nemo.");
        return new CorpusRunOptions(passes, cut, timeGpuOperations, nemo,
            arguments.Value("--model") ?? SpeechModel.Default().Path, arguments.Value("--device") ?? "cpu",
            arguments.Value("--int8-path"), arguments.Value("--out"), arguments.Value("--results"));
    }

    private static bool OnlyWithoutNemo(bool asked, string? nemo, string refusal) =>
        asked && nemo is not null ? throw new ArgumentException(refusal) : asked;
}
