namespace ParakeetRuntime.Net.Cli.Commands;

internal static class Usage
{
    public const string Text = """
        Usage:
          parakeet-runtime                                                       the same as serve: opens the page in the browser
          parakeet-runtime transcribe <file.wav> [--device cpu|gpu|gpu:<name>]   prints the text of a WAV file
          parakeet-runtime record [--device cpu|gpu|gpu:<name>]                  records the default microphone until Enter, prints the text
          parakeet-runtime download [--from <file.gguf>]                         installs the speech model (714 MB), or from a local copy
          parakeet-runtime serve [--port 5092] [--device cpu|gpu|gpu:<name>] [--no-browser]
                                                                                 serves the page and the HTTP API on 127.0.0.1 until Ctrl+C
          parakeet-runtime --help | --version

        The text goes to standard output; messages go to standard error. --device defaults to a usable
        discrete GPU, else the CPU; an integrated GPU runs only when named, as in --device gpu:UHD.

        HTTP API of serve:
          GET  /                          the page: drop a WAV, read its text.
          POST /v1/audio/transcriptions   multipart/form-data with one 'file' part (a WAV); optional
                                          response_format=text. Answers {"text": ..., "duration": seconds}.
          GET  /health                    the model's status: no-model, downloading, loading, ready or failed.

        Benchmarks:
          parakeet-runtime --list-gpus
          parakeet-runtime --corpus <list.txt | wav folder> [options]   speed, word error rate and memory on a list of WAVs
          parakeet-runtime --cpu-bench [options]                       the CPU encoder's kernels per layer
          parakeet-runtime --gemm-bench [options]                      the encoder's Q8 matrix multiplications on every GPU
          parakeet-runtime --session-memory <clip.wav> [options]       whether memory goes back after repeated sessions
        """;

    public static int Show(TextWriter to, int exitCode)
    {
        to.WriteLine(Text);
        return exitCode;
    }
}
