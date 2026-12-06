using ParakeetRuntime.Net.Cli.Benchmarks.Corpus;

namespace ParakeetRuntime.Net.Acceptance;

internal static class WordErrors
{
    public static int Print(string expectedFile, string actualFile)
    {
        var wer = Between(File.ReadAllText(expectedFile), File.ReadAllText(actualFile));
        Console.WriteLine($"{wer.Errors} {wer.Words}");
        return 0;
    }

    public static Wer Between(string expected, string actual) => Wer.Measure([(expected, actual)]);

    public static double Percent(this Wer wer) => wer.Words == 0 ? 100 : 100.0 * wer.Errors / wer.Words;
}
