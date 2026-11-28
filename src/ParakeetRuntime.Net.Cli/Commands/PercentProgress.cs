namespace ParakeetRuntime.Net.Cli.Commands;

internal sealed class PercentProgress(TextWriter errors, string what) : IProgress<double>
{
    private int shown = -1;

    public void Report(double fraction)
    {
        var percent = (int)(fraction * 100);
        if (percent == shown)
            return;
        shown = percent;
        errors.Write($"\r{what}: {percent}%");
    }
}
