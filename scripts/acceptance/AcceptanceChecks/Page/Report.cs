namespace ParakeetRuntime.Net.Acceptance.Page;

internal sealed class Report
{
    private bool failed;

    public void Check(bool ok, string what)
    {
        failed |= !ok;
        Console.WriteLine($"{(ok ? "ok" : "FAIL")}: {what}");
    }

    public void Fail(string what) => Check(false, what);

    public void Note(string what) => Console.WriteLine($"note: {what}");

    public int ExitCode => failed ? 1 : 0;
}
