using System.Runtime.InteropServices;
using System.Text;

namespace ParakeetRuntime.Net.Acceptance;

internal static partial class BrowserWindows
{
    public static int Wait(string title, TimeSpan timeout)
    {
        var deadline = DateTime.UtcNow + timeout;
        var found = VisibleTitles().FirstOrDefault(Has(title));
        while (found is null && DateTime.UtcNow < deadline)
        {
            Thread.Sleep(300);
            found = VisibleTitles().FirstOrDefault(Has(title));
        }
        Console.WriteLine(found is null ? $"No window titled \"{title}\" within {timeout.TotalSeconds:0} s." : $"Found the window \"{found}\".");
        return found is null ? 1 : 0;
    }

    private static Func<string, bool> Has(string title) => window => window.Contains(title, StringComparison.Ordinal);

    private static List<string> VisibleTitles()
    {
        var titles = new List<string>();
        EnumWindows((window, _) =>
        {
            if (IsWindowVisible(window))
                titles.Add(TitleOf(window));
            return true;
        }, IntPtr.Zero);
        return titles;
    }

    private static string TitleOf(IntPtr window)
    {
        var title = new StringBuilder(512);
        _ = GetWindowText(window, title, title.Capacity);
        return title.ToString();
    }

    private delegate bool EnumWindowsProc(IntPtr window, IntPtr parameter);

    [DllImport("user32.dll")]
    private static extern bool EnumWindows(EnumWindowsProc callback, IntPtr parameter);

    [DllImport("user32.dll")]
    private static extern bool IsWindowVisible(IntPtr window);

    [DllImport("user32.dll", CharSet = CharSet.Unicode)]
    private static extern int GetWindowText(IntPtr window, StringBuilder title, int capacity);
}
