using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text;

namespace ParakeetRuntime.Net.Acceptance;

internal static partial class ConsoleInterrupt
{
    private const uint CtrlCEvent = 0;
    private const uint AllProcessesOnTheConsole = 0;
    private static readonly TimeSpan ReadyTimeout = TimeSpan.FromMinutes(2);
    private static readonly TimeSpan ExitTimeout = TimeSpan.FromSeconds(30);

    public static int Run(string readyText, string exe, string[] arguments)
    {
        using var report = new StreamWriter(Console.OpenStandardOutput(), new UTF8Encoding(false)) { AutoFlush = true };
        using var child = StartWithoutWindow(exe, arguments);
        var output = new CapturedOutput(child);
        var ready = output.WaitFor(readyText, ReadyTimeout);
        if (ready)
            PressCtrlC(child.Id);
        var exited = child.WaitForExit(ExitTimeout);
        if (!exited)
            child.Kill(entireProcessTree: true);
        child.WaitForExit();
        report.Write(output.Text);
        report.WriteLine();
        report.WriteLine($"ready={ready} stopped-by-ctrl-c={ready && exited} exit={child.ExitCode}");
        return ready && exited ? 0 : 1;
    }

    private static Process StartWithoutWindow(string exe, string[] arguments)
    {
        var start = new ProcessStartInfo(exe, arguments)
        {
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            StandardOutputEncoding = Encoding.UTF8,
            StandardErrorEncoding = Encoding.UTF8,
        };
        return Process.Start(start) ?? throw new InvalidOperationException($"{exe} did not start.");
    }

    private static void PressCtrlC(int processId)
    {
        Thread.Sleep(TimeSpan.FromSeconds(1));
        FreeConsole();
        if (!AttachConsole((uint)processId))
            throw new InvalidOperationException($"Could not attach to the console of process {processId}: error {Marshal.GetLastPInvokeError()}.");
        SetConsoleCtrlHandler(IntPtr.Zero, true);
        GenerateConsoleCtrlEvent(CtrlCEvent, AllProcessesOnTheConsole);
        FreeConsole();
    }

    [LibraryImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static partial bool FreeConsole();

    [LibraryImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static partial bool AttachConsole(uint processId);

    [LibraryImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static partial bool SetConsoleCtrlHandler(IntPtr handler, [MarshalAs(UnmanagedType.Bool)] bool add);

    [LibraryImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static partial bool GenerateConsoleCtrlEvent(uint controlEvent, uint processGroupId);

    private sealed class CapturedOutput
    {
        private readonly StringBuilder text = new();

        public CapturedOutput(Process child)
        {
            _ = CopyAsync(child.StandardOutput);
            _ = CopyAsync(child.StandardError);
        }

        public string Text
        {
            get { lock (text) return text.ToString(); }
        }

        public bool WaitFor(string expected, TimeSpan timeout)
        {
            var deadline = DateTime.UtcNow + timeout;
            while (!Text.Contains(expected, StringComparison.Ordinal) && DateTime.UtcNow < deadline)
                Thread.Sleep(200);
            return Text.Contains(expected, StringComparison.Ordinal);
        }

        private async Task CopyAsync(StreamReader reader)
        {
            var buffer = new char[4096];
            int read;
            while ((read = await reader.ReadAsync(buffer)) > 0)
                lock (text) text.Append(buffer, 0, read);
        }
    }
}
