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
        SetConsoleCtrlHandler(IntPtr.Zero, false);
        using var child = StartWithoutWindow(exe, arguments);
        using var diesWithThisTool = KillOnCloseJob.Holding(child);
        var output = new CapturedOutput(child);
        var delivered = false;
        var exited = false;
        try
        {
            delivered = output.WaitFor(readyText, child, ReadyTimeout) && PressCtrlC(child.Id);
            exited = delivered && child.WaitForExit(ExitTimeout);
        }
        finally
        {
            if (!child.HasExited)
                child.Kill(entireProcessTree: true);
            child.WaitForExit();
        }
        report.Write(output.Finished());
        report.WriteLine();
        report.WriteLine($"ctrl-c-delivered={delivered} stopped-by-ctrl-c={exited} exit={child.ExitCode}");
        return exited ? 0 : 1;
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

    private static bool PressCtrlC(int processId)
    {
        Thread.Sleep(TimeSpan.FromSeconds(1));
        FreeConsole();
        try
        {
            return AttachConsole((uint)processId) && SetConsoleCtrlHandler(IntPtr.Zero, true) && GenerateConsoleCtrlEvent(CtrlCEvent, AllProcessesOnTheConsole);
        }
        finally
        {
            FreeConsole();
        }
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
        private readonly Task copying;

        public CapturedOutput(Process child) => copying = Task.WhenAll(CopyAsync(child.StandardOutput), CopyAsync(child.StandardError));

        public string Text
        {
            get { lock (text) return text.ToString(); }
        }

        public bool WaitFor(string expected, Process child, TimeSpan timeout)
        {
            var deadline = DateTime.UtcNow + timeout;
            while (!Text.Contains(expected, StringComparison.Ordinal) && !child.HasExited && DateTime.UtcNow < deadline)
                Thread.Sleep(200);
            return Text.Contains(expected, StringComparison.Ordinal);
        }

        public string Finished()
        {
            copying.Wait(TimeSpan.FromSeconds(10));
            return Text;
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
