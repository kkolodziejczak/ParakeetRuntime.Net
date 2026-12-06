using ParakeetRuntime.Net.Acceptance;
using ParakeetRuntime.Net.Acceptance.Page;

return args switch
{
    ["wer", var expectedFile, var actualFile] => WordErrors.Print(expectedFile, actualFile),
    ["interrupt", "--after-output", var readyText, "--", var exe, .. var arguments] => ConsoleInterrupt.Run(readyText, exe, arguments),
    ["microphones", "hide", var stateFile] => Microphones.Hide(stateFile),
    ["microphones", "restore", var stateFile] => Microphones.Restore(stateFile),
    ["window", var title, var seconds] when int.TryParse(seconds, out var wait) => BrowserWindows.Wait(title, TimeSpan.FromSeconds(wait)),
    ["install-firefox"] => Microsoft.Playwright.Program.Main(["install", "firefox"]),
    ["page", var browser, var audioFolder, .. var check] => await PageChecks.RunAsync(browser, audioFolder, check),
    _ => Usage()
};

static int Usage()
{
    Console.Error.WriteLine("""
        acceptance-checks: the automatic checks behind scripts/acceptance/Start-Acceptance.ps1.
          wer <expected-text-file> <actual-text-file>
          interrupt --after-output <text> -- <exe> <arguments...>
          microphones hide|restore <state-file>
          window <title> <seconds>
          install-firefox
          page msedge|firefox <audio-folder> <check> [arguments...]
        """);
    return 2;
}
