<#
.SYNOPSIS
Runs the acceptance checks of a release build before it is tagged. Only reading two sentences aloud needs a person.

.DESCRIPTION
Builds the release files for -Version (scripts/Build-Release.ps1 and Test-ReleaseArtifacts.ps1) and the checks tool
in .\AcceptanceChecks, then runs every step and decides each verdict on its own. Steps 1.1 and 1.2 ask you to read a
sentence aloud and press Enter; everything else needs nobody: the microphone is hidden from Windows and shown again,
the microphone privacy switch is turned off and on in Settings, Ctrl+C is sent to the exe, and the page is driven in
Edge and Firefox by Playwright. Each verdict, with its evidence, is written at once to
artifacts\acceptance\<version>\results-<time>.md. Start again at any step with -From 3.1.

Everything it changes is put back: the models folder it moves aside (a test download of the model is deleted), the
microphones, the privacy switch, and every process it starts, also when you press Ctrl+C in this window; if the run
is killed, the next one puts the microphones and the switch back before it starts. Step 4.1
opens the page in your default browser; close that tab afterwards. The audio is FLEURS clips in .\audio.
-NoSpeech skips 1.1 and 1.2, for a run nobody is watching. -PrepareOnly builds the release and the test files and stops.

.EXAMPLE
.\scripts\acceptance\Start-Acceptance.ps1 -Version 0.6.0
.\scripts\acceptance\Start-Acceptance.ps1 -Version 0.6.0 -SkipBuild -From 3.1
#>
param(
    [Parameter(Mandatory)] [ValidatePattern('^\d+\.\d+\.\d+$')] [string] $Version,
    [string] $From,
    [switch] $SkipBuild,
    [switch] $NoSpeech,
    [switch] $PrepareOnly
)

$ErrorActionPreference = 'Stop'
$Repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$Release = Join-Path $Repo "artifacts\release\$Version"
$Exe = Join-Path $Release "ParakeetRuntime.Net-$Version-win-x64\parakeet-runtime.exe"
$Package = Join-Path $Release "ParakeetRuntime.Net.$Version.nupkg"
$Work = Join-Path $Repo "artifacts\acceptance\$Version"
$Results = Join-Path $Work ("results-{0:yyyy-MM-dd-HHmmss}.md" -f (Get-Date))
$StepIds = '1.1 1.2 1.3 1.4 1.5 1.6 2.1 2.2 2.3 2.4 2.5 2.6 2.7 2.8 3.1 3.2 3.3 3.4 3.5 3.6 4.1 4.2 4.3 4.4 4.5 4.6 4.7 4.8 4.9 4.10 5.1 5.2 5.3' -split ' '
if ($From -and $StepIds -notcontains $From) { throw "There is no step $From; the steps are $($StepIds -join ', ')." }
$Checks = Join-Path $Work 'checks\acceptance-checks.exe'
$Audio = Join-Path $PSScriptRoot 'audio'
$Models = Join-Path $env:LOCALAPPDATA 'ParakeetRuntime\models'
$ModelFile = 'parakeet-tdt-0.6b-v3.q8_0.gguf'
$Aside = "$Models.acceptance-aside"
$State = Join-Path $env:LOCALAPPDATA 'ParakeetRuntime.Acceptance'
$HiddenMicrophones = Join-Path $State 'hidden-microphones.json'
$PrivacySwitch = Join-Path $State 'microphone-access-switch.txt'
$Origin = 'http://127.0.0.1:5092'
$Utf8 = New-Object Text.UTF8Encoding $false
$Clips = Import-Csv -LiteralPath (Join-Path $Audio 'clips.tsv') -Delimiter "`t" -Encoding UTF8
$MostWordErrors = @{ Clip = 15; Polish = 25; LongFile = 1; ReadAloud = 40 }
$PolishLetters = '[' + (-join [char[]](0x105, 0x107, 0x119, 0x142, 0x144, 0xF3, 0x15B, 0x17A, 0x17C)) + ']'
$EasyPolishSentence = "Dzisiaj jest $([char]0x142)adna pogoda, wi$([char]0x119)c id$([char]0x119) na spacer."
$script:Started = New-Object System.Collections.Generic.List[System.Diagnostics.Process]
$script:Reached = [string]::IsNullOrWhiteSpace($From)
$script:Passed = 0; $script:Failed = 0; $script:Skipped = 0
$script:ModelsMoved = $false
$CommandMinutes = 10

function Say([string] $text, [string] $color = 'Gray') { Write-Host $text -ForegroundColor $color }

function Clip([string] $file) { Join-Path $Audio $file }
function Reference([string] $file) { ($Clips | Where-Object file -eq $file).text }

# ---------------------------------------------------------------- Steps and verdicts

function Selected([string] $id) {
    if ($id -eq $From) { $script:Reached = $true }
    $script:Reached
}

function Step([string] $id, [string] $title, [scriptblock] $body) {
    if (-not (Selected $id)) { return }
    Write-Host ''
    Say "=== $id  $title" White
    $script:Problems = New-Object System.Collections.Generic.List[string]
    $script:Evidence = New-Object System.Collections.Generic.List[string]
    try { & $body | Out-Host } catch { Check $false "the step stopped: $($_.Exception.Message)" }
    if ($script:Problems.Count + $script:Evidence.Count -eq 0) { Check $false 'the step recorded no check' }
    if ($script:Problems.Count -eq 0) { $script:Passed++; Write-Result $id $title 'pass' ($script:Evidence -join '; ') }
    else { $script:Failed++; Write-Result $id $title '**FAIL**' ($script:Problems -join '; ') }
}

function Skip-Step([string] $id, [string] $title, [string] $why) {
    if (-not (Selected $id)) { return }
    $script:Skipped++
    Write-Result $id $title 'skipped' $why
}

function Check([bool] $ok, [string] $what) {
    if ($ok) { Say "  ok: $what" Green; $script:Evidence.Add($what) }
    else { Say "  FAIL: $what" Red; $script:Problems.Add($what) }
}

function Write-Result([string] $id, [string] $title, [string] $verdict, [string] $note) {
    if (-not (Test-Path $Results)) {
        $build = (& $Exe --version | Out-String).Trim()
        $cpu = (Get-CimInstance Win32_Processor | Select-Object -First 1).Name.Trim()
        @("# Acceptance results, $(Get-Date -Format 'yyyy-MM-dd HH:mm')", '', "Build: parakeet-runtime $build  ", "Machine: $cpu", '',
          '| Step | Check | Result | Evidence |', '| --- | --- | --- | --- |') | Set-Content -LiteralPath $Results -Encoding UTF8
    }
    "| $id | $title | $verdict | $($note -replace '\|', '/' -replace '\r?\n', ' ') |" | Add-Content -LiteralPath $Results -Encoding UTF8
}

# ---------------------------------------------------------------- Running the exe

function Quote-All([string[]] $arguments) {
    ($arguments | ForEach-Object { '"' + ($_ -replace '(\\*)"', '$1$1\"' -replace '(\\+)$', '$1$1') + '"' }) -join ' '
}

function Start-Redirected([string] $file, [string[]] $arguments, [switch] $Spoken, [switch] $WithInput) {
    $start = New-Object Diagnostics.ProcessStartInfo $file, (Quote-All $arguments)
    $start.UseShellExecute = $false
    $start.RedirectStandardOutput = $true
    $start.RedirectStandardError = -not $Spoken
    $start.RedirectStandardInput = [bool]$WithInput
    $start.StandardOutputEncoding = $Utf8
    if (-not $Spoken) { $start.StandardErrorEncoding = $Utf8 }
    [Diagnostics.Process]::Start($start)
}

function Wait-Exit([Diagnostics.Process] $process, [int] $minutes) {
    $deadline = (Get-Date).AddMinutes($minutes)
    while (-not $process.WaitForExit(250)) {
        if ((Get-Date) -ge $deadline) {
            & taskkill.exe /PID $process.Id /T /F 2>&1 | Out-Null
            $process.WaitForExit()
            return $false
        }
    }
    $process.WaitForExit()
    $true
}

function Invoke-Exe([string[]] $arguments, [scriptblock] $whileRecording, [switch] $Spoken) {
    Say "  > parakeet-runtime $($arguments -join ' ')" DarkGray
    $process = Start-Redirected $Exe $arguments -Spoken:$Spoken -WithInput:([bool]$whileRecording)
    $out = $process.StandardOutput.ReadToEndAsync()
    $early = ''
    if ($whileRecording) {
        $early = Read-ErrorsUntil $process 'Recording from'
        Press-Enter $process $whileRecording
    }
    $err = if ($Spoken) { $null } else { $process.StandardError.ReadToEndAsync() }
    if (-not (Wait-Exit $process $CommandMinutes)) { Check $false "parakeet-runtime $($arguments -join ' ') did not finish within $CommandMinutes minutes" }
    $run = [pscustomobject]@{ Code = $process.ExitCode; Out = $out.Result.Trim(); Err = $(if ($err) { "$early$($err.Result)".Trim() } else { '' }) }
    $run.Err -split "`r?`n" | Where-Object { $_ } | ForEach-Object { Say "    $_" DarkGray }
    if ($run.Out) { Say "    $($run.Out)" White }
    Say "    (exit code $($run.Code))" DarkGray
    $run
}

function Read-ErrorsUntil([Diagnostics.Process] $process, [string] $text) {
    $read = New-Object Text.StringBuilder
    do {
        $next = $process.StandardError.ReadLineAsync()
        if (-not $next.Wait(60000)) { & taskkill.exe /PID $process.Id /T /F 2>&1 | Out-Null }
        $line = $next.Result
        if ($null -ne $line) { [void]$read.AppendLine($line) }
    } while ($null -ne $line -and -not $line.Contains($text))
    $read.ToString()
}

function Press-Enter([Diagnostics.Process] $process, [scriptblock] $whileRecording) {
    try { & $whileRecording | Out-Host }
    finally {
        try { $process.StandardInput.WriteLine(); $process.StandardInput.Close() } catch { }
    }
}

function Invoke-Checks([string[]] $arguments, [int] $minutes = $CommandMinutes) {
    $process = Start-Redirected $Checks $arguments
    $out = $process.StandardOutput.ReadToEndAsync()
    $err = $process.StandardError.ReadToEndAsync()
    $finished = Wait-Exit $process $minutes
    $lines = @("$($out.Result)`n$($err.Result)" -split "`r?`n" | Where-Object { $_ })
    if (-not $finished) { $lines += "FAIL: acceptance-checks $($arguments[0]) did not finish within $minutes minutes" }
    [pscustomobject]@{ Code = $process.ExitCode; Lines = $lines }
}

function Check-Tool([string] $what, [string[]] $arguments, [int] $minutes = $CommandMinutes) {
    $run = Invoke-Checks $arguments $minutes
    foreach ($line in $run.Lines) {
        if ($line -match '^(ok|FAIL): (.*)$') { Check ($Matches[1] -eq 'ok') $Matches[2] } else { Say "    $line" DarkGray }
    }
    if ($run.Code -ne 0 -and -not ($run.Lines -match '^FAIL: ')) { Check $false "$what ended with exit code $($run.Code)" }
}

function Check-Transcript([string] $expected, [string] $actual, [int] $mostPercent, [string] $what) {
    $expectedFile = Join-Path $Work 'expected.txt'
    $actualFile = Join-Path $Work 'actual.txt'
    [IO.File]::WriteAllText($expectedFile, $expected, $Utf8)
    [IO.File]::WriteAllText($actualFile, $actual, $Utf8)
    $wer = Invoke-Checks @('wer', $expectedFile, $actualFile) 1
    $counted = $wer.Lines -join ' '
    if ($wer.Code -ne 0 -or $counted -notmatch '^(\d+) (\d+)$') { Check $false "${what}: the word count failed: $counted"; return }
    $errors, $words = [int]$Matches[1], [int]$Matches[2]
    $percent = if ($words -eq 0) { 100 } else { 100.0 * $errors / $words }
    Check ($percent -le $mostPercent) ("{0}: {1} of {2} words wrong ({3:0.#}%, at most {4}%)" -f $what, $errors, $words, $percent, $mostPercent)
}

function Check-Clip([string] $file, [string[]] $extra = @()) {
    $run = Invoke-Exe (@('transcribe', (Clip $file)) + $extra)
    Check ($run.Code -eq 0) "transcribe $file exited with $($run.Code)"
    Check-Transcript (Reference $file) $run.Out $MostWordErrors.Clip $file
    $run
}

function Check-ReadAloud([string] $sentence) {
    Say "  YOU: read this aloud, then press Enter:  $sentence" Yellow
    $run = Invoke-Exe @('record') -Spoken
    Check ($run.Code -eq 0) "record exited with $($run.Code)"
    Check-Transcript $sentence $run.Out $MostWordErrors.ReadAloud 'what you read'
    $run
}

function Check-Failure($run, [string] $message) {
    Check ($run.Code -eq 1) "exit code $($run.Code), expected 1"
    Check ($run.Err.Contains($message)) "it says ""$message"""
}

function Check-Interrupted([string[]] $arguments, [string] $readyText, [int] $expectedExit, [string] $message) {
    $run = Invoke-Checks (@('interrupt', '--after-output', $readyText, '--', $Exe) + $arguments)
    $run.Lines | ForEach-Object { Say "    $_" DarkGray }
    Check ($run.Code -eq 0) 'Ctrl+C was delivered and the exe stopped'
    Check (($run.Lines -join "`n").Contains($message)) "it printed ""$message"""
    Check ($run.Lines -contains "ctrl-c-delivered=True stopped-by-ctrl-c=True exit=$expectedExit") "exit code $expectedExit"
}

function Use-Microphones([string] $action) {
    $run = Invoke-Checks @('microphones', $action, $HiddenMicrophones) 1
    Check ($run.Code -eq 0) "microphones ${action}: $($run.Lines -join ' ')"
}

function Restore-Microphones {
    $run = Invoke-Checks @('microphones', 'restore', $HiddenMicrophones) 1
    $run.Lines | ForEach-Object { Say "  ($_)" DarkGray }
    if ($run.Code -ne 0) { throw "the microphones hidden by a run are not all back; $HiddenMicrophones lists them." }
}

# ---------------------------------------------------------------- Processes, port and the models folder

function Start-Exe([string[]] $arguments, [string] $errorsFile) {
    $options = @{ FilePath = $Exe; PassThru = $true; WindowStyle = 'Minimized' }
    if ($arguments) { $options.ArgumentList = Quote-All $arguments }
    if ($errorsFile) { $options.RedirectStandardError = $errorsFile; $options.WindowStyle = 'Hidden' }
    $process = Start-Process @options
    $script:Started.Add($process)
    $process
}

function Start-Server([string[]] $arguments = @('serve', '--no-browser'), [string] $errorsFile, [switch] $AnyAnswer) {
    if (Port-Listeners) { throw "port 5092 belongs to process $(Port-Owners), not to a server this run started." }
    $server = Start-Exe $arguments $errorsFile
    Wait-Health $server -AnyAnswer:$AnyAnswer
    if ("$(Port-Owners)" -ne "$($server.Id)") { throw "port 5092 belongs to process $(Port-Owners), not to the server this step started ($($server.Id))." }
    $server
}

function Wait-Health([Diagnostics.Process] $server, [switch] $AnyAnswer) {
    $deadline = (Get-Date).AddSeconds(90)
    while ((Get-Date) -lt $deadline -and -not $server.HasExited) {
        $code = & curl.exe -s --max-time 5 -o NUL -w '%{http_code}' "$Origin/health"
        if ($code -eq '200' -or ($AnyAnswer -and $code -ne '000')) { return }
        Start-Sleep -Milliseconds 500
    }
    if ($server.HasExited) { throw 'the server exited before it answered.' }
    throw 'the server did not answer within 90 s.'
}

function Ensure-Server {
    if (-not (Port-Listeners)) { return Start-Server }
    $ours = $script:Started | Where-Object { -not $_.HasExited -and "$($_.Id)" -eq "$(Port-Owners)" } | Select-Object -Last 1
    if (-not $ours) { throw "port 5092 belongs to process $(Port-Owners), not to this build's server." }
    $ours
}

function Invoke-Curl([string[]] $arguments) {
    $reply = (& curl.exe -s --max-time 120 @arguments | Out-String).Trim()
    Check ($LASTEXITCODE -eq 0) "curl exited with $LASTEXITCODE"
    $reply
}

function Stop-Started {
    $ErrorActionPreference = 'Continue'
    foreach ($process in $script:Started) {
        if (-not $process.HasExited) { & taskkill.exe /PID $process.Id /T /F 2>&1 | Out-Null }
        [void]$process.WaitForExit(10000)
    }
    $script:Started.Clear()
    $deadline = (Get-Date).AddSeconds(10)
    while ((Port-Listeners) -and (Get-Date) -lt $deadline) { Start-Sleep -Milliseconds 200 }
    if (Port-Listeners) { Say "  port 5092 is still held by process $(Port-Owners)" Red }
}

function Port-Listeners { @(Get-NetTCPConnection -LocalPort 5092 -State Listen -ErrorAction SilentlyContinue) }

function Port-Owners { (@(Port-Listeners | ForEach-Object OwningProcess | Sort-Object -Unique)) -join ', ' }

function Move-ModelsAside {
    if (Test-Path $Aside) { throw "$Aside is left from an earlier run; check it and rename it back to $Models first." }
    if (-not (Test-Path $Models)) { New-Item -ItemType Directory -Path $Models | Out-Null }
    Rename-Item -LiteralPath $Models -NewName (Split-Path -Leaf $Aside)
    $script:ModelsMoved = $true
    Say "  (moved the models folder aside to $Aside)" DarkGray
}

function Restore-Models {
    if (-not ($script:ModelsMoved -and (Test-Path $Aside))) { return }
    if (Test-Path $Models) {
        Remove-Item -LiteralPath $Models -Recurse -Force
        Say '  (deleted the test download)' DarkGray
    }
    Rename-Item -LiteralPath $Aside -NewName (Split-Path -Leaf $Models)
    $script:ModelsMoved = $false
    Say '  (put the models folder back)' DarkGray
}

function Without-Model([scriptblock] $body) {
    Move-ModelsAside
    try { & $body }
    finally { Stop-Started; Restore-Models }
}

# ---------------------------------------------------------------- Microphone access switch in Settings

function Set-DesktopMicrophoneAccess([string] $wanted, [switch] $Remember) {
    Add-Type -AssemblyName UIAutomationClient, UIAutomationTypes
    $settingsWasOpen = [bool](Get-Process SystemSettings -ErrorAction SilentlyContinue)
    Start-Process 'ms-settings:privacy-microphone'
    try {
        $toggle = Find-MicrophoneAccessSwitch
        $before = "$($toggle.Current.ToggleState)"
        if ($Remember -and -not (Test-Path $PrivacySwitch)) { [IO.File]::WriteAllText($PrivacySwitch, $before) }
        if ($before -ne $wanted) { $toggle.Toggle() }
        Start-Sleep -Milliseconds 500
        $now = "$($toggle.Current.ToggleState)"
        if ($now -ne $wanted) { throw "the switch is $now, not $wanted." }
        $before
    }
    finally { if (-not $settingsWasOpen) { Get-Process SystemSettings -ErrorAction SilentlyContinue | Stop-Process -Force } }
}

function Find-MicrophoneAccessSwitch {
    $element = [Windows.Automation.AutomationElement]
    $byId = New-Object Windows.Automation.PropertyCondition $element::AutomationIdProperty, 'SystemSettings_CapabilityAccess_Microphone_ClassicGlobal_ToggleSwitch'
    $deadline = (Get-Date).AddSeconds(20)
    do { Start-Sleep -Milliseconds 500; $switch = $element::RootElement.FindFirst([Windows.Automation.TreeScope]::Descendants, $byId) }
    while (-not $switch -and (Get-Date) -lt $deadline)
    if (-not $switch) { throw 'Settings did not show the "Let desktop apps access your microphone" switch.' }
    $switch.GetCurrentPattern([Windows.Automation.TogglePattern]::Pattern)
}

function Restore-MicrophoneAccess {
    if (-not (Test-Path $PrivacySwitch)) { return }
    $was = [IO.File]::ReadAllText($PrivacySwitch).Trim()
    if ($was -notin 'On', 'Off') { throw "$PrivacySwitch says ""$was""; set the switch by hand and delete the file." }
    [void](Set-DesktopMicrophoneAccess $was)
    Remove-Item -LiteralPath $PrivacySwitch
    Say "  (put ""Let desktop apps access your microphone"" back to $was)" DarkGray
}

# ---------------------------------------------------------------- Test files and the GPUs

function Pcm-Of([string] $path) {
    $bytes = [IO.File]::ReadAllBytes($path)
    $at = 12
    while ($at + 8 -le $bytes.Length) {
        $id = [Text.Encoding]::ASCII.GetString($bytes, $at, 4)
        $size = [BitConverter]::ToInt32($bytes, $at + 4)
        if ($id -eq 'data') {
            $pcm = New-Object byte[] $size
            [Array]::Copy($bytes, $at + 8, $pcm, 0, $size)
            return , $pcm
        }
        $at += 8 + $size + ($size % 2)
    }
    throw "$path has no data chunk."
}

function Write-Wav([string] $path, [byte[]] $pcm) {
    $writer = New-Object IO.BinaryWriter ([IO.File]::Create("$path.new"))
    try {
        $writer.Write([Text.Encoding]::ASCII.GetBytes('RIFF')); $writer.Write([int](36 + $pcm.Length)); $writer.Write([Text.Encoding]::ASCII.GetBytes('WAVEfmt '))
        $writer.Write([int]16); $writer.Write([int16]1); $writer.Write([int16]1); $writer.Write([int]16000); $writer.Write([int]32000); $writer.Write([int16]2); $writer.Write([int16]16)
        $writer.Write([Text.Encoding]::ASCII.GetBytes('data')); $writer.Write([int]$pcm.Length); $writer.Write($pcm)
    }
    finally { $writer.Close() }
    Move-Item -LiteralPath "$path.new" -Destination $path -Force
}

function New-LongFile([string] $path) {
    $halfSecond = New-Object byte[] 16000
    $pieces = New-Object System.Collections.Generic.List[byte]
    $texts = New-Object System.Collections.Generic.List[string]
    $english = @($Clips | Where-Object language -eq 'en_us')
    for ($i = 0; $pieces.Count -lt 32000 * 360; $i++) {
        $clip = $english[$i % $english.Count]
        $pieces.AddRange([byte[]](Pcm-Of (Clip $clip.file))); $pieces.AddRange($halfSecond); $texts.Add($clip.text)
    }
    Write-Wav $path $pieces.ToArray()
    [IO.File]::WriteAllText([IO.Path]::ChangeExtension($path, '.txt'), ($texts -join ' '), $Utf8)
}

function New-TestFiles {
    $long = Join-Path $Work 'english-6-minutes.wav'
    if (-not (Test-Path ([IO.Path]::ChangeExtension($long, '.txt')))) { New-LongFile $long }
    $longSilence = Join-Path $Work 'eleven-minutes-of-silence.wav'
    if (-not (Test-Path $longSilence)) { Write-Wav $longSilence (New-Object byte[] (32000 * 660)) }
    $silence = Join-Path $Work 'ten-seconds-of-silence.wav'
    if (-not (Test-Path $silence)) { Write-Wav $silence (New-Object byte[] (32000 * 10)) }
    $fake = Join-Path $Work 'an-mp3-renamed.wav'
    [IO.File]::WriteAllBytes($fake, [byte[]](0x49, 0x44, 0x33, 0x04, 0, 0, 0, 0, 0, 0x21) + (1..4000 | ForEach-Object { [byte]($_ % 251) }))
    $picture = Join-Path $Work 'a-picture.png'
    [IO.File]::WriteAllBytes($picture, [Convert]::FromBase64String('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=='))
    @{ Long = $long; LongSilence = $longSilence; Silence = $silence; Fake = $fake; Picture = $picture }
}

function Get-Gpus {
    $printed = @(& $Exe --list-gpus)
    if ($LASTEXITCODE -ne 0) { throw "parakeet-runtime --list-gpus exited with $LASTEXITCODE." }
    $listed = $printed | ForEach-Object {
        if ($_ -match '^\[\d+\] (.+?) \| dedicated=(\d+) MB .*software=(\w+) \| eligible=(\w+)$' -and $Matches[3] -eq 'False' -and $Matches[4] -eq 'True') {
            [pscustomobject]@{ Name = $Matches[1]; DedicatedMB = [int]$Matches[2] }
        }
    }
    $discrete = @($listed | Where-Object DedicatedMB -ge 1024)
    [pscustomobject]@{
        Default = $(if ($discrete) { "GPU: $($discrete[0].Name) (D3D12)" } else { 'CPU' })
        Integrated = @($listed | Where-Object DedicatedMB -lt 1024 | ForEach-Object Name)
    }
}

# ---------------------------------------------------------------- Preparation

New-Item -ItemType Directory -Force -Path $Work | Out-Null

if (-not $SkipBuild) {
    Say "Building the $Version release files..." White
    & (Join-Path $Repo 'scripts\Build-Release.ps1') -Version $Version | Out-Null
    & (Join-Path $Repo 'scripts\Test-ReleaseArtifacts.ps1') -Version $Version
}
if (-not (Test-Path $Exe)) { throw "No release build at $Exe; run without -SkipBuild." }
Say 'Building the checks tool...' White
& dotnet build (Join-Path $PSScriptRoot 'AcceptanceChecks') -c Release -o (Split-Path $Checks) --nologo -v quiet | Out-Null
if ($LASTEXITCODE -ne 0) { throw 'The checks tool did not build; run dotnet build on scripts\acceptance\AcceptanceChecks to see why.' }
$Files = New-TestFiles
if ($PrepareOnly) {
    $Files.Values | ForEach-Object { Say "  $_" }
    return
}
New-Item -ItemType Directory -Force -Path $State | Out-Null
try { $RunLock = [IO.File]::Open((Join-Path $State 'run.lock'), 'OpenOrCreate', 'ReadWrite', 'None') }
catch { throw 'Another acceptance run is going on this machine; wait for it to end.' }
$en = 'en-01.wav'
$pl = 'pl-01.wav'
$previousOutputEncoding = [Console]::OutputEncoding
try {
    [Console]::OutputEncoding = $Utf8
    Restore-Microphones
    Restore-MicrophoneAccess
    if (Port-Listeners) { throw "Something already listens on port 5092; stop it first, so the checks test this build's server." }
    if (-not (Test-Path (Join-Path $Models $ModelFile))) { throw "The steps that transcribe need the model in $Models; run parakeet-runtime download first." }
    if (Test-Path $Aside) { throw "$Aside is left from an earlier run; check it and rename it back to $Models first." }
    $Gpus = Get-Gpus

    Say "ParakeetRuntime.Net $Version acceptance. Results go to:" White
    Say "  $Results"
    Say 'Ctrl+C here stops it and puts everything back.'
    # ---------------------------------------------------------------- 1 Microphone
    if ($NoSpeech) {
        Skip-Step '1.1' 'Record English speech' '-NoSpeech'
        Skip-Step '1.2' 'Record Polish speech' '-NoSpeech'
    }
    else {
        Step '1.1' 'Record English speech' { Check-ReadAloud (Reference 'en-03.wav') }
        Step '1.2' 'Record Polish speech' {
            $run = Check-ReadAloud $EasyPolishSentence
            Check ($run.Out -match $PolishLetters) "Polish letters came through: ""$($run.Out)"""
        }
        Say '  Nothing else needs you; the rest runs on its own.' Yellow
    }
    Step '1.3' 'The microphone disappears while recording' {
        try {
            $run = Invoke-Exe @('record') {
                Start-Sleep -Seconds 1
                Use-Microphones hide
                Start-Sleep -Seconds 1
            }
        }
        finally { Use-Microphones restore }
        Check-Failure $run 'The microphone stopped working: The microphone was unplugged or turned off.'
    }
    Step '1.4' 'Microphone access off for desktop apps' {
        try {
            $was = Set-DesktopMicrophoneAccess 'Off' -Remember
            Check $true "turned off ""Let desktop apps access your microphone"" (it was $was)"
            $run = Invoke-Exe @('record') { Start-Sleep -Seconds 2 }
        }
        finally { Restore-MicrophoneAccess }
        Check-Failure $run 'Settings > Privacy & security > Microphone'
    }
    Step '1.5' 'No microphone at all' {
        Use-Microphones hide
        try { $run = Invoke-Exe @('record') { Start-Sleep -Seconds 2 } }
        finally { Use-Microphones restore }
        Check-Failure $run 'Windows has no microphone to record from.'
    }
    Step '1.6' 'Silence' {
        $run = Invoke-Exe @('record') { Start-Sleep -Seconds 3 }
        Check ($run.Code -eq 0) "a 3-second recording exited with $($run.Code) and heard: ""$($run.Out)"""
        $silent = Invoke-Exe @('transcribe', $Files.Silence)
        $words = @($silent.Out -split '\s+' | Where-Object { $_ }).Count
        Check ($silent.Code -eq 0 -and $words -le 3) "10 s of digital silence gave $words word(s): ""$($silent.Out)"""
    }

    # ---------------------------------------------------------------- 2 Exe commands
    Step '2.1' '--help lists the commands' {
        $help = & $Exe --help | Out-String
        $missing = @('transcribe', 'record', 'download', 'serve') | Where-Object { $help -notmatch $_ }
        Check (-not $missing) "transcribe, record, download and serve are listed$(if ($missing) { "; missing: $($missing -join ', ')" })"
    }
    Step '2.2' 'Transcribe speech' {
        foreach ($file in @($Clips | Where-Object language -eq 'en_us' | Select-Object -First 3 -ExpandProperty file)) { Check-Clip $file | Out-Null }
    }
    Step '2.3' 'Transcribe 6 minutes, cut every 20 s' {
        $run = Invoke-Exe @('transcribe', $Files.Long)
        Check ($run.Code -eq 0) "exit code $($run.Code)"
        $expected = [IO.File]::ReadAllText([IO.Path]::ChangeExtension($Files.Long, '.txt'), $Utf8)
        Check-Transcript $expected $run.Out $MostWordErrors.LongFile 'all the sentences, in order'
    }
    Step '2.4' 'An MP3 renamed to .wav' {
        Check-Failure (Invoke-Exe @('transcribe', $Files.Fake)) 'This is not a WAV file'
    }
    Step '2.5' 'No model, then download' {
        Without-Model {
            Check-Failure (Invoke-Exe @('transcribe', (Clip $en))) 'parakeet-runtime download'
            $run = Invoke-Exe @('download')
            Check ($run.Code -eq 0 -and $run.Err.Contains('The speech model is installed at')) "download exited with $($run.Code) and said it installed the model"
            Check-Clip $en | Out-Null
        }
    }
    Step '2.6' 'Install from a copy' {
        Without-Model {
            $run = Invoke-Exe @('download', '--from', (Join-Path $Aside $ModelFile))
            Check ($run.Code -eq 0 -and $run.Err.Contains('The speech model is installed at')) "download --from exited with $($run.Code) and said it installed the model"
            Check ((Get-Item (Join-Path $Models $ModelFile)).Length -eq (Get-Item (Join-Path $Aside $ModelFile)).Length) 'the installed file has the size of the copy'
        }
    }
    Step '2.7' 'Ctrl+C during download leaves no .part file' {
        Without-Model {
            Check-Interrupted @('download') 'Downloading the speech model: 1%' 1 'Cancelled.'
            $left = @(Get-ChildItem $Models -ErrorAction SilentlyContinue | Where-Object { $_.Name -like '*.part' -or $_.Name -eq $ModelFile })
            Check ($left.Count -eq 0) "no partial or finished model left$(if ($left) { ": $($left.Name -join ', ')" })"
        }
    }
    Step '2.8' 'Polish letters through stdout' {
        $run = Invoke-Exe @('transcribe', (Clip $pl))
        Check ($run.Code -eq 0) "exit code $($run.Code)"
        Check-Transcript (Reference $pl) $run.Out $MostWordErrors.Polish $pl
        Check ($run.Out -match $PolishLetters -and -not $run.Out.Contains([char]0xFFFD)) "the UTF-8 output has Polish letters and no broken characters: ""$($run.Out)"""
    }

    # ---------------------------------------------------------------- 3 HTTP server
    Step '3.1' 'curl gets JSON with text and duration' {
        Ensure-Server | Out-Null
        $reply = Invoke-Curl @('-F', "file=@$(Clip $en)", "$Origin/v1/audio/transcriptions") | ConvertFrom-Json
        Check-Transcript (Reference $en) $reply.text $MostWordErrors.Clip 'text'
        Check ([math]::Abs($reply.duration - 6.54) -lt 0.1) "duration $($reply.duration) s"
        $longReply = Invoke-Curl @('-F', "file=@$($Files.LongSilence)", "$Origin/v1/audio/transcriptions") | ConvertFrom-Json
        Check ($longReply.duration -eq 660) 'all eleven minutes reached the engine'
    }
    Step '3.2' 'response_format=text' {
        Ensure-Server | Out-Null
        $reply = Invoke-Curl @('-F', "file=@$(Clip $en)", '-F', 'response_format=text', "$Origin/v1/audio/transcriptions")
        Check (-not $reply.StartsWith('{')) "plain text, not JSON: ""$reply"""
        Check-Transcript (Reference $en) $reply $MostWordErrors.Clip 'text'
    }
    Step '3.3' 'Only 127.0.0.1 listens' {
        Ensure-Server | Out-Null
        $addresses = @(Port-Listeners | ForEach-Object LocalAddress | Sort-Object -Unique)
        Check ($addresses.Count -eq 1 -and $addresses[0] -eq '127.0.0.1') "listening on $($addresses -join ', ')"
    }
    Step '3.4' 'An OpenAI-style request' {
        Ensure-Server | Out-Null
        $reply = Invoke-Curl @('-F', "file=@$(Clip $en)", '-F', 'model=whisper-1', '-F', 'language=en', '-F', 'temperature=0', "$Origin/v1/audio/transcriptions") | ConvertFrom-Json
        Check-Transcript (Reference $en) $reply.text $MostWordErrors.Clip 'the extra OpenAI fields are ignored and the text comes back'
    }
    Stop-Started
    Step '3.5' 'No model: /health and the console' {
        Without-Model {
            $console = Join-Path $Work 'serve-without-model.txt'
            Start-Server @('serve', '--no-browser') $console -AnyAnswer | Out-Null
            $health = (& curl.exe -s --max-time 10 "$Origin/health") | ConvertFrom-Json
            Check ($health.status -eq 'no-model') "status is $($health.status)"
            Check ($health.model.source -match '^https://' -and $health.model.bytes -gt 0 -and $health.model.folder -eq $Models) "the JSON gives $($health.model.bytes) bytes from $($health.model.source) into $($health.model.folder)"
            Start-Sleep -Seconds 1
            $reader = New-Object IO.StreamReader ([IO.File]::Open($console, 'Open', 'Read', 'ReadWrite'))
            try { $printed = $reader.ReadToEnd() } finally { $reader.Dispose() }
            Check ($printed.Contains('parakeet-runtime download')) 'the console names "parakeet-runtime download"'
        }
    }
    Step '3.6' 'Ctrl+C stops the server and frees the port' {
        Check-Interrupted @('serve', '--no-browser') 'Serving on' 0 'Stopped.'
        Check (-not (Port-Listeners)) 'port 5092 is free'
    }

    # ---------------------------------------------------------------- 4 Page
    $edge = @('page', 'msedge', $Audio)
    $firefox = @('page', 'firefox', $Audio)
    $badFiles = @('bad-files', 'en-03.wav', $Files.Fake, 'This is not a WAV file', $Files.Picture, 'This is not a WAV file')
    Step '4.1' 'Double-click opens the page; --no-browser does not' {
        Start-Server | Out-Null
        $none = Invoke-Checks @('window', 'Parakeet Runtime', '5')
        Check ($none.Code -eq 1 -and ($none.Lines -match '^No window titled')) "no browser window shows the page after serve --no-browser (close any Parakeet Runtime tab before the run): $($none.Lines -join ' ')"
        Stop-Started
        Start-Server @() | Out-Null
        $opened = Invoke-Checks @('window', 'Parakeet Runtime', '30')
        Check ($opened.Code -eq 0) "starting it with no arguments opens the page: $($opened.Lines -join ' ')"
    }
    Stop-Started
    Step '4.2' 'The pill and the version' {
        Ensure-Server | Out-Null
        Check-Tool 'the page' ($edge + @('ready', $Version, $Gpus.Default))
    }
    Step '4.3' 'Drop a WAV of speech, copy the text' { Ensure-Server | Out-Null; Check-Tool 'the page' ($edge + @('drop', $en)) }
    Step '4.4' 'Choose file with the keyboard only' { Ensure-Server | Out-Null; Check-Tool 'the page' ($edge + @('keyboard', 'en-02.wav')) }
    Step '4.5' 'Bad files' {
        Ensure-Server | Out-Null
        Check-Tool 'the page' ($edge + $badFiles)
        Check-Tool 'microphone' ($edge + @('microphone'))
    }
    Step '4.6' 'Copy the curl line and run it' { Ensure-Server | Out-Null; Check-Tool 'the page' ($edge + @('curl-line', $en)) }
    Stop-Started
    Step '4.7' 'Model missing, download from the page' {
        Without-Model {
            Start-Server -AnyAnswer | Out-Null
            Check-Tool 'the page' ($edge + @('model-missing', $Models)) 40
        }
    }
    Step '4.8' 'Server closed while the page is open' {
        $server = Ensure-Server
        Check-Tool 'the page' ($edge + @('server-closed', $server.Id, $en))
    }
    Stop-Started
    Step '4.9' 'Phone width' { Ensure-Server | Out-Null; Check-Tool 'the page' ($edge + @('phone', 'en-04.wav')) }
    Step '4.10' 'Firefox' {
        Ensure-Server | Out-Null
        $installed = Invoke-Checks @('install-firefox')
        Check ($installed.Code -eq 0) "Playwright's Firefox is installed"
        Check-Tool 'Firefox' ($firefox + @('ready', $Version, $Gpus.Default))
        Check-Tool 'Firefox' ($firefox + @('drop', $en))
        Check-Tool 'Firefox' ($firefox + @('keyboard', 'en-02.wav'))
        Check-Tool 'Firefox' ($firefox + $badFiles)
        Check-Tool 'Firefox' ($firefox + @('curl-line', $en))
        Check-Tool 'Firefox' ($firefox + @('phone', 'en-04.wav'))
    }
    Stop-Started

    # ---------------------------------------------------------------- 5 Device choice and the package
    Step '5.1' 'The default GPU is discrete; an integrated one only when named' {
        $run = Check-Clip $en
        Check ($run.Err.Contains("on $($Gpus.Default)")) "the default is $($Gpus.Default): ""$(($run.Err -split "`r?`n")[-1])"""
        foreach ($integrated in $Gpus.Integrated) {
            $named = Check-Clip $en @('--device', "gpu:$integrated")
            Check ($named.Err.Contains("on GPU: $integrated (D3D12)")) "--device gpu:$integrated runs on it"
        }
    }
    Step '5.2' 'The package in a new console app' {
        $ErrorActionPreference = 'Continue'
        $stamp = [IO.Path]::GetFileNameWithoutExtension($Results) -replace '^results-', ''
        $app = Join-Path $Work "package-app-$stamp"
        $cache = Join-Path $Work "nuget-cache-$stamp"
        & dotnet new console -f net10.0 -n package-app -o $app 2>&1 | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "dotnet new console exited with $LASTEXITCODE." }
        $project = Join-Path $app 'package-app.csproj'
        (Get-Content $project -Raw) -replace '<TargetFramework>net10.0</TargetFramework>', '<TargetFramework>net10.0-windows</TargetFramework>' | Set-Content $project -Encoding UTF8
        $releaseFolder = [Security.SecurityElement]::Escape($Release)
        @"
<configuration>
  <packageSources><clear /><add key="release" value="$releaseFolder" /><add key="nuget.org" value="https://api.nuget.org/v3/index.json" /></packageSources>
  <packageSourceMapping>
    <packageSource key="release"><package pattern="ParakeetRuntime.Net*" /></packageSource>
    <packageSource key="nuget.org"><package pattern="*" /></packageSource>
  </packageSourceMapping>
</configuration>
"@ | Set-Content (Join-Path $app 'nuget.config') -Encoding UTF8
        @"
using ParakeetRuntime.Net.Models;

var model = SpeechModel.Default();
await model.EnsureInstalledAsync();
using var engine = await model.LoadAsync();
string text = await engine.TranscribeWavAsync(@"$(Clip $en)");
Console.WriteLine(text);
"@ | Set-Content (Join-Path $app 'Program.cs') -Encoding UTF8
        $previousCache = $env:NUGET_PACKAGES
        Push-Location -LiteralPath $app -ErrorAction Stop
        try {
            $env:NUGET_PACKAGES = $cache
            & dotnet add package ParakeetRuntime.Net --version $Version 2>&1 | Out-Null
            Check ($LASTEXITCODE -eq 0) "dotnet add package ParakeetRuntime.Net $Version"
            $restored = Join-Path $cache "parakeetruntime.net\$Version\parakeetruntime.net.$Version.nupkg"
            Check ((Test-Path $restored) -and (Get-FileHash $restored).Hash -eq (Get-FileHash $Package).Hash) 'the app got the package from the release folder (same SHA-256)'
            $printed = @(& dotnet run | ForEach-Object { "$_" })
            Check ($LASTEXITCODE -eq 0) "the sample app exited with $LASTEXITCODE"
            Check-Transcript (Reference $en) $printed[-1] $MostWordErrors.Clip 'the README sample prints the clip''s text'
        }
        finally { Pop-Location; $env:NUGET_PACKAGES = $previousCache }
    }
    Step '5.3' 'The package readme' {
        Add-Type -AssemblyName System.IO.Compression.FileSystem
        $zip = [IO.Compression.ZipFile]::OpenRead($Package)
        try { $readme = (New-Object IO.StreamReader (($zip.Entries | Where-Object FullName -eq 'README.md').Open())).ReadToEnd() }
        finally { $zip.Dispose() }
        $prose = $readme -replace '(?s)```.*?```', '' -replace '`[^`]*`', ''
        Check ($readme.Length -gt 500) "the package has a README.md of $($readme.Length) characters"
        Check ($prose -notmatch '<[a-zA-Z/!]') 'no HTML, which nuget.org does not render'
        Check ($prose -notmatch '!\[') 'no images, which nuget.org blocks from many hosts'
        $relative = @([regex]::Matches($prose, '\]\(([^)]+)\)') | ForEach-Object { $_.Groups[1].Value } | Where-Object { $_ -notmatch '^https?://' })
        Check ($relative.Count -eq 0) "every link is absolute$(if ($relative) { "; relative: $($relative -join ', ')" })"
    }
}
finally {
    try { [Console]::TreatControlCAsInput = $true } catch { }
    foreach ($cleanup in @({ Stop-Started }, { Restore-Models }, { Restore-Microphones }, { Restore-MicrophoneAccess })) {
        try { & $cleanup } catch { Say "Could not put something back: $($_.Exception.Message)" Red }
    }
    try { [Console]::TreatControlCAsInput = $false } catch { }
    $RunLock.Dispose()
    [Console]::OutputEncoding = $previousOutputEncoding
    $complete = $script:Passed -eq $StepIds.Count
    Write-Host ''
    Say "Done: $script:Passed passed, $script:Failed failed, $script:Skipped skipped. Results: $Results" White
    if ($complete) {
        Say "Every step passed. Next, once .github/release-notes/v$Version.md is on master: git tag -a v$Version -m ""ParakeetRuntime.Net $Version""; git push origin v$Version" White
    }
    elseif ($script:Failed -eq 0) {
        Say 'Not every step ran; a release needs one run in which all of them pass.' Yellow
    }
}
if ($script:Failed -gt 0) { exit 1 }
