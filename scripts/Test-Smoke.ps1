<#
.SYNOPSIS
    A quick check that the engine still transcribes the same text at the same speed as a baseline build.

.DESCRIPTION
    Builds parakeet-runtime.exe from the working tree and from -Baseline (built once per commit and kept in
    %TEMP%\parakeet-smoke), then runs both on the eight acceptance clips plus one file that joins them (about
    60 s, so long audio is cut at its quietest points), on the CPU and, when there is one, on the GPU.

    It fails when any transcript differs from the baseline's, or when the current build's best pass is more
    than -Tolerance slower than the baseline's. The builds take turns, -Rounds times each, so thermal drift
    hits both. It takes a few minutes; scripts/Run-Matrix.ps1 remains the measurement for published numbers.

.EXAMPLE
    .\scripts\Test-Smoke.ps1
.EXAMPLE
    .\scripts\Test-Smoke.ps1 -Baseline HEAD~1 -Affinity 5500 -Tolerance 0.03
#>
param(
    [string] $Baseline = 'origin/master',
    [double] $Tolerance = 0.05,
    [int] $Rounds = 5,
    [int] $Passes = 3,
    [string] $Affinity,
    [ValidateSet('cpu', 'gpu')] [string[]] $Devices = @('cpu', 'gpu')
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path $PSScriptRoot
$work = Join-Path $env:TEMP 'parakeet-smoke'
$gapBetweenClipsSeconds = 0.5

function Build-Cli([string] $sourceRoot, [string] $outputFolder) {
    dotnet build (Join-Path $sourceRoot 'src\ParakeetRuntime.Net.Cli') -c Release -nologo -v q -o $outputFolder | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "The build of $sourceRoot failed." }
    Join-Path $outputFolder 'parakeet-runtime.exe'
}

function Get-BaselineExe([string] $ref) {
    $sha = (git -C $repo rev-parse --verify "$ref^{commit}").Trim()
    if ($LASTEXITCODE -ne 0) { throw "Unknown baseline $ref." }
    $folder = Join-Path $work "baseline-$sha"
    $exe = Join-Path $folder 'exe\parakeet-runtime.exe'
    if (Test-Path $exe) { return $exe }
    $source = Join-Path $folder 'source'
    Remove-Item -Recurse -Force $folder -ErrorAction SilentlyContinue
    New-Item -ItemType Directory -Force $source | Out-Null
    $zip = Join-Path $folder 'source.zip'
    git -C $repo archive --format=zip -o $zip $sha
    if ($LASTEXITCODE -ne 0) { throw "git archive of $sha failed." }
    Expand-Archive $zip $source
    Build-Cli $source (Join-Path $folder 'exe')
}

function Read-PcmData([string] $path) {
    $bytes = [IO.File]::ReadAllBytes($path)
    $format = '{0} {1} {2} {3}' -f [BitConverter]::ToUInt16($bytes, 20), [BitConverter]::ToUInt16($bytes, 22), [BitConverter]::ToInt32($bytes, 24), [BitConverter]::ToUInt16($bytes, 34)
    if ($format -ne '1 1 16000 16' -or [Text.Encoding]::ASCII.GetString($bytes, 36, 4) -ne 'data') {
        throw "$path is not a plain 16 kHz mono 16-bit PCM WAV file."
    }
    $samples = [byte[]]::new($bytes.Length - 44)
    [Array]::Copy($bytes, 44, $samples, 0, $samples.Length)
    , $samples
}

function Write-JoinedClip([string[]] $clips, [string] $path) {
    $silence = [byte[]]::new([int](16000 * 2 * $gapBetweenClipsSeconds))
    $data = [Collections.Generic.List[byte]]::new()
    foreach ($clip in $clips) {
        $data.AddRange((Read-PcmData $clip))
        $data.AddRange($silence)
    }
    $stream = [IO.File]::Create($path)
    $writer = [IO.BinaryWriter]::new($stream)
    try {
        $writer.Write([Text.Encoding]::ASCII.GetBytes('RIFF')); $writer.Write([int](36 + $data.Count))
        $writer.Write([Text.Encoding]::ASCII.GetBytes('WAVEfmt ')); $writer.Write([int]16)
        $writer.Write([uint16]1); $writer.Write([uint16]1); $writer.Write([int]16000); $writer.Write([int]32000)
        $writer.Write([uint16]2); $writer.Write([uint16]16)
        $writer.Write([Text.Encoding]::ASCII.GetBytes('data')); $writer.Write([int]$data.Count)
        $writer.Write($data.ToArray())
    } finally {
        $writer.Dispose()
    }
}

function New-SmokeCorpus {
    $folder = Join-Path $work 'audio'
    Remove-Item -Recurse -Force $folder -ErrorAction SilentlyContinue
    New-Item -ItemType Directory -Force $folder | Out-Null
    $clips = Get-ChildItem (Join-Path $repo 'scripts\acceptance\audio') -Filter *.wav | Sort-Object Name
    $clips | Copy-Item -Destination $folder
    Write-JoinedClip $clips.FullName (Join-Path $folder 'zz-joined.wav')
    $folder
}

function Invoke-Corpus([string] $exe, [string] $corpus, [string] $device, [string] $name) {
    $ErrorActionPreference = 'Continue'
    $transcripts = Join-Path $work "$name.tsv"
    $log = Join-Path $work "$name.log"
    $arguments = @('--corpus', $corpus, '--device', $device, '--passes', $Passes, '--cut', '--out', $transcripts)
    if ($Affinity) { $arguments += @('--affinity', $Affinity) }
    & $exe @arguments *> $log
    if ($LASTEXITCODE -ne 0) { throw "$name failed; see $log." }
    $seconds = Select-String -Path $log -Pattern '^pass \d+: ([\d.]+) s compute' | ForEach-Object { [double]$_.Matches[0].Groups[1].Value }
    if (-not $seconds) { throw "$name printed no pass times; see $log." }
    [pscustomobject]@{ Seconds = ($seconds | Measure-Object -Minimum).Minimum; Transcripts = $transcripts }
}

function Test-GpuUsable([string] $exe, [string] $corpus) {
    $ErrorActionPreference = 'Continue'
    $log = Join-Path $work 'gpu-probe.log'
    & $exe --corpus $corpus --device gpu --limit 1 --passes 1 *> $log
    if ($LASTEXITCODE -eq 0) { return $true }
    if (Select-String -Path $log -SimpleMatch 'No usable GPU matched' -Quiet) { return $false }
    throw "The baseline failed on the GPU for another reason than a missing GPU; see $log."
}

function Read-Transcripts([string] $path) {
    $byFile = @{}
    foreach ($line in [IO.File]::ReadAllLines($path)) {
        $file, $text = $line -split "`t", 2
        $byFile[$file] = $text
    }
    $byFile
}

function Compare-Transcripts([string] $reference, [string[]] $others) {
    $expected = Read-Transcripts $reference
    foreach ($other in $others) {
        $actual = Read-Transcripts $other
        @($expected.Keys) + @($actual.Keys) | Sort-Object -Unique |
            Where-Object { -not [string]::Equals($expected[$_], $actual[$_], [StringComparison]::Ordinal) }
    }
}

function Test-Device([string] $device, [string] $baselineExe, [string] $currentExe, [string] $corpus) {
    $best = @{ baseline = [double]::MaxValue; current = [double]::MaxValue }
    $transcripts = [Collections.Generic.List[string]]::new()
    for ($round = 1; $round -le $Rounds; $round++) {
        foreach ($build in @(@('baseline', $baselineExe), @('current', $currentExe))) {
            $run = Invoke-Corpus $build[1] $corpus $device "$device-$($build[0])-$round"
            $transcripts.Add($run.Transcripts)
            $best[$build[0]] = [Math]::Min($best[$build[0]], $run.Seconds)
            Write-Host ("  {0} {1} round {2}: best pass {3:0.00} s" -f $device, $build[0], $round, $run.Seconds)
        }
    }
    $different = @(Compare-Transcripts $transcripts[0] $transcripts.GetRange(1, $transcripts.Count - 1) | Sort-Object -Unique)
    $slowdown = $best.current / $best.baseline - 1
    Write-Host ("  {0}: transcripts {1}, best pass {2:0.00} s against {3:0.00} s ({4:+0.0;-0.0}%)" -f $device,
        $(if ($different.Count) { "DIFFER in $($different -join ', ')" } else { 'identical' }), $best.current, $best.baseline, (100 * $slowdown))
    ($different.Count -eq 0) -and ($slowdown -le $Tolerance)
}

New-Item -ItemType Directory -Force $work | Out-Null
Write-Host "Building the baseline ($Baseline) and the working tree..."
$baselineExe = @(Get-BaselineExe $Baseline)[-1]
$currentExe = @(Build-Cli $repo (Join-Path $work 'current'))[-1]
$corpus = New-SmokeCorpus
dotnet build-server shutdown *> $null

$passed = $true
$compared = 0
foreach ($device in $Devices) {
    if ($device -eq 'gpu' -and -not (Test-GpuUsable $baselineExe $corpus)) {
        Write-Host 'The baseline finds no usable GPU on this machine; the GPU check is skipped.'
        continue
    }
    Write-Host "Running on $device..."
    $passed = (Test-Device $device $baselineExe $currentExe $corpus) -and $passed
    $compared++
}
if ($compared -eq 0) {
    Write-Host 'FAIL: nothing was compared.'
    exit 1
}
if ($passed) {
    Write-Host 'PASS'
    exit 0
}
Write-Host "FAIL (logs and transcripts in $work)"
exit 1
