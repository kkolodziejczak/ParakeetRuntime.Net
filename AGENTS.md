# ParakeetRuntime.Net agent guide

Repository-specific guidance. Inspect the current code and scripts before acting on it.

## Project shape

| Path | Purpose |
| --- | --- |
| `ParakeetRuntime.Net.slnx` | The solution. |
| `src/ParakeetRuntime.Net` | The engine library, packed as the `ParakeetRuntime.Net` NuGet package. Plain `net10.0`, marked Windows-only. One folder and namespace per feature: `Transcription` (with `ModelFile`, `Cpu` and `Gpu`), `AudioConversion`, `Recording`, `Models`. |
| `src/ParakeetRuntime.Net.Testing` | The `ParakeetRuntime.Net.Testing` package: `FakeSpeechModel`, `FakeSpeechEngine` and `FakeMicrophone` for apps' tests. It uses the library's internal WAV reader, so it depends on exactly the same version. |
| `src/ParakeetRuntime.Net.Cli` | `parakeet-runtime.exe`, published self-contained as one file: the user commands `transcribe`, `record`, `download` and `serve` in `Commands/`; the HTTP server on Kestrel, loopback only, in `Server/` (one class per route in `Controllers/`, the upload reading in `Transcriptions/`, the reply records and model state in `Models/`, and in `Views/` the embedded `Page.html` served at `/`, whose script hash `Page.cs` puts in the Content-Security-Policy); and the benchmarks in `Benchmarks/` (`--corpus`, `--list-gpus`, `--cpu-bench`, `--gemm-bench`, `--session-memory`). |
| `tests/ParakeetRuntime.Net.Tests` | xUnit tests in the same feature folders: kernels, GGUF reading, GPU kernels (skipped without a GPU), the fakes, and the real model (skipped when it isn't installed). The skip conditions are in `Conditions/`. |
| `scripts/Test-Smoke.ps1` | The quick check after an engine change: same transcripts and speed as a baseline build, on the acceptance clips. |
| `scripts/Run-Matrix.ps1` | The full speed matrix against NeMo-Speech.cpp, one run at a time, through `parakeet-runtime.exe --corpus`. |
| `scripts/Build-Release.ps1` | Builds the unsigned release files into `artifacts\release\<version>`. |
| `scripts/Test-ReleaseArtifacts.ps1` | Checks those files, and their signatures when given a thumbprint. |
| `scripts/acceptance/` | The acceptance run for a release build (`Start-Acceptance.ps1`), its checks tool on Playwright (`AcceptanceChecks/`, outside the solution), and eight FLEURS clips (the only audio in the repository). |
| `Directory.Build.props` | Shared settings: target framework, version, embedded PDBs, package metadata. |

The library has no Windows SDK projection: the engine reaches Windows only through P/Invoke into
`d3d12.dll`, `dxgi.dll`, `d3dcompiler_47.dll`, `kernel32.dll` and `ole32.dll`, which every supported Windows
ships. Keep it that way, so that any `net10.0` application can reference the package.

## The engine

- The public API is one interface per feature with its implementation: `ISpeechModel` and
  `SpeechModel` with `SpeechModelFile` (`Models`), `ISpeechEngine` and `SpeechEngine` with
  `SpeechEngineOptions` (`Transcription`), and `IMicrophone`, `IMicrophoneRecording`, `Microphone`,
  `MicrophoneRecording` and `MicrophoneDevice` (`Recording`); everything else in the engine is
  internal. Design a change to it before making more types public, and change the fakes in
  `ParakeetRuntime.Net.Testing` with it.
- Every method, in the library, the CLI, the testing package and the tests, stays at cyclomatic
  complexity 6 or less: CA1502 fails the build above that (`CodeMetricsConfig.txt`, an error in
  `.editorconfig`). Split a method instead of raising the limit.
- Keep the shaders as embedded resources and the attribution to NeMo-Speech.cpp. Port more of
  NeMo-Speech.cpp only with an update to [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).
- `SpeechModel.Default()` keeps the model in `%LOCALAPPDATA%\ParakeetRuntime\models`. The tests
  that need the real model look for it there.

### Engine documentation

- [docs/model-and-decoding.md](docs/model-and-decoding.md): GGUF reading, Q8_0 blocks, the mel front end, encoder, TDT decoding, model install.
- [docs/cpu-kernels.md](docs/cpu-kernels.md): the int8 CPU paths, quantization, threads and the thread budget.
- [docs/gpu-path.md](docs/gpu-path.md): the Direct3D 12 host side: adapters, pipelines, buffers, the Q8 GEMM tiles, driver caveats.
- [docs/gpu-shaders.md](docs/gpu-shaders.md): what every shader entry point computes, its layouts and invariants.
- [docs/microphone.md](docs/microphone.md): WASAPI capture into memory, its thread, cap, timeouts and errors.
- [docs/benchmarks-howto.md](docs/benchmarks-howto.md) and [docs/benchmarks.md](docs/benchmarks.md): how to measure, and every measurement so far.
- [docs/ideas.md](docs/ideas.md): performance ideas not built yet, with what is known and how to prove them.

### Owner's rules for the engine code

- No comments in code: a reason goes into a name, and hardware-specific behaviour becomes a named
  method or constant. License and attribution headers stay.
- Facts that hold on every machine and don't change (for example the ggml Q8_0 quantize contract
  or the model format) go into `docs/`.
- Measured values go into `docs/benchmarks.md`, which is append-only and dated: date, machine,
  commit and numbers, never edited afterwards.

### Open follow-ups

- Tiered JIT: the hot CPU code is marked `AggressiveOptimization` (see
  [docs/cpu-kernels.md](docs/cpu-kernels.md)). Mark every new hot method or lambda the same way,
  and still A/B kernels with `DOTNET_TieredCompilation=0`.
- Performance ideas not built yet, including the positions-table walk in the attention scores, are
  in [docs/ideas.md](docs/ideas.md).
- Other platforms (decided 2026-11-24: v1 stays Windows-only): the cheap first step is CPU
  transcription and WAV on Linux x64. `ThreadBudget` calls `GetSystemCpuSetInformation` without an
  `OperatingSystem.IsWindows()` guard; guard it, drop the assembly's Windows-only mark for that path,
  and add a Linux CI job. The GPU (Direct3D 12) and microphone (WASAPI) stay Windows-only.
- Benchmarks: pin 4 P-cores (`--affinity C03` on the owner's Core Ultra 7 270K Plus) and run one at
  a time. The CPU has no AVX-512.

## Verification

```powershell
dotnet test ParakeetRuntime.Net.slnx --configuration Release
.\scripts\Build-Release.ps1 -Version 0.0.0
.\scripts\Test-ReleaseArtifacts.ps1 -Version 0.0.0
```

- CI (`.github/workflows/ci.yml`) runs all three on every pull request and push to `master`.
- Hosted runners have no GPU. GPU tests must skip cleanly there and run on a local machine.
- Every engine change compares transcripts against the reference output and states the speed
  before and after, measured on the same machine, model and audio. `scripts/Test-Smoke.ps1` does
  both in a few minutes against `origin/master` (see
  [docs/benchmarks-howto.md](docs/benchmarks-howto.md#smoke-check)); run it after each step, and the
  full matrix only after the change lands on `master`.

## Data and claims

- Never commit models, recordings, or transcripts of real speech. Test audio is synthetic or from
  a public set (for example FLEURS) whose license allows it.
- Every speed or accuracy figure in a document names its machine, model, audio, and date.
- The table against NeMo-Speech.cpp in [README.md](README.md) and its shorter copy in the package
  readme [src/ParakeetRuntime.Net/README.md](src/ParakeetRuntime.Net/README.md) have rows for the
  owner's laptop and desktop. After an engine change lands on `master`, re-run
  `scripts/Run-Matrix.ps1` on the machine you are working on (and the load harness, for the load
  column), update that machine's rows and their measurement dates and `master` commit in both
  readmes, and add the run to `docs/benchmarks.md`. The other
  machine's rows stay as they are until someone works there; the commit line shows how old they are.

## Documentation boundaries

- [README.md](README.md) is the front page, for users and agents: what it is, a code sample, why,
  the table against NeMo-Speech.cpp, a quick start, links into `docs/`, license. Keep it short;
  details go into `docs/` ([library.md](docs/library.md), [app.md](docs/app.md),
  [speech-model.md](docs/speech-model.md), [how-it-works.md](docs/how-it-works.md)). Its links are
  absolute, because the release zip ships it.
- [src/ParakeetRuntime.Net/README.md](src/ParakeetRuntime.Net/README.md) is the NuGet package's
  readme, for developers using the library: install, the sample, how to use the engine, speed,
  requirements. Plain CommonMark with absolute links and no images: nuget.org renders no HTML
  and blocks images from many hosts.
- Write or reword these public pages with the `public-docs` skill when it is available.
- [CONTRIBUTING.md](CONTRIBUTING.md) is for contributors: setup, commands, pull requests.
- Release mechanics and repository internals stay in this file.

## Releasing (maintainer only)

1. Run `.\scripts\acceptance\Start-Acceptance.ps1 -Version X.Y.Z` (see its
   [README](scripts/acceptance/README.md)); every step must pass. It decides every verdict itself; only
   steps 1.1 and 1.2 need the owner, to read two sentences aloud. Start it for them in its own window like
   the approval script below, then read `artifacts\acceptance\X.Y.Z\results-*.md`. To check a fix, re-run
   with `-NoSpeech` yourself; it never prints the tag command, so the release still needs one full run in the
   owner's window in which every step passes.
2. Add `.github/release-notes/vX.Y.Z.md` (see the [README there](.github/release-notes/README.md))
   on `master`.
3. Push the tag `vX.Y.Z`. `release.yml` tests and builds, then waits for signing.
4. Run `gh release-signing approve -Tag vX.Y.Z` and type the SimplySign phone code. The signing
   job (in [gh-release-signing](https://github.com/kkolodziejczak/gh-release-signing)) signs
   `parakeet-runtime.exe`, `ParakeetRuntime.Net.dll` and `ParakeetRuntime.Net.Testing.dll` inside
   their packages, and both packages, all in one approval.
5. Review the draft release, then publish it. `publish-nuget.yml` pushes both signed packages to
   nuget.org, the library first.

A manual run of `release.yml` from a branch builds unsigned test files and never signs or
releases.

### Starting the approval for the owner

<!-- Shared with every repository that signs through gh-release-signing; keep it identical to the
     copy in that repository's README ("Instructions for agents"). -->
When a run waits for signing, start the approval script for the owner instead of asking them to
run it. Open it in its own window, from this repository's folder, so the owner can answer it:

```powershell
Start-Process powershell.exe -WorkingDirectory (Get-Location) -ArgumentList '-NoExit', '-Command', 'gh release-signing approve -Tag vX.Y.Z'
```

- Pass `-RunId <id>` after a rerun, and `-Workflow <file>` when the calling workflow is not
  `release.yml`.
- If `gh extension list` does not show `release-signing`, run `Approve-ReleaseSigning.ps1` from a
  local clone of gh-release-signing instead (`-NoExit -ExecutionPolicy Bypass -File <path> …`),
  still with this repository's folder as the working directory.
- Never answer its prompts or type the code yourself. Tell the owner the window is open, then wait
  for the run to finish in the background and report its result.

### One-time setup

- The `code-signing` environment (owner as required reviewer; `v*.*.*` tags and `master`) needs
  the secrets `CERTUM_EMAIL` and `MAILBOX_TOKEN`, and this repository must be on that token's
  access list. See the gh-release-signing README.
- `publish-nuget.yml` pushes through nuget.org trusted publishing, so no API key is stored. On
  nuget.org, add a trusted publishing policy (Repository owner `kkolodziejczak`, Repository
  `ParakeetRuntime.Net`, Workflow file `publish-nuget.yml`, Environment empty, scope "Push new
  packages and package versions", package glob `ParakeetRuntime.Net*`). The workflow logs in as the
  nuget.org user `kkolodziejczak`, which owns that policy (set up on 2026-11-22). The glob must
  match every package ID exactly or with a wildcard: with `ParakeetRuntime` the login worked but the
  push got 403 (the first v0.5.0 publish, 2026-11-27). It was `ParakeetRuntime.Net` until 0.6.0
  added `ParakeetRuntime.Net.Testing`, which that glob does not match.
- nuget.org accepts a signed package only after its certificate is registered on the account:
  export the public certificate (`.cer`) from a signed `parakeet-runtime.exe` and upload it in the
  nuget.org account settings. Repeat after each yearly certificate renewal.

## Conventions

- Pin package and GitHub Action versions (Actions by SHA with a version comment); dependabot
  updates the Actions weekly. The one deliberate exception is `gh-release-signing`'s `sign.yml@main`:
  the owner's yearly certificate renewal reaches every repository through that branch.
- Keep nullable reference types on and resolve warnings instead of suppressing them.
