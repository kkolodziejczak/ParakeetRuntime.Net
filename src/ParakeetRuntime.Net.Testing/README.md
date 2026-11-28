# ParakeetRuntime.Net.Testing

Test fakes for apps built on [ParakeetRuntime.Net](https://www.nuget.org/packages/ParakeetRuntime.Net). `FakeSpeechModel`, `FakeSpeechEngine`, and `FakeMicrophone` implement the library's interfaces so your tests run without downloading the 714 MB model or needing a GPU or microphone.

```powershell
dotnet add package ParakeetRuntime.Net.Testing
```

## Example

Write your app against the interfaces:

```csharp
using ParakeetRuntime.Net.Models;
using ParakeetRuntime.Net.Recording;

public sealed class Dictation(ISpeechModel model, IMicrophone microphone)
{
    public async Task<string> TakeNoteAsync(CancellationToken cancellationToken)
    {
        await model.EnsureInstalledAsync(cancellationToken: cancellationToken);
        using var engine = await model.LoadAsync(cancellationToken: cancellationToken);
        using var recording = microphone.StartRecording();
        return await engine.TranscribeAsync(recording.Stop(), cancellationToken);
    }
}
```

Then pass the fakes in your test:

```csharp
using ParakeetRuntime.Net.Testing;

var model = new FakeSpeechModel { IsInstalled = false, Otherwise = "Buy milk." };
var microphone = new FakeMicrophone(recorded: new float[16000]);

var note = await new Dictation(model, microphone).TakeNoteAsync(CancellationToken.None);

Assert.Equal("Buy milk.", note);
Assert.True(model.IsInstalled);
Assert.Equal(16000, model.LoadedEngines[0].Requests[0].Samples16KhzMono.Length);
```

## Writing tests

Say your app shows a progress bar while the model downloads. By default `FakeSpeechModel` starts with `IsInstalled = true` so other tests don't have to install it first; flip it to `false` when you want to test setup. While it's uninstalled, `LoadAsync` throws `FileNotFoundException`. `EnsureInstalledAsync` marks it installed and reports `0.5` and `1` (or a single `1` if it was already installed). `InstallFromFileAsync` works on any existing file on disk and skips the hash check, so a small temp file is enough.

When your app transcribes WAV files, pass a dictionary of file names and expected text to `FakeSpeechModel` or `FakeSpeechEngine`. A plain file name like `"hello.wav"` matches in any folder, while a key with a folder matches that full path. Anything else, including raw samples and non-file streams, gets `Otherwise`, and empty audio gets an empty string. WAV files and streams still go through `ParakeetRuntime.Net`'s real WAV reader, so anything the real engine refuses fails in your tests too.

Sometimes you want to check what your UI does while a transcription is running, or what happens if the user cancels or starts a second one. Like the real engine, `FakeSpeechEngine` answers one call at a time, so a second call waits its turn. Call `HoldTranscriptions()` before running your code, wait for the call to arrive with `WaitForRequestsAsync()`, check your busy state or cancel the token, and call `ReleaseTranscriptions()` when you're done.

When you need a step to fail, set `InstallFailure` or `LoadFailure` on the model, or `TranscribeFailure` on the engine; a failing transcription still shows up in `Requests` if WAV reading succeeded. On the microphone side, `FakeMicrophone.NoDevice()` and `FakeMicrophone.Failing(exception)` fail in `StartRecording()`, while `FakeMicrophone.UnpluggedWhileRecording()` fails in `Stop()`, like Windows does.

If your app cares whether the engine landed on a GPU, set `HasGpu = true` on `FakeSpeechModel`. `LoadAsync` then hands back a fake engine with `IsUsingGpu = true` whenever `SpeechEngineOptions.UseGpu` is true and `GpuNameContains` matches `GpuName` (which defaults to `"Fake GPU"`).

When you test recording limits or inspect recordings afterward, `FakeMicrophone` trims the 16 kHz mono samples from its constructor to the `longest` duration your app asked for (10 minutes by default) and keeps each recording in `Recordings`. Everything else on the fakes, like `IsDisposed` or a recording's `Level` and `Duration`, is covered in IntelliSense.

We call `ParakeetRuntime.Net`'s internal WAV reader from the fakes, so this package depends on the exact same version of `ParakeetRuntime.Net`; update both together. See [Using the library](https://github.com/kkolodziejczak/ParakeetRuntime.Net/blob/master/docs/library.md) for the main library's options and lifecycle.

## License

[MIT](https://github.com/kkolodziejczak/ParakeetRuntime.Net/blob/master/LICENSE).
