# ParakeetRuntime.Net.Testing

Fakes for testing an app that uses [ParakeetRuntime.Net](https://www.nuget.org/packages/ParakeetRuntime.Net):
`FakeSpeechModel`, `FakeSpeechEngine` and `FakeMicrophone` stand in for `ISpeechModel`, `ISpeechEngine` and
`IMicrophone`, so tests run without the 714 MB model, a GPU or a microphone.

```
dotnet add package ParakeetRuntime.Net.Testing
```

## Example

Your app depends on the interfaces:

```csharp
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

Your test gives it fakes:

```csharp
var model = new FakeSpeechModel { IsInstalled = false, Otherwise = "Buy milk." };
var microphone = new FakeMicrophone(recorded: new float[16000]);

var note = await new Dictation(model, microphone).TakeNoteAsync(CancellationToken.None);

Assert.Equal("Buy milk.", note);
Assert.True(model.IsInstalled);
Assert.Equal(16000, model.LoadedEngines[0].Requests[0].Samples16KhzMono.Length);
```

## What the fakes do

- `FakeSpeechModel` installs without downloading (it reports progress 0.5 and 1) and loads a
  `FakeSpeechEngine`. Loading fails with `FileNotFoundException` while it is not installed, as the real
  model does. `InstallFailure` and `LoadFailure` make those steps fail.
- `FakeSpeechEngine` answers from a dictionary of WAV files and their text; a key that is only a file name
  matches that name in any folder. Everything else gets `Otherwise`. WAV files and streams are read with the
  real engine's reader, so a file the real engine refuses fails here the same way. `Requests` lists what it
  was asked, and `TranscribeFailure` makes every transcription fail.
- `FakeMicrophone` returns the samples you give it. `NoDevice()`, `Failing(exception)` and
  `UnpluggedWhileRecording()` fail the way Windows does.

Use the same version as ParakeetRuntime.Net.

## License

MIT.
