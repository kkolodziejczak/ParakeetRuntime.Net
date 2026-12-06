# Release acceptance

Before a version is tagged, `Start-Acceptance.ps1` checks the release build the way a user meets it: the
microphone, the exe's commands, the HTTP server, the page in Edge and Firefox, the device choice and the package
in a new app.

```powershell
.\scripts\acceptance\Start-Acceptance.ps1 -Version 0.6.0
```

It builds the release files for that version and the checks tool in `AcceptanceChecks\`, makes its test files, and
runs every step on its own. Only steps 1.1 and 1.2 need a person: they show a sentence to read aloud (one English,
one Polish) and wait for Enter. Every verdict is decided by a check, not by eye, and goes with its evidence to
`artifacts\acceptance\<version>\results-<time>.md`. `-From 3.1` starts at a step, `-SkipBuild` reuses the release
files already built, `-NoSpeech` skips 1.1 and 1.2 for a run nobody watches, and `-PrepareOnly` builds and stops.

| Steps | How they are checked |
| --- | --- |
| 1.1, 1.2 | You read a sentence aloud; the transcript must match it within 40% word errors. 1.1 reads a FLEURS sentence; 1.2 reads an everyday Polish one that is easy to say and must come back with its Polish letters. |
| 1.3, 1.5 | Every capture endpoint, virtual microphones included, is hidden from Windows during, or before, a recording (the same switch as disabling it in Sound settings) and shown again a few seconds later. An app using one, such as a call, loses it meanwhile. |
| 1.4 | The "Let desktop apps access your microphone" switch in Settings is turned off and on through UI Automation. |
| 1.6 | A 3-second recording must succeed (what the room said is only logged), and 10 s of digital silence must give at most 3 words. |
| 2.x, 3.x, 5.x | Exit codes, messages and transcripts against the reference texts in `audio\clips.tsv`; the 6-minute file must come back with at most 1% word errors, so no sentence is missing. |
| 2.7, 3.6 | The tool sends Ctrl+C to the exe's own console. |
| 4.1 | A browser window titled "Parakeet Runtime" must appear after a plain start and not after `--no-browser`. The page stays open in your default browser; close that tab afterwards. |
| 4.2–4.10 | Playwright drives Edge, then Firefox (downloaded once into `%LOCALAPPDATA%\ms-playwright`), headless. |
| 5.2 | A new console app in its own folder, with its own package cache, gets the package; its SHA-256 must match the one in the release folder. |

Everything it changes is put back, also on Ctrl+C: the models folder it moves aside (a test download of the model
is deleted), the microphones and their defaults, the privacy switch as it was, and every process it starts. What
the microphones and the switch were is kept in `%LOCALAPPDATA%\ParakeetRuntime.Acceptance`, so a run that was killed
is put right by the next one before it starts; only one run at a time is allowed. Steps 2.5 and 4.7 download the
model (714 MB each). It exits with 1 when a step fails, and prints the tag command only after a run in which every
step passed.

Before the run: an interactive Windows session (not a service or a remote job without a desktop), the model
installed (`parakeet-runtime download`), Edge, at least one microphone, nothing on port 5092, no Parakeet Runtime
tab open in a browser, and no `models.acceptance-aside` folder left from an earlier run.

Not checked: whether Windows Firewall asks anything (the server listening on 127.0.0.1 only, step 3.3, is why it
shouldn't), and the clipboard's contents in Firefox, which Playwright cannot read there (the button's "Copied" is
checked; Edge checks the contents). Steps 4.2, 4.10 and 5.1 count a GPU with less than 1 GB of its own memory as
integrated, while the engine skips adapters that share system memory; on a machine with an integrated GPU that has
1 GB or more of its own memory, they fail although the engine is right.

## Audio

`audio\` holds eight clips from the FLEURS dev set: six English (`en_us`) and two Polish (`pl_pl`), 16 kHz mono
16-bit. `audio\clips.tsv` gives each clip's original FLEURS file name and its reference text, which the checks
compare with what the engine writes. The 6-minute file and the bad files are made at run time in
`artifacts\acceptance\<version>\`.

FLEURS is © Google, released under [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/)
([dataset](https://huggingface.co/datasets/google/fleurs); Conneau et al., "FLEURS: Few-shot Learning Evaluation of
Universal Representations of Speech", 2022). The clips are unchanged copies.
