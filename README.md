# Local Meet Transcriber

A free, fully offline voice tool for Windows, in two parts:

- **Meetings** — captures system audio (what you hear) and your microphone **as
  two separate sources**, transcribes with a local
  [faster-whisper](https://github.com/SYSTRAN/faster-whisper) model, and shows
  the conversation as **You** and **Remote**.
- **Dictation** — the [Handy](https://github.com/cjpais/Handy) workflow: press a
  hotkey, speak, and the text is typed into whatever app you're in. Runs
  [Parakeet](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) (fast) or any
  Whisper model.

No account, no upload, no cloud API.

Built for therapists, coaches, and anyone who needs a private record of a
call: audio and transcripts never leave your machine.

![Live recording](docs/live.png)

| | |
|---|---|
| ![Record](docs/record.png) | ![Library](docs/library-detail.png) |

## Dictation (a Handy replacement)

Press your hotkey, talk, release — the text appears at the cursor, in any app.

- **Same controls as Handy**: *hold or tap* (hold to talk, or tap once to start
  and tap again to stop, with an adjustable threshold), *hold only*, or
  *press / press*. **Modifier-only hotkeys work** (e.g. `Ctrl+Shift`); pressing a
  different key with them (Ctrl+Shift+T) cancels quietly instead of dictating.
  `Esc` cancels.
- **Paste like Handy**: Ctrl+V, Ctrl+Shift+V (terminals), or type it out; your
  clipboard is put back afterwards, an image on the clipboard is never
  destroyed, and the paste waits until you've let go of the hotkey so it can't
  turn into Ctrl+Shift+V.
- **Clean-up**: “um”/“uh” removal, **My words** (names and jargon are corrected
  to your spelling), optional trailing space.
- **A recording pill** (bottom/top/hidden) with a live waveform and **words as
  you speak**; it never takes focus, so the paste still lands where you were
  typing.
- **Engines**: **Parakeet v3** — about 0.6 s for a spoken sentence on a laptop
  CPU, auto-detects the language (25 European languages) — or **Whisper**
  (Tiny/Base/Small/Medium/Turbo/Large v3, 99 languages — use it for Swahili, Arabic, etc.).
- **History** in the Library (Dictations filter, copy button), kept separately
  from meetings so a day of dictating never pushes a meeting out.
- **Import from Handy**: Settings → Dictation → one click brings over your
  hotkey, hold/tap behaviour, paste options, words, overlay choice and your
  saved dictations (with their audio). Safe to run twice; API keys are never read.

| Dictating a spoken sentence (this laptop CPU) | Latency | Word error rate |
|---|---|---|
| Whisper Tiny | 0.69 s | 3.5% |
| Whisper Base | 1.15 s | 2.1% |
| Whisper Small | 3.96 s | 1.4% |
| **Parakeet v3** | **0.64 s** | 2.8% |

(`tests/stress/engine_bench.py`, clean TTS speech. Whisper Small is the right
choice for meetings but too slow to wait for after every phrase.)

![Dictation settings](docs/dictation.png)

**Limits.** In the default mode the microphone is opened when you press the key,
so the first ~0.2 s is not captured — turn on *Keep the microphone open* to avoid
that (Windows then shows the mic as in use). Windows won't let a normal app
type into an **administrator** window; run this app as administrator for those.
Handy's own streaming model is a private GGUF format this app can't load;
Parakeet v3 is the equivalent. Parakeet needs a one-time ~650 MB download (until
then Whisper Base is used). **Quit Handy before switching** — with the same
hotkey, both apps would type every dictation.

## Features

- **See who spoke.** Because your mic and the call audio are captured
  separately, every line is labelled **You** or **Remote** (exports included),
  and quick replies that start under a second after the other person stops
  still get their own line and the right label.
- **Both sides visible while recording.** Live level meters for You and Remote
  make a dead side obvious while it is happening — the classic "the other
  person's audio never recorded" failure.
- **One global hotkey** (`Ctrl+Alt+R` by default) starts/stops from anywhere.
  It uses your saved default accuracy and language. A **modifier-only** hotkey
  such as `Ctrl+Alt` also works: it fires when you let go, and only if no other key
  was pressed with it — so typing `@` or `€` with AltGr (which is Ctrl+Alt on many
  keyboard layouts) never starts a recording.
- **Runs in the background:** system tray, optional launch at Windows startup.
- **Library** with search, day grouping, playback that follows the transcript,
  click-a-line-to-seek, in-transcript search with match count, a You/Remote
  filter, and export to **.txt, .md, .srt, .wav**.
- **Improve accuracy after the call.** Record live with *Accurate*, then re-run
  the saved audio with the *Best* (Turbo) model from the Library. Speaker
  labels carry over.
- **Upload a file** (drag & drop) — audio or video, transcribed on this PC and
  then deleted.
- **100% local.** The only network use is a one-time model download if you
  choose the Turbo model.

## Install

Download the latest `MeetTranscriber_Setup.exe` from
[Releases](../../releases/latest), run it, and launch
**Local Meet Transcriber** from the Start Menu.

Windows SmartScreen may warn that the app is from an "unknown publisher" —
that's expected for an independently published tool with no commercial code
signing certificate. Click **More info → Run anyway** if you trust the
source.

## Accuracy choices

| Choice | Model | Use it for |
|---|---|---|
| Fast | Tiny | Quick drafts |
| Balanced | Base | Clear, close audio |
| **Accurate** (recommended) | Small | Live meetings |
| Best | Turbo | Uploaded files, and re-running a recording after the call. Measured at 0.5–0.7× real time on a 15 W laptop CPU, so it can't keep up live. ~1.6 GB one-time download. |

*Reduce background noise* is **off by default**: in testing it made accuracy
worse on white-noise recordings (see below). Turn it on only for a very hissy
recording.

## What changed in 1.1 — and how it was tested

1.1 was driven by a failure-mode stress suite, not by guesses. It builds a
meeting from text we wrote (two Windows TTS voices on separate mic /
system-audio tracks) and runs it through the same code the app runs, so word
error rate (WER) and speaker labels are measured against ground truth.

| Failure mode (measured) | 1.0 | 1.1 |
|---|---|---|
| Remote side 30 dB too quiet | **68.3% WER** — every Remote word lost | **0.0%** |
| Short replies ("Yes." "Okay." "No.") kept | 2/3 on a clean call; **0/3** in every noisy test | **3/3** on a clean call and at 10 dB noise |
| Replies starting within 0.6 s of the other person: speech labelled to the right speaker | 67–77% | **over 99%** |
| Phantom phrases on non-speech (60 s of mains hum + clicks) | 26, at 1.4× real-time load | **0** |
| Words invented from silence / noise / hum / music | 0 | 0 |
| Clean two-party call, WER | 0.8% | **0.0%** |
| White-noise WER at 10 / 5 / 0 dB: "Clean audio" on (1.0 default) vs off (1.1 default) | 6.5 / 15.4 / 53.7% | **4.1 / 9.8 / 37.4%** |
| Catching up on 4 queued phrases | 49.6 s | **21.4 s** (2.3×), same WER and labels |
| Transcribing a file (4 min of real recording) | 111 s | **62 s** |

**Where 1.1 is not better.** In steady noise the plain word error rate is
roughly a wash with 1.0 — within 1–2 words in 122 at 5 dB and 0 dB white noise
and 10 dB pink noise, and 1.0 was ahead with three competing talkers at 10 dB
(6.5% vs 13.8%). That is because 1.0's VAD mistook noise for continuous speech
and fed Whisper long 24-second blocks, which gives it more context — at the cost
of losing every short reply, merging speakers, and burning CPU on phantom
phrases. 1.1 trades a little steady-noise WER for correct structure.
At 0 dB SNR the You/Remote label also becomes unreliable (75–85% right).

Full tables: [`tests/stress/REPORT.md`](tests/stress/REPORT.md).

### Known limits (measured, not hidden)

- **Competing talkers** (people chatting near your mic) at about 5 dB below the
  meeting audio defeats Whisper: WER of roughly 80% in the test. There is no
  source separation. Use a headset mic.
- **Both people talking at once**: only the louder voice is reliably
  transcribed (about two thirds of the words in the test). Both sides are captured, but
  one transcript pass per phrase can't untangle two voices.
- **Languages other than English** could not be scored (the test voices are
  English). Swahili, Arabic, etc. rely on Whisper's own multilingual quality.
- Turbo needs a one-time download and is slower than real time on CPU-only
  machines.

## Privacy & consent — please read

This app records **system audio and your microphone**, which means it can
capture everything said in a meeting or call, including the other
participant(s). Recording a conversation without the knowledge or consent
of everyone on the call is **illegal in many places** (for example, several
U.S. states require all-party consent). You are responsible for getting
consent before recording. This tool only runs what you point it at —
nothing is transcribed or saved without you starting a recording.

## Building from source

```bash
pip install -r requirements.txt
python build_tools/download_models.py   # fetches the bundled Whisper models
python main.py
```

To build the installer yourself:

```bash
python -m PyInstaller build_tools/MeetTranscriber.spec --noconfirm
iscc build_tools/installer.iss
```

## Tests

```bash
python -m unittest tests.test_core tests.test_dictation -v   # 77 fast tests, no model or audio hardware
python tests/paste_live.py                     # real paste into a window it owns (clipboard, unicode, held modifiers)
python tests/dictation_live.py                 # real Parakeet + paste end to end, with a TTS voice as the microphone
python tests/overlay_live.py                   # shows the pill, checks it never steals focus
python tests/stress/engine_bench.py            # Whisper vs Parakeet latency and accuracy
python tests/ui/qa_ui.py                       # drives every screen in headless Chrome (?demo= mode)
python tests/stress/run_stress.py              # ~40 min: accuracy under noise, overlap, quiet audio, hallucination
python tests/stress/report.py                  # -> tests/stress/REPORT.md
python tests/stress/turn_taking.py             # fast turn-taking labelling, no model needed
python tests/stress/file_mode_bench.py         # sequential vs batched file decoding
```

Open the UI without a microphone: `templates/index.html?demo=live` (also
`demo=library`, `demo=detail`, `demo=settings`, `demo=file`, `demo=done`) when
served from any static server.

## License

See [LICENSE](LICENSE). Bundled third-party components (faster-whisper,
CTranslate2, Silero VAD, PyAudioWPatch, etc.) retain their own licenses.
