# Changelog

## 1.1.0

Driven by a failure-mode stress suite (`tests/stress`) that scores the live
pipeline against text we wrote ourselves. Each fix below is tied to a measured
failure.

### Fixed
- **Quiet remote audio was thrown away.** An absolute level gate (0.004 RMS) ran
  after the VAD and discarded any phrase softer than about −48 dBFS, so a
  soft-spoken or low-volume remote side vanished entirely (68% WER in the test:
  every Remote word lost). The VAD decides what is speech; the gate now only
  skips digital silence, and auto-gain reaches 50× (was 8×).
- **The last sentence of a recording could be lost.** Pressing Stop dropped the
  phrase still being spoken, and finalising waited only 0.6 s for in-flight
  transcription (a phrase takes seconds). Stop now flushes the pending phrase and
  waits for the recogniser to finish everything queued.
- **Real "Okay." / "Yeah." / "Yes." / "No." replies were deleted** by a
  hallucination filter that dropped any lone filler word. They are now kept when
  Whisper is confident and the VAD heard real speech, and dropped only when it
  isn't (so "Thank you." on noise is still removed).
- **Fast turn-taking merged both speakers into one phrase.** A reply starting
  under 0.7 s after the other person stopped shared a phrase and a label with
  them (only 67–77% of speech correctly attributed at 0.2–0.6 s gaps). Phrases
  now cut when the dominant source changes for 240 ms (over 99% correct).
- **Hotkey/tray recordings ignored your settings** (always Small / auto-detect).
  They now use the saved default accuracy and language (Turbo falls back to
  Small, which is too slow live).
- `transcribe.py` (CLI) wrote to a hard-coded `C:/Users/monny/...` path.

### Changed
- **VAD: WebRTC → Silero VAD v6** (the ONNX model already bundled with
  faster-whisper; no new dependency). On non-speech input the old VAD created
  phantom phrases (26 on a mains-hum recording, at 1.4× real-time load); Silero
  created none on silence, white/pink noise, hum or music. WebRTC remains as a
  fallback.
- **"Clean audio" is now off by default and renamed "Reduce background noise".**
  Measured with it on, white-noise WER was 6.5 / 15.4 / 53.7% at 10 / 5 / 0 dB,
  against 4.1 / 9.8 / 37.4% with it off. Whisper is already trained on noise and
  spectral gating adds artifacts. (It helps slightly on pink noise at 0 dB, so
  the option stays.)
- Long non-stop speech now ends phrases at a 300 ms pause after 12 s, and cuts
  at the quietest point (never mid-word) at the 24 s cap, instead of a blind hard
  cut. Phrases line up with sentences, which improves timestamps and readability
  (no measurable WER change in the test).
- When recognition falls behind (quick back-and-forth), waiting phrases are
  decoded together in one Whisper call — Whisper pads every call to 30 s, so a
  1 s phrase costs about as much as a 25 s one. Word timestamps map words back to
  the right phrase, keeping times and You/Remote labels.
- Dependencies pinned: `faster-whisper>=1.2.1,<1.3` and `av<19` (faster-whisper
  1.2.1 fails on every file with PyAV 19).
- Installer version 1.1.0.

### Also changed
- File transcription: `condition_on_previous_text=False` — about 1.8× faster on a real
  4-minute recording (111 s → 62 s) with no measurable accuracy change, and no
  repetition loops. (faster-whisper's batched pipeline was tested and is no
  faster than this on that recording, so it was not adopted.)

### Added
- **Dictation (Handy replacement).** Hotkey → speak → text typed into the focused app.
  Hold-or-tap / hold / toggle with an adjustable threshold, modifier-only hotkeys
  (`Ctrl+Shift`) that cancel quietly when another key is pressed, `Esc` to cancel;
  paste via Ctrl+V / Ctrl+Shift+V / typing with the clipboard restored (and never
  destroyed if it holds an image); filler-word removal, custom words, trailing space;
  a no-focus recording pill with live words; History in the Library kept separate
  from meetings; idle model unload; and **Settings → Dictation → Import from Handy**
  (hotkey, behaviour, paste options, words, overlay, saved dictations + audio).
- **Modifier-only meeting hotkey** (e.g. `Ctrl+Alt`): fires on release and only if nothing else
  was pressed with it, so AltGr typing (Ctrl+Alt on many layouts) can't start a recording.
- **Whisper Medium and Large v3** engines (the sizes Handy offers) alongside Tiny/Base/Small/Turbo.
- A one-time tray notice when Handy is still running with dictation enabled (same hotkey = double typing).
- **Parakeet v3 engine** (onnx-asr, int8): ~0.64 s per spoken sentence vs ~3.96 s for
  Whisper Small on the same CPU, with auto language detection (25 European
  languages). Whisper stays for meetings and for every other language.
- **You / Remote labels** from the separately captured mic and system-audio
  sources (noise-floor corrected), in the live view, History, and exports
  (`.txt` paragraphs, `.srt` prefixes, new `.md`). Switch off in
  Settings → Transcription.
- **Live level meters** for You and Remote, with a warning when one side stays
  flat.
- **Improve accuracy** in the Library: re-run a saved recording with Turbo;
  speaker labels carry over by time overlap.
- **Turbo (Best)** model option, with a "downloading model" status instead of
  looking frozen. Disabled for live use.
- **Library:** search, day grouping, in-transcript search with match count,
  You/Remote filter, click-to-seek, follow-audio highlighting, Conversation /
  Timestamps views, copy, export menu.
- **New UI** (calm neutral palette, one accent, red only for recording; keyboard
  focus rings, reduced-motion support, light/dark/system theme, drag-and-drop
  upload). The window now notices a recording started by the global hotkey or
  tray while it is open.
- `?demo=` mode to exercise every screen without a microphone.

### Not better than 1.0
- Steady-noise WER is roughly equal to 1.0 (within 1–2 words in 122 at 5 dB and
  0 dB white noise and 10 dB pink); 1.0 was ahead with three competing talkers at
  10 dB (6.5% vs 13.8%) because its VAD merged everything into long 24 s blocks
  that gave Whisper more context — while losing every short reply, merging
  speakers, and burning CPU on phantom phrases.
- At 0 dB SNR the You/Remote label is only 75–85% right.

### Known limits
- Dictation: the first ~0.2 s after the key press is not captured unless *Keep the
  microphone open* is on; a normal app cannot type into an administrator window.
- Competing talkers near the mic (≈5 dB under the meeting audio): ~80% WER.
- Simultaneous speech: only the louder voice is reliably transcribed.
- Non-English accuracy not measured (English-only test voices).
