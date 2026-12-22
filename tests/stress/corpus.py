"""
Ground-truth meeting corpus built from Windows' built-in TTS voices.

David plays "You" (the microphone track), Zira plays "Remote" (system audio /
loopback track), exactly the two sources the real capture keeps separate.
Everything here is text we wrote, so word error rate and speaker attribution
can be measured for real -- the recordings in your history have no reference.
"""

import json
import os
import subprocess
import wave

import numpy as np

SR = 16000
HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "corpus")

YOU, REMOTE = "You", "Remote"
VOICE = {YOU: "Microsoft David Desktop", REMOTE: "Microsoft Zira Desktop"}

# (speaker, text). No digits, so WER isn't polluted by "42" vs "forty two".
DIALOGUE = [
    (REMOTE, "Good morning everyone, thanks for joining the call today."),
    (REMOTE, "Let's start with the budget review for the third quarter."),
    (YOU,    "Yes."),
    (REMOTE, "Sarah from the Nairobi office will present the product roadmap on Thursday."),
    (YOU,    "Sounds good to me, I have a couple of questions about the timeline."),
    (REMOTE, "Please go ahead, we have plenty of time before the next meeting."),
    (YOU,    "Can you repeat the deadline for the migration of the billing service?"),
    (REMOTE, "The deadline is the end of next month, and the engineering team is confident."),
    (YOU,    "Okay."),
    (YOU,    "I will update the Kubernetes configuration and send the pull request tonight."),
    (REMOTE, "Perfect, then we can ship the release candidate on Friday morning."),
    (REMOTE, "Any other business before we wrap up?"),
    (YOU,    "No."),
    (REMOTE, "Great, thank you all, have a wonderful afternoon."),
]

# (speaker, spoken text, [regexes that must appear in the transcript])
FACTS = [
    (REMOTE, "The marketing spend was forty two thousand five hundred dollars.",
     [r"42[, ]?500|forty[- ]two thousand,? five hundred"]),
    (YOU,    "Please call Doctor Wanjiru Kamau on zero seven one two three four five six seven eight.",
     [r"wanjiru|wangiru|wanjuru", r"kamau|kamao", r"0\W?7\W?1\W?2\W?3\W?4\W?5\W?6\W?7\W?8|zero seven one two"]),
    (REMOTE, "The new endpoint is version two point one and it launches on November twenty ninth.",
     [r"2\.1|two point one", r"29|twenty[- ]ninth"]),
]

SHORT_REPLIES = {"yes": "Yes.", "okay": "Okay.", "no": "No."}

_PS = r"""
param($Json, $OutDir)
Add-Type -AssemblyName System.Speech
$items = Get-Content $Json -Raw | ConvertFrom-Json
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono)
foreach ($it in $items) {
  $s.SelectVoice($it.voice)
  $s.SetOutputToWaveFile((Join-Path $OutDir ($it.id + '.wav')), $fmt)
  $s.Speak($it.text)
  $s.SetOutputToNull()
}
"""


def _read_wav(path):
    with wave.open(path) as w:
        assert w.getframerate() == SR and w.getnchannels() == 1
        raw = w.readframes(w.getnframes())
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def _write_wav(path, audio):
    pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


def synth_lines():
    """Render every distinct line once (cached on disk). Returns {id: audio}."""
    os.makedirs(CACHE, exist_ok=True)
    items = []
    for i, (spk, text) in enumerate(DIALOGUE):
        items.append({"id": f"d{i:02d}", "voice": VOICE[spk], "text": text})
    for i, (spk, text, _) in enumerate(FACTS):
        items.append({"id": f"f{i:02d}", "voice": VOICE[spk], "text": text})
    todo = [it for it in items if not os.path.exists(os.path.join(CACHE, it["id"] + ".wav"))]
    if todo:
        jpath = os.path.join(CACHE, "_items.json")
        with open(jpath, "w", encoding="utf-8") as f:
            json.dump(todo, f)
        ps1 = os.path.join(CACHE, "_tts.ps1")
        with open(ps1, "w", encoding="utf-8") as f:
            f.write(_PS)
        subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", ps1,
                        "-Json", jpath, "-OutDir", CACHE], check=True)
    return {it["id"]: _read_wav(os.path.join(CACHE, it["id"] + ".wav")) for it in items}


def normalise_level(x, target_rms=0.08):
    """Give every voice the same active-speech loudness (TTS levels differ)."""
    act = x[np.abs(x) > 0.01]
    rms = float(np.sqrt(np.mean(act ** 2))) if len(act) else 1.0
    return x * (target_rms / max(rms, 1e-6))


def trim_silence(x, thr=0.02, pad_s=0.03):
    """Strip the quiet lead-in/tail TTS leaves on every clip."""
    idx = np.flatnonzero(np.abs(x) > thr)
    if not len(idx):
        return x
    pad = int(pad_s * SR)
    return x[max(0, idx[0] - pad): idx[-1] + pad]


def build_meeting(lines, gap_s=1.3, lead_s=1.0, tail_s=1.5, gap_jitter=0.5, seed=1):
    """Lay (speaker, text, audio) lines on a timeline.

    Returns (mic, loop, truth) where truth = [{speaker,text,start,end}] in seconds.
    """
    rng = np.random.default_rng(seed)
    t = lead_s
    placed = []
    for spk, text, audio in lines:
        a = normalise_level(audio)
        placed.append((spk, text, a, t))
        t += len(a) / SR + gap_s + float(rng.uniform(0, gap_jitter))
    total = int((t + tail_s) * SR)
    mic = np.zeros(total, dtype=np.float32)
    loop = np.zeros(total, dtype=np.float32)
    truth = []
    for spk, text, a, start in placed:
        i = int(start * SR)
        (mic if spk == YOU else loop)[i:i + len(a)] += a
        truth.append({"speaker": spk, "text": text, "start": start, "end": start + len(a) / SR})
    return mic, loop, truth


def dialogue_lines(audio):
    return [(s, t, audio[f"d{i:02d}"]) for i, (s, t) in enumerate(DIALOGUE)]


def facts_lines(audio):
    return [(s, t, audio[f"f{i:02d}"]) for i, (s, t, _) in enumerate(FACTS)]
