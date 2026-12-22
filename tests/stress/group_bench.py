"""
Backlog coalescing on real Whisper: one call per phrase vs phrases decoded together.

    python tests/stress/group_bench.py [--model small] [--group 4]
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import corpus as C        # noqa: E402
import harness as H       # noqa: E402
import pipeline as P      # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="small")
ap.add_argument("--group", type=int, default=4)
args = ap.parse_args()

from faster_whisper import WhisperModel   # noqa: E402
mp = os.path.join(os.path.dirname(os.path.dirname(HERE)), "models", f"faster-whisper-{args.model}")
model = WhisperModel(mp if os.path.isdir(mp) else args.model, device="cpu", compute_type="int8")
audio = C.synth_lines()
clips = [(s, t, C.trim_silence(a)) for s, t, a in C.dialogue_lines(audio)]
mic, loop, truth = C.build_meeting(clips, gap_s=0.9, gap_jitter=0.2, lead_s=0.5)

seg = P.Segmenter(H.make_vad("silero"), has_mic=True)
phrases = []
for f in H.make_frames(mic, loop):
    phrases += seg.push(f)
phrases += seg.flush()
print(f"{len(phrases)} phrases, {len(mic)/C.SR:.0f} s of audio, {len(truth)} true lines\n")


def score(rows, label, secs):
    d = H.score_dialogue(truth, rows)
    calls = rows[0].get("calls")
    print(f"{label:34s} {secs:6.1f}s  WER {d['wer']*100:5.1f}%  speaker acc {d['speaker_acc']*100 if d['speaker_acc'] is not None else float('nan'):5.1f}%  short replies {sum(d['short_reply_recall'].values())}/{len(d['short_reply_recall'])}  model calls {calls}")


# warm-up so neither side pays one-time init
model.transcribe(phrases[0].audio, language="en", beam_size=1)

rows, prev = [], ""
t = time.perf_counter()
for p in phrases:
    txt = P.transcribe_phrase(model, p.audio, language="en", prev_text=prev, speech_ratio=p.speech_ratio)
    prev = (prev + " " + txt).strip()
    rows.append({"start": p.start, "end": p.end, "speaker": p.speaker, "text": txt, "calls": len(phrases)})
score(rows, "one call per phrase", time.perf_counter() - t)

for g in (2, args.group):
    rows, prev, calls = [], "", 0
    t = time.perf_counter()
    for i in range(0, len(phrases), g):
        batch = phrases[i:i + g]
        for p, txt in P.transcribe_group(model, batch, language="en", prev_text=prev):
            prev = (prev + " " + txt).strip()
            rows.append({"start": p.start, "end": p.end, "speaker": p.speaker, "text": txt})
        calls += 1
    rows[0]["calls"] = calls
    score(rows, f"grouped x{g} (backlog catch-up)", time.perf_counter() - t)
