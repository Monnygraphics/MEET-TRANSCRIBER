"""
File-mode decoding strategies vs ground truth: sequential vs batched (faster-whisper's
BatchedInferencePipeline). A ~5 minute passage of known text is read by a TTS voice.

    python tests/stress/file_mode_bench.py [--model small]
"""
import argparse
import json
import os
import subprocess
import sys
import time
import wave

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import corpus as C   # noqa: E402
import harness as H  # noqa: E402

PARAS = [
 "Good morning everyone. Today I want to walk you through how our team handles a typical customer request from the moment it arrives until the moment it is closed. The process looks simple on paper, but there are several places where things can quietly go wrong, and most of what we have learned this year comes from those small failures.",
 "First, every request lands in a shared inbox. A coordinator reads it, decides whether it is a question, a complaint, or a feature suggestion, and tags it accordingly. We found that unclear tagging was responsible for almost a third of our delays, because a complaint that sits in the wrong queue can wait for days before anyone notices it.",
 "Second, we assign an owner. The owner is not necessarily the person who solves the problem, but the person who is responsible for making sure that it does get solved. This distinction matters. When nobody owns a request, everybody assumes someone else is looking at it, and the customer simply waits without any explanation.",
 "Third, we set an expectation. Within one working day, the owner writes back to the customer with a clear message explaining what we understood, what we will do next, and when they should hear from us again. Even when the answer is that we do not know yet, a honest message with a date attached is far better than silence.",
 "Next, let me talk about escalation. Some requests are urgent, such as a service outage or a billing error that affects many people at once. For these we have a separate channel, and anyone on the team can raise an alarm. The rule is that raising an alarm by mistake is always forgivable, while staying quiet about a real problem is not.",
 "We also review our work every Friday afternoon. We look at the requests that took longest, and we ask a single question about each one: what would have made this faster? The answers are often surprisingly practical, like adding a missing link to our documentation or agreeing on a shorter template for common replies.",
 "Over the past year this routine has reduced our average response time by more than half, and it has made the work calmer for everyone involved. People know what they are responsible for, customers know what to expect, and the occasional emergency no longer feels like a crisis because we have practiced how to handle it.",
 "Finally, a word about measurement. Numbers can be misleading if we are not careful. A fast reply that does not solve the problem is worse than a slower reply that does, so we track how often customers have to come back a second time. If that rate goes up, we slow down and fix the cause before we try to speed up again.",
 "To summarize, clear tagging, a named owner, an honest expectation, a fast path for emergencies, and a weekly review are the five habits that carry most of the weight. None of them is complicated, but together they turn a pile of messages into a dependable service. Thank you for listening, and I am happy to take questions.",
]
REF = " ".join(PARAS)


def synth():
    wav = os.path.join(C.CACHE, "long_passage.wav")
    if not os.path.exists(wav):
        os.makedirs(C.CACHE, exist_ok=True)
        items = [{"id": "long_passage", "voice": C.VOICE[C.REMOTE], "text": " ".join(PARAS)}]
        j = os.path.join(C.CACHE, "_long.json")
        json.dump(items, open(j, "w", encoding="utf-8"))
        ps1 = os.path.join(C.CACHE, "_tts.ps1")
        open(ps1, "w", encoding="utf-8").write(C._PS)
        subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", ps1, "-Json", j, "-OutDir", C.CACHE], check=True)
    return C._read_wav(wav)


ap = argparse.ArgumentParser()
ap.add_argument("--model", default="small")
args = ap.parse_args()

from faster_whisper import WhisperModel, BatchedInferencePipeline   # noqa: E402
audio = synth()
print(f"passage: {len(audio)/C.SR:.0f} s, {len(H.words(REF))} reference words\n")
mp = os.path.join(os.path.dirname(os.path.dirname(HERE)), "models", f"faster-whisper-{args.model}")
model = WhisperModel(mp if os.path.isdir(mp) else args.model, device="cpu", compute_type="int8")
list(model.transcribe(audio[:C.SR * 3], language="en", beam_size=1)[0])      # warm-up

runs = {
    "sequential, condition_on_previous=True (current file mode)":
        lambda: model.transcribe(audio, language="en", beam_size=5, vad_filter=True, condition_on_previous_text=True, no_speech_threshold=0.6),
    "sequential, condition_on_previous=False":
        lambda: model.transcribe(audio, language="en", beam_size=5, vad_filter=True, condition_on_previous_text=False, no_speech_threshold=0.6),
}
bp = BatchedInferencePipeline(model=model)
for bs in (8,):
    runs[f"batched, batch_size={bs}"] = (lambda bs=bs: bp.transcribe(audio, language="en", beam_size=5, batch_size=bs))

print(f"{'strategy':62s} {'time':>7s} {'x realtime':>10s} {'WER':>7s} {'words':>6s}")
for name, fn in runs.items():
    t = time.perf_counter()
    segs, _ = fn()
    text = " ".join(s.text.strip() for s in segs)
    el = time.perf_counter() - t
    print(f"{name:62s} {el:6.0f}s {len(audio)/C.SR/el:9.1f}x {H.wer(REF, text)*100:6.1f}% {len(H.words(text)):6d}", flush=True)
