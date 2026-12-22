"""
Dictation-style latency + accuracy: Whisper (tiny/base/small) vs Parakeet TDT 0.6B v3 (onnx-asr, int8).
Each clip is one spoken sentence or short paragraph, like a dictation burst.

    python tests/stress/engine_bench.py [--skip-parakeet]
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import corpus as C   # noqa: E402
import harness as H  # noqa: E402

TEXTS = [
    "Please send the updated proposal to the finance team before the end of the day.",
    "I think we should move the review meeting to Thursday morning because several people are travelling on Wednesday.",
    "The new onboarding flow reduces the number of steps from seven to four, and early feedback has been very positive.",
    "Remind me to call the supplier about the delayed shipment and ask for a revised delivery schedule.",
    "Thanks for the quick reply, that makes sense, and I will update the document with your suggestions tonight.",
    "Can you check whether the backup completed successfully and let me know if anything failed?",
    "In my experience, clear communication early in a project saves far more time than it costs, especially with remote teams.",
    "Let's keep the agenda short today, start with the open questions, and leave the planning discussion for the end.",
]

ap = argparse.ArgumentParser()
ap.add_argument("--skip-parakeet", action="store_true")
args = ap.parse_args()

# ---- synthesize (cached) ----
os.makedirs(C.CACHE, exist_ok=True)
items = [{"id": f"dict{i}", "voice": C.VOICE[C.YOU if i % 2 else C.REMOTE], "text": t} for i, t in enumerate(TEXTS)]
todo = [it for it in items if not os.path.exists(os.path.join(C.CACHE, it["id"] + ".wav"))]
if todo:
    j = os.path.join(C.CACHE, "_dict.json")
    json.dump(todo, open(j, "w", encoding="utf-8"))
    ps1 = os.path.join(C.CACHE, "_tts.ps1")
    open(ps1, "w", encoding="utf-8").write(C._PS)
    subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", ps1, "-Json", j, "-OutDir", C.CACHE], check=True)
clips = [C.trim_silence(C._read_wav(os.path.join(C.CACHE, it["id"] + ".wav"))) for it in items]
# a little silence either side, as a real dictation clip has
clips = [np.concatenate([np.zeros(int(.25 * C.SR), np.float32), c, np.zeros(int(.35 * C.SR), np.float32)]) for c in clips]
print(f"{len(clips)} clips, {np.mean([len(c) for c in clips]) / C.SR:.1f} s average\n")

engines = {}
from faster_whisper import WhisperModel   # noqa: E402
root = os.path.dirname(os.path.dirname(HERE))
for name in ("tiny", "base", "small"):
    m = WhisperModel(os.path.join(root, "models", f"faster-whisper-{name}"), device="cpu", compute_type="int8")
    engines[f"whisper-{name}"] = (lambda a, m=m: " ".join(s.text for s in m.transcribe(a, language="en", beam_size=1,
                                  condition_on_previous_text=False, vad_filter=False)[0]))
if not args.skip_parakeet:
    import onnx_asr
    t = time.perf_counter()
    pk = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v3", quantization="int8")
    print(f"parakeet load (incl. first-time download): {time.perf_counter() - t:.0f}s")
    engines["parakeet-v3-int8"] = lambda a: pk.recognize(a, sample_rate=16000)

ref = " ".join(TEXTS)
print(f"{'engine':20s} {'median latency':>15s} {'mean':>7s} {'WER':>7s}")
for name, fn in engines.items():
    fn(clips[0])                                   # warm-up
    lat, out = [], []
    for c in clips:
        t = time.perf_counter()
        out.append(str(fn(c)))
        lat.append(time.perf_counter() - t)
    print(f"{name:20s} {np.median(lat):13.2f}s {np.mean(lat):6.2f}s {H.wer(ref, ' '.join(out)) * 100:6.1f}%", flush=True)
