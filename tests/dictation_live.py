"""
Opt-in end-to-end test with REAL components (flashes a window, injects Ctrl+V into it, uses a
temp data folder so your Library is untouched):

    python tests/dictation_live.py [--engine parakeet-v3|base|small]

A TTS voice stands in for the microphone; everything after that is the real code path:
Silero trim -> engine -> filler/custom-word clean-up -> clipboard paste -> Library entry.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests", "stress"))

ap = argparse.ArgumentParser()
ap.add_argument("--engine", default="parakeet-v3")
args = ap.parse_args()

tmp = tempfile.mkdtemp(prefix="mt_dictlive_")
os.environ["APPDATA"] = tmp

import corpus as C        # noqa: E402
import app                # noqa: E402
import dictation, engines # noqa: E402

SR = 16000
TEXT = "Um, please send the updated proposal to the finance team before the end of the day."
os.makedirs(C.CACHE, exist_ok=True)
items = [{"id": "live_dict", "voice": C.VOICE[C.YOU], "text": TEXT}]
if not os.path.exists(os.path.join(C.CACHE, "live_dict.wav")):
    j = os.path.join(C.CACHE, "_live.json"); json.dump(items, open(j, "w", encoding="utf-8"))
    ps1 = os.path.join(C.CACHE, "_tts.ps1"); open(ps1, "w", encoding="utf-8").write(C._PS)
    subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", ps1, "-Json", j, "-OutDir", C.CACHE], check=True)
voice = C.trim_silence(C._read_wav(os.path.join(C.CACHE, "live_dict.wav")))
clip = np.concatenate([np.zeros(int(.5 * SR), np.float32), voice, np.zeros(int(.8 * SR), np.float32)])
quiet = (np.random.default_rng(0).standard_normal(SR * 2) * 0.004).astype(np.float32)


class WavRec:
    audio = clip
    def __init__(self, always_on=False, device=None): self.on_level = None
    def prepare(self): pass
    def start(self): pass
    def snapshot(self, last_s=None): return self.audio
    def stop(self): return self.audio
    def shutdown(self): pass


class Dummy:
    position, live_text = "bottom", True
    def __getattr__(self, n): return lambda *a, **k: None
    def push_level(self, v): pass


dictation.get_overlay = lambda: Dummy()
app.save_settings({"dictation_engine": args.engine, "custom_words": ["Kubernetes"], "filler_removal": True,
                   "dictation_history": True, "save_audio": False, "append_trailing_space": False})
if args.engine == engines.PARAKEET and not engines.is_cached(args.engine):
    sys.exit("Parakeet isn't downloaded yet -- run: python tests/stress/engine_bench.py (or use --engine base)")

OUT = os.path.join(tempfile.gettempdir(), "mt_dictlive_target.txt")
TARGET = r'''
import sys, tkinter as tk
r = tk.Tk(); r.title("MT dictation target"); r.geometry("560x180+60+60")
t = tk.Text(r, wrap="word", font=("Segoe UI", 11)); t.pack(fill="both", expand=True)
r.attributes("-topmost", True); r.update(); r.focus_force(); t.focus_force()
def done():
    open(sys.argv[1], "w", encoding="utf-8").write(t.get("1.0", "end-1c")); r.destroy()
r.after(int(sys.argv[2]) * 1000, done); r.mainloop()
'''


def dictate(audio, seconds=14):
    if os.path.exists(OUT):
        os.remove(OUT)
    from pynput import keyboard as kb
    c = kb.Controller(); c.press(kb.Key.shift); c.release(kb.Key.shift)       # earn foreground rights
    p = subprocess.Popen([sys.executable, "-c", TARGET, OUT, str(seconds)])
    time.sleep(2.8)
    WavRec.audio = audio
    d = dictation.Dictation(app, recorder_factory=WavRec)
    d.configure_mic(app.load_settings())
    t0 = time.time()
    d.start(); time.sleep(0.2); d.stop()
    while d.state != "idle" and time.time() - t0 < 30:
        time.sleep(0.02)
    latency = time.time() - t0 - 0.2
    p.wait(timeout=seconds + 10)
    return open(OUT, encoding="utf-8").read(), latency


fails = []
def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  -- {detail}" if not ok and detail else ""))
    if not ok:
        fails.append(name)


print(f"engine: {args.engine}\n")
# warm the model first so we time dictation, not a one-off load
engines.get_engine(dictation.Dictation(app)._engine_name(app.load_settings())).transcribe(clip[: SR * 2])

pasted, lat = dictate(clip)
print(f"typed into the window: {pasted!r}\nstop -> text in the window: {lat:.2f} s\n")
low = pasted.lower()
check("text arrived in the focused window", len(pasted.strip()) > 20, repr(pasted))
check("key words transcribed", all(w in low for w in ("proposal", "finance", "team", "end of the day")), repr(pasted))
check("filler 'um' removed", not low.lstrip().startswith("um") and " um " not in low, repr(pasted))
check("no trailing/leading junk", pasted == pasted.strip())
check("latency under 2.5 s", lat < 2.5, f"{lat:.2f}s")
idx = app._load_index()
check("saved to the Library as a dictation", bool(idx) and idx[0]["kind"] == "dictation" and "proposal" in idx[0]["preview"].lower(), str(idx[:1]))

pasted2, _ = dictate(quiet, seconds=9)
check("silence pastes nothing (no invented text)", pasted2 == "", repr(pasted2))

print(f"\n{'ALL PASSED' if not fails else str(len(fails)) + ' FAILED'}")
shutil.rmtree(tmp, ignore_errors=True)
sys.exit(1 if fails else 0)
