"""
How well does phrase segmentation + the You/Remote label survive fast turn-taking?
No Whisper needed: scores, per frame of real speech, whether the phrase it landed in
carries the right speaker label.

    python tests/stress/turn_taking.py
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import corpus as C        # noqa: E402
import harness as H       # noqa: E402
import pipeline as P      # noqa: E402

SR = C.SR
audio = C.synth_lines()
clips = [(s, t, C.trim_silence(a)) for s, t, a in C.dialogue_lines(audio)]


def run(gap, legacy=False, vad="silero"):
    mic, loop, truth = C.build_meeting(clips, gap_s=gap, gap_jitter=0.0, lead_s=0.5)
    seg = P.Segmenter(H.make_vad(vad), has_mic=True, legacy=legacy)
    ph = []
    for f in H.make_frames(mic, loop):
        ph += seg.push(f)
    ph += seg.flush()
    # speech-time accuracy: every 30 ms of true speech vs the label of the phrase covering it
    ok = tot = 0
    for t in truth:
        for x in np.arange(t["start"], t["end"], 0.03):
            cov = [p for p in ph if p.start <= x <= p.end]
            tot += 1
            ok += bool(cov and cov[0].speaker == t["speaker"])
    merged = sum(1 for p in ph if len({t["speaker"] for t in truth if H.overlap(p.start, p.end, t["start"], t["end"]) > 0.15}) > 1)
    return len(truth), len(ph), merged, ok / tot


print(f"{'gap between turns':>18} | {'lines':>5} {'phrases':>7} {'phrases mixing both speakers':>29} {'speech-time labelled right':>27}")
for gap in (1.3, 0.8, 0.6, 0.4, 0.2):
    n, p, m, acc = run(gap)
    print(f"{gap:>16.1f} s | {n:>5} {p:>7} {m:>29} {acc*100:>26.1f}%")
