"""
Failure-mode stress suite for the live pipeline.

    python tests/stress/run_stress.py                  # everything, model "small"
    python tests/stress/run_stress.py --only clean,white_5 --model base
    python tests/stress/run_stress.py --configs legacy,new

Each scenario is scored against text we wrote ourselves (see corpus.py), through
the same Segmenter / transcribe_phrase the app uses. Results are appended to
tests/stress/results.json as they finish; report.py turns them into REPORT.md.
"""

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import corpus as C                                             # noqa: E402
import harness as H                                            # noqa: E402

SR = C.SR
CONFIGS = {
    "legacy": dict(vad="webrtc", legacy=True, denoise=True),      # pre-1.1 behaviour
    "new": dict(vad="silero", legacy=False, denoise=True),
    "new_nodenoise": dict(vad="silero", legacy=False, denoise=False),
}


def _pad(a, n):
    out = np.zeros(n, np.float32)
    out[:min(n, len(a))] = a[:n]
    return out


def noisy(mic, loop, kind, snr, seed=7, clips=None):
    rng = np.random.default_rng(seed)
    n = max(len(mic), len(loop))
    out = []
    for sig in (mic, loop):
        sig = _pad(sig, n)
        if kind == "white":
            z = H.white(n, rng)
        elif kind == "pink":
            z = H.pink(n, rng)
        else:
            z = H.babble(clips, n, rng)
        out.append(sig + H.at_snr(sig, z, snr))
    return out[0], out[1]


def echo_leak(mic, loop, db=-12, delay_ms=60):
    d = int(delay_ms / 1000 * SR)
    ir = np.zeros(int(0.15 * SR), np.float32)
    ir[d] = 1.0
    tail = np.exp(-np.arange(len(ir)) / (0.04 * SR))
    tail = tail / tail.sum() * 0.5            # reverb tail worth half the direct sound's energy
    ir[d:] += tail[:len(ir) - d].astype(np.float32)
    leak = np.convolve(loop, ir)[:len(loop)] * (10 ** (db / 20))
    return mic + leak.astype(np.float32), loop


def build(name, audio):
    """-> (mic, loop, truth, kind, extra)"""
    dl = C.dialogue_lines(audio)
    if name.startswith("facts"):
        mic, loop, truth = C.build_meeting(C.facts_lines(audio))
        return mic, loop, truth, "facts", {"regex": [f[2] for f in C.FACTS]}
    mic, loop, truth = C.build_meeting(dl)
    kind = "dialogue"
    clips = [a for _, _, a in dl]
    if name == "clean":
        pass
    elif name.startswith(("white_", "pink_", "babble_")):
        k, snr = name.split("_")
        mic, loop = noisy(mic, loop, k, float(snr), clips=clips)
    elif name == "remote_quiet":
        loop = loop * 0.03
    elif name == "echo_leak":
        mic, loop = echo_leak(mic, loop)
    elif name == "overlap":
        pairs = []
        for i in range(0, len(dl) - 1, 2):
            pairs.append((dl[i], dl[i + 1]))
        n = int(sum(max(len(a[2]), len(b[2])) / SR + 1.6 for a, b in pairs) * SR) + SR
        mic, loop = np.zeros(n, np.float32), np.zeros(n, np.float32)
        truth, t = [], 1.0
        for a, b in pairs:
            for spk, text, au in (a, b):
                au = C.normalise_level(au)
                i = int(t * SR)
                (mic if spk == C.YOU else loop)[i:i + len(au)] += au
                truth.append({"speaker": spk, "text": text, "start": t, "end": t + len(au) / SR})
            t += max(len(a[2]), len(b[2])) / SR + 1.6
        kind = "overlap"
    elif name == "dense":      # quick back-and-forth: replies start 0.4 s after the other person stops
        mic, loop, truth = C.build_meeting([(s, t_, C.trim_silence(a)) for s, t_, a in dl],
                                           gap_s=0.4, gap_jitter=0.1, lead_s=0.5)
    elif name == "continuous":
        rem = [(s, t_, C.trim_silence(a)) for s, t_, a in dl if s == C.REMOTE] * 3
        mic, loop, truth = C.build_meeting(rem, gap_s=0.12, gap_jitter=0.03, lead_s=0.5)
        kind = "continuous"
    elif name.startswith("halluc_"):
        rng = np.random.default_rng(3)
        n = 60 * SR
        z = np.zeros(n, np.float32)
        which = name.split("_", 1)[1]
        if which == "silence":
            loop = (rng.standard_normal(n) * 1e-4).astype(np.float32)
        elif which == "white":
            loop = H.white(n, rng) * 0.02
        elif which == "pink":
            loop = H.pink(n, rng) * 0.05
        elif which == "hum":
            t_ = np.arange(n) / SR
            loop = (0.03 * np.sin(2 * np.pi * 50 * t_) + 0.01 * np.sin(2 * np.pi * 150 * t_)).astype(np.float32)
            for c in rng.uniform(1, 58, 40):
                i = int(c * SR)
                loop[i:i + 300] += (rng.standard_normal(300) * 0.15).astype(np.float32)
        elif which == "music":
            loop = H.music_like(n, rng, 0.1)
        mic, truth, kind = z, [], "noise_only"
    else:
        raise ValueError(name)
    return mic, loop, truth, kind, {}


SCENARIOS = (["clean", "facts", "white_10", "white_5", "white_0", "pink_10", "pink_0",
              "babble_10", "babble_5", "remote_quiet", "echo_leak", "overlap", "dense", "continuous",
              "halluc_silence", "halluc_white", "halluc_pink", "halluc_hum", "halluc_music"])


def evaluate(kind, truth, extra, rows, stats):
    if kind == "noise_only":
        w = sum(len(H.words(r["text"])) for r in rows)
        return {**stats, "words_out": w, "lines_out": sum(1 for r in rows if r["text"]),
                "sample": [r["text"][:60] for r in rows if r["text"]][:3]}
    if kind == "facts":
        return {**stats, **H.score_facts(truth, extra["regex"], rows)}
    res = H.score_dialogue(truth, rows)
    if kind == "overlap":
        ref = set(w for t in truth for w in H.words(t["text"]))
        got = set(w for r in rows for w in H.words(r["text"]))
        res["word_recall"] = round(len(ref & got) / max(1, len(ref)), 3)
    if kind == "continuous":
        res["hard_cap_hits"] = sum(1 for r in rows if r["dur"] >= 23.5)
    return {**stats, **res}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="small")
    ap.add_argument("--only", default="")
    ap.add_argument("--configs", default="legacy,new,new_nodenoise")
    ap.add_argument("--out", default=os.path.join(HERE, "results.json"))
    args = ap.parse_args()

    from faster_whisper import WhisperModel
    mp = os.path.join(os.path.dirname(os.path.dirname(HERE)), "models", f"faster-whisper-{args.model}")
    model = WhisperModel(mp if os.path.isdir(mp) else args.model, device="cpu", compute_type="int8")
    audio = C.synth_lines()

    results = {}
    if os.path.exists(args.out):
        results = json.load(open(args.out, encoding="utf-8"))
    names = [s for s in SCENARIOS if not args.only or s in args.only.split(",")]
    for name in names:
        mic, loop, truth, kind, extra = build(name, audio)
        for cfg in args.configs.split(","):
            t0 = time.time()
            rows, stats = H.run_pipeline(mic, loop, model, **CONFIGS[cfg])
            res = evaluate(kind, truth, extra, rows, stats)
            results.setdefault(args.model, {}).setdefault(name, {})[cfg] = res
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=1)
            print(f"[{time.time()-t0:5.0f}s] {name:15s} {cfg:14s} {json.dumps(res)}", flush=True)


if __name__ == "__main__":
    main()
