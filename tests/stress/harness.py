"""Drive the real live pipeline offline with known audio and score the result."""

import os
import re
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from pipeline import Segmenter, transcribe_phrase          # noqa: E402
from transcribe import FRAME_SAMPLES, _rms                  # noqa: E402
from vad import SileroVAD, WebRtcVAD                        # noqa: E402

try:
    import noisereduce as nr
except Exception:
    nr = None

SR = 16000


# ----------------------------------------------------------------- capture --
def make_frames(mic, loop):
    """Same mixing the real AudioCapture does: 0.85*each, soft limit, 30 ms frames
    carrying (mixed, mic_rms, loop_rms)."""
    n = max(len(mic), len(loop))
    m = np.zeros(n, np.float32); m[:len(mic)] = mic
    l = np.zeros(n, np.float32); l[:len(loop)] = loop
    m, l = m * 0.85, l * 0.85
    mixed = m + l
    peak = np.abs(mixed).max()
    if peak > 1.0:
        mixed, m, l = mixed / peak, m / peak, l / peak
    out = []
    for i in range(0, n - FRAME_SAMPLES + 1, FRAME_SAMPLES):
        s = slice(i, i + FRAME_SAMPLES)
        out.append((mixed[s].copy(), _rms(m[s]), _rms(l[s])))
    return out


def make_vad(kind):
    return SileroVAD() if kind == "silero" else WebRtcVAD(1)


# ---------------------------------------------------------------- pipeline --
def run_pipeline(mic, loop, model, *, vad="silero", legacy=False, denoise=True,
                 has_mic=True, language="en"):
    """Returns (phrases, stats). phrases = [{start,end,speaker,text,dur}]."""
    seg = Segmenter(make_vad(vad), has_mic=has_mic, legacy=legacy)
    prev, rows, t_asr, n_phr = "", [], 0.0, 0

    def handle(phrases):
        nonlocal prev, t_asr, n_phr
        for p in phrases:
            n_phr += 1
            t0 = time.perf_counter()
            text = transcribe_phrase(
                model, p.audio, language=language, prev_text=prev, denoise=denoise,
                nr=nr, speech_ratio=p.speech_ratio, legacy=legacy)
            t_asr += time.perf_counter() - t0
            if text:
                prev = (prev + " " + text).strip()
            rows.append({"start": p.start, "end": p.end, "speaker": p.speaker,
                         "text": text, "dur": len(p.audio) / SR})

    for fr in make_frames(mic, loop):
        handle(seg.push(fr))
    handle(seg.flush())
    audio_s = max(len(mic), len(loop)) / SR
    stats = {"phrases": n_phr, "asr_s": round(t_asr, 1), "audio_s": round(audio_s, 1),
             "rtf": round(t_asr / audio_s, 2) if audio_s else None,
             "max_phrase_s": round(max((r["dur"] for r in rows), default=0), 1)}
    return rows, stats


# ----------------------------------------------------------------- scoring --
def words(text):
    t = re.sub(r"[^\w\s']", " ", text.lower())
    return ["okay" if w == "ok" else w for w in t.split()]


def edit_distance(ref, hyp):
    d = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, d[0] = d[0], i
        for j, h in enumerate(hyp, 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r != h))
            prev, d[j] = d[j], cur
    return d[len(hyp)]


def wer(ref_text, hyp_text):
    r, h = words(ref_text), words(hyp_text)
    return edit_distance(r, h) / max(1, len(r))


def overlap(a0, a1, b0, b1):
    return max(0.0, min(a1, b1) - max(a0, b0))


def attribute(truth, rows):
    """Map each hypothesis phrase to the truth line it overlaps most."""
    out = {}
    for i, r in enumerate(rows):
        best, bi = 0.0, None
        for j, t in enumerate(truth):
            o = overlap(r["start"], r["end"], t["start"], t["end"])
            if o > best:
                best, bi = o, j
        out[i] = bi
    return out


def score_dialogue(truth, rows):
    """Global WER (time-ordered) + per-line short-reply recall + speaker accuracy."""
    ref = " ".join(t["text"] for t in truth)
    hyp = " ".join(r["text"] for r in sorted(rows, key=lambda r: r["start"]) if r["text"])
    amap = attribute(truth, rows)
    labelled = [(i, r) for i, r in enumerate(rows) if r["speaker"] and r["text"] and amap[i] is not None]
    spk_ok = sum(1 for i, r in labelled if r["speaker"] == truth[amap[i]]["speaker"])
    short = {}
    for j, t in enumerate(truth):
        if len(words(t["text"])) == 1:
            got = " ".join(r["text"] for i, r in enumerate(rows) if amap[i] == j and r["text"])
            short[t["text"].strip(".").lower()] = words(t["text"])[0] in words(got)
    return {"wer": round(wer(ref, hyp), 3),
            "speaker_acc": round(spk_ok / len(labelled), 3) if labelled else None,
            "short_reply_recall": short,
            "words_out": len(words(hyp))}


def score_facts(truth, facts_regex, rows):
    amap = attribute(truth, rows)
    hit = 0
    total = 0
    for j, regs in enumerate(facts_regex):
        got = " ".join(r["text"] for i, r in enumerate(rows) if amap[i] == j and r["text"]).lower()
        for rg in regs:
            total += 1
            hit += bool(re.search(rg, got))
    return {"facts_hit": hit, "facts_total": total}


# ------------------------------------------------------------------- noise --
def active_rms(x):
    a = x[np.abs(x) > 0.01]
    return float(np.sqrt(np.mean(a ** 2))) if len(a) else 1e-6


def pink(n, rng):
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.arange(len(spec)); f[0] = 1
    y = np.fft.irfft(spec / np.sqrt(f), n)
    return (y / np.sqrt(np.mean(y ** 2))).astype(np.float32)


def white(n, rng):
    return rng.standard_normal(n).astype(np.float32)


def at_snr(signal, noise, snr_db):
    target = active_rms(signal) / (10 ** (snr_db / 20))
    return noise * target


def babble(clips, n, rng, voices=3):
    """Several intelligible talkers: concatenated clips, rolled by random offsets."""
    base = np.concatenate(clips).astype(np.float32)
    base = np.tile(base, int(np.ceil(n / len(base))) + 1)[:n * 2]
    mix = np.zeros(n, np.float32)
    for _ in range(voices):
        o = int(rng.integers(0, len(base) - n))
        mix += base[o:o + n]
    return mix / np.sqrt(np.mean(mix ** 2) + 1e-9)


def music_like(n, rng, level=0.1):
    t = np.arange(n) / SR
    out = np.zeros(n, np.float32)
    for k in range(40):
        t0, dur = rng.uniform(0, n / SR), rng.uniform(1, 4)
        f = 110 * 2 ** (rng.integers(0, 24) / 12)
        env = np.clip(1 - np.abs((t - t0) / dur - 0.5) * 2, 0, 1)
        out += (np.sin(2 * np.pi * f * t) + 0.5 * np.sin(4 * np.pi * f * t)) * env
    return (out / (np.abs(out).max() + 1e-9) * level).astype(np.float32)
