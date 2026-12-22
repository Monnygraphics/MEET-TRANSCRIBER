"""
Live pipeline pieces shared by the app, the CLI and the stress tests.

    frames --> Segmenter (VAD, phrase boundaries, who-spoke) --> Phrase
    Phrase --> transcribe_phrase (gate, denoise, gain, Whisper, hallucination filter) --> text

Keeping this out of app.py means the exact code that runs in a meeting can be
driven offline by tests/stress with known audio. `legacy=True` reproduces the
pre-1.1 behaviour so before/after numbers come from the same harness.
"""

import re
from collections import deque
from dataclasses import dataclass

import numpy as np

from transcribe import (
    FRAME_MS, MAX_PHRASE_S, MIN_PHRASE_MS, PREROLL_MS, SILENCE_TAIL_MS,
    TARGET_RATE, normalize_gain,
)

FRAME_S = FRAME_MS / 1000.0

# Fast turn-taking: a reply that starts < 700 ms after the other person stops would
# otherwise share one phrase (and one label) with them. Because the two sources are
# captured separately we can cut where the dominant source changes.
DOMINANCE_RATIO = 4.0        # one source must carry 4x the other's energy (6 dB) to "own" a frame
FLIP_FRAMES = 8              # ...for 8 frames (240 ms) in a row before we cut
FLIP_CONFIRM_FRAMES = 4      # frames needed to confirm who is speaking when a phrase starts
FLIP_MIN_PAUSE_FRAMES = 3    # a real hand-off has a pause (VAD sees silence) between the two speakers;
                             # in noise the VAD hears continuous "speech", and cutting there only chops it up


@dataclass
class Phrase:
    audio: np.ndarray
    start: float
    end: float
    speaker: str | None = None      # "You" | "Remote" | None (system audio only)
    speech_ratio: float = 1.0       # share of frames the VAD called speech


def label_speaker(mic_energy, loop_energy):
    """Dominant source for a phrase. Energies are noise-floor-corrected sums."""
    if mic_energy <= 0 and loop_energy <= 0:
        return None
    return "You" if mic_energy > loop_energy else "Remote"


class Segmenter:
    """Cuts a stream of 30 ms frames into phrases.

    New behaviour (default):
      * after `soft_after_s` of continuous speech a short 300 ms pause is enough
        to end the phrase (sentence boundaries in non-stop talkers);
      * if speech still reaches `max_phrase_s`, cut at the quietest ~120 ms in
        the tail instead of mid-word, and carry the remainder into the next phrase.
    legacy=True: fixed 700 ms tail and a hard cut at max_phrase_s.
    """

    def __init__(self, vad, *, has_mic=True, legacy=False,
                 silence_tail_ms=SILENCE_TAIL_MS, max_phrase_s=MAX_PHRASE_S,
                 min_phrase_ms=MIN_PHRASE_MS, preroll_ms=PREROLL_MS,
                 soft_after_s=12.0, soft_tail_ms=300):
        self.vad = vad
        self.has_mic = has_mic
        self.smart = not legacy
        self.silence_tail_ms = silence_tail_ms
        self.max_phrase_s = max_phrase_s
        self.min_phrase_ms = min_phrase_ms
        self.preroll_n = max(1, preroll_ms // FRAME_MS)
        self.soft_after_s = soft_after_s
        self.soft_tail_ms = soft_tail_ms
        self.t = 0.0                         # audio clock: end of the last frame
        self._preroll = []
        self._collected = []
        self._started = False
        self._trailing = 0
        self._phrase_start = 0.0
        self._last_speech = 0.0
        self._floor_mic = deque(maxlen=100)  # recent non-speech rms, per source
        self._floor_loop = deque(maxlen=100)
        self._cur = None                     # confirmed dominant source of the phrase in progress
        self._pend = None                    # a different source that may be taking over...
        self._pend_n = 0                     # ...for this many consecutive speech frames
        self._pend_i = 0                     # ...starting at this index in _collected
        self._cur_last_i = 0                 # last frame owned by the confirmed speaker

    def _dominant(self, mic_rms, loop_rms):
        """'M' (you), 'L' (remote) or None when neither clearly owns the frame
        (silence, or both talking at once)."""
        fm = float(np.median(self._floor_mic)) if self._floor_mic else 0.0
        fl = float(np.median(self._floor_loop)) if self._floor_loop else 0.0
        me = max(0.0, mic_rms * mic_rms - fm * fm)
        le = max(0.0, loop_rms * loop_rms - fl * fl)
        if me > DOMINANCE_RATIO * le and me > 1e-6:
            return "M"
        if le > DOMINANCE_RATIO * me and le > 1e-6:
            return "L"
        return None

    def _track_speaker(self):
        """Called after a speech frame is appended. Returns True when the dominant
        source has genuinely changed and the phrase should be cut here."""
        d = self._dominant(*self._collected[-1][1:3])
        if d is None:
            return False
        i = len(self._collected) - 1
        if self._cur is None:
            if d == self._pend:
                self._pend_n += 1
            else:
                self._pend, self._pend_n, self._pend_i = d, 1, i
            if self._pend_n >= FLIP_CONFIRM_FRAMES:
                self._cur, self._pend, self._pend_n = d, None, 0
                self._cur_last_i = i
            return False
        if d == self._cur:
            self._pend, self._pend_n = None, 0
            self._cur_last_i = i
            return False
        if d == self._pend:
            self._pend_n += 1
        else:
            self._pend, self._pend_n, self._pend_i = d, 1, i
        if self._pend_n < FLIP_FRAMES:
            return False
        gap = self._collected[self._cur_last_i + 1:self._pend_i]
        return sum(1 for r in gap if not r[3]) >= FLIP_MIN_PAUSE_FRAMES

    def _flip_cut(self):
        cut = max(1, self._pend_i - 2)           # keep a little lead-in with the new speaker
        head = self._emit(cut, end=self._phrase_start + cut * FRAME_S)
        self._collected = self._collected[cut:]
        self._phrase_start += cut * FRAME_S
        self._cur, self._pend, self._pend_n = self._pend, None, 0
        self._cur_last_i = len(self._collected) - 1
        self._trailing = 0
        return head

    # frame = (samples, mic_rms, loop_rms); a bare ndarray is accepted too
    def push(self, frame, mic_rms=0.0, loop_rms=0.0):
        if isinstance(frame, tuple):
            frame, mic_rms, loop_rms = frame
        is_sp = bool(self.vad.is_speech(frame))
        self.t += FRAME_S
        rec = (frame, mic_rms, loop_rms, is_sp)
        out = []

        if is_sp:
            if not self._started:
                self._collected = list(self._preroll)
                self._phrase_start = max(0.0, self.t - (len(self._collected) + 1) * FRAME_S)
                self._started = True
            self._collected.append(rec)
            self._trailing = 0
            self._last_speech = self.t
            if self.smart and self.has_mic and self._track_speaker():
                out += self._flip_cut()
        elif self._started:
            self._collected.append(rec)
            self._trailing += FRAME_MS
            self._floor_mic.append(mic_rms)
            self._floor_loop.append(loop_rms)
        else:
            self._preroll.append(rec)
            if len(self._preroll) > self.preroll_n:
                self._preroll.pop(0)
            self._floor_mic.append(mic_rms)
            self._floor_loop.append(loop_rms)

        if self._started:
            dur = len(self._collected) * FRAME_S
            tail = self.silence_tail_ms
            if self.smart and dur >= self.soft_after_s:
                tail = self.soft_tail_ms
            if self._trailing >= tail:
                out += self._emit(len(self._collected), end=self._last_speech)
                self._reset()
            elif dur >= self.max_phrase_s:
                if self.smart:
                    out += self._cut_at_quietest()
                else:
                    out += self._emit(len(self._collected), end=self._last_speech)
                    self._reset()
        return out

    def flush(self):
        """End of stream: emit whatever speech is still pending."""
        out = []
        if self._started and self._collected:
            out += self._emit(len(self._collected), end=self._last_speech or self.t)
        self._reset()
        return out

    def _reset(self):
        self._collected = []
        self._started = False
        self._trailing = 0
        self._preroll = []
        self._cur = self._pend = None
        self._pend_n = 0

    def _cut_at_quietest(self):
        n = len(self._collected)
        lo = max(1, int(self.soft_after_s / FRAME_S))
        win = 4
        rms = np.array([float(np.sqrt(np.mean(r[0] ** 2))) for r in self._collected])
        best, best_i = None, n - win
        for i in range(lo, n - win + 1):
            e = float(rms[i:i + win].mean())
            if best is None or e < best:
                best, best_i = e, i
        cut = best_i + win // 2
        head = self._emit(cut, end=self._phrase_start + cut * FRAME_S)
        self._collected = self._collected[cut:]
        self._phrase_start += cut * FRAME_S
        self._trailing = 0
        self._pend, self._pend_n = None, 0
        self._cur_last_i = max(0, self._cur_last_i - cut)
        return head

    def _emit(self, n_frames, end):
        recs = self._collected[:n_frames]
        if not recs or len(recs) * FRAME_MS < self.min_phrase_ms:
            return []
        audio = np.concatenate([r[0] for r in recs])
        speech = [r for r in recs if r[3]]
        if not speech:
            return []
        # Ratio over first..last speech frame only: the pre-roll and the
        # trailing-silence tail would otherwise make a short "Yes." look like
        # a mostly-silent (i.e. suspicious) phrase.
        first = next(i for i, r in enumerate(recs) if r[3])
        last = max(i for i, r in enumerate(recs) if r[3])
        ratio = len(speech) / (last - first + 1)
        speaker = None
        if self.has_mic:
            fm = float(np.median(self._floor_mic)) if self._floor_mic else 0.0
            fl = float(np.median(self._floor_loop)) if self._floor_loop else 0.0
            me = sum(max(0.0, r[1] ** 2 - fm ** 2) for r in speech)
            le = sum(max(0.0, r[2] ** 2 - fl ** 2) for r in speech)
            speaker = label_speaker(me, le)
        return [Phrase(audio=audio, start=self._phrase_start, end=max(end, self._phrase_start),
                       speaker=speaker, speech_ratio=ratio)]


# ------------------------------------------------------------ recognition --
# Whole-line outputs Whisper invents on silence/noise. Matched after
# lower-casing and stripping punctuation.
ALWAYS_DROP = {
    "thanks for watching", "thank you for watching", "please subscribe",
    "subscribe", "like and subscribe", "see you in the next video",
    "subtitles by the amara org community", "thank you for listening",
    "bye bye", "the end",
}
LONE_FILLERS = {
    "you", "thank you", "thanks", "thank you very much", "bye", "okay", "ok",
    "the", "yeah", "so", "uh", "um", "hmm", "mm", "oh", "yes", "no", "right",
}
_PUNCT = re.compile(r"[^\w\s]")


def _norm(text):
    return re.sub(r"\s+", " ", _PUNCT.sub(" ", text.lower())).strip()


def has_repetition_loop(text):
    """Whisper's classic failure: the same word/phrase repeated over and over."""
    w = _norm(text).split()
    if len(w) < 6:
        return False
    for n in (1, 2, 3, 4):
        run = best = 1
        for i in range(n, len(w) - n + 1, n):
            run = run + 1 if w[i:i + n] == w[i - n:i] else 1
            best = max(best, run)
        if best * n >= max(6, int(0.6 * len(w))) and best >= 4:
            return True
    return False


def clean_phrase_text(text, *, confident, speech_ratio):
    """Return '' when the line is a known hallucination, else the text.

    A lone "Okay." / "Yes." is a real, common reply in meetings; it is only
    dropped when the recogniser was unsure or the VAD barely heard speech.
    """
    n = _norm(text)
    if not n:
        return ""
    if n in ALWAYS_DROP or "amara org" in n:
        return ""
    if has_repetition_loop(text):
        return ""
    if n in LONE_FILLERS and not (confident and speech_ratio >= 0.5):
        return ""
    return text


# Only skips digital silence. The VAD decides what is speech; an absolute level
# gate of 0.004 used to throw away a quiet remote participant (a -30 dB remote
# track sits around 0.0015) before auto-gain could lift it.
MIN_PHRASE_RMS = 0.0003

MAX_GROUP_PHRASES = 6
MAX_GROUP_S = 25.0          # stays inside Whisper's 30 s window
GROUP_GAP_S = 0.35


def transcribe_group(model, phrases, *, language=None, task="transcribe", prev_text="",
                     denoise=False, nr=None, beam_size=5):
    """Decode several queued phrases in ONE Whisper call.

    Whisper pads every call to a 30 s window, so a 1.5 s phrase costs about as
    much as a 25 s one. When a fast back-and-forth builds a backlog, grouping the
    waiting phrases cuts the number of passes (and so the lag) by up to the group
    size. Word timestamps send every word back to the phrase it came from, so
    start/end times and the You/Remote label of each phrase are preserved.

    Returns [(phrase, text)] in order; text may be '' for filtered phrases.
    """
    if len(phrases) == 1:
        p = phrases[0]
        return [(p, transcribe_phrase(model, p.audio, language=language, task=task,
                                      prev_text=prev_text, denoise=denoise, nr=nr,
                                      speech_ratio=p.speech_ratio, beam_size=beam_size))]

    gap = np.zeros(int(GROUP_GAP_S * TARGET_RATE), dtype=np.float32)
    pieces, bounds, usable = [], [], []
    pos = 0
    for p in phrases:
        a = p.audio
        if len(a) == 0 or float(np.sqrt(np.mean(a ** 2))) < MIN_PHRASE_RMS:
            continue                                   # same energy gate as the single path
        if denoise and nr is not None:
            try:
                a = nr.reduce_noise(y=a, sr=TARGET_RATE, stationary=False).astype(np.float32)
            except Exception:
                pass
        a = normalize_gain(a)                          # per phrase: a quiet one is boosted on its own
        bounds.append((pos, pos + len(a)))
        pieces += [a, gap]
        pos += len(a) + len(gap)
        usable.append(p)
    if not usable:
        return [(p, "") for p in phrases]

    segments, _ = model.transcribe(
        np.concatenate(pieces), language=language, task=task, beam_size=beam_size,
        vad_filter=False, condition_on_previous_text=False, word_timestamps=True,
        initial_prompt=(prev_text[-200:] if prev_text else None), no_speech_threshold=0.6,
        compression_ratio_threshold=2.4, log_prob_threshold=-1.0)

    words = [[] for _ in usable]
    stats = [[] for _ in usable]
    for s in segments:
        if getattr(s, "no_speech_prob", 0.0) >= 0.6 or getattr(s, "avg_logprob", 0.0) <= -1.1:
            continue
        for w in (s.words or []):
            # Midpoint, not start: Whisper often starts the first word after a
            # pause early, inside the gap, which would hand a short reply to the
            # previous phrase (and its speaker).
            t = (w.start + w.end) / 2 * TARGET_RATE
            idx = next((i for i, (lo, hi) in enumerate(bounds) if t < hi + len(gap) // 2), len(usable) - 1)
            words[idx].append(w.word)
            stats[idx].append((getattr(s, "avg_logprob", 0.0), getattr(s, "no_speech_prob", 0.0)))

    out = {}
    for p, ws, st in zip(usable, words, stats):
        text = "".join(ws).strip()
        confident = bool(st) and all(lp > -0.75 and ns < 0.3 for lp, ns in st)
        out[id(p)] = clean_phrase_text(text, confident=confident, speech_ratio=p.speech_ratio) if text else ""
    return [(p, out.get(id(p), "")) for p in phrases]


def transcribe_phrase(model, phrase_audio, *, language=None, task="transcribe",
                      prev_text="", denoise=False, nr=None, speech_ratio=1.0,
                      beam_size=5, legacy=False):
    """Audio of one phrase -> cleaned text ('' if nothing trustworthy)."""
    rms = float(np.sqrt(np.mean(phrase_audio ** 2))) if len(phrase_audio) else 0.0
    if rms < MIN_PHRASE_RMS:
        return ""
    audio = phrase_audio
    if denoise and nr is not None:
        try:
            audio = nr.reduce_noise(y=audio, sr=TARGET_RATE,
                                    stationary=False).astype(np.float32)
        except Exception:
            pass
    audio = normalize_gain(audio)

    prompt = prev_text[-200:] if prev_text else None
    segments, _ = model.transcribe(
        audio, language=language, task=task, beam_size=beam_size,
        vad_filter=False, condition_on_previous_text=False,
        initial_prompt=prompt, no_speech_threshold=0.6,
        compression_ratio_threshold=2.4, log_prob_threshold=-1.0)
    segs = [s for s in segments
            if getattr(s, "no_speech_prob", 0.0) < 0.6
            and getattr(s, "avg_logprob", 0.0) > -1.1]
    text = " ".join(s.text.strip() for s in segs).strip()
    if not text:
        return ""

    if legacy:
        legacy_drop = {"you", "thank you", "thanks", "thanks for watching",
                       "thank you for watching", "thank you very much", "bye",
                       "okay", "ok", "the", "yeah", "so", "uh", "um", "subscribe"}
        return "" if text.lower().strip(" .!,") in legacy_drop else text

    confident = all(getattr(s, "avg_logprob", 0.0) > -0.75
                    and getattr(s, "no_speech_prob", 0.0) < 0.3 for s in segs)
    return clean_phrase_text(text, confident=confident, speech_ratio=speech_ratio)
