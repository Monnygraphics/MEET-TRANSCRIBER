"""
Fast unit tests (no Whisper model, no audio hardware):

    python -m unittest tests.test_core -v
"""
import json
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from pipeline import (Segmenter, clean_phrase_text, has_repetition_loop,   # noqa: E402
                      label_speaker)
from transcribe import FRAME_SAMPLES                                          # noqa: E402

SR = 16000


class EnergyVAD:
    """Deterministic stand-in for the real VAD: loud frame == speech."""
    def is_speech(self, frame):
        return float(np.sqrt(np.mean(frame ** 2))) > 0.02


def tone(seconds, amp=0.2):
    n = int(seconds * SR)
    return (amp * np.sin(2 * np.pi * 220 * np.arange(n) / SR)).astype(np.float32)


def feed(seg, audio, mic_gain=0.0, loop_gain=1.0):
    out = []
    for i in range(0, len(audio) - FRAME_SAMPLES + 1, FRAME_SAMPLES):
        f = audio[i:i + FRAME_SAMPLES]
        rms = float(np.sqrt(np.mean(f ** 2)))
        out += seg.push((f, rms * mic_gain, rms * loop_gain))
    return out


class SegmenterTests(unittest.TestCase):
    def test_splits_on_pause(self):
        a = np.concatenate([tone(1.5), np.zeros(SR * 1), tone(1.0), np.zeros(SR * 1)])
        ph = feed(Segmenter(EnergyVAD()), a)
        self.assertEqual(len(ph), 2)
        self.assertAlmostEqual(ph[0].start, 0.0, delta=0.3)
        self.assertGreater(ph[1].start, 2.0)

    def test_short_word_is_kept(self):
        a = np.concatenate([np.zeros(SR), tone(0.3), np.zeros(SR)])
        self.assertEqual(len(feed(Segmenter(EnergyVAD()), a)), 1)

    def test_speech_ratio_ignores_trailing_silence(self):
        a = np.concatenate([np.zeros(SR), tone(0.4), np.zeros(SR)])
        (p,) = feed(Segmenter(EnergyVAD()), a)
        self.assertGreater(p.speech_ratio, 0.8)

    def test_flush_returns_phrase_in_progress(self):
        seg = Segmenter(EnergyVAD())
        self.assertEqual(feed(seg, tone(2.0)), [])      # still speaking: nothing yet
        ph = seg.flush()
        self.assertEqual(len(ph), 1)                     # Stop pressed mid-sentence
        self.assertGreater(len(ph[0].audio), SR)

    def test_soft_cut_uses_short_pause_after_long_speech(self):
        a = np.concatenate([tone(13.0), np.zeros(int(SR * 0.4)), tone(3.0), np.zeros(SR * 2)])
        new = feed(Segmenter(EnergyVAD()), a)
        old = feed(Segmenter(EnergyVAD(), legacy=True), a)
        self.assertEqual(len(new), 2)                    # 400 ms pause is enough after 12 s
        self.assertEqual(len(old), 1)                    # legacy needs 700 ms

    def test_hard_cap_cuts_in_the_quietest_spot_not_mid_word(self):
        # 30 s of speech with one very brief dip (~100 ms, below the pause threshold) at 18 s
        parts = [tone(18.0), tone(0.1, amp=0.03), tone(12.0)]
        a = np.concatenate(parts + [np.zeros(SR * 2)])
        ph = feed(Segmenter(EnergyVAD()), a)
        self.assertGreaterEqual(len(ph), 2)
        self.assertAlmostEqual(ph[0].end, 18.05, delta=0.5)   # cut at the dip
        self.assertLessEqual(max(len(p.audio) for p in ph) / SR, 24.6)
        total = sum(len(p.audio) for p in ph) / SR
        self.assertGreater(total, 29.0)                        # nothing lost around the cut

    def test_legacy_hard_cuts_at_cap(self):
        a = np.concatenate([tone(30.0), np.zeros(SR * 2)])
        ph = feed(Segmenter(EnergyVAD(), legacy=True), a)
        self.assertAlmostEqual(len(ph[0].audio) / SR, 24.0, delta=0.1)


class TurnTakingTests(unittest.TestCase):
    def _two_turns(self, gap_s, first=("remote", 2.0), second=("you", 1.5), legacy=False):
        seg = Segmenter(EnergyVAD(), legacy=legacy)
        out = []
        for who, dur in (first, second):
            m, l = (1.0, 0.02) if who == "you" else (0.02, 1.0)
            if out or seg.t > 0:
                out += feed(seg, np.zeros(int(gap_s * SR), np.float32))
            out += feed(seg, tone(dur), mic_gain=m, loop_gain=l)
        out += feed(seg, np.zeros(SR * 2, np.float32))
        return out

    def test_fast_reply_gets_its_own_phrase_and_label(self):
        ph = self._two_turns(0.3)                     # reply 300 ms after the question
        self.assertEqual([p.speaker for p in ph], ["Remote", "You"])
        self.assertAlmostEqual(ph[1].start, 2.3, delta=0.25)

    def test_legacy_merges_fast_turns(self):
        self.assertEqual(len(self._two_turns(0.3, legacy=True)), 1)

    def test_same_speaker_is_not_split(self):
        ph = self._two_turns(0.3, first=("remote", 2.0), second=("remote", 2.0))
        self.assertEqual(len(ph), 1)

    def test_brief_interjection_under_240ms_is_ignored(self):
        seg = Segmenter(EnergyVAD())
        out = feed(seg, tone(2.0), mic_gain=0.02, loop_gain=1.0)
        out += feed(seg, tone(0.15), mic_gain=1.0, loop_gain=0.02)     # a cough
        out += feed(seg, tone(2.0), mic_gain=0.02, loop_gain=1.0)
        out += feed(seg, np.zeros(SR * 2, np.float32))
        self.assertEqual([p.speaker for p in out], ["Remote"])

    def test_no_cut_without_a_pause_between_speakers(self):
        # Noisy/continuous audio: the VAD never sees silence, so a change in which
        # source is louder must not chop the phrase (this regressed noisy calls once).
        seg = Segmenter(EnergyVAD())
        out = feed(seg, tone(2.0), mic_gain=0.02, loop_gain=1.0)
        out += feed(seg, tone(2.0), mic_gain=1.0, loop_gain=0.02)      # no gap at all
        out += feed(seg, np.zeros(SR * 2, np.float32))
        self.assertEqual(len(out), 1)

    def test_overlap_does_not_trigger_cuts(self):
        seg = Segmenter(EnergyVAD())
        out = feed(seg, tone(2.0), mic_gain=0.02, loop_gain=1.0)
        out += feed(seg, tone(2.0), mic_gain=0.8, loop_gain=1.0)       # both loud: no clear owner
        out += feed(seg, tone(1.0), mic_gain=0.02, loop_gain=1.0)
        out += feed(seg, np.zeros(SR * 2, np.float32))
        self.assertEqual(len(out), 1)

    def test_nothing_is_lost_around_a_flip(self):
        ph = self._two_turns(0.3)
        self.assertGreater(sum(len(p.audio) for p in ph) / SR, 3.4)    # 2.0 + 1.5 s of speech


class SpeakerTests(unittest.TestCase):
    def test_label_by_dominant_source(self):
        self.assertEqual(label_speaker(5.0, 1.0), "You")
        self.assertEqual(label_speaker(1.0, 5.0), "Remote")
        self.assertIsNone(label_speaker(0.0, 0.0))

    def test_phrase_gets_label_from_source_levels(self):
        a = np.concatenate([tone(1.5), np.zeros(SR)])
        you = feed(Segmenter(EnergyVAD()), a, mic_gain=1.0, loop_gain=0.02)
        rem = feed(Segmenter(EnergyVAD()), a, mic_gain=0.02, loop_gain=1.0)
        self.assertEqual(you[0].speaker, "You")
        self.assertEqual(rem[0].speaker, "Remote")

    def test_no_mic_means_no_label(self):
        a = np.concatenate([tone(1.5), np.zeros(SR)])
        self.assertIsNone(feed(Segmenter(EnergyVAD(), has_mic=False), a)[0].speaker)

    def test_noise_floor_is_subtracted(self):
        # mic has a constant hiss; remote speaks quietly above silence. Without
        # floor correction the hissy mic would win and label it "You".
        seg = Segmenter(EnergyVAD())
        sil = np.zeros(FRAME_SAMPLES, np.float32)
        for _ in range(40):
            seg.push((sil, 0.01, 0.0))
        out = []
        for _ in range(60):
            out += seg.push((tone(FRAME_SAMPLES / SR)[:FRAME_SAMPLES], 0.012, 0.05))
        for _ in range(40):
            out += seg.push((sil, 0.01, 0.0))
        self.assertEqual(out[0].speaker, "Remote")


class FilterTests(unittest.TestCase):
    def test_confident_short_reply_is_kept(self):
        for w in ("Okay.", "Yes.", "No.", "Yeah."):
            self.assertEqual(clean_phrase_text(w, confident=True, speech_ratio=0.9), w)

    def test_unsure_filler_is_dropped(self):
        for w in ("Thank you.", "You", "Okay.", "Bye."):
            self.assertEqual(clean_phrase_text(w, confident=False, speech_ratio=0.9), "")
        self.assertEqual(clean_phrase_text("Thank you.", confident=True, speech_ratio=0.2), "")

    def test_credits_and_subscribe_always_dropped(self):
        for t in ("Thanks for watching!", "Subtitles by the Amara.org community", "Please subscribe."):
            self.assertEqual(clean_phrase_text(t, confident=True, speech_ratio=1.0), "")

    def test_real_sentences_pass(self):
        t = "Thank you all for joining, let's start with the budget."
        self.assertEqual(clean_phrase_text(t, confident=False, speech_ratio=0.9), t)

    def test_repetition_loops(self):
        self.assertTrue(has_repetition_loop("the the the the the the the the"))
        self.assertTrue(has_repetition_loop("I don't know I don't know I don't know I don't know I don't know"))
        self.assertFalse(has_repetition_loop("we need to talk about the budget and the timeline for the budget"))
        self.assertEqual(clean_phrase_text("no no no no no no no no", confident=True, speech_ratio=1), "")


class _W:
    def __init__(self, word, start, end):
        self.word, self.start, self.end, self.probability = word, start, end, 0.95


class _Seg:
    def __init__(self, words):
        self.words = words
        self.text = "".join(w.word for w in words)
        self.start, self.end = words[0].start, words[-1].end
        self.avg_logprob, self.no_speech_prob = -0.2, 0.01


class FakeModel:
    """Emits one timestamped word per run of loud audio, so grouping/mapping is checkable."""
    def __init__(self):
        self.calls = 0

    def transcribe(self, audio, **kw):
        self.calls += 1
        fl = 320                                                     # 20 ms energy frames
        n = len(audio) // fl
        rms = np.sqrt((audio[:n * fl].reshape(n, fl) ** 2).mean(axis=1))
        loud = (rms > 0.05).astype(np.int8)
        edges = np.flatnonzero(np.diff(np.concatenate([[0], loud, [0]])))
        runs = list(zip(edges[::2] * fl, edges[1::2] * fl))
        words = [_W(f" run{i}", s / SR, e / SR) for i, (s, e) in enumerate(runs)]
        segs = [_Seg(words)] if words else []        # one merged segment: words must still map back
        return iter(segs), None


def _phrase(seconds, speaker, start):
    from pipeline import Phrase
    return Phrase(audio=tone(seconds), start=start, end=start + seconds, speaker=speaker, speech_ratio=1.0)


class GroupTests(unittest.TestCase):
    def test_words_map_back_to_their_phrase_and_speaker(self):
        from pipeline import transcribe_group
        ps = [_phrase(1.0, "Remote", 0.0), _phrase(0.5, "You", 3.0), _phrase(2.0, "Remote", 6.0)]
        m = FakeModel()
        out = transcribe_group(m, ps)
        self.assertEqual(m.calls, 1)                              # three phrases, ONE Whisper pass
        self.assertEqual([t for _, t in out], ["run0", "run1", "run2"])
        self.assertEqual([p.speaker for p, _ in out], ["Remote", "You", "Remote"])
        self.assertEqual([p.start for p, _ in out], [0.0, 3.0, 6.0])   # original times kept

    def test_single_phrase_takes_the_normal_path(self):
        from pipeline import transcribe_group
        m = FakeModel()
        out = transcribe_group(m, [_phrase(1.0, "You", 0.0)])
        self.assertEqual(m.calls, 1)
        self.assertEqual(len(out), 1)

    def test_silent_phrase_is_skipped_not_misaligned(self):
        from pipeline import Phrase, transcribe_group
        quiet = Phrase(audio=np.zeros(SR, np.float32), start=2.0, end=3.0, speaker="You")
        ps = [_phrase(1.0, "Remote", 0.0), quiet, _phrase(1.0, "Remote", 5.0)]
        out = transcribe_group(FakeModel(), ps)
        self.assertEqual([t for _, t in out], ["run0", "", "run1"])


class WorkerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="mt_test_w_")
        os.environ["APPDATA"] = cls.tmp
        import app as appmod
        cls.app = appmod

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _worker(self, phrases):
        import queue
        s = self.app.Session.__new__(self.app.Session)
        s.lines, s._idx, s.language, s.task, s.denoise = [], 0, None, "transcribe", False
        s.subscribers, s._stop, s._discard = [], type("E", (), {"is_set": lambda self: False})(), False
        q = queue.Queue()
        for p in phrases:
            q.put(p)
        q.put(None)
        m = FakeModel()
        s._transcribe_worker(m, q)
        return s, m

    def test_backlog_is_grouped_and_nothing_is_lost(self):
        ps = [_phrase(1.0, "Remote" if i % 2 else "You", i * 3.0) for i in range(5)]
        s, m = self._worker(ps)
        self.assertEqual(len(s.lines), 5)
        self.assertLess(m.calls, 5)                                # grouped, not 5 separate passes
        self.assertEqual([l["speaker"] for l in s.lines], [p.speaker for p in ps])
        self.assertEqual([l["idx"] for l in s.lines], [1, 2, 3, 4, 5])

    def test_last_phrase_before_sentinel_is_processed(self):
        s, _ = self._worker([_phrase(1.0, "You", 0.0)])
        self.assertEqual(len(s.lines), 1)

    def test_oversized_backlog_splits_into_several_groups(self):
        ps = [_phrase(10.0, "Remote", i * 12.0) for i in range(4)]    # 40 s total > 25 s window
        s, m = self._worker(ps)
        self.assertEqual(len(s.lines), 4)
        self.assertGreaterEqual(m.calls, 2)


class AppTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="mt_test_")
        os.environ["APPDATA"] = cls.tmp                       # keep the real settings/History untouched
        import importlib
        import app as appmod
        cls.app = importlib.reload(appmod)
        cls.docs = os.path.join(cls.tmp, "Docs")
        os.makedirs(cls.docs)
        cls.app.output_dir = lambda: cls.docs

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    LINES = [
        {"idx": 1, "start": 1.0, "end": 3.0, "text": "Good morning everyone.", "speaker": "Remote", "wall": ""},
        {"idx": 2, "start": 3.2, "end": 5.0, "text": "Let's begin.", "speaker": "Remote", "wall": ""},
        {"idx": 3, "start": 6.0, "end": 6.6, "text": "Yes.", "speaker": "You", "wall": ""},
    ]

    def test_speaker_text_groups_turns(self):
        out = self.app.speaker_text(self.LINES, True)
        self.assertEqual(out, "Remote: Good morning everyone. Let's begin.\n\nYou: Yes.\n")

    def test_speaker_text_plain_when_off_or_unlabelled(self):
        self.assertEqual(self.app.speaker_text(self.LINES, False),
                         "Good morning everyone.\nLet's begin.\nYes.\n")
        bare = [{**l, "speaker": None} for l in self.LINES]
        self.assertEqual(self.app.speaker_text(bare, True), "Good morning everyone.\nLet's begin.\nYes.\n")

    def test_session_cache_and_exports(self):
        sid = "2026-11-21_10-00-00_abcdef"
        self.app.save_session_cache(sid, self.LINES, "live", "meet_transcript", "small", "en",
                                    False, None, None, None, None)
        entry = self.app._load_index()[0]
        self.assertTrue(entry["speakers"])
        self.assertIn("Good morning", entry["preview"])
        self.assertEqual(entry["model"], "small")
        for kind, needle in (("txt", "Remote: Good morning"), ("srt", "Remote: Good morning"),
                             ("md", "**Remote:** Good morning")):
            p = self.app._export_session_file(sid, kind)
            self.assertIn(needle, open(p, encoding="utf-8").read(), kind)

    def test_labels_can_be_switched_off(self):
        sid = "2026-11-21_10-05-00_abcdef"
        self.app.save_settings({"speaker_labels": False})
        try:
            self.app.save_session_cache(sid, self.LINES, "live", "meet_transcript", "small", "en",
                                        False, None, None, None, None)
            txt = open(self.app._export_session_file(sid, "txt"), encoding="utf-8").read()
            self.assertNotIn("Remote:", txt)
        finally:
            self.app.save_settings({"speaker_labels": True})

    def test_hotkey_start_uses_saved_defaults_and_never_turbo_live(self):
        seen = {}

        class Fake:
            _stop = type("E", (), {"is_set": lambda s: True})()
            status = "stopped"

            def __init__(self, **kw):
                seen.update(kw)
        real = self.app.Session
        self.app.Session = Fake
        self.app.session = None
        try:
            self.app.save_settings({"default_model": "turbo", "default_language": "sw"})
            ok, _ = self.app.start_live_session()
            self.assertTrue(ok)
            self.assertEqual(seen["model_name"], "small")      # turbo can't keep up live
            self.assertEqual(seen["language"], "sw")
            self.assertFalse(seen["denoise"])                   # denoise is off by default now
        finally:
            self.app.Session = real
            self.app.session = None
            self.app.save_settings({"default_model": "small", "default_language": "en"})

    def test_hotkey_risk_still_flags_ctrl_r(self):
        self.assertIsNotNone(self.app.hotkey_risk("<ctrl>+r"))
        self.assertIsNone(self.app.hotkey_risk("<ctrl>+<alt>+r"))

    def test_routes(self):
        c = self.app.app.test_client()
        self.assertEqual(c.get("/").status_code, 200)
        self.assertTrue(c.get("/history").get_json()["ok"])
        self.assertEqual(c.get("/session/not-a-valid-id").status_code, 404)
        self.assertEqual(c.post("/session/not-a-valid-id/retranscribe").status_code, 400)
        r = c.post("/settings", json={"speaker_labels": True, "bogus": 1})
        self.assertNotIn("bogus", r.get_json()["settings"])
        self.assertEqual(c.get("/session/2026-11-21_10-00-00_abcdef/export/xyz").status_code, 400)


if __name__ == "__main__":
    unittest.main()
