"""
Fast tests for dictation (no microphone, no model, nothing is pasted):

    python -m unittest tests.test_dictation -v
"""
import os
import shutil
import sqlite3
import sys
import tempfile
import time
import unittest
import wave

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import handy_import      # noqa: E402
import textproc          # noqa: E402

SR = 16000


class TextProcTests(unittest.TestCase):
    def test_removes_fillers_and_fixes_spacing(self):
        self.assertEqual(textproc.remove_fillers("Um, I think uh we should go."), "I think we should go.")
        self.assertEqual(textproc.remove_fillers("So hmm that is mmm interesting"), "So that is interesting")

    def test_does_not_touch_real_words(self):
        for t in ("My umbrella is here.", "We ate hummus.", "Ahead of schedule.", "Hello there."):
            self.assertEqual(textproc.remove_fillers(t), t)

    def test_keeps_capital_after_removing_first_word(self):
        self.assertEqual(textproc.remove_fillers("Uh, the meeting is at noon."), "The meeting is at noon.")

    def test_custom_words_fix_near_misses(self):
        c = ["Wanjiru Kamau", "Kubernetes"]
        self.assertEqual(textproc.apply_custom_words("call wangiru kamau about kubernetes", c),
                         "call Wanjiru Kamau about Kubernetes")
        self.assertEqual(textproc.apply_custom_words("Kubernetes, again.", c), "Kubernetes, again.")

    def test_custom_words_leave_unrelated_text_alone(self):
        self.assertEqual(textproc.apply_custom_words("the cat sat on the mat", ["Kubernetes", "Wanjiru"]),
                         "the cat sat on the mat")

    def test_custom_word_threshold_zero_is_exact_only(self):
        self.assertEqual(textproc.apply_custom_words("wangiru", ["Wanjiru"], 0.0), "wangiru")

    def test_finalize_uses_settings(self):
        s = {"filler_removal": True, "custom_words": ["Kubernetes"], "append_trailing_space": True,
             "word_correction_threshold": 0.18}
        self.assertEqual(textproc.finalize("um deploy to kubernetes", s), "deploy to Kubernetes ")
        self.assertEqual(textproc.finalize("   ", s), "")
        s["filler_removal"] = False
        self.assertTrue(textproc.finalize("um yes", s).startswith("um"))


class K:
    """Stand-in for a pynput key."""
    def __init__(self, name):
        self.name = name
    def __repr__(self):
        return self.name


CTRL, SHIFT, ALT, SPACE, ESC, T = K("ctrl"), K("shift"), K("alt"), K("space"), K("esc"), K("t")


class FakeCtrl:
    def __init__(self):
        self.state = "idle"
        self.calls = []

    def start(self):
        self.state = "recording"; self.calls.append("start")

    def stop(self):
        self.state = "idle"; self.calls.append("stop")

    def cancel(self, silent=False):
        self.state = "idle"; self.calls.append("cancel-silent" if silent else "cancel")


class Clock:
    def __init__(self):
        self.t = 100.0
    def __call__(self):
        return self.t


class HotkeyTests(unittest.TestCase):
    def setUp(self):
        from dictation import DictationHotkey
        self.c, self.clock, self.pressed = FakeCtrl(), Clock(), set()
        self.hk = DictationHotkey(self.c, clock=self.clock)
        self.hk.configure({CTRL, SHIFT}, {ESC}, "hold_or_toggle", 300)

    def down(self, *keys):
        for k in keys:
            self.pressed.add(k); self.hk.on_press(k, self.pressed)

    def up(self, *keys):
        for k in keys:
            self.pressed.discard(k); self.hk.on_release(k, self.pressed)

    def test_hold_to_talk(self):
        self.down(CTRL, SHIFT); self.clock.t += 1.2; self.up(SHIFT, CTRL)
        self.assertEqual(self.c.calls, ["start", "stop"])

    def test_quick_tap_keeps_recording_until_next_press(self):
        self.down(CTRL, SHIFT); self.clock.t += 0.1; self.up(SHIFT, CTRL)
        self.assertEqual(self.c.calls, ["start"])
        self.clock.t += 3; self.down(CTRL, SHIFT); self.up(SHIFT, CTRL)
        self.assertEqual(self.c.calls, ["start", "stop"])

    def test_threshold_is_configurable(self):
        self.hk.configure({CTRL, SHIFT}, {ESC}, "hold_or_toggle", 800)
        self.down(CTRL, SHIFT); self.clock.t += 0.5; self.up(SHIFT, CTRL)
        self.assertEqual(self.c.calls, ["start"])                 # 500 ms < 800 ms -> still a tap

    def test_hold_mode_always_stops_on_release(self):
        self.hk.configure({CTRL, SHIFT}, {ESC}, "hold", 300)
        self.down(CTRL, SHIFT); self.clock.t += 0.05; self.up(SHIFT, CTRL)
        self.assertEqual(self.c.calls, ["start", "stop"])

    def test_toggle_mode(self):
        self.hk.configure({CTRL, SHIFT}, {ESC}, "toggle", 300)
        self.down(CTRL, SHIFT); self.clock.t += 2; self.up(SHIFT, CTRL)
        self.assertEqual(self.c.calls, ["start"])                 # releasing does nothing
        self.down(CTRL, SHIFT); self.up(SHIFT, CTRL)
        self.assertEqual(self.c.calls, ["start", "stop"])

    def test_auto_repeat_does_not_restart(self):
        self.down(CTRL, SHIFT, SHIFT, SHIFT, SHIFT)
        self.assertEqual(self.c.calls, ["start"])

    def test_other_shortcut_with_same_modifiers_is_cancelled_silently(self):
        self.down(CTRL, SHIFT); self.clock.t += 0.2; self.down(T)    # Ctrl+Shift+T
        self.assertEqual(self.c.calls, ["start", "cancel-silent"])
        self.up(T, SHIFT, CTRL)
        self.assertEqual(self.c.calls, ["start", "cancel-silent"])  # release must not stop/start anything

    def test_extra_key_after_a_second_does_not_cancel(self):
        self.down(CTRL, SHIFT); self.clock.t += 1.5; self.down(T)
        self.assertEqual(self.c.calls, ["start"])

    def test_non_modifier_combo_is_not_cancelled_by_other_keys(self):
        self.hk.configure({CTRL, ALT, SPACE}, {ESC}, "hold_or_toggle", 300)
        self.down(CTRL, ALT, SPACE); self.down(T)
        self.assertEqual(self.c.calls, ["start"])

    def test_escape_cancels(self):
        self.down(CTRL, SHIFT); self.clock.t += 0.1; self.up(SHIFT, CTRL)      # toggled on
        self.down(ESC)
        self.assertEqual(self.c.calls, ["start", "cancel"])

    def test_disabled_does_nothing(self):
        self.hk.configure({CTRL, SHIFT}, {ESC}, "hold", 300, enabled=False)
        self.down(CTRL, SHIFT); self.up(SHIFT, CTRL)
        self.assertEqual(self.c.calls, [])

    def test_ignored_while_transcribing(self):
        self.c.state = "transcribing"
        self.down(CTRL, SHIFT); self.up(SHIFT, CTRL)
        self.assertEqual(self.c.calls, [])


class DummyOverlay:
    position, live_text = "bottom", True
    def __getattr__(self, name):
        return lambda *a, **k: None
    def push_level(self, v):
        pass


class FakeRec:
    audio = np.zeros(0, np.float32)
    def __init__(self, always_on=False, device=None):
        self.on_level = None
    def prepare(self): pass
    def start(self): pass
    def snapshot(self, last_s=None): return self.audio
    def stop(self): return self.audio
    def shutdown(self): pass


class FakeEngine:
    def __init__(self, text): self.text, self.got = text, []
    def transcribe(self, audio, language=None):
        self.got.append((len(audio), language)); return self.text


class DictationFlowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="mt_dict_")
        os.environ["APPDATA"] = cls.tmp
        import importlib
        import app as appmod
        cls.app = importlib.reload(appmod)
        import dictation, engines
        cls.dictation, cls.engines = dictation, engines
        dictation.get_overlay = lambda: DummyOverlay()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def setUp(self):
        self.pasted, self.notes = [], []
        self.eng = FakeEngine("um, send the proposal to kubernetes today")
        self.dictation.trim_to_speech = lambda a: a
        self.engines.get_engine = lambda name: self.eng
        self.engines.available = lambda n: True
        self.engines.is_cached = lambda n: True
        FakeRec.audio = (np.random.default_rng(1).standard_normal(SR * 2) * 0.05).astype(np.float32)
        self.app.save_settings({"dictation_engine": "small", "custom_words": ["Kubernetes"], "filler_removal": True,
                                "append_trailing_space": False, "dictation_history": True, "save_audio": False})
        self.d = self.dictation.Dictation(self.app, notify=self.notes.append, recorder_factory=FakeRec,
                                          paste_fn=lambda text, **kw: self.pasted.append((text, kw)))

    def run_cycle(self, wait=5.0):
        self.d.start(); time.sleep(0.05); self.d.stop()
        end = time.time() + wait
        while self.d.state != "idle" and time.time() < end:
            time.sleep(0.02)
        self.assertEqual(self.d.state, "idle", "dictation never finished")

    def test_full_cycle_pastes_cleaned_text(self):
        self.run_cycle()
        self.assertEqual(len(self.pasted), 1)
        text, kw = self.pasted[0]
        self.assertEqual(text, "send the proposal to Kubernetes today")     # filler gone, custom word applied
        self.assertEqual(kw["method"], "ctrl_v")
        self.assertEqual(kw["clipboard"], "restore")

    def test_saved_to_library_as_dictation(self):
        before = len(self.app._load_index())
        self.run_cycle()
        idx = self.app._load_index()
        self.assertEqual(len(idx), before + 1)
        self.assertEqual(idx[0]["kind"], "dictation")
        self.assertIn("Kubernetes", idx[0]["preview"])

    def test_history_can_be_turned_off(self):
        self.app.save_settings({"dictation_history": False})
        before = len(self.app._load_index())
        self.run_cycle()
        self.assertEqual(len(self.app._load_index()), before)
        self.assertEqual(len(self.pasted), 1)

    def test_silence_pastes_nothing(self):
        self.dictation.trim_to_speech = lambda a: None
        self.run_cycle()
        self.assertEqual(self.pasted, [])
        self.assertEqual(self.eng.got, [])                                  # the engine never saw it

    def test_too_short_is_dropped(self):
        FakeRec.audio = np.zeros(int(SR * 0.1), np.float32)
        self.run_cycle()
        self.assertEqual(self.pasted, [])

    def test_engine_error_is_reported_and_recovers(self):
        self.engines.get_engine = lambda name: (_ for _ in ()).throw(RuntimeError("boom"))
        self.run_cycle()
        self.assertTrue(any("boom" in n for n in self.notes))
        self.assertEqual(self.d.state, "idle")
        self.engines.get_engine = lambda name: self.eng
        self.run_cycle()
        self.assertEqual(len(self.pasted), 1)                               # works again afterwards

    def test_cancel_discards(self):
        self.d.start(); self.d.cancel()
        time.sleep(0.1)
        self.assertEqual(self.pasted, [])
        self.assertEqual(self.d.state, "idle")

    def test_cannot_start_twice(self):
        self.assertTrue(self.d.start())
        self.assertFalse(self.d.start())
        self.d.cancel()

    def test_falls_back_to_bundled_whisper_until_parakeet_is_downloaded(self):
        self.app.save_settings({"dictation_engine": "parakeet-v3"})
        self.engines.is_cached = lambda n: n != "parakeet-v3"
        self.assertEqual(self.d._engine_name(self.app.load_settings()), "base")
        self.engines.is_cached = lambda n: True
        self.assertEqual(self.d._engine_name(self.app.load_settings()), "parakeet-v3")

    def test_whisper_gets_the_language_parakeet_does_not(self):
        self.app.save_settings({"dictation_language": "sw"})
        self.run_cycle()
        self.assertEqual(self.eng.got[-1][1], "sw")


class DesktopWiringTests(unittest.TestCase):
    """Real pynput Key objects through desktop.py's handlers (no OS-level key injection)."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="mt_wire_")
        os.environ["APPDATA"] = cls.tmp
        import importlib
        import app as appmod
        importlib.reload(appmod)
        import desktop
        cls.desktop = desktop
        from pynput import keyboard as kb
        cls.kb = kb

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def setUp(self):
        import dictation
        d = self.desktop
        self.ctrl = FakeCtrl()
        d._dict_ctrl = self.ctrl
        d._dict_keys = dictation.DictationHotkey(self.ctrl)
        d._pressed.clear()
        kb = d._init_pynput_maps()
        d._dict_keys.configure(d._parse_combo(kb, "<ctrl>+<shift>"), d._parse_combo(kb, "<esc>"),
                               "hold_or_toggle", 300)
        # keep the meeting hotkey out of the way
        d._record_combo = d._parse_combo(kb, "<ctrl>+<alt>+r")

    def tearDown(self):
        self.desktop._dict_ctrl = None
        self.desktop._dict_keys = None

    def test_left_ctrl_left_shift_matches_a_generic_ctrl_shift_binding(self):
        kb, d = self.kb, self.desktop
        d._on_key_press(kb.Key.ctrl_l); d._on_key_press(kb.Key.shift_l)
        self.assertEqual(self.ctrl.calls, ["start"])
        time.sleep(0.35)
        d._on_key_release(kb.Key.shift_l); d._on_key_release(kb.Key.ctrl_l)
        self.assertEqual(self.ctrl.calls, ["start", "stop"])            # held > 300 ms = push-to-talk

    def test_right_hand_modifiers_work_too(self):
        kb, d = self.kb, self.desktop
        d._on_key_press(kb.Key.ctrl_r); d._on_key_press(kb.Key.shift_r)
        self.assertEqual(self.ctrl.calls, ["start"])
        d._on_key_release(kb.Key.shift_r); d._on_key_release(kb.Key.ctrl_r)

    def test_ctrl_shift_t_is_not_dictation(self):
        kb, d = self.kb, self.desktop
        d._on_key_press(kb.Key.ctrl_l); d._on_key_press(kb.Key.shift_l)
        d._on_key_press(kb.KeyCode.from_char("t"))
        self.assertEqual(self.ctrl.calls, ["start", "cancel-silent"])

    def _meeting_ctrl_alt(self):
        d, kb = self.desktop, self.kb
        d.apply_hotkey("<ctrl>+<alt>", "<esc>", False)
        calls = []
        self._orig_toggle = d._toggle_record
        d._toggle_record = lambda: calls.append("toggle")
        self.addCleanup(lambda: setattr(d, "_toggle_record", self._orig_toggle))
        d._pressed.clear()
        return calls

    def test_meeting_ctrl_alt_toggles_on_release_not_on_press(self):
        kb, d = self.kb, self.desktop
        calls = self._meeting_ctrl_alt()
        d._on_key_press(kb.Key.ctrl_l); d._on_key_press(kb.Key.alt_l)
        self.assertEqual(calls, [])                                   # nothing yet: wait for release
        d._on_key_release(kb.Key.alt_l); d._on_key_release(kb.Key.ctrl_l)
        self.assertEqual(calls, ["toggle"])                           # exactly once

    def test_altgr_typing_does_not_start_a_recording(self):
        # AltGr is Ctrl+Alt on many layouts: typing "@" or a euro sign must never toggle a meeting.
        kb, d = self.kb, self.desktop
        calls = self._meeting_ctrl_alt()
        d._on_key_press(kb.Key.ctrl_l); d._on_key_press(kb.Key.alt_r)
        d._on_key_press(kb.KeyCode.from_char("q"))
        d._on_key_release(kb.KeyCode.from_char("q")); d._on_key_release(kb.Key.alt_r); d._on_key_release(kb.Key.ctrl_l)
        self.assertEqual(calls, [])

    def test_meeting_ctrl_alt_works_repeatedly(self):
        kb, d = self.kb, self.desktop
        calls = self._meeting_ctrl_alt()
        for _ in range(3):
            d._on_key_press(kb.Key.ctrl_l); d._on_key_press(kb.Key.alt_l)
            d._on_key_release(kb.Key.alt_l); d._on_key_release(kb.Key.ctrl_l)
        self.assertEqual(calls, ["toggle"] * 3)

    def test_ctrl_alt_plus_a_letter_hotkey_still_toggles_immediately(self):
        kb, d = self.kb, self.desktop
        d.apply_hotkey("<ctrl>+<alt>+r", "<esc>", False)
        calls = []
        orig = d._toggle_record
        d._toggle_record = lambda: calls.append("toggle")
        self.addCleanup(lambda: setattr(d, "_toggle_record", orig))
        d._pressed.clear()
        d._on_key_press(kb.Key.ctrl_l); d._on_key_press(kb.Key.alt_l); d._on_key_press(kb.KeyCode.from_char("r"))
        self.assertEqual(calls, ["toggle"])

    def test_meeting_hotkey_does_not_trigger_dictation(self):
        kb, d = self.kb, self.desktop
        d._on_key_press(kb.Key.ctrl_l); d._on_key_press(kb.Key.alt_l); d._on_key_press(kb.KeyCode.from_char("r"))
        self.assertEqual(self.ctrl.calls, [])


class RetentionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="mt_ret_")
        os.environ["APPDATA"] = cls.tmp
        import importlib
        import app as appmod
        cls.app = importlib.reload(appmod)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_dictations_never_push_meetings_out(self):
        a = self.app
        a.save_settings({"history_limit": 3, "dictation_history_limit": 2})
        line = [{"idx": 1, "start": 0, "end": 1, "text": "x", "wall": "", "speaker": None}]
        n = 0
        def add(kind, minute):
            nonlocal n
            n += 1
            sid = f"2026-11-20_10-{minute:02d}-00_{n:06x}"
            a.save_session_cache(sid, line, kind, "p", "small", "en", False, None, None, None, None,
                                 created_at=f"2026-11-20T10:{minute:02d}:00")
        for m in range(4):
            add("live", m)                      # 4 meetings, limit 3
        for m in range(10, 20):
            add("dictation", m)                 # 10 dictations (newer), limit 2
        kinds = [e["kind"] for e in a._load_index()]
        self.assertEqual(kinds.count("live"), 3)
        self.assertEqual(kinds.count("dictation"), 2)


class HandyImportTests(unittest.TestCase):
    # Binding strings exactly as they appear in this user's Handy settings.
    def test_binding_conversion(self):
        f = handy_import.binding_to_combo
        self.assertEqual(f("ctrl_left+shift_left"), "<ctrl>+<shift>")
        self.assertEqual(f("ctrl+shift+space"), "<ctrl>+<shift>+<space>")
        self.assertEqual(f("escape"), "<esc>")
        self.assertEqual(f("alt+r"), "<alt>+r")
        self.assertEqual(f("f9"), "<f9>")

    def test_settings_mapping(self):
        handy = {
            "bindings": {"transcribe": {"current_binding": "ctrl_left+shift_left"},
                         "cancel": {"current_binding": "escape"}},
            "shortcut_activation": "hold_or_toggle", "hold_threshold_ms": 300,
            "paste_method": "ctrl_v", "clipboard_handling": "dont_modify", "paste_delay_ms": 60,
            "append_trailing_space": False, "filler_word_removal_enabled": True, "audio_feedback": False,
            "always_on_microphone": False, "custom_words": ["Wanjiru"], "word_correction_threshold": 0.18,
            "overlay_position": "bottom", "overlay_style": "live", "selected_language": "auto",
            "selected_model": "handy-computer/multitalker-parakeet-streaming-0.6b-v1-gguf/x.gguf",
            "model_unload_timeout": "min5",
            "post_process_api_keys": {"openai": "sk-SECRET"},
        }
        m = handy_import.map_settings(handy)
        self.assertEqual(m["dictation_hotkey"], "<ctrl>+<shift>")
        self.assertEqual(m["cancel_hotkey"], "<esc>")
        self.assertEqual(m["dictation_mode"], "hold_or_toggle")
        self.assertEqual(m["dictation_hold_ms"], 300)
        self.assertEqual(m["clipboard_handling"], "restore")
        self.assertEqual(m["dictation_engine"], "parakeet-v3")
        self.assertEqual(m["dictation_language"], "")
        self.assertTrue(m["overlay_live"])
        self.assertEqual(m["model_unload_minutes"], 5)
        self.assertEqual(m["custom_words"], ["Wanjiru"])
        self.assertNotIn("SECRET", repr(m))                      # keys are never read into our settings

    def test_history_import_is_idempotent_and_keeps_dates_and_audio(self):
        tmp = tempfile.mkdtemp(prefix="mt_handy_")
        os.environ["APPDATA"] = tmp
        try:
            import importlib
            import app as appmod
            app = importlib.reload(appmod)
            hd = os.path.join(tmp, "handyfake")
            os.makedirs(os.path.join(hd, "recordings"))
            with wave.open(os.path.join(hd, "recordings", "handy-1.wav"), "wb") as w:
                w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes(b"\0\0" * SR * 2)
            c = sqlite3.connect(os.path.join(hd, "history.db"))
            c.execute("create table transcription_history (id integer primary key, file_name text, timestamp integer, "
                      "saved boolean, title text, transcription_text text, post_processed_text text, "
                      "post_process_prompt text, post_process_requested boolean)")
            ts = int(time.mktime((2026, 10, 20, 9, 30, 0, 0, 0, -1)))
            c.executemany("insert into transcription_history(file_name,timestamp,saved,transcription_text,post_processed_text) values (?,?,?,?,?)",
                          [("handy-1.wav", ts, 0, "first dictation", None),
                           ("handy-2.wav", ts + 60, 0, "second one", "Second one, polished."),
                           ("handy-3.wav", ts + 120, 0, "", None)])      # empty -> skipped
            c.commit(); c.close()
            r1 = handy_import.import_history(app, hd)
            self.assertEqual(r1, {"imported": 2, "skipped": 1})
            r2 = handy_import.import_history(app, hd)
            self.assertEqual(r2["imported"], 0)                           # safe to run twice
            idx = {e["preview"]: e for e in app._load_index()}
            self.assertTrue(idx["first dictation"]["has_audio"])
            self.assertEqual(idx["first dictation"]["created_at"][:16], "2026-10-20T09:30")
            self.assertIn("Second one, polished.", idx)                    # post-processed text wins
            self.assertFalse(idx["Second one, polished."]["has_audio"])    # no wav on disk for that one
            self.assertTrue(all(e["kind"] == "dictation" for e in idx.values()))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
