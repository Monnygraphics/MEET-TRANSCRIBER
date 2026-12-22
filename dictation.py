"""
Dictation: press a hotkey, speak, and the text appears in whatever app you're typing in
(the Handy workflow), alongside the meeting transcriber.

    DictationHotkey  -- hold-or-tap / hold / toggle state machine over raw key events
    Dictation        -- record -> trim silence (VAD) -> engine -> clean up -> paste -> History
    MicRecorder      -- microphone only (no loopback), optionally always-on with a pre-roll
"""

import collections
import datetime as dt
import os
import threading
import time
import uuid

import numpy as np

import engines
import paster
import textproc
from overlay import get_overlay
from transcribe import to_mono_16k      # module level: never import inside the audio callback

try:
    import pyaudiowpatch as pyaudio
except Exception:                          # not on Windows / not installed: dictation can't record
    pyaudio = None

SR = 16000
FRAME = 480                      # 30 ms @ 16 kHz
MODIFIERS = {"ctrl", "alt", "shift", "cmd", "ctrl_l", "ctrl_r", "alt_l", "alt_r", "alt_gr",
             "shift_l", "shift_r", "cmd_l", "cmd_r"}
SHOW_DELAY_S = 0.22              # overlay/sound appear only if recording survives this long


# ------------------------------------------------------------------ audio ----
class MicRecorder:
    """Records the microphone only. always_on keeps the stream open (mic indicator stays lit)
    with a short rolling buffer, so the first word after the hotkey isn't clipped."""

    PREROLL_S = 0.5

    def __init__(self, always_on=False, device=None):
        self.always_on = always_on
        self.device = device
        self._pa = None
        self._stream = None
        self._fmt = (SR, 1)
        self._lock = threading.Lock()
        self._ring = collections.deque()
        self._ring_s = 0.0
        self._buf = []
        self._rec = False
        self.level = 0.0
        self.on_level = None
        self._opener = None

    # -- stream ---------------------------------------------------------------
    def _open(self):
        if self._stream is not None:
            return
        self._pa = pyaudio.PyAudio()
        wasapi = self._pa.get_host_api_info_by_type(pyaudio.paWASAPI)
        dev = None
        if self.device not in (None, "", "auto"):
            try:
                d = self._pa.get_device_info_by_index(int(self.device))
                dev = d if d.get("maxInputChannels", 0) > 0 else None
            except Exception:
                dev = None
        if dev is None:
            idx = wasapi.get("defaultInputDevice", -1)
            dev = self._pa.get_device_info_by_index(idx) if idx >= 0 else self._pa.get_default_input_device_info()
        rate, ch = int(dev["defaultSampleRate"]), max(1, int(dev["maxInputChannels"]))
        self._fmt = (rate, ch)
        self._stream = self._pa.open(format=pyaudio.paInt16, channels=ch, rate=rate, input=True,
                                     input_device_index=dev["index"], frames_per_buffer=int(rate * 0.03),
                                     stream_callback=self._cb)
        self.device_name = dev["name"]

    def _cb(self, data, frames, t, status):
        a = to_mono_16k(data, *self._fmt)
        self.level = float(np.sqrt(np.mean(a * a))) if len(a) else 0.0
        with self._lock:
            if self._rec:
                self._buf.append(a)
            elif self.always_on:
                self._ring.append(a)
                self._ring_s += len(a) / SR
                while self._ring_s > self.PREROLL_S and self._ring:
                    self._ring_s -= len(self._ring.popleft()) / SR
        if self.on_level:
            try:
                self.on_level(self.level)
            except Exception:
                pass
        return (None, pyaudio.paContinue)

    def _close(self):
        try:
            if self._stream is not None:
                self._stream.stop_stream(); self._stream.close()
        except Exception:
            pass
        try:
            if self._pa is not None:
                self._pa.terminate()
        except Exception:
            pass
        self._stream = self._pa = None

    # -- control --------------------------------------------------------------
    def prepare(self):
        """Open the stream in the background (called on every hotkey press, and at startup for always-on)."""
        def work():
            try:
                self._open()
            except Exception as e:
                self.error = e
        self.error = None
        self._opener = threading.Thread(target=work, daemon=True)
        self._opener.start()

    def start(self):
        self.prepare()
        with self._lock:
            self._buf = list(self._ring) if self.always_on else []
            self._rec = True

    def snapshot(self, last_s=None):
        with self._lock:
            parts = list(self._buf)
        if not parts:
            return np.zeros(0, np.float32)
        a = np.concatenate(parts)
        return a[-int(last_s * SR):] if last_s else a

    def stop(self):
        if self._opener is not None:
            self._opener.join(timeout=3)
        with self._lock:
            self._rec = False
            parts, self._buf = self._buf, []
        if not self.always_on:
            self._close()
        return np.concatenate(parts) if parts else np.zeros(0, np.float32)

    def shutdown(self):
        self._rec = False
        self._close()


# ------------------------------------------------------------- VAD trimming ---
def trim_to_speech(audio, pad_before=0.25, pad_after=0.35):
    """Return the span from first to last speech (padded), or None when there is no speech.
    Nothing silent ever reaches an engine, which is also what stops 'Thank you.' on silence."""
    from vad import make_vad
    vad = make_vad()
    first = last = None
    for i in range(0, len(audio) - FRAME + 1, FRAME):
        if vad.is_speech(audio[i:i + FRAME]):
            if first is None:
                first = i
            last = i + FRAME
    if first is None:
        return None
    lo = max(0, first - int(pad_before * SR))
    hi = min(len(audio), last + int(pad_after * SR))
    return audio[lo:hi]


# ------------------------------------------------------------- controller -----
class Dictation:
    def __init__(self, appmod, notify=None, recorder_factory=MicRecorder, paste_fn=paster.paste):
        self.app = appmod
        self.notify = notify or (lambda msg: None)
        self._recorder_factory = recorder_factory
        self._paste = paste_fn
        self.state = "idle"                      # idle | recording | transcribing
        self._lock = threading.RLock()
        self._rec = None
        self._t_start = 0.0
        self._token = 0
        self.last_text = ""
        self.last_used = time.time()
        self._preview_busy = False
        self._always = None                      # persistent recorder when 'always-on microphone' is set

    # -- settings ---------------------------------------------------------------
    def settings(self):
        return self.app.load_settings()

    def _engine_name(self, s):
        name = s.get("dictation_engine") or engines.PARAKEET
        if name == engines.PARAKEET and not (engines.available(name) and engines.is_cached(name)):
            return "base"             # bundled; Parakeet is used once it has been downloaded
        return name

    def configure_mic(self, s):
        """Keep the mic open (with a 0.5 s pre-roll) when 'always-on microphone' is set."""
        want = bool(s.get("dictation_always_on")) and bool(s.get("dictation_enabled", True))
        dev = s.get("dictation_mic") or None
        with self._lock:
            if want and (self._always is None or getattr(self._always, "device", None) != dev):
                if self._always is not None:
                    self._always.shutdown()
                self._always = self._recorder_factory(always_on=True, device=dev)
                self._always.prepare()
            elif not want and self._always is not None:
                self._always.shutdown()
                self._always = None

    # -- public -----------------------------------------------------------------
    def toggle(self):
        if self.state == "recording":
            self.stop()
        elif self.state == "idle":
            self.start()

    def start(self):
        with self._lock:
            if self.state != "idle":
                return False
            s = self.settings()
            self.state = "recording"
            self._token += 1
            token = self._token
            self._t_start = time.monotonic()
            self._rec = self._always if self._always is not None else self._recorder_factory(
                always_on=False, device=s.get("dictation_mic") or None)
            ov = get_overlay()
            ov.position = s.get("overlay_position", "bottom")
            ov.live_text = bool(s.get("overlay_live", True))
            self._rec.on_level = ov.push_level
            self._rec.start()
        # Visible/audible feedback only if this wasn't an accidental chord (e.g. Ctrl+Shift+T).
        threading.Timer(SHOW_DELAY_S, self._announce, args=(token,)).start()
        return True

    def _announce(self, token):
        with self._lock:
            if self.state != "recording" or token != self._token:
                return
            s = self.settings()
        get_overlay().show("listening")
        self._beep(880, s)
        if s.get("overlay_live", True) and self._engine_name(s) == engines.PARAKEET:
            threading.Thread(target=self._live_preview, args=(token,), daemon=True).start()

    def stop(self):
        with self._lock:
            if self.state != "recording":
                return False
            self.state = "transcribing"
            rec, self._rec = self._rec, None
            token = self._token
        s = self.settings()
        get_overlay().show("transcribing")
        self._beep(660, s)
        threading.Thread(target=self._process, args=(rec, token), daemon=True).start()
        return True

    def cancel(self, silent=False):
        with self._lock:
            if self.state != "recording":
                return False
            self.state = "idle"
            self._token += 1
            rec, self._rec = self._rec, None
        try:
            rec.stop()
        except Exception:
            pass
        get_overlay().hide()
        if not silent:
            self._beep(440, self.settings())
        return True

    # -- internals ----------------------------------------------------------------
    def _beep(self, hz, s):
        if not s.get("dictation_sounds"):
            return
        def run():
            try:
                import winsound
                winsound.Beep(hz, 70)
            except Exception:
                pass
        threading.Thread(target=run, daemon=True).start()

    def _live_preview(self, token):
        """Show words as you speak (Parakeet is fast enough to re-run on the audio so far)."""
        time.sleep(0.8)
        while True:
            with self._lock:
                if self.state != "recording" or token != self._token or self._rec is None:
                    return
                rec = self._rec
            try:
                audio = rec.snapshot(last_s=14)
                if len(audio) > SR * 0.8:
                    eng = engines.get_engine(engines.PARAKEET)
                    text = eng.transcribe(audio).strip()
                    with self._lock:
                        still = self.state == "recording" and token == self._token
                    if still and text:
                        get_overlay().set_text(text[-90:])
            except Exception:
                pass
            time.sleep(0.9)

    def _process(self, rec, token):
        s = self.settings()
        text = ""
        try:
            audio = rec.stop()
            dur = len(audio) / SR
            if dur < 0.25:
                return
            clip = trim_to_speech(audio)
            if clip is None:
                return                                   # nothing but silence/noise: paste nothing
            name = self._engine_name(s)
            lang = None if name == engines.PARAKEET else (s.get("dictation_language") or None)
            raw = engines.get_engine(name).transcribe(clip, language=lang)
            text = textproc.finalize(raw, s)
            self.last_used = time.time()
            if not text.strip():
                return
            self._paste(text, method=s.get("paste_method", "ctrl_v"),
                        clipboard=s.get("clipboard_handling", "restore"),
                        delay_ms=int(s.get("paste_delay_ms", 60)), after_ms=int(s.get("paste_delay_ms", 60)))
            self.last_text = text
            if s.get("dictation_history", True):
                self._save_history(text.strip(), clip, name, s)
        except Exception as e:
            self.notify(f"Dictation failed: {e}")
        finally:
            with self._lock:
                if self._token == token:
                    self.state = "idle"
            get_overlay().hide()

    def _save_history(self, text, audio, engine_name, s):
        app = self.app
        sid = f"{dt.datetime.now():%Y-%m-%d_%H-%M-%S}_{uuid.uuid4().hex[:6]}"
        audio_path = None
        if s.get("save_audio", True):
            import wave
            audio_path = os.path.join(app.session_cache_dir(sid), "audio.wav")
            with wave.open(audio_path, "wb") as w:
                w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
                w.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())
        line = {"idx": 1, "start": 0.0, "end": round(len(audio) / SR, 2), "text": text,
                "wall": dt.datetime.now().strftime("%H:%M:%S"), "speaker": None}
        app.save_session_cache(sid, [line], "dictation", "dictation", engine_name,
                               s.get("dictation_language") or None, False, "Dictation", audio_path, None, None)


# --------------------------------------------------------------- hotkey -------
class DictationHotkey:
    """hold_or_toggle (Handy's default): hold >= hold_ms = push-to-talk; a quick tap keeps
    recording until the next press.  hold: push-to-talk only.  toggle: press / press."""

    def __init__(self, ctrl, clock=time.monotonic):
        self.ctrl = ctrl
        self.clock = clock
        self.combo, self.cancel_combo = set(), set()
        self.mode, self.hold_ms = "hold_or_toggle", 300
        self.enabled = True
        self._edge = self._cancel_edge = False
        self._chord_held = False
        self._toggled = False
        self._swallow_release = False
        self._t_press = 0.0
        self._mod_only = False

    def configure(self, combo, cancel_combo, mode, hold_ms, enabled=True):
        self.combo, self.cancel_combo = set(combo), set(cancel_combo)
        self.mode = mode if mode in ("hold_or_toggle", "hold", "toggle") else "hold_or_toggle"
        self.hold_ms = int(hold_ms or 300)
        self.enabled = enabled
        self._mod_only = bool(self.combo) and all(self._is_mod(k) for k in self.combo)
        self._edge = self._cancel_edge = self._chord_held = self._toggled = self._swallow_release = False

    @staticmethod
    def _is_mod(k):
        n = getattr(k, "name", None) or str(k)
        return n in MODIFIERS

    def on_press(self, key, pressed):
        if not self.enabled:
            return
        if self.cancel_combo and self.cancel_combo <= pressed and not self._cancel_edge:
            self._cancel_edge = True
            if self.ctrl.state == "recording":
                self.ctrl.cancel()
                self._toggled = False
                self._swallow_release = True
                return
        if self.combo and self.combo <= pressed and not self._edge:
            self._edge = True
            self._chord_held = True
            if self.ctrl.state == "recording":                 # second press of a toggled recording
                self.ctrl.stop()
                self._toggled = False
                self._swallow_release = True
            elif self.ctrl.state == "idle":
                self._t_press = self.clock()
                self._toggled = False
                self._swallow_release = False
                self.ctrl.start()
            return
        if (self._chord_held and self._mod_only and self.ctrl.state == "recording" and not self._toggled
                and key not in self.combo and not self._is_mod(key)
                and (self.clock() - self._t_press) < 1.0):
            # A different shortcut that happens to start with the same modifiers (Ctrl+Shift+T...).
            self.ctrl.cancel(silent=True)
            self._chord_held = False
            self._swallow_release = True

    def on_release(self, key, pressed_after):
        if not self.enabled:
            return
        if self.cancel_combo and not (self.cancel_combo <= pressed_after):
            self._cancel_edge = False
        if self._chord_held and key in self.combo:
            self._chord_held = False
            if self._swallow_release:
                self._swallow_release = False
            elif self.ctrl.state == "recording":
                held_ms = (self.clock() - self._t_press) * 1000
                if self.mode == "hold" or (self.mode == "hold_or_toggle" and held_ms >= self.hold_ms):
                    self.ctrl.stop()
                elif self.mode == "hold_or_toggle":
                    self._toggled = True                          # quick tap: keep recording
        if not (self.combo and self.combo <= pressed_after):
            self._edge = False
