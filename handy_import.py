"""
Carry your Handy setup over: hotkey, hold/toggle behaviour, paste options, filler/custom
words, overlay, and the transcription history (text + the saved recordings).

Handy stores everything under %APPDATA%\\com.pais.handy (settings_store.json, history.db,
recordings\\). API keys and anything else secret are never read.
"""

import datetime as dt
import hashlib
import json
import os
import re
import shutil
import sqlite3
import subprocess
import wave

import engines

HANDY_DIR = os.path.join(os.environ.get("APPDATA", ""), "com.pais.handy")

_KEYNAMES = {"escape": "esc", "esc": "esc", "return": "enter", "enter": "enter", "space": "space", "tab": "tab",
             "super": "cmd", "meta": "cmd", "win": "cmd", "windows": "cmd", "control": "ctrl",
             "ctrl": "ctrl", "shift": "shift", "alt": "alt", "option": "alt"}
_SIDE = re.compile(r"_(left|right|l|r)$")


def binding_to_combo(binding):
    """'ctrl_left+shift_left' -> '<ctrl>+<shift>',  'ctrl+shift+space' -> '<ctrl>+<shift>+<space>'."""
    parts = []
    for raw in (binding or "").lower().replace(" ", "").split("+"):
        p = _SIDE.sub("", raw)
        p = _KEYNAMES.get(p, p)
        if not p:
            continue
        parts.append(p if len(p) == 1 else f"<{p}>")
    return "+".join(parts)


def detect():
    """What's there, without reading anything secret."""
    found = os.path.isfile(os.path.join(HANDY_DIR, "settings_store.json"))
    running = False
    try:
        out = subprocess.run(["tasklist", "/FI", "IMAGENAME eq handy.exe", "/FO", "CSV", "/NH"],
                             capture_output=True, text=True, timeout=5).stdout.lower()
        running = "handy.exe" in out
    except Exception:
        pass
    n = 0
    try:
        c = sqlite3.connect(os.path.join(HANDY_DIR, "history.db"))
        n = c.execute("select count(*) from transcription_history").fetchone()[0]
        c.close()
    except Exception:
        pass
    return {"found": found, "running": running, "history_entries": n, "dir": HANDY_DIR}


def map_settings(h):
    """Handy settings dict -> our settings patch."""
    out = {}
    b = (h.get("bindings") or {})
    t = (b.get("transcribe") or {}).get("current_binding")
    if t:
        out["dictation_hotkey"] = binding_to_combo(t)
    c = (b.get("cancel") or {}).get("current_binding")
    if c:
        out["cancel_hotkey"] = binding_to_combo(c)
    act = str(h.get("shortcut_activation", "")).lower()
    if act in ("hold_or_toggle", "hold", "toggle"):
        out["dictation_mode"] = act
    elif act == "push_to_talk":
        out["dictation_mode"] = "hold"
    if isinstance(h.get("hold_threshold_ms"), int):
        out["dictation_hold_ms"] = h["hold_threshold_ms"]
    pm = str(h.get("paste_method", "")).lower()
    out["paste_method"] = {"ctrl_v": "ctrl_v", "ctrl_shift_v": "ctrl_shift_v",
                           "direct": "type", "type": "type", "typing": "type"}.get(pm, "ctrl_v")
    ch = str(h.get("clipboard_handling", "")).lower()
    out["clipboard_handling"] = "copy" if "copy" in ch else "restore"
    for src, dst in (("paste_delay_ms", "paste_delay_ms"), ("word_correction_threshold", "word_correction_threshold")):
        if isinstance(h.get(src), (int, float)):
            out[dst] = h[src]
    for src, dst in (("append_trailing_space", "append_trailing_space"),
                     ("filler_word_removal_enabled", "filler_removal"),
                     ("audio_feedback", "dictation_sounds"),
                     ("always_on_microphone", "dictation_always_on")):
        if isinstance(h.get(src), bool):
            out[dst] = h[src]
    if isinstance(h.get("custom_words"), list):
        out["custom_words"] = [str(w) for w in h["custom_words"] if str(w).strip()]
    if isinstance(h.get("custom_filler_words"), list):
        out["custom_fillers"] = [str(w) for w in h["custom_filler_words"] if str(w).strip()]
    pos = str(h.get("overlay_position", "")).lower()
    if pos in ("bottom", "top", "none"):
        out["overlay_position"] = pos
    if "overlay_style" in h:
        out["overlay_live"] = str(h["overlay_style"]).lower() == "live"
    lang = str(h.get("selected_language", "auto"))
    out["dictation_language"] = "" if lang in ("auto", "", "None") else lang.split("-")[0]
    m = str(h.get("selected_model", "")).lower()
    if "parakeet" in m or "nemotron" in m:
        out["dictation_engine"] = engines.PARAKEET
    elif "turbo" in m:
        out["dictation_engine"] = "turbo"
    elif "small" in m or "medium" in m or "large" in m:
        out["dictation_engine"] = "small"
    elif "base" in m:
        out["dictation_engine"] = "base"
    elif "tiny" in m:
        out["dictation_engine"] = "tiny"
    mu = str(h.get("model_unload_timeout", ""))
    mm = re.match(r"min(\d+)", mu)
    if mm:
        out["model_unload_minutes"] = int(mm.group(1))
    elif mu.lower() in ("never", "none"):
        out["model_unload_minutes"] = 0
    return out


def _wav_seconds(path):
    try:
        with wave.open(path) as w:
            return w.getnframes() / float(w.getframerate())
    except Exception:
        return None


def import_history(appmod, handy_dir=None):
    """Copy Handy's history into the Library as 'dictation' entries. Safe to run twice."""
    handy_dir = handy_dir or HANDY_DIR
    db = os.path.join(handy_dir, "history.db")
    if not os.path.isfile(db):
        return {"imported": 0, "skipped": 0}
    c = sqlite3.connect(db)
    rows = c.execute("select file_name, timestamp, transcription_text, post_processed_text "
                     "from transcription_history order by timestamp").fetchall()
    c.close()
    existing = {e["session_id"] for e in appmod._load_index()}
    imported = skipped = 0
    for file_name, ts, text, pp in rows:
        text = (pp or text or "").strip()
        if not text:
            skipped += 1
            continue
        when = dt.datetime.fromtimestamp(ts)
        tag = hashlib.sha1(f"handy:{file_name}".encode()).hexdigest()[:6]
        sid = f"{when:%Y-%m-%d_%H-%M-%S}_{tag}"
        if sid in existing:
            skipped += 1
            continue
        wav = os.path.join(handy_dir, "recordings", file_name)
        dur = _wav_seconds(wav)
        audio_path = None
        if dur is not None:
            audio_path = os.path.join(appmod.session_cache_dir(sid), "audio.wav")
            shutil.copyfile(wav, audio_path)
        line = {"idx": 1, "start": 0.0, "end": round(dur or 0, 2), "text": text,
                "wall": f"{when:%H:%M:%S}", "speaker": None}
        appmod.save_session_cache(sid, [line], "dictation", "dictation", "handy", None, False,
                                  "Dictation (from Handy)", audio_path, None, None,
                                  created_at=when.isoformat(timespec="seconds"))
        imported += 1
    return {"imported": imported, "skipped": skipped}


def import_all(appmod):
    p = os.path.join(HANDY_DIR, "settings_store.json")
    if not os.path.isfile(p):
        return {"ok": False, "error": "Handy's settings were not found on this PC."}
    j = json.load(open(p, encoding="utf-8"))
    patch = map_settings(j.get("settings", j))
    appmod.save_settings(patch)
    hist = import_history(appmod)
    return {"ok": True, "settings": patch, **hist}
