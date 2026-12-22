"""
Put text into whatever window has focus, the way Handy does: set the clipboard, send
Ctrl+V, put your old clipboard back. Windows only (ctypes, no extra dependency).

Things that matter and are easy to get wrong:
  * wait for the hotkey's modifiers to be released first, or Ctrl+Shift is still down and the
    target gets Ctrl+Shift+V ("paste as plain text") instead of Ctrl+V;
  * never destroy a non-text clipboard (an image, copied files): fall back to typing instead;
  * give the target app a moment (paste_delay_ms) to take the clipboard before and after.
"""

import ctypes
import sys
import time
from ctypes import wintypes

CF_UNICODETEXT = 13
VK = {"shift": 0x10, "ctrl": 0x11, "alt": 0x12, "lwin": 0x5B, "rwin": 0x5C}

_IS_WIN = sys.platform == "win32"
if _IS_WIN:
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    user32.OpenClipboard.argtypes = [wintypes.HWND]
    user32.GetClipboardData.restype = wintypes.HANDLE
    user32.GetClipboardData.argtypes = [wintypes.UINT]
    user32.SetClipboardData.restype = wintypes.HANDLE
    user32.SetClipboardData.argtypes = [wintypes.UINT, wintypes.HANDLE]
    user32.IsClipboardFormatAvailable.argtypes = [wintypes.UINT]
    kernel32.GlobalAlloc.restype = wintypes.HGLOBAL
    kernel32.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
    kernel32.GlobalLock.restype = ctypes.c_void_p
    kernel32.GlobalLock.argtypes = [wintypes.HGLOBAL]
    kernel32.GlobalUnlock.argtypes = [wintypes.HGLOBAL]


def _open_clipboard(tries=20):
    for _ in range(tries):
        if user32.OpenClipboard(None):
            return True
        time.sleep(0.015)
    return False


def clipboard_state():
    """('text', str) | ('empty', None) | ('other', None) -- 'other' = image/files we can't restore."""
    if not _IS_WIN or not _open_clipboard():
        return ("other", None)
    try:
        if user32.IsClipboardFormatAvailable(CF_UNICODETEXT):
            h = user32.GetClipboardData(CF_UNICODETEXT)
            p = kernel32.GlobalLock(h) if h else None
            if p:
                try:
                    return ("text", ctypes.wstring_at(p))
                finally:
                    kernel32.GlobalUnlock(h)
        return ("empty", None) if user32.CountClipboardFormats() == 0 else ("other", None)
    finally:
        user32.CloseClipboard()


def set_clipboard_text(text):
    if not _IS_WIN or not _open_clipboard():
        return False
    try:
        user32.EmptyClipboard()
        data = (text + "\0").encode("utf-16-le")
        h = kernel32.GlobalAlloc(0x0002, len(data))          # GMEM_MOVEABLE
        p = kernel32.GlobalLock(h)
        ctypes.memmove(p, data, len(data))
        kernel32.GlobalUnlock(h)
        return bool(user32.SetClipboardData(CF_UNICODETEXT, h))
    finally:
        user32.CloseClipboard()


def clear_clipboard():
    if _IS_WIN and _open_clipboard():
        try:
            user32.EmptyClipboard()
        finally:
            user32.CloseClipboard()


def wait_modifiers_released(timeout=1.5):
    """Block until Ctrl/Shift/Alt/Win are all up (the hotkey chord may still be held)."""
    if not _IS_WIN:
        return True
    end = time.time() + timeout
    while time.time() < end:
        if not any(user32.GetAsyncKeyState(vk) & 0x8000 for vk in VK.values()):
            return True
        time.sleep(0.02)
    return False


def _controller():
    from pynput import keyboard as kb
    return kb, kb.Controller()


def _send_chord(kb, c, *mods_then_key):
    *mods, key = mods_then_key
    for m in mods:
        c.press(m)
    c.press(key); c.release(key)
    for m in reversed(mods):
        c.release(m)


def paste(text, *, method="ctrl_v", clipboard="restore", delay_ms=60, after_ms=60):
    """Insert `text` at the cursor. Returns the method actually used ('ctrl_v', 'ctrl_shift_v',
    'type', or 'clipboard' when only copied)."""
    if not text:
        return None
    kb, c = _controller()
    wait_modifiers_released()

    if clipboard == "copy":
        # Leave the transcript on the clipboard (no restore); still paste it.
        set_clipboard_text(text)
        time.sleep(delay_ms / 1000)
        _send_chord(kb, c, kb.Key.ctrl, "v") if method != "ctrl_shift_v" else _send_chord(kb, c, kb.Key.ctrl, kb.Key.shift, "v")
        return method if method != "type" else "ctrl_v"

    state, old = clipboard_state()
    if method == "type" or state == "other":
        # Typing never touches the clipboard -- also the safe choice when it holds an image/files.
        c.type(text)
        return "type"

    set_clipboard_text(text)
    time.sleep(delay_ms / 1000)
    if method == "ctrl_shift_v":
        _send_chord(kb, c, kb.Key.ctrl, kb.Key.shift, "v")
    else:
        _send_chord(kb, c, kb.Key.ctrl, "v")
    time.sleep(after_ms / 1000)
    if state == "text":
        set_clipboard_text(old)
    else:
        clear_clipboard()
    return method
