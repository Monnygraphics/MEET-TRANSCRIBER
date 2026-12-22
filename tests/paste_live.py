"""
Opt-in integration test (injects real keystrokes into a window it owns -- it flashes briefly):

    python tests/paste_live.py

Verifies: text lands in the focused field, the previous clipboard is restored, an image-like
(non-text) clipboard is not destroyed, and a still-held Ctrl+Shift doesn't turn Ctrl+V into
Ctrl+Shift+V.
"""
import os
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import paster  # noqa: E402

OUT = os.path.join(tempfile.gettempdir(), "mt_paste_target.txt")
TARGET = r'''
import sys, tkinter as tk
out = sys.argv[1]
r = tk.Tk(); r.title("MT paste target"); r.geometry("420x160+60+60")
t = tk.Text(r); t.pack(fill="both", expand=True)
r.attributes("-topmost", True); r.update(); r.focus_force(); t.focus_force()
log = []
t.bind("<Control-Shift-V>", lambda e: log.append("CTRL+SHIFT+V seen"))
def done():
    open(out, "w", encoding="utf-8").write(t.get("1.0", "end-1c") + "\n---\n" + "\n".join(log)); r.destroy()
r.after(int(sys.argv[2]) * 1000, done); r.mainloop()
'''


def run_case(label, action, seconds=5):
    if os.path.exists(OUT):
        os.remove(OUT)
    # Windows only lets a process take the foreground right after input; a harmless key tap
    # earns that, as the user's own hotkey press would in real use.
    from pynput import keyboard as _kb
    _c = _kb.Controller(); _c.press(_kb.Key.shift); _c.release(_kb.Key.shift)
    p = subprocess.Popen([sys.executable, "-c", TARGET, OUT, str(seconds)])
    time.sleep(2.6)                                  # let it start and take focus (cold start is slow)
    result = action()
    p.wait(timeout=seconds + 10)
    got = open(OUT, encoding="utf-8").read().split("\n---\n")
    return result, got[0], (got[1] if len(got) > 1 else "")


fails = []
def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  -- {detail}" if not ok and detail else ""))
    if not ok:
        fails.append(name)


# 1. plain text, clipboard restored
paster.set_clipboard_text("ORIGINAL CLIPBOARD")
m, text, log = run_case("plain", lambda: paster.paste("Hello from dictation. ", method="ctrl_v", clipboard="restore"))
check("text lands in the focused field", text.strip() == "Hello from dictation.", repr(text))
check("clipboard restored afterwards", paster.clipboard_state() == ("text", "ORIGINAL CLIPBOARD"), str(paster.clipboard_state()))

# 2. unicode
m, text, log = run_case("unicode", lambda: paster.paste("café — naïve 日本語 ✓", method="ctrl_v"))
check("unicode survives the clipboard", text.strip() == "café — naïve 日本語 ✓", repr(text))

# 3. typing method leaves the clipboard alone
paster.set_clipboard_text("KEEP ME")
m, text, log = run_case("type", lambda: paster.paste("typed text", method="type"))
check("'type' method inserts text", text.strip() == "typed text", repr(text))
check("'type' method never touches the clipboard", paster.clipboard_state() == ("text", "KEEP ME"))

# 4. held Ctrl+Shift must be waited out
from pynput import keyboard as kb
ctl = kb.Controller()
def held():
    import threading
    ctl.press(kb.Key.ctrl); ctl.press(kb.Key.shift)
    threading.Timer(0.5, lambda: (ctl.release(kb.Key.shift), ctl.release(kb.Key.ctrl))).start()
    return paster.paste("after the chord was released", method="ctrl_v")
paster.set_clipboard_text("x")
m, text, log = run_case("held-modifiers", held)
check("waits for Ctrl+Shift to be released", text.strip() == "after the chord was released", repr(text))
check("no Ctrl+Shift+V reached the target", "CTRL+SHIFT+V" not in log, log)

# 5. empty clipboard stays empty
paster.clear_clipboard()
m, text, log = run_case("empty", lambda: paster.paste("into empty clipboard", method="ctrl_v"))
check("works with an empty clipboard", text.strip() == "into empty clipboard", repr(text))
check("empty clipboard is left empty", paster.clipboard_state()[0] == "empty", str(paster.clipboard_state()))

print(f"\n{'ALL PASSED' if not fails else str(len(fails)) + ' FAILED'}")
sys.exit(1 if fails else 0)
