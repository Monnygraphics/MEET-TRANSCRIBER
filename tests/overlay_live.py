"""
Opt-in visual test: shows the dictation pill for a moment, screenshots it, and checks it never
steals the foreground window.      python tests/overlay_live.py
"""
import ctypes
import math
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from PIL import ImageGrab  # noqa: E402
import overlay             # noqa: E402

OUT = os.path.join(ROOT, "tests", "ui", "shots")
os.makedirs(OUT, exist_ok=True)
user32 = ctypes.WinDLL("user32")
user32.GetForegroundWindow.restype = ctypes.c_void_p

ov = overlay.get_overlay()
fg_before = user32.GetForegroundWindow()
ov.show("listening")
for i in range(40):
    ov.push_level(0.15 + 0.7 * abs(math.sin(i / 3.0)))
    time.sleep(0.03)
fg_during = user32.GetForegroundWindow()
time.sleep(0.2)
sw, sh = user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)
img = ImageGrab.grab()
img.crop((sw // 2 - 260, sh - 190, sw // 2 + 260, sh)).save(os.path.join(OUT, "overlay_listening.png"))

ov.set_text("Please send the updated proposal to the finance team before the end of the")
time.sleep(0.4)
ImageGrab.grab().crop((sw // 2 - 260, sh - 190, sw // 2 + 260, sh)).save(os.path.join(OUT, "overlay_live.png"))

ov.show("transcribing"); time.sleep(0.5)
ImageGrab.grab().crop((sw // 2 - 260, sh - 190, sw // 2 + 260, sh)).save(os.path.join(OUT, "overlay_transcribing.png"))
ov.hide(); time.sleep(0.3)
fg_after = user32.GetForegroundWindow()

print("PASS" if fg_before == fg_during == fg_after else "FAIL", "foreground window unchanged while the overlay was shown",
      f"(before={fg_before}, during={fg_during}, after={fg_after})")
print("screen", sw, "x", sh, "-> screenshots in tests/ui/shots/overlay_*.png")
