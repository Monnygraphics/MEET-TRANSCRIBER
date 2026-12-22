"""
A small always-on-top pill shown while dictating (waveform + status + optional live text).

Native Win32 window via ctypes, deliberately:
  * WS_EX_NOACTIVATE + SW_SHOWNOACTIVATE -- it never takes focus, so the paste still lands in
    the app you were typing in;
  * WS_EX_TRANSPARENT -- clicks pass straight through it;
  * no extra dependency, and it runs in its own thread so it can't block the hotkey listener.
"""

import ctypes
import sys
import threading
import time
from ctypes import wintypes as w

IS_WIN = sys.platform == "win32"

W_NORMAL, W_LIVE = (300, 46), (380, 78)
BARS = 28

# COLORREF is 0x00BBGGRR
def rgb(r, g, b):
    return r | (g << 8) | (b << 16)

C_BG, C_TEXT, C_MUTED = rgb(22, 24, 29), rgb(236, 238, 242), rgb(155, 162, 174)
C_REC, C_ACCENT = rgb(242, 84, 91), rgb(61, 214, 192)

if IS_WIN:
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    LRESULT = ctypes.c_ssize_t
    WNDPROC = ctypes.WINFUNCTYPE(LRESULT, w.HWND, w.UINT, w.WPARAM, w.LPARAM)

    class WNDCLASSW(ctypes.Structure):
        _fields_ = [("style", w.UINT), ("lpfnWndProc", WNDPROC), ("cbClsExtra", ctypes.c_int),
                    ("cbWndExtra", ctypes.c_int), ("hInstance", w.HINSTANCE), ("hIcon", w.HICON),
                    ("hCursor", w.HANDLE), ("hbrBackground", w.HBRUSH), ("lpszMenuName", w.LPCWSTR),
                    ("lpszClassName", w.LPCWSTR)]

    class PAINTSTRUCT(ctypes.Structure):
        _fields_ = [("hdc", w.HDC), ("fErase", w.BOOL), ("rcPaint", w.RECT), ("fRestore", w.BOOL),
                    ("fIncUpdate", w.BOOL), ("rgbReserved", ctypes.c_byte * 32)]

    user32.DefWindowProcW.argtypes = [w.HWND, w.UINT, w.WPARAM, w.LPARAM]
    user32.DefWindowProcW.restype = LRESULT
    user32.CreateWindowExW.argtypes = [w.DWORD, w.LPCWSTR, w.LPCWSTR, w.DWORD, ctypes.c_int, ctypes.c_int,
                                       ctypes.c_int, ctypes.c_int, w.HWND, w.HMENU, w.HINSTANCE, w.LPVOID]
    user32.CreateWindowExW.restype = w.HWND
    user32.RegisterClassW.argtypes = [ctypes.POINTER(WNDCLASSW)]
    user32.GetMessageW.argtypes = [ctypes.POINTER(w.MSG), w.HWND, w.UINT, w.UINT]
    user32.DispatchMessageW.argtypes = [ctypes.POINTER(w.MSG)]
    user32.TranslateMessage.argtypes = [ctypes.POINTER(w.MSG)]
    user32.PostMessageW.argtypes = [w.HWND, w.UINT, w.WPARAM, w.LPARAM]
    user32.SetTimer.argtypes = [w.HWND, ctypes.c_size_t, w.UINT, w.LPVOID]
    user32.BeginPaint.argtypes = [w.HWND, ctypes.POINTER(PAINTSTRUCT)]
    user32.BeginPaint.restype = w.HDC
    user32.EndPaint.argtypes = [w.HWND, ctypes.POINTER(PAINTSTRUCT)]
    user32.FillRect.argtypes = [w.HDC, ctypes.POINTER(w.RECT), w.HBRUSH]
    user32.DrawTextW.argtypes = [w.HDC, w.LPCWSTR, ctypes.c_int, ctypes.POINTER(w.RECT), w.UINT]
    user32.GetClientRect.argtypes = [w.HWND, ctypes.POINTER(w.RECT)]
    user32.InvalidateRect.argtypes = [w.HWND, ctypes.c_void_p, w.BOOL]
    user32.ShowWindow.argtypes = [w.HWND, ctypes.c_int]
    user32.SetWindowPos.argtypes = [w.HWND, w.HWND, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, w.UINT]
    user32.SetLayeredWindowAttributes.argtypes = [w.HWND, w.COLORREF, ctypes.c_ubyte, w.DWORD]
    user32.SetWindowRgn.argtypes = [w.HWND, w.HRGN, w.BOOL]
    user32.SystemParametersInfoW.argtypes = [w.UINT, w.UINT, ctypes.c_void_p, w.UINT]
    gdi32.CreateSolidBrush.argtypes = [w.COLORREF]
    gdi32.CreateSolidBrush.restype = w.HBRUSH
    gdi32.CreateCompatibleDC.argtypes = [w.HDC]
    gdi32.CreateCompatibleDC.restype = w.HDC
    gdi32.CreateCompatibleBitmap.argtypes = [w.HDC, ctypes.c_int, ctypes.c_int]
    gdi32.CreateCompatibleBitmap.restype = w.HBITMAP
    gdi32.SelectObject.argtypes = [w.HDC, w.HGDIOBJ]
    gdi32.SelectObject.restype = w.HGDIOBJ
    gdi32.DeleteObject.argtypes = [w.HGDIOBJ]
    gdi32.DeleteDC.argtypes = [w.HDC]
    gdi32.BitBlt.argtypes = [w.HDC, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, w.HDC,
                             ctypes.c_int, ctypes.c_int, w.DWORD]
    gdi32.CreateRoundRectRgn.argtypes = [ctypes.c_int] * 6
    gdi32.CreateRoundRectRgn.restype = w.HRGN
    gdi32.RoundRect.argtypes = [w.HDC, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    gdi32.Ellipse.argtypes = [w.HDC, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    gdi32.SetBkMode.argtypes = [w.HDC, ctypes.c_int]
    gdi32.SetTextColor.argtypes = [w.HDC, w.COLORREF]
    gdi32.GetStockObject.argtypes = [ctypes.c_int]
    gdi32.GetStockObject.restype = w.HGDIOBJ
    gdi32.CreateFontW.argtypes = [ctypes.c_int] * 5 + [w.DWORD] * 8 + [w.LPCWSTR]
    gdi32.CreateFontW.restype = w.HFONT

WM_APP_SYNC = 0x8000 + 1
WM_TIMER, WM_PAINT, WM_DESTROY, WM_ERASEBKGND = 0x0113, 0x000F, 0x0002, 0x0014


class Overlay:
    """show(status) / hide() / push_level(x) / set_text(s). Safe to call from any thread."""

    def __init__(self):
        self.position = "bottom"          # bottom | top | none
        self.live_text = True
        self._lock = threading.Lock()
        self._visible = False
        self._status = "listening"        # listening | transcribing
        self._text = ""
        self._levels = [0.0] * BARS
        self._hwnd = None
        self._thread = None
        self._ready = threading.Event()
        self._since = 0.0

    # ---------------------------------------------------------------- public --
    def show(self, status="listening"):
        if not IS_WIN or self.position == "none":
            return
        self._ensure_thread()
        with self._lock:
            self._status = status
            if not self._visible:
                self._since = time.time()
                self._levels = [0.0] * BARS
                self._text = ""
            self._visible = True
        self._poke()

    def hide(self):
        if not IS_WIN:
            return
        with self._lock:
            self._visible = False
        self._poke()

    def push_level(self, v):
        with self._lock:
            self._levels = self._levels[1:] + [max(0.0, min(1.0, float(v)))]

    def set_text(self, s):
        with self._lock:
            self._text = s or ""
        self._poke()

    # -------------------------------------------------------------- internals --
    def _poke(self):
        if self._hwnd:
            user32.PostMessageW(self._hwnd, WM_APP_SYNC, 0, 0)

    def _ensure_thread(self):
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
            self._ready.wait(3)

    def _size(self):
        return W_LIVE if (self.live_text and self._text) else W_NORMAL

    def _place(self, hwnd):
        wd, ht = self._size()
        rc = w.RECT()
        user32.SystemParametersInfoW(0x0030, 0, ctypes.byref(rc), 0)     # SPI_GETWORKAREA
        x = rc.left + (rc.right - rc.left - wd) // 2
        y = rc.top + 28 if self.position == "top" else rc.bottom - ht - 28
        # HWND_TOPMOST = -1; SWP_NOACTIVATE | SWP_SHOWWINDOW
        user32.SetWindowPos(hwnd, w.HWND(-1), x, y, wd, ht, 0x0010 | 0x0040)
        user32.SetWindowRgn(hwnd, gdi32.CreateRoundRectRgn(0, 0, wd + 1, ht + 1, 22, 22), True)

    def _sync(self, hwnd):
        with self._lock:
            vis = self._visible
        if vis:
            self._place(hwnd)
            user32.ShowWindow(hwnd, 4)                                   # SW_SHOWNOACTIVATE
            user32.InvalidateRect(hwnd, None, False)
        else:
            user32.ShowWindow(hwnd, 0)

    def _paint(self, hwnd):
        ps = PAINTSTRUCT()
        hdc = user32.BeginPaint(hwnd, ctypes.byref(ps))
        rc = w.RECT()
        user32.GetClientRect(hwnd, ctypes.byref(rc))
        wd, ht = rc.right, rc.bottom
        mem = gdi32.CreateCompatibleDC(hdc)
        bmp = gdi32.CreateCompatibleBitmap(hdc, wd, ht)
        old = gdi32.SelectObject(mem, bmp)
        brush = gdi32.CreateSolidBrush(C_BG)
        user32.FillRect(mem, ctypes.byref(rc), brush)
        gdi32.DeleteObject(brush)

        with self._lock:
            status, text, levels, since = self._status, self._text, list(self._levels), self._since
        top_h = 46
        # status dot (pulses while listening)
        pulse = 0.5 + 0.5 * abs(((time.time() - since) % 1.2) / 0.6 - 1)
        col = C_REC if status == "listening" else C_ACCENT
        b = gdi32.CreateSolidBrush(col)
        pen = gdi32.GetStockObject(8)                                    # NULL_PEN
        ob, op = gdi32.SelectObject(mem, b), gdi32.SelectObject(mem, pen)
        r = int(5 + 2 * pulse) if status == "listening" else 6
        cy = top_h // 2
        gdi32.Ellipse(mem, 22 - r, cy - r, 22 + r, cy + r)
        gdi32.SelectObject(mem, ob); gdi32.DeleteObject(b)

        # waveform bars
        b = gdi32.CreateSolidBrush(C_ACCENT)
        ob = gdi32.SelectObject(mem, b)
        x0 = 44
        for i, v in enumerate(levels):
            if status == "transcribing":
                v = 0.15 + 0.35 * abs(((time.time() * 2 + i * 0.18) % 2) - 1)
            h = max(4, int(4 + v * 26))
            x = x0 + i * 6
            gdi32.RoundRect(mem, x, cy - h // 2, x + 4, cy + h // 2, 3, 3)
        gdi32.SelectObject(mem, ob); gdi32.SelectObject(mem, op); gdi32.DeleteObject(b)

        # status text
        font = gdi32.CreateFontW(-14, 0, 0, 0, 600, 0, 0, 0, 1, 0, 0, 4, 0, "Segoe UI")
        of = gdi32.SelectObject(mem, font)
        gdi32.SetBkMode(mem, 1)
        gdi32.SetTextColor(mem, C_MUTED)
        label = "Listening" if status == "listening" else "Transcribing"
        tr = w.RECT(x0 + BARS * 6 + 6, 0, wd - 12, top_h)
        user32.DrawTextW(mem, label, -1, ctypes.byref(tr), 0x0004 | 0x0020 | 0x8000)   # VCENTER|SINGLELINE|END_ELLIPSIS
        if text and ht > top_h:
            gdi32.SetTextColor(mem, C_TEXT)
            font2 = gdi32.CreateFontW(-15, 0, 0, 0, 400, 0, 0, 0, 1, 0, 0, 4, 0, "Segoe UI")
            gdi32.SelectObject(mem, font2)
            tr2 = w.RECT(18, top_h - 6, wd - 18, ht - 8)
            user32.DrawTextW(mem, text, -1, ctypes.byref(tr2), 0x0020 | 0x8000)          # SINGLELINE|END_ELLIPSIS
            gdi32.SelectObject(mem, of); gdi32.DeleteObject(font2)
        else:
            gdi32.SelectObject(mem, of)
        gdi32.DeleteObject(font)

        gdi32.BitBlt(hdc, 0, 0, wd, ht, mem, 0, 0, 0x00CC0020)           # SRCCOPY
        gdi32.SelectObject(mem, old); gdi32.DeleteObject(bmp); gdi32.DeleteDC(mem)
        user32.EndPaint(hwnd, ctypes.byref(ps))

    def _run(self):
        def proc(hwnd, msg, wp, lp):
            if msg == WM_PAINT:
                self._paint(hwnd); return 0
            if msg == WM_ERASEBKGND:
                return 1
            if msg == WM_APP_SYNC:
                self._sync(hwnd); return 0
            if msg == WM_TIMER:
                if self._visible:
                    user32.InvalidateRect(hwnd, None, False)
                return 0
            if msg == WM_DESTROY:
                user32.PostQuitMessage(0); return 0
            return user32.DefWindowProcW(hwnd, msg, wp, lp)

        self._proc = WNDPROC(proc)            # keep a reference or it is garbage collected
        hinst = kernel32.GetModuleHandleW(None)
        wc = WNDCLASSW()
        wc.lpfnWndProc, wc.hInstance, wc.lpszClassName = self._proc, hinst, "MTOverlayPill"
        user32.RegisterClassW(ctypes.byref(wc))
        # TOPMOST | TOOLWINDOW (no taskbar button) | NOACTIVATE | LAYERED | TRANSPARENT (click-through)
        ex = 0x00000008 | 0x00000080 | 0x08000000 | 0x00080000 | 0x00000020
        self._hwnd = user32.CreateWindowExW(ex, "MTOverlayPill", "Dictation", 0x80000000,   # WS_POPUP
                                            0, 0, W_NORMAL[0], W_NORMAL[1], None, None, hinst, None)
        user32.SetLayeredWindowAttributes(self._hwnd, 0, 238, 0x2)       # LWA_ALPHA
        user32.SetTimer(self._hwnd, 1, 40, None)
        self._ready.set()
        msg = w.MSG()
        while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            user32.TranslateMessage(ctypes.byref(msg))
            user32.DispatchMessageW(ctypes.byref(msg))


_instance = None


def get_overlay():
    global _instance
    if _instance is None:
        _instance = Overlay()
    return _instance
