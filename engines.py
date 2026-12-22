"""
Speech engines behind one interface.

    get_engine("parakeet-v3").transcribe(audio_16k_float32, language=None) -> str
    get_engine("small")       ... Whisper (faster-whisper)

Parakeet (NVIDIA TDT 0.6B v3, int8 ONNX, via onnx-asr) answers a dictation burst in about
0.6 s on a laptop CPU -- about 6x faster than Whisper Small -- and detects its language
itself, but only covers 25 European languages. Whisper covers ~99 languages, so it stays
the engine for meetings and for languages Parakeet doesn't know (Swahili, Arabic, ...).
"""

import threading

import numpy as np

PARAKEET = "parakeet-v3"
PARAKEET_REPO = "nemo-parakeet-tdt-0.6b-v3"
SR = 16000

# id -> (label, one-line description, language note)
ENGINES = {
    PARAKEET: ("Parakeet v3", "Fastest and very accurate. Detects the language itself.",
               "25 European languages incl. English, French, German, Spanish, Portuguese, Russian"),
    "tiny": ("Whisper Tiny", "Very fast, least accurate.", "99 languages"),
    "base": ("Whisper Base", "Fast and decent.", "99 languages"),
    "small": ("Whisper Small", "Accurate, about 4 s per phrase on a laptop CPU.", "99 languages"),
    "turbo": ("Whisper Turbo", "Most accurate Whisper; too slow to dictate with on a laptop CPU.", "99 languages"),
    "medium": ("Whisper Medium", "More accurate than Small, roughly 3x slower. Better for files than for dictation.", "99 languages"),
    "large-v3": ("Whisper Large v3", "Highest accuracy and by far the slowest; realistic only with a GPU.", "99 languages"),
}

_LOCK = threading.Lock()
_CACHE = {}


class WhisperEngine:
    def __init__(self, name):
        self.name = name

    def transcribe(self, audio, language=None):
        from app import get_model          # shares the meeting transcriber's model cache
        model = get_model(self.name)
        segs, _ = model.transcribe(
            audio.astype(np.float32), language=language or None, beam_size=1,
            condition_on_previous_text=False, vad_filter=False)
        return " ".join(s.text.strip() for s in segs).strip()


class ParakeetEngine:
    name = PARAKEET

    def __init__(self):
        import onnx_asr
        self._model = onnx_asr.load_model(PARAKEET_REPO, quantization="int8")

    def transcribe(self, audio, language=None):          # language is auto-detected
        audio = audio.astype(np.float32)
        out = []
        for chunk in split_long(audio):
            out.append(str(self._model.recognize(chunk, sample_rate=SR)).strip())
        return " ".join(t for t in out if t).strip()


def split_long(audio, max_s=28.0, search_s=8.0):
    """Parakeet works best on <~30 s: cut longer audio at the quietest point near the limit."""
    n_max = int(max_s * SR)
    if len(audio) <= n_max:
        return [audio]
    parts, pos, win = [], 0, int(0.15 * SR)
    while len(audio) - pos > n_max:
        lo, hi = pos + n_max - int(search_s * SR), pos + n_max
        seg = np.abs(audio[lo:hi])
        k = len(seg) // win
        energy = seg[:k * win].reshape(k, win).mean(axis=1)
        cut = lo + int(np.argmin(energy)) * win + win // 2
        parts.append(audio[pos:cut])
        pos = cut
    parts.append(audio[pos:])
    return parts


def is_cached(name):
    """True when this engine loads without a download."""
    if name == PARAKEET:
        try:
            from huggingface_hub import snapshot_download
            snapshot_download("istupakov/parakeet-tdt-0.6b-v3-onnx", local_files_only=True)
            return True
        except Exception:
            return False
    try:
        from app import model_is_cached
        return model_is_cached(name)
    except Exception:
        return False


def available(name):
    """Parakeet needs the optional onnx-asr package."""
    if name == PARAKEET:
        try:
            import onnx_asr  # noqa: F401
            return True
        except Exception:
            return False
    return name in ENGINES


def get_engine(name):
    with _LOCK:
        if name not in _CACHE:
            if name == PARAKEET:
                _CACHE[name] = ParakeetEngine()
            elif name in ENGINES:
                _CACHE[name] = WhisperEngine(name)
            else:
                raise ValueError(f"unknown engine: {name}")
        return _CACHE[name]


def unload(name=None):
    """Free a model (e.g. after idle) -- it reloads on next use."""
    with _LOCK:
        for k in ([name] if name else list(_CACHE)):
            _CACHE.pop(k, None)
