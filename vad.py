"""
Streaming voice-activity detection for the live pipeline.

Primary: Silero VAD v6 (the ONNX model that ships inside faster-whisper, run
through onnxruntime -- no extra dependency or download). It is far more robust
to noise, music and compressed call audio than WebRTC's 2016-era GMM detector,
which means fewer phantom phrases (and so fewer Whisper hallucinations such as
"Thank you.") and fewer clipped quiet words.

Fallback: WebRTC VAD, used only if the Silero model can't be loaded.

Both expose the same tiny interface:  vad.is_speech(frame_float32) -> bool
for the 30 ms / 480-sample frames the capture pipeline produces.
"""

import os

import numpy as np

SAMPLE_RATE = 16000
_CHUNK = 512      # Silero v6 wants 512-sample (32 ms) windows at 16 kHz
_CONTEXT = 64     # ...each preceded by the last 64 samples of the previous one


class SileroVAD:
    name = "silero-v6"

    def __init__(self, on_threshold=0.45, off_threshold=0.30):
        import onnxruntime
        from faster_whisper.utils import get_assets_path

        path = os.path.join(get_assets_path(), "silero_vad_v6.onnx")
        opts = onnxruntime.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        opts.log_severity_level = 4
        self._session = onnxruntime.InferenceSession(
            path, providers=["CPUExecutionProvider"], sess_options=opts)
        self.on_threshold = on_threshold
        self.off_threshold = off_threshold
        self.reset()
        # Fail now (so the caller can fall back), not mid-recording.
        self._run(np.zeros(_CHUNK, dtype=np.float32))
        self.reset()

    def reset(self):
        self._h = np.zeros((1, 1, 128), dtype=np.float32)
        self._c = np.zeros((1, 1, 128), dtype=np.float32)
        self._context = np.zeros(_CONTEXT, dtype=np.float32)
        self._pending = np.zeros(0, dtype=np.float32)
        self._speaking = False
        self.last_prob = 0.0

    def _run(self, chunk):
        x = np.concatenate([self._context, chunk])[None, :]
        prob, self._h, self._c = self._session.run(
            None, {"input": x, "h": self._h, "c": self._c})
        self._context = chunk[-_CONTEXT:]
        return float(prob.reshape(-1)[-1])

    def is_speech(self, frame):
        self._pending = np.concatenate([self._pending, frame.astype(np.float32)])
        while len(self._pending) >= _CHUNK:
            chunk, self._pending = self._pending[:_CHUNK], self._pending[_CHUNK:]
            p = self.last_prob = self._run(chunk)
            # Hysteresis: easier to stay "in speech" than to enter it, so a
            # soft word ending doesn't chop a phrase in two.
            if self._speaking:
                self._speaking = p >= self.off_threshold
            else:
                self._speaking = p >= self.on_threshold
        return self._speaking


class WebRtcVAD:
    name = "webrtc"

    def __init__(self, aggressiveness=1):
        import webrtcvad
        self._vad = webrtcvad.Vad(aggressiveness)

    def reset(self):
        pass

    def is_speech(self, frame):
        pcm16 = (frame * 32767).astype(np.int16).tobytes()
        return self._vad.is_speech(pcm16, SAMPLE_RATE)


def make_vad():
    """Best available detector; never raises as long as webrtcvad imports."""
    try:
        return SileroVAD()
    except Exception:
        return WebRtcVAD()
