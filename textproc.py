"""Clean-up applied to dictated text before it is pasted (filler words, custom words, spacing)."""

import difflib
import re

DEFAULT_FILLERS = ["uh", "um", "uhm", "umm", "uhh", "uhhh", "ah", "eh", "ehh", "hmm", "hm", "mmm", "mm", "mh"]


def remove_fillers(text, extra=None):
    """Drop 'um', 'uh', ... (with the comma that usually follows) and tidy what's left."""
    words = sorted(set(DEFAULT_FILLERS) | {w.strip().lower() for w in (extra or []) if w and w.strip()},
                   key=len, reverse=True)
    if not words:
        return text
    pat = re.compile(r"(?<![\w'])(?:%s)(?![\w'])[,.…]*\s*" % "|".join(re.escape(w) for w in words), re.I)
    out = pat.sub("", text)
    out = re.sub(r"\s{2,}", " ", out)
    out = re.sub(r"\s+([,.;:!?])", r"\1", out)
    out = re.sub(r"^[,.;:\s]+", "", out).strip()
    if text[:1].isupper() and out[:1].islower():
        out = out[:1].upper() + out[1:]
    return out


def _norm(s):
    return re.sub(r"[^\w]", "", s.lower())


def apply_custom_words(text, custom, threshold=0.18):
    """Replace near-misses of your own vocabulary (names, jargon) with the spelling you want.

    A run of words is replaced when it differs from a custom entry by no more than `threshold`
    (0 = exact, higher = looser), so 'wangiru' -> 'Wanjiru', 'kubernetes' -> 'Kubernetes'.
    """
    custom = [c.strip() for c in (custom or []) if c and c.strip()]
    if not custom or not text:
        return text
    toks = re.findall(r"\S+|\s+", text)                 # keep original spacing
    word_idx = [i for i, t in enumerate(toks) if not t.isspace()]
    for entry in sorted(custom, key=lambda c: -len(c.split())):
        n = len(entry.split())
        target = _norm(entry)
        if not target:
            continue
        i = 0
        while i + n <= len(word_idx):
            span = word_idx[i:i + n]
            cand = "".join(toks[j] for j in range(span[0], span[-1] + 1))
            core = re.match(r"^([^\w]*)(.*?)([^\w]*)$", cand, re.S)
            lead, mid, trail = core.group(1), core.group(2), core.group(3)
            norm = _norm(mid)
            if norm and abs(len(norm) - len(target)) <= max(2, len(target) // 3):
                dist = 1 - difflib.SequenceMatcher(None, norm, target).ratio()
                if dist <= threshold and mid != entry:
                    toks[span[0]:span[-1] + 1] = [lead + entry + trail] + [""] * (span[-1] - span[0])
                    word_idx = [k for k, t in enumerate(toks) if t and not t.isspace()]
                    continue
            i += 1
    return "".join(toks)


def finalize(text, settings):
    """Everything between 'engine output' and 'paste', driven by the saved settings."""
    t = (text or "").strip()
    if not t:
        return ""
    if settings.get("filler_removal", True):
        t = remove_fillers(t, settings.get("custom_fillers"))
    t = apply_custom_words(t, settings.get("custom_words"), float(settings.get("word_correction_threshold", 0.18)))
    t = t.strip()
    if t and settings.get("append_trailing_space"):
        t += " "
    return t
