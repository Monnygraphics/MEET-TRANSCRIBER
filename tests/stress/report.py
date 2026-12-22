"""Turn results.json into REPORT.md.   python tests/stress/report.py"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "results.json"), encoding="utf-8"))
model = next(iter(R))
D = R[model]

LABEL = {
    "clean": "Clean two-party call", "facts": "Numbers & names (facts)",
    "white_10": "White noise, 10 dB SNR", "white_5": "White noise, 5 dB SNR", "white_0": "White noise, 0 dB SNR",
    "pink_10": "Pink noise, 10 dB SNR", "pink_0": "Pink noise, 0 dB SNR",
    "babble_10": "3 competing talkers, 10 dB", "babble_5": "3 competing talkers, 5 dB",
    "remote_quiet": "Remote side 30 dB too quiet", "echo_leak": "Speaker echo into the mic (no headphones)",
    "overlap": "Both people talking at once", "dense": "Fast turn-taking (replies after 0.4 s)", "continuous": "Non-stop talker (60 s, no pauses)",
    "halluc_silence": "Silence (60 s)", "halluc_white": "White noise only", "halluc_pink": "Pink noise only",
    "halluc_hum": "Mains hum + clicks", "halluc_music": "Music-like tones",
}
CFG = [("legacy", "Before (WebRTC VAD, old filter, denoise on)"), ("new", "After, denoise on"),
       ("new_nodenoise", "After, denoise off (new default)")]


def pct(x):
    return "–" if x is None or x == "" else f"{x*100:.1f}%"


def short(d):
    s = d.get("short_reply_recall")
    return "–" if not s else f"{sum(s.values())}/{len(s)}"


out = [f"# Stress-test report — Whisper `{model}`, CPU int8\n",
       "Ground truth is text we wrote, spoken by Windows TTS voices (David = *You*/mic track, Zira = *Remote*/system-audio track), "
       "run through the same `Segmenter` + `transcribe_phrase` the app uses. **WER = word error rate (lower is better).**\n"]

spoken = [k for k in LABEL if k in D and not k.startswith(("halluc_", "facts"))]
out.append("## Accuracy and behaviour\n")
out.append("| Scenario | Config | WER | Short replies kept | Who-spoke accuracy | Longest phrase | Real-time factor |")
out.append("|---|---|---|---|---|---|---|")
for k in spoken:
    for c, cl in CFG:
        d = D[k].get(c)
        if not d:
            continue
        extra = ""
        if k == "overlap" and d.get("word_recall") is not None:
            extra = f" (word recall {pct(d['word_recall'])})"
        out.append(f"| {LABEL[k] if c == 'legacy' else ''} | {cl.split(',')[0] if c != 'legacy' else 'Before'}"
                   f"{' (denoise off)' if c == 'new_nodenoise' else ''} | {pct(d.get('wer'))}{extra} | {short(d)} | "
                   f"{pct(d.get('speaker_acc')) if c != 'legacy' else pct(d.get('speaker_acc')) + '*'} | {d.get('max_phrase_s','–')} s | {d.get('rtf','–')} |")
out.append("\n\\* The old pipeline had no You/Remote labels; the figure shown is what the same energy rule would have scored on its (merged) phrases.\n")

if "facts" in D:
    out.append("## Numbers and names (pattern-matched facts)\n")
    out.append("| Config | Facts found |\n|---|---|")
    for c, cl in CFG:
        d = D["facts"].get(c)
        if d:
            out.append(f"| {cl} | {d['facts_hit']}/{d['facts_total']} |")

hal = [k for k in LABEL if k.startswith("halluc_") and k in D]
if hal:
    out.append("\n## Hallucination on non-speech (words emitted from 60 s of nothing — should be 0)\n")
    out.append("| Input | " + " | ".join(c for c, _ in CFG) + " |\n|---|" + "---|" * len(CFG))
    for k in hal:
        cells = []
        for c, _ in CFG:
            d = D[k].get(c)
            cells.append("–" if not d else f"{d['words_out']} words" + (f" (“{d['sample'][0]}”)" if d.get("sample") else ""))
        out.append(f"| {LABEL[k]} | " + " | ".join(cells) + " |")

open(os.path.join(HERE, "REPORT.md"), "w", encoding="utf-8").write("\n".join(out) + "\n")
print("wrote REPORT.md")
