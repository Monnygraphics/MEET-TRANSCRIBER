# Stress-test report — Whisper `small`, CPU int8

Ground truth is text we wrote, spoken by Windows TTS voices (David = *You*/mic track, Zira = *Remote*/system-audio track), run through the same `Segmenter` + `transcribe_phrase` the app uses. **WER = word error rate (lower is better).**

## Accuracy and behaviour

| Scenario | Config | WER | Short replies kept | Who-spoke accuracy | Longest phrase | Real-time factor |
|---|---|---|---|---|---|---|
| Clean two-party call | Before | 0.8% | 2/3 | 100.0%* | 5.4 s | 0.73 |
|  | After | 0.0% | 3/3 | 100.0% | 5.2 s | 0.77 |
|  | After (denoise off) | 0.0% | 3/3 | 100.0% | 5.2 s | 0.8 |
| White noise, 10 dB SNR | Before | 8.1% | 0/3 | 66.7%* | 24.0 s | 0.3 |
|  | After | 6.5% | 3/3 | 100.0% | 5.2 s | 0.76 |
|  | After (denoise off) | 4.1% | 3/3 | 100.0% | 5.2 s | 0.76 |
| White noise, 5 dB SNR | Before | 8.1% | 0/3 | 66.7%* | 24.0 s | 0.3 |
|  | After | 15.4% | 3/3 | 100.0% | 5.2 s | 0.72 |
|  | After (denoise off) | 9.8% | 2/3 | 100.0% | 5.2 s | 0.69 |
| White noise, 0 dB SNR | Before | 35.8% | 0/3 | 66.7%* | 24.0 s | 0.3 |
|  | After | 53.7% | 2/3 | 100.0% | 5.2 s | 0.74 |
|  | After (denoise off) | 37.4% | 1/3 | 100.0% | 5.2 s | 0.77 |
| Pink noise, 10 dB SNR | Before | 2.4% | 0/3 | 100.0%* | 20.2 s | 0.66 |
|  | After | 3.3% | 3/3 | 100.0% | 5.2 s | 0.71 |
|  | After (denoise off) | 3.3% | 3/3 | 100.0% | 5.2 s | 0.7 |
| Pink noise, 0 dB SNR | Before | 17.9% | 0/3 | 100.0%* | 24.0 s | 0.31 |
|  | After | 12.2% | 3/3 | 75.0% | 5.2 s | 0.77 |
|  | After (denoise off) | 14.6% | 1/3 | 84.6% | 5.2 s | 0.75 |
| 3 competing talkers, 10 dB | Before | 6.5% | 0/3 | 66.7%* | 24.0 s | 0.78 |
|  | After | 20.3% | 0/3 | 100.0% | 21.8 s | 0.31 |
|  | After (denoise off) | 13.8% | 0/3 | 100.0% | 21.8 s | 0.32 |
| 3 competing talkers, 5 dB | Before | 93.5% | 0/3 | 0.0%* | 24.0 s | 2.13 |
|  | After | 79.7% | 0/3 | 100.0% | 23.5 s | 1.35 |
|  | After (denoise off) | 76.4% | 0/3 | 66.7% | 23.5 s | 1.49 |
| Remote side 30 dB too quiet | Before | 68.3% | 2/3 | 100.0%* | 5.3 s | 0.29 |
|  | After | 0.8% | 3/3 | 100.0% | 5.2 s | 0.68 |
|  | After (denoise off) | 0.0% | 3/3 | 100.0% | 5.2 s | 0.67 |
| Speaker echo into the mic (no headphones) | Before | 0.8% | 2/3 | 100.0%* | 5.4 s | 0.72 |
|  | After | 0.0% | 3/3 | 100.0% | 5.2 s | 0.67 |
|  | After (denoise off) | 0.0% | 3/3 | 100.0% | 5.2 s | 0.65 |
| Both people talking at once | Before | 43.1% (word recall 66.3%) | 0/3 | 85.7%* | 5.3 s | 0.6 |
|  | After | 39.8% (word recall 68.6%) | 0/3 | 85.7% | 5.2 s | 0.58 |
|  | After (denoise off) | 43.9% (word recall 66.3%) | 0/3 | 85.7% | 5.2 s | 1.39 |
| Fast turn-taking (replies after 0.4 s) | Before | 0.0% | 0/3 | 100.0%* | 24.0 s | 0.37 |
|  | After | 0.0% | 2/3 | 100.0% | 6.8 s | 0.87 |
|  | After (denoise off) | 0.8% | 2/3 | 100.0% | 6.8 s | 0.86 |
| Non-stop talker (60 s, no pauses) | Before | 0.0% | – | 100.0%* | 24.0 s | 0.46 |
|  | After | 0.0% | – | 100.0% | 16.6 s | 0.41 |
|  | After (denoise off) | 0.0% | – | 100.0% | 16.6 s | 0.39 |

\* The old pipeline had no You/Remote labels; the figure shown is what the same energy rule would have scored on its (merged) phrases.

## Numbers and names (pattern-matched facts)

| Config | Facts found |
|---|---|
| Before (WebRTC VAD, old filter, denoise on) | 6/6 |
| After, denoise on | 6/6 |
| After, denoise off (new default) | 5/6 |

## Hallucination on non-speech (words emitted from 60 s of nothing — should be 0)

| Input | legacy | new | new_nodenoise |
|---|---|---|---|
| Silence (60 s) | 0 words | 0 words | 0 words |
| White noise only | 0 words | 0 words | 0 words |
| Pink noise only | 0 words | 0 words | 0 words |
| Mains hum + clicks | 0 words | 0 words | 0 words |
| Music-like tones | 0 words | 0 words | 0 words |
