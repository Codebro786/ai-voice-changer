"""Measures the delay of the test harness itself (no voice changer):
play into Steam's virtual speaker and record its virtual mic directly; also time VB-CABLE alone."""
import sys
import time

import librosa
import numpy as np
import sounddevice as sd

src = sys.argv[1]


def dev(kind, part):
    api = next(i for i, h in enumerate(sd.query_hostapis()) if "WASAPI" in h["name"])
    key = "max_input_channels" if kind == "input" else "max_output_channels"
    for i, d in enumerate(sd.query_devices()):
        if d["hostapi"] == api and d[key] > 0 and part.lower() in d["name"].lower():
            return i, d


def env(sig, sr):
    hop = sr // 100
    return np.array([np.sqrt(np.mean(sig[i:i + hop] ** 2)) for i in range(0, len(sig) - hop, hop)])


def measure(play_part, rec_part):
    pi, pd = dev("output", play_part)
    ri, rd = dev("input", rec_part)
    psr, rsr = int(pd["default_samplerate"]), int(rd["default_samplerate"])
    x, _ = librosa.load(src, sr=psr)
    x = x[: psr * 6]
    rec = []
    st = sd.InputStream(device=ri, samplerate=rsr, channels=1, dtype="float32", latency="low",
                        callback=lambda d, f, t, s: rec.append(d[:, 0].copy()))
    st.start(); time.sleep(0.5)
    sd.play(np.stack([x, x], 1), psr, device=pi, latency="low"); time.sleep(len(x) / psr + 1.5)
    st.stop()
    y = np.concatenate(rec)
    es, eo = (env(x, psr) > 0.03).astype(float), (env(y, rsr)[50:] > 0.03).astype(float)
    n = len(es)
    best = max(range(0, 300), key=lambda lag: float(np.sum(es[: max(0, min(n, len(eo) - lag))] *
                                                           eo[lag: lag + max(0, min(n, len(eo) - lag))])))
    return best * 10


print("Steam virtual speaker -> Steam virtual mic:", measure("Speakers (Steam Streaming Microphone)",
                                                             "Microphone (Steam Streaming Microphone)"), "ms")
print("VB-CABLE Input -> CABLE Output:            ", measure("CABLE Input", "CABLE Output"), "ms")
