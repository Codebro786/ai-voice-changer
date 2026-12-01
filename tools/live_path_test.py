"""End-to-end test of the live path without a human voice.

recording --play--> "Speakers (Steam Streaming Microphone)"  (a virtual cable built into Steam)
          --mic-->  "Microphone (Steam Streaming Microphone)" --> voice changer (live) --> "CABLE Input"
          --record from "CABLE Output" (what WhatsApp / Meet / Valorant would hear) --> out.wav
"""
import os
import sys
import threading
import time

import librosa
import numpy as np
import sounddevice as sd
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vc.engine import Engine  # noqa: E402


def dev(kind, part):
    api = next(i for i, h in enumerate(sd.query_hostapis()) if "WASAPI" in h["name"])
    key = "max_input_channels" if kind == "input" else "max_output_channels"
    for i, d in enumerate(sd.query_devices()):
        if d["hostapi"] == api and d[key] > 0 and part.lower() in d["name"].lower():
            return i, d
    raise SystemExit(f"no {kind} device matching {part}")


src, voice, out = sys.argv[1:4]
block = float(sys.argv[4]) if len(sys.argv) > 4 else 0.15
steps = int(sys.argv[5]) if len(sys.argv) > 5 else 8

play_i, play_d = dev("output", "Speakers (Steam Streaming Microphone)")
mic_i, mic_d = dev("input", "Microphone (Steam Streaming Microphone)")
cab_i, cab_d = dev("output", "CABLE Input")
rec_i, rec_d = dev("input", "CABLE Output")

e = Engine()
e.load()
e.settings.block_time, e.settings.diffusion_steps = block, steps
e.set_voice(voice)
e.settings.bypass = os.environ.get("BYPASS") == "1"
e.start(mic_i, cab_i)

rec_sr = int(rec_d["default_samplerate"])
play_sr = int(play_d["default_samplerate"])
x, _ = librosa.load(src, sr=play_sr)
x = x[: play_sr * 12]
dur = len(x) / play_sr + 2.0
rec = []
rs = sd.InputStream(device=rec_i, samplerate=rec_sr, channels=1, dtype="float32",
                    callback=lambda d, f, t, s: rec.append(d[:, 0].copy()))
rs.start()
time.sleep(0.5)
t_play = time.time()
sd.play(np.stack([x, x], 1), play_sr, device=play_i)
time.sleep(dur)
rs.stop(); e.stop()
y = np.concatenate(rec)
sf.write(out, y, rec_sr)

# delay: line up the loudness envelopes (10 ms frames) of source and cable output
def env(sig, sr):
    hop = sr // 100
    return np.array([np.sqrt(np.mean(sig[i:i + hop] ** 2)) for i in range(0, len(sig) - hop, hop)])

es, eo = env(x, play_sr), env(y, rec_sr)
eo = eo[50:]                                  # recording started 0.5 s before playback
es, eo = (es > 0.03).astype(float), (eo > 0.03).astype(float)
best = max(range(0, 300), key=lambda lag: np.sum(es[: len(eo) - lag] * eo[lag: lag + len(es)][: len(es[: len(eo) - lag])]))
print(f"recorded {len(y) / rec_sr:.1f}s from CABLE Output, rms {np.sqrt(np.mean(y ** 2)):.3f}, "
      f"speech present in {np.mean(eo):.0%} of frames (source {np.mean(es):.0%})")
print(f"end-to-end delay (mic -> what the app hears): {best * 10} ms")
