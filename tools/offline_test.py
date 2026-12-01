"""Feeds a recording through the live converter block by block (as if it were the mic) and times it.
Usage: python tools/offline_test.py <source.wav> <voice.wav> <out.wav> [diffusion_steps] [block_time]
"""
import os
import sys
import time

import librosa
import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vc.engine import Engine  # noqa: E402

src, voice, out = sys.argv[1:4]
steps = int(sys.argv[4]) if len(sys.argv) > 4 else 8
block = float(sys.argv[5]) if len(sys.argv) > 5 else 0.25

e = Engine()
t = time.time()
e.load(progress=lambda m: print("..", m, flush=True))
print(f"models loaded in {time.time() - t:.1f}s")
e.settings.diffusion_steps = steps
e.settings.block_time = block
e.set_voice(voice)

MIC_SR = 48000
x, _ = librosa.load(src, sr=MIC_SR)
p = e.processor(MIC_SR, MIC_SR)
outs, times = [], []
for i in range(0, len(x) - p.in_block, p.in_block):
    outs.append(p.process(x[i: i + p.in_block]))
    times.append(e.last_ms)
y = np.concatenate(outs)
sf.write(out, y, MIC_SR)
t = np.array(times[3:])
print(f"blocks={len(times)} block={block*1000:.0f}ms steps={steps} | per-block ms: median {np.median(t):.0f}, "
      f"p95 {np.percentile(t, 95):.0f}, max {t.max():.0f} | real-time OK: {np.percentile(t, 95) < block*1000}")
print("output rms", float(np.sqrt(np.mean(y ** 2))), "nan:", bool(np.isnan(y).any()))
