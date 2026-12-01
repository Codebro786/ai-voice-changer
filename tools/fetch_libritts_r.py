"""Builds studio-quality voices from LibriTTS-R (CC BY 4.0; Koizumi et al. 2023, derived from LibriVox).

Fetches individual utterances through the Hugging Face dataset viewer API (no huge archive download),
joins a speaker's sentences into a ~20 s clip with short natural pauses, and saves it to voices/.
"""
import io
import json
import os
import urllib.request
from collections import defaultdict

import librosa
import numpy as np
import soundfile as sf

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(APP, "voices")
API = "https://datasets-server.huggingface.co/rows?dataset=mythicinfinity/libritts_r&config=clean&split=test.clean"
SR = 22050
TARGET_S = 20.0
UA = {"User-Agent": "voice-changer-setup/1.0"}


def get(url, tries=6):
    import time
    import urllib.error
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=90) as r:
                data = r.read()
            time.sleep(0.4)            # be gentle with the free API
            return data
        except urllib.error.HTTPError as e:
            if e.code != 429 or i == tries - 1:
                raise
            time.sleep(5 * (i + 1))    # rate limited: back off and retry


def main():
    os.makedirs(OUT, exist_ok=True)
    meta_path = os.path.join(OUT, "voices.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}

    rows_by_spk = defaultdict(list)
    offset = 0
    while True:
        page = json.loads(get(f"{API}&offset={offset}&length=100"))
        rows = page.get("rows", [])
        if not rows:
            break
        for r in rows:
            row = r["row"]
            rows_by_spk[str(row["speaker_id"])].append(row)
        offset += len(rows)
        if offset >= page.get("num_rows_total", 0):
            break
    print("speakers:", len(rows_by_spk), "utterances:", offset)

    for spk, rows in sorted(rows_by_spk.items()):
        key = f"libritts_r_{spk}"
        if os.path.exists(os.path.join(OUT, key + ".wav")):
            continue
        pieces, total = [], 0.0
        # longer sentences first: steadier voice character
        for row in sorted(rows, key=lambda r: -len(r["text_normalized"])):
            if total >= TARGET_S:
                break
            try:
                y, _ = librosa.load(io.BytesIO(get(row["audio"][0]["src"])), sr=SR)
            except Exception:
                continue
            y, _ = librosa.effects.trim(y, top_db=35)
            if len(y) < SR * 2:
                continue
            pieces += [y, np.zeros(int(SR * 0.25), np.float32)]
            total += len(y) / SR
        if total < 12:
            print("skip", spk, f"{total:.1f}s"); continue
        clip = np.concatenate(pieces)[: int(SR * 25)]
        clip = clip / (np.max(np.abs(clip)) + 1e-9) * 0.9
        f0, _, _ = librosa.pyin(clip[: SR * 10], fmin=60, fmax=400, sr=SR)
        sf.write(os.path.join(OUT, key + ".wav"), clip, SR)
        meta[key] = {"file": key + ".wav", "pitch_hz": round(float(np.nanmedian(f0)), 1),
                     "source": "LibriTTS-R test-clean, speaker " + spk,
                     "license": "CC BY 4.0 (LibriTTS-R, Koizumi et al. 2023)", "quality": "studio"}
        print(f"ok {key}: {total:.1f}s, {meta[key]['pitch_hz']} Hz", flush=True)
        json.dump(meta, open(meta_path, "w"), indent=2)


if __name__ == "__main__":
    main()
