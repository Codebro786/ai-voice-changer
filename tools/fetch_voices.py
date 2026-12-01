"""Builds starter voices from public-domain LibriVox recordings (librivox.org, archive.org).

For each audiobook: download only the first ~3 MB of one chapter, skip LibriVox's spoken intro,
cut ~20 s of continuous speech, and save it as a reference clip in voices/.
"""
import io
import json
import os
import sys
import urllib.request

import librosa
import numpy as np
import soundfile as sf

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(APP, "voices")
BOOKS = sys.argv[1:] or [
    "solo_pride_librivox", "emma_solo_librivox", "huckleberry_mfs_librivox", "timemachine_sjm_librivox",
    "anthem_librivox", "invisible_man_librivox", "heart_of_darkness", "art_of_war_librivox",
    "game_of_life_0911_librivox", "treasure_island_ap_librivox", "walden_librivox", "secret_garden_librivox",
]
UA = {"User-Agent": "voice-changer-setup/1.0"}


def get(url, nbytes=None):
    req = urllib.request.Request(url, headers=dict(UA, **({"Range": f"bytes=0-{nbytes}"} if nbytes else {})))
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def pick_clip(y, sr, start=35.0, length=20.0):
    """Skip the intro, then take the stretch of speech with the fewest long pauses."""
    y = y[int(start * sr):]
    best, best_score = None, -1
    for s in range(0, max(1, len(y) - int(length * sr)), int(2 * sr)):
        seg = y[s: s + int(length * sr)]
        rms = librosa.feature.rms(y=seg)[0]
        score = float(np.mean(rms > 0.02))      # share of frames with speech
        if score > best_score:
            best, best_score = seg, score
    return best, best_score


def main():
    os.makedirs(OUT, exist_ok=True)
    meta_path = os.path.join(OUT, "voices.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    for ident in BOOKS:
        try:
            md = json.loads(get(f"https://archive.org/metadata/{ident}"))
            mp3s = sorted(f["name"] for f in md["files"] if f["name"].endswith("_64kb.mp3"))
            if not mp3s:
                print("skip (no mp3):", ident); continue
            fname = mp3s[0]
            raw = get(f"https://archive.org/download/{ident}/{urllib.request.quote(fname)}", 3_000_000)
            tmp = os.path.join(OUT, "_tmp.mp3")
            open(tmp, "wb").write(raw)
            y, sr = librosa.load(tmp, sr=22050, mono=True)
            os.remove(tmp)
            clip, score = pick_clip(y, sr)
            if clip is None or score < 0.5:
                print("skip (not enough speech):", ident); continue
            clip = clip / (np.max(np.abs(clip)) + 1e-9) * 0.9
            f0, _, _ = librosa.pyin(clip, fmin=60, fmax=400, sr=sr)
            pitch = float(np.nanmedian(f0))
            out = os.path.join(OUT, ident + ".wav")
            sf.write(out, clip, sr)
            title = md.get("metadata", {}).get("title", ident)
            meta[ident] = {"file": ident + ".wav", "pitch_hz": round(pitch, 1), "source_title": title,
                           "source": f"https://archive.org/details/{ident}", "license": "Public domain (LibriVox)"}
            print(f"ok {ident}: {pitch:.0f} Hz, speech {score:.0%}")
        except Exception as e:
            print("fail", ident, e)
    json.dump(meta, open(meta_path, "w"), indent=2)


if __name__ == "__main__":
    main()
