<p align="center"><img src="assets/icon_live.png" width="96" alt="Voice Changer icon"></p>

# Voice Changer

A realistic, real-time AI voice changer for Windows that works in **any** app: WhatsApp, Google Meet,
Discord, Zoom, games like Valorant. It runs entirely on your own NVIDIA GPU. Free, no account, no cloud.

```
your mic  ->  Voice Changer (AI voice conversion on the GPU)  ->  VB-CABLE  ->  any app's microphone
```

- **37 studio-quality voices** (17 F, 20 M), plus **Add a voice…** to use your own 10–30 s clip
- **~0.35–0.55 s delay**, depending on mode (measured mic → app)
- Tray app with an on/off switch and a **Ctrl+Alt+V** shortcut
- Follows your Windows default mic, or pick any mic
- Silence gate, voice strength, mic/output volume, "hear yourself" monitor

## Requirements
- Windows 10/11, an **NVIDIA GPU** with ~2 GB free VRAM (tested on an RTX 5070)
- [Python 3.12](https://www.python.org/downloads/) and [Git](https://git-scm.com/)
- [VB-CABLE](https://vb-audio.com/Cable/), a free (donationware) virtual audio cable

## Install
```powershell
git clone https://github.com/Codebro786/ai-voice-changer
cd ai-voice-changer
.\setup.ps1        # ~4 GB: PyTorch (CUDA 12.8), the Seed-VC engine and the starter voices
.\install.ps1      # Start menu + startup shortcuts
```
Then install **VB-CABLE** (run `VBCABLE_Setup_x64.exe` as administrator). The installer sometimes makes the
cable your *default* speaker and mic. If your sound goes quiet, set them back:
```powershell
.\set_default_audio.ps1 -Playback "Headphones" -Recording "Microphone"
```
(Use any part of your device names, as shown in Windows Sound settings.)

The first start downloads the AI models (~1.5 GB) from Hugging Face. After that it starts in a few seconds.

## Use
1. Open **Voice Changer** from the Start menu or the tray.
2. Pick a voice (**All / F / M** tabs). **Preview** plays it on your headphones only.
3. Flip the switch on, or press **Ctrl+Alt+V**. The tray icon turns blue while live.
4. In each app, set the **microphone** to **CABLE Output (VB-Audio Virtual Cable)**:

| App | Where |
|---|---|
| WhatsApp | Settings → Voice and video → Microphone |
| Google Meet | ⋮ → Settings → Audio → Microphone |
| Discord | User settings → Voice & Video → Input device |
| Valorant | Settings → Audio → Voice Chat → Input Device |

Pick **My voice**, or switch it off, to talk normally.

## Modes
| Mode | Delay | Notes |
|---|---|---|
| Lowest delay | ~0.33 s | a little rougher |
| **Fast** (default) | ~0.37 s | good while gaming |
| Balanced | ~0.40 s | |
| Best quality | ~0.55 s | most natural |

Delay below ~0.33 s is limited by Windows audio and VB-CABLE buffers, not the AI.

## Use responsibly
Don't use a voice to make people believe they're talking to a specific real person, and only add voices of
people who agreed. Impersonating someone in calls can be fraud.

## How it works
Speech is converted in short chunks by [Seed-VC](https://github.com/Plachtaa/seed-vc), a zero-shot voice
conversion model: it takes the words and timing from your speech and the voice from a short reference clip,
so no per-voice training is needed. Chunks are joined with SOLA crossfades. A silence gate keeps background
noise from being converted. See `vc/engine.py`.

Dev tools in `tools/`:
- `offline_test.py`: converts a file chunk by chunk and times it
- `live_path_test.py`: measures end-to-end delay through VB-CABLE
- `fetch_libritts_r.py`: rebuilds the voices
- `make_icons.py`: redraws the icons

## Credits and licence
- **Licence: GPL-3.0** (see `LICENSE`), because it builds on Seed-VC (GPL-3.0).
- Engine: [Seed-VC](https://github.com/Plachtaa/seed-vc) by Plachtaa and contributors, downloaded by `setup.ps1`.
- Voices: [LibriTTS-R](https://huggingface.co/datasets/mythicinfinity/libritts_r), CC BY 4.0. Y. Koizumi et al.,
  "LibriTTS-R: A Restored Multi-Speaker Text-to-Speech Corpus", 2023. Derived from LibriVox public-domain recordings.
- Virtual cable: [VB-CABLE](https://vb-audio.com/Cable/) by VB-Audio (not included; install it yourself).
