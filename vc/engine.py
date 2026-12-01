"""Real-time voice conversion engine built on Seed-VC (GPL-3.0, github.com/Plachtaa/seed-vc).

Mic -> [this engine on the GPU] -> "CABLE Input" (apps hear it as the "CABLE Output" microphone)
                                 -> optional monitor (your headphones)

The model math (load_models / _infer) follows Seed-VC's own real-time-gui.py; the audio I/O is rebuilt
so it can run headless behind our Qt app, follow any mic, and gate silence without extra models.
"""
import logging
import os
import queue
import sys
import threading
import time

import numpy as np

APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENGINE_DIR = os.path.join(APP_DIR, "engine")
MODELS_DIR = os.path.join(APP_DIR, "models")
os.environ.setdefault("HF_HOME", os.path.join(MODELS_DIR, "hf"))   # keep all downloads in this folder
os.environ.setdefault("OMP_NUM_THREADS", "4")

log = logging.getLogger("vc.engine")


class Settings:
    """Everything the UI can tweak while running."""

    def __init__(self, **kw):
        self.block_time = 0.25           # seconds of audio per step (lower = less delay, more GPU)
        self.crossfade_time = 0.04
        self.extra_time_ce = 2.5         # context for the speech encoder
        self.extra_time = 0.5            # context for the voice model
        self.extra_time_right = 0.02
        self.diffusion_steps = 8         # quality vs. speed (4-10 is the useful range)
        self.inference_cfg_rate = 0.7
        self.max_prompt_length = 3.0     # seconds of the target voice used
        self.gate_db = -45.0             # below this loudness you're silent (no hiss/garble when not talking)
        self.input_gain = 1.0
        self.output_gain = 1.0
        self.bypass = False              # True = pass your real voice through
        self.keep_blocks = 1.0           # output safety buffer, in blocks (lower = less delay, risk of gaps)
        for k, v in kw.items():
            setattr(self, k, v)


class Engine:
    def __init__(self):
        self.torch = None
        self.model_set = None
        self.sr = 22050
        self.settings = Settings()
        self.voice_path = None
        self.voice_wav = None
        self._voice_changed = True
        self.running = False
        self.status = "idle"
        self.last_ms = 0.0
        self.level = 0.0
        self._threads = []
        self._streams = []
        self.on_status = lambda s: None

    # ------------------------------------------------------------ models
    def load(self, progress=lambda s: None):
        """Loads (and on first run downloads) the AI models. Takes a while the first time."""
        import torch
        import yaml
        self.torch = torch
        sys.path.insert(0, ENGINE_DIR)
        cwd = os.getcwd()
        os.chdir(ENGINE_DIR)  # Seed-VC uses relative paths (configs/, ./checkpoints)
        try:
            from hf_utils import load_custom_model_from_hf
            from modules.commons import build_model, load_checkpoint, recursive_munch
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            progress("Loading voice model")
            ckpt, cfg_path = load_custom_model_from_hf("Plachta/Seed-VC", "DiT_uvit_tat_xlsr_ema.pth",
                                                       "config_dit_mel_seed_uvit_xlsr_tiny.yml")
            config = yaml.safe_load(open(cfg_path, "r"))
            mp = recursive_munch(config["model_params"])
            mp.dit_type = "DiT"
            model = build_model(mp, stage="DiT")
            sr = config["preprocess_params"]["sr"]
            model, _, _, _ = load_checkpoint(model, None, ckpt, load_only_params=True,
                                             ignore_modules=[], is_distributed=False)
            for k in model:
                model[k].eval(); model[k].to(self.device)
            model.cfm.estimator.setup_caches(max_batch_size=1, max_seq_length=8192)

            progress("Loading speaker encoder")
            from modules.campplus.DTDNN import CAMPPlus
            cp = load_custom_model_from_hf("funasr/campplus", "campplus_cn_common.bin", config_filename=None)
            campplus = CAMPPlus(feat_dim=80, embedding_size=192)
            campplus.load_state_dict(torch.load(cp, map_location="cpu"))
            campplus.eval().to(self.device)

            progress("Loading vocoder")
            from modules.hifigan.f0_predictor import ConvRNNF0Predictor
            from modules.hifigan.generator import HiFTGenerator
            hc = yaml.safe_load(open("configs/hifigan.yml", "r"))
            hift = HiFTGenerator(**hc["hift"], f0_predictor=ConvRNNF0Predictor(**hc["f0_predictor"]))
            hift.load_state_dict(torch.load(load_custom_model_from_hf("FunAudioLLM/CosyVoice-300M", "hift.pt", None),
                                            map_location="cpu"))
            hift.eval().to(self.device)

            progress("Loading speech encoder (first time: ~1.2 GB download)")
            from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model
            name = config["model_params"]["speech_tokenizer"]["name"]
            layer = config["model_params"]["speech_tokenizer"]["output_layer"]
            fe = Wav2Vec2FeatureExtractor.from_pretrained(name)
            w2v = Wav2Vec2Model.from_pretrained(name)
            w2v.encoder.layers = w2v.encoder.layers[:layer]
            w2v = w2v.to(self.device).eval().half()
            dev = self.device

            def semantic_fn(waves_16k):
                inp = fe([waves_16k[i].cpu().numpy() for i in range(len(waves_16k))], return_tensors="pt",
                         return_attention_mask=True, padding=True, sampling_rate=16000).to(dev)
                with torch.no_grad():
                    out = w2v(inp.input_values.half())
                return out.last_hidden_state.float()

            from modules.audio import mel_spectrogram
            sp = config["preprocess_params"]["spect_params"]
            mel_args = {"n_fft": sp["n_fft"], "win_size": sp["win_length"], "hop_size": sp["hop_length"],
                        "num_mels": sp["n_mels"], "sampling_rate": sr, "fmin": sp.get("fmin", 0),
                        "fmax": None if sp.get("fmax", "None") == "None" else 8000, "center": False}
            to_mel = lambda x: mel_spectrogram(x, **mel_args)
            self.model_set = (model, semantic_fn, hift, campplus, to_mel, mel_args)
            self.sr = sr
            progress("Ready")
        finally:
            os.chdir(cwd)

    def set_voice(self, path):
        """Switch to the voice in this reference clip (10-30 s of clean speech)."""
        import librosa
        wav, _ = librosa.load(path, sr=self.sr)
        self.voice_wav = wav
        self.voice_path = path
        self._voice_changed = True
        log.info("Voice -> %s", path)

    # ------------------------------------------------------------ conversion (from Seed-VC)
    def _infer(self, input_wav_res, skip_head, skip_tail, return_length):
        torch = self.torch
        import torchaudio
        model, semantic_fn, vocoder_fn, campplus, to_mel, mel_args = self.model_set
        s = self.settings
        sr, hop = mel_args["sampling_rate"], mel_args["hop_size"]
        with torch.no_grad():
            if self._voice_changed:
                ref = torch.from_numpy(self.voice_wav[: int(sr * s.max_prompt_length)]).to(self.device)
                ref16 = torchaudio.functional.resample(ref, sr, 16000)
                S_ori = semantic_fn(ref16.unsqueeze(0))
                feat = torchaudio.compliance.kaldi.fbank(ref16.unsqueeze(0), num_mel_bins=80, dither=0,
                                                         sample_frequency=16000)
                feat = feat - feat.mean(dim=0, keepdim=True)
                self._style = campplus(feat.unsqueeze(0))
                self._mel2 = to_mel(ref.unsqueeze(0))
                lens = torch.LongTensor([self._mel2.size(2)]).to(self.device)
                self._prompt = model.length_regulator(S_ori, ylens=lens, n_quantizers=3, f0=None)[0]
                self._voice_changed = False

            diff = int((s.extra_time_ce - s.extra_time) * 50)
            S_alt = semantic_fn(input_wav_res.unsqueeze(0))[:, diff:]
            tl = torch.LongTensor([(skip_head + return_length + skip_tail - diff) / 50 * sr // hop]).to(self.device)
            cond = model.length_regulator(S_alt, ylens=tl, n_quantizers=3, f0=None)[0]
            cat = torch.cat([self._prompt, cond], dim=1)
            vc = model.cfm.inference(cat, torch.LongTensor([cat.size(1)]).to(self.device), self._mel2,
                                     self._style, None, n_timesteps=int(s.diffusion_steps),
                                     inference_cfg_rate=s.inference_cfg_rate)
            vc = vc[:, :, self._mel2.size(-1):]
            wave = vocoder_fn(vc).squeeze()
        out_len, tail = return_length * sr // 50, skip_tail * sr // 50
        return wave[-out_len - tail: -tail]

    # ------------------------------------------------------------ live audio
    def warmup(self):
        """Runs the GPU once so the first real sentence isn't delayed. Call after set_voice()."""
        t0 = time.perf_counter()
        p = self.processor(48000, 48000)
        for _ in range(3):
            p.gate_open = True
            p.process(np.random.randn(p.in_block).astype(np.float32) * 0.05)
        self._warm = True
        log.info("Startup warm-up %.0f ms", (time.perf_counter() - t0) * 1000)

    def processor(self, in_sr, out_sr):
        """A block-by-block converter: feed it mic audio at in_sr, get converted audio at out_sr."""
        return BlockProcessor(self, in_sr, out_sr)

    def start(self, input_device, output_device, monitor_device=None):
        import sounddevice as sd
        if self.running:
            self.stop()
        if self.voice_wav is None:
            raise RuntimeError("Pick a voice first")
        s = self.settings
        in_info = sd.query_devices(input_device, "input")
        out_info = sd.query_devices(output_device, "output")
        in_sr, out_sr = int(in_info["default_samplerate"]), int(out_info["default_samplerate"])
        proc = self.processor(in_sr, out_sr)
        # warm-up: the first GPU runs are slow; do them now, before any real audio is waiting
        t0 = time.perf_counter()
        for _ in range(1 if getattr(self, "_warm", False) else 3):
            proc.gate_open = True
            proc.process(np.random.randn(proc.in_block).astype(np.float32) * 0.05)
        proc.gate_open = False
        proc.sola_buffer.zero_(); proc.input_wav.zero_()
        log.info("Warm-up %.0f ms", (time.perf_counter() - t0) * 1000)
        q_in, q_out, q_mon = queue.Queue(maxsize=16), queue.Queue(maxsize=8), queue.Queue(maxsize=8)
        self.running = True

        def in_cb(indata, frames, t, status):
            try:
                q_in.put_nowait(indata.mean(axis=1).astype(np.float32) * s.input_gain)
            except queue.Full:
                pass

        def make_out_cb(q):
            buf = [np.zeros(0, np.float32)]

            max_keep = int(out_sr * (s.block_time * float(os.environ.get("VC_KEEP", s.keep_blocks)) + 0.03))   # safety margin vs. gaps

            def cb(outdata, frames, t, status):
                while buf[0].size < frames:
                    try:
                        buf[0] = np.concatenate([buf[0], q.get_nowait()])
                    except queue.Empty:
                        break
                if buf[0].size > max_keep + frames:          # running behind: skip ahead, keep delay low
                    buf[0] = buf[0][-(max_keep):]
                n = min(frames, buf[0].size)
                outdata.fill(0)
                outdata[:n, :] = buf[0][:n, None]
                buf[0] = buf[0][n:]
            return cb

        def worker():
            pending = np.zeros(0, np.float32)
            while self.running:
                while pending.size < proc.in_block and self.running:
                    try:
                        pending = np.concatenate([pending, q_in.get(timeout=0.5)])
                    except queue.Empty:
                        continue
                if not self.running:
                    break
                # if the GPU fell behind, drop old mic audio instead of building up delay
                while q_in.qsize() * int(in_sr * 0.02) > proc.in_block:
                    try:
                        pending = np.concatenate([pending, q_in.get_nowait()])
                    except queue.Empty:
                        break
                if pending.size > 2 * proc.in_block:
                    pending = pending[-proc.in_block:]
                data, pending = pending[:proc.in_block], pending[proc.in_block:]
                try:
                    y = proc.process(data)
                except Exception:
                    log.exception("Conversion step failed")
                    continue
                for q in (q_out, q_mon):
                    try:
                        q.put_nowait(y)
                    except queue.Full:
                        pass

        ch = lambda info, key: max(1, min(2, info[key]))
        si = sd.InputStream(device=input_device, samplerate=in_sr, channels=ch(in_info, "max_input_channels"),
                            dtype="float32", blocksize=int(in_sr * 0.02), latency="low", callback=in_cb)
        so = sd.OutputStream(device=output_device, samplerate=out_sr, channels=ch(out_info, "max_output_channels"),
                             dtype="float32", blocksize=int(out_sr * 0.02), latency="low", callback=make_out_cb(q_out))
        self._streams = [si, so]
        if monitor_device is not None:
            mi = sd.query_devices(monitor_device, "output")
            if int(mi["default_samplerate"]) == out_sr:
                self._streams.append(sd.OutputStream(device=monitor_device, samplerate=out_sr,
                                                     channels=ch(mi, "max_output_channels"), dtype="float32",
                                                     blocksize=int(out_sr * 0.02), latency="low", callback=make_out_cb(q_mon)))
        self._proc = proc
        th = threading.Thread(target=worker, daemon=True, name="vc-worker")
        self._threads = [th]
        th.start()
        for st in self._streams:
            st.start()
        self.status = "live"
        log.info("Live: %s -> %s (block %.2fs)", in_info["name"], out_info["name"], s.block_time)

    def stop(self):
        self.running = False
        for st in self._streams:
            try:
                st.stop(); st.close()
            except Exception:
                pass
        self._streams = []
        for th in self._threads:
            th.join(timeout=2)
        self._threads = []
        self.status = "idle"


class BlockProcessor:
    """Holds the rolling buffers for live conversion (Seed-VC's real-time scheme with SOLA crossfades)."""

    def __init__(self, engine, in_sr, out_sr):
        import torch
        import torchaudio.transforms as tat
        self.e, self.torch = engine, torch
        s, dev, sr = engine.settings, engine.device, engine.sr
        self.dev = dev
        zc = sr // 50
        rnd = lambda t: int(np.round(t * sr / zc)) * zc
        self.block, cross = rnd(s.block_time), rnd(s.crossfade_time)
        self.sola_buf, self.sola_search = min(cross, 4 * zc), zc
        self.extra, extra_r = rnd(s.extra_time_ce), rnd(s.extra_time_right)
        total = self.extra + cross + self.sola_search + self.block + extra_r
        self.input_wav = torch.zeros(total, device=dev)
        self.input_res = torch.zeros(320 * total // zc, device=dev)
        self.sola_buffer = torch.zeros(self.sola_buf, device=dev)
        self.skip_head, self.skip_tail = self.extra // zc, extra_r // zc
        self.return_length = (self.block + self.sola_buf + self.sola_search) // zc
        self.fade_in = torch.sin(0.5 * np.pi * torch.linspace(0, 1, self.sola_buf, device=dev)) ** 2
        self.fade_out = 1 - self.fade_in
        self.to16k = tat.Resample(sr, 16000).to(dev)
        self.res_in = tat.Resample(in_sr, sr).to(dev) if in_sr != sr else None
        self.res_out = tat.Resample(sr, out_sr).to(dev) if out_sr != sr else None
        self.in_block = int(round(self.block * in_sr / sr))
        self.gate_open = False

    def process(self, data):
        import torch.nn.functional as F
        torch, e, s, dev = self.torch, self.e, self.e.settings, self.dev
        t0 = time.perf_counter()
        level = float(np.sqrt(np.mean(data ** 2)) + 1e-9)
        e.level = level
        with torch.no_grad():
            x = torch.from_numpy(np.ascontiguousarray(data)).to(dev)
            if self.res_in is not None:
                x = self.res_in(x)
            b = self.block
            x = x[:b] if x.numel() >= b else F.pad(x, (0, b - x.numel()))
            self.input_wav[:-b] = self.input_wav[b:].clone()
            self.input_wav[-b:] = x
            self.input_res[:] = self.to16k(self.input_wav)[: self.input_res.numel()]

            speaking = 20 * np.log10(level) > s.gate_db
            n = b + self.sola_buf + self.sola_search
            if s.bypass:
                out = self.input_wav[self.extra: self.extra + n].clone()
            elif speaking or self.gate_open:
                out = e._infer(self.input_res, self.skip_head, self.skip_tail, self.return_length)
            else:
                out = torch.zeros(n, device=dev)
            self.gate_open = speaking

            conv = out[None, None, : self.sola_buf + self.sola_search]
            nom = F.conv1d(conv, self.sola_buffer[None, None, :])
            den = torch.sqrt(F.conv1d(conv ** 2, torch.ones(1, 1, self.sola_buf, device=dev)) + 1e-8)
            corr = nom[0, 0] / den[0, 0]
            off = int(torch.argmax(corr).item()) if corr.numel() > 1 else 0
            out = out[off:]
            out[: self.sola_buf] = out[: self.sola_buf] * self.fade_in + self.sola_buffer * self.fade_out
            self.sola_buffer[:] = out[b: b + self.sola_buf]
            y = out[:b] * s.output_gain
            if self.res_out is not None:
                y = self.res_out(y)
            y = y.clamp(-1, 1).cpu().numpy().astype(np.float32)
        e.last_ms = (time.perf_counter() - t0) * 1000
        return y
