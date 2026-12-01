"""Voice Changer: tray app. Pick a voice, and anyone in your call or game hears it.

Your mic -> this app (AI voice conversion on the GPU) -> "CABLE Input"
In WhatsApp / Meet / Discord / Valorant choose "CABLE Output (VB-Audio Virtual Cable)" as the microphone.
"""
import json
import logging
import logging.handlers
import os
import shutil
import sys
import threading

APP_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, APP_DIR)
DATA = os.path.join(APP_DIR, "data")
VOICES = os.path.join(APP_DIR, "voices")
CFG_PATH = os.path.join(DATA, "settings.json")
ASSETS = os.path.join(APP_DIR, "assets")
os.makedirs(DATA, exist_ok=True)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s",
                    handlers=[logging.handlers.RotatingFileHandler(os.path.join(DATA, "voice_changer.log"),
                                                                   maxBytes=1_000_000, backupCount=1,
                                                                   encoding="utf-8")])
log = logging.getLogger("vc.app")

from PySide6.QtCore import QObject, QPointF, QRectF, Qt, QTimer, Signal  # noqa: E402
from PySide6.QtGui import QAction, QColor, QFont, QIcon, QPainter, QPainterPath, QPen, QPixmap  # noqa: E402
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QFileDialog, QFrame, QGridLayout,  # noqa: E402
                               QHBoxLayout, QInputDialog, QLabel, QMenu, QPushButton, QScrollArea, QSlider,
                               QSystemTrayIcon, QVBoxLayout, QWidget)

FONT = "Segoe UI Variable Display"
ACCENT = "#007AFF"
PRESETS = {  # name: (block_time, diffusion_steps); delay = measured mic -> app
    "Lowest delay": (0.08, 4),     # ~0.33 s
    "Fast": (0.10, 5),             # ~0.37 s  (default)
    "Balanced": (0.12, 6),         # ~0.40 s
    "Best quality": (0.20, 10),    # ~0.55 s
}
DEFAULTS = {"voice": None, "preset": "Fast", "input": "", "output": "CABLE Input", "monitor": False,
            "monitor_device": "", "strength": 0.7, "gate_db": -45, "in_gain": 1.0, "out_gain": 1.0,
            "hotkey": "ctrl+alt+v", "names": {}}
FEMALE_NAMES = ["Ava", "Iris", "Maya", "Nora", "Lena", "Clara", "Ruby", "Elsie", "Hazel", "June", "Ivy", "Mabel",
                "Wren", "Stella", "Alma", "Greta", "Opal", "Thea", "Lila", "Esme", "Vera", "Pearl", "Daisy", "Edie",
                "Sadie", "Flora"]
MALE_NAMES = ["Noah", "Leo", "Felix", "Theo", "Owen", "Jonah", "Silas", "Arlo", "Miles", "Rowan", "Ezra", "Caleb",
              "Oscar", "Hugo", "Ellis", "Remy", "Abel", "Bram", "Nico", "Jude", "Otis", "Rhys", "Cyrus", "Milo",
              "Knox", "Wade"]
NAMES_VERSION = 2


def load_cfg():
    cfg = dict(DEFAULTS)
    if os.path.exists(CFG_PATH):
        try:
            cfg.update(json.load(open(CFG_PATH, encoding="utf-8")))
        except ValueError:
            pass
    return cfg


def save_cfg(cfg):
    tmp = CFG_PATH + ".tmp"
    json.dump(cfg, open(tmp, "w", encoding="utf-8"), indent=2)
    os.replace(tmp, CFG_PATH)


def describe(pitch):
    if pitch != pitch or pitch <= 0:  # NaN
        return "Voice"
    if pitch < 100:
        return "Deep"
    if pitch < 140:
        return "Low"
    if pitch < 185:
        return "Mid"
    if pitch < 230:
        return "Bright"
    return "High"


def list_voices(cfg):
    meta = {}
    p = os.path.join(VOICES, "voices.json")
    if os.path.exists(p):
        meta = json.load(open(p, encoding="utf-8"))
    out = []
    # studio-quality voices first
    for key, m in sorted(meta.items(), key=lambda kv: (kv[1].get("quality") != "studio", kv[1].get("pitch_hz", 0))):
        f = os.path.join(VOICES, m["file"])
        if os.path.exists(f):
            out.append({"key": key, "path": f, **m})
    for f in sorted(os.listdir(VOICES)) if os.path.isdir(VOICES) else []:
        key = os.path.splitext(f)[0]
        if f.endswith(".wav") and key not in meta:
            out.append({"key": key, "path": os.path.join(VOICES, f), "pitch_hz": float("nan"),
                        "license": "Your own clip", "source": "Added by you", "quality": "custom"})
    if cfg.get("names_version") != NAMES_VERSION:      # older versions named voices at random
        cfg["names"] = {k: n for k, n in cfg["names"].items() if k.startswith("custom_")}
        cfg["names_version"] = NAMES_VERSION
    for v in out:
        p = v.get("pitch_hz", float("nan"))
        v["gender"] = "" if p != p else ("female" if p >= 160 else "male")   # by speaking pitch
    used = set(cfg["names"].values())
    pools = {"female": [n for n in FEMALE_NAMES if n not in used], "male": [n for n in MALE_NAMES if n not in used]}
    for v in out:
        if v["key"] not in cfg["names"]:
            pool = pools.get(v["gender"]) or []
            cfg["names"][v["key"]] = pool.pop(0) if pool else v["key"]
        v["name"] = cfg["names"][v["key"]]
        v["kind"] = ({"female": "F · ", "male": "M · "}.get(v["gender"], "")) + describe(p).lower()
    return out


def wasapi_devices(kind):
    import sounddevice as sd
    api = next(i for i, h in enumerate(sd.query_hostapis()) if "WASAPI" in h["name"])
    key = "max_input_channels" if kind == "input" else "max_output_channels"
    return [(i, d["name"]) for i, d in enumerate(sd.query_devices()) if d["hostapi"] == api and d[key] > 0]


def resolve(kind, name_part):
    """Device index for a name; '' means the current Windows default (so it follows your default mic)."""
    import sounddevice as sd
    devs = wasapi_devices(kind)
    if name_part:
        for i, n in devs:
            if name_part.lower() in n.lower():
                return i, n
    api = next(h for h in sd.query_hostapis() if "WASAPI" in h["name"])
    i = api["default_input_device" if kind == "input" else "default_output_device"]
    return i, sd.query_devices(i)["name"]


class Bridge(QObject):
    status = Signal(str)
    loaded = Signal()
    toggle = Signal()          # from the global hotkey thread


# ------------------------------------------------------------------ widgets
class Toggle(QWidget):
    """iOS-style switch with a spring-y knob."""
    toggled = Signal(bool)

    def __init__(self, on=False):
        super().__init__()
        self.setFixedSize(52, 32)
        self.setCursor(Qt.PointingHandCursor)
        self.on = on
        self.x = 1.0 if on else 0.0
        self.v = 0.0
        self.t = QTimer(self, interval=16, timeout=self._step)

    def set(self, on, emit=False):
        self.on = on
        self.t.start()
        if emit:
            self.toggled.emit(on)

    def mousePressEvent(self, e):
        self.set(not self.on, emit=True)

    def _step(self):
        target = 1.0 if self.on else 0.0
        a = (380 * (target - self.x) - 30 * self.v) / 0.8
        self.v += a / 60
        self.x += self.v / 60
        if abs(target - self.x) < 0.002 and abs(self.v) < 0.01:
            self.x, self.v = target, 0.0
            self.t.stop()
        self.update()

    def paintEvent(self, _):
        p = QPainter(self); p.setRenderHint(QPainter.Antialiasing)
        k = max(0.0, min(1.0, self.x))
        off, on = QColor(58, 58, 62), QColor(ACCENT)
        bg = QColor(int(off.red() + (on.red() - off.red()) * k), int(off.green() + (on.green() - off.green()) * k),
                    int(off.blue() + (on.blue() - off.blue()) * k))
        p.setPen(Qt.NoPen); p.setBrush(bg); p.drawRoundedRect(QRectF(0, 0, 52, 32), 16, 16)
        p.setBrush(QColor(255, 255, 255)); p.drawEllipse(QPointF(16 + 20 * self.x, 16), 13, 13)
        p.end()


class VoiceCard(QFrame):
    clicked = Signal(str)

    def __init__(self, voice):
        super().__init__()
        self.key = voice["key"]
        self.setCursor(Qt.PointingHandCursor)
        self.setMinimumHeight(76)
        lay = QVBoxLayout(self); lay.setContentsMargins(16, 12, 16, 12); lay.setSpacing(2)
        name = QLabel(voice["name"]); name.setObjectName("cardName")
        sub = QLabel(voice["kind"] + (" · studio" if voice.get("quality") == "studio" else
                                      " · yours" if voice.get("quality") == "custom" else ""))
        sub.setObjectName("cardSub")
        lay.addWidget(name); lay.addWidget(sub)
        self.setToolTip(f"{voice.get('source', '')}\n{voice.get('license', '')}")
        self.set_selected(False)

    def set_selected(self, on):
        self.setProperty("selected", on)
        self.style().unpolish(self); self.style().polish(self)

    def mousePressEvent(self, e):
        self.clicked.emit(self.key)


class Meter(QWidget):
    def __init__(self, level_fn):
        super().__init__()
        self.level_fn = level_fn
        self.setFixedHeight(6)
        self.v = 0.0
        QTimer(self, interval=33, timeout=self.update).start()

    def paintEvent(self, _):
        import math
        lvl = self.level_fn()
        db = 20 * math.log10(max(lvl, 1e-6))
        target = max(0.0, min(1.0, (db + 60) / 60))
        self.v += (target - self.v) * 0.35
        p = QPainter(self); p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(self.rect())
        p.setPen(Qt.NoPen); p.setBrush(QColor(44, 44, 48)); p.drawRoundedRect(r, 3, 3)
        p.setBrush(QColor(ACCENT)); p.drawRoundedRect(QRectF(0, 0, r.width() * self.v, r.height()), 3, 3)
        p.end()


STYLE = f"""
QWidget#root {{ background: #0A0A0C; }}
QLabel {{ color: #F5F5F7; font: 10pt '{FONT}'; }}
QLabel#title {{ font: 600 20pt '{FONT}'; }}
QLabel#hint, QLabel#cardSub {{ color: #8E8E93; font: 9pt '{FONT}'; }}
QLabel#section {{ font: 600 12pt '{FONT}'; padding-top: 6px; }}
QLabel#cardName {{ font: 600 11.5pt '{FONT}'; }}
QFrame[selected="false"] {{ background: #16161A; border: 1px solid rgba(255,255,255,0.06); border-radius: 14px; }}
QFrame[selected="false"]:hover {{ background: #1E1E23; }}
QFrame[selected="true"] {{ background: rgba(0,122,255,0.16); border: 1px solid {ACCENT}; border-radius: 14px; }}
QComboBox {{ background: #1C1C20; color: #F5F5F7; border: 1px solid rgba(255,255,255,0.1); border-radius: 10px;
             padding: 0 12px; min-height: 36px; font: 10pt '{FONT}'; }}
QComboBox QAbstractItemView {{ background: #1C1C20; color: #F5F5F7; selection-background-color: {ACCENT}; }}
QPushButton {{ background: rgba(255,255,255,0.08); color: #F5F5F7; border: none; border-radius: 12px;
               padding: 0 16px; min-height: 40px; font: 600 10pt '{FONT}'; }}
QPushButton:hover {{ background: rgba(255,255,255,0.14); }}
QPushButton#tab {{ background: transparent; color: #8E8E93; min-height: 32px; padding: 0 14px; border-radius: 16px; }}
QPushButton#tab:hover {{ color: #F5F5F7; }}
QPushButton#tab:checked {{ background: rgba(255,255,255,0.12); color: #F5F5F7; }}
QPushButton#primary {{ background: {ACCENT}; color: white; }}
QPushButton#primary:hover {{ background: #1A88FF; }}
QSlider::groove:horizontal {{ height: 4px; background: #2C2C30; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {ACCENT}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: white; width: 20px; height: 20px; margin: -8px 0; border-radius: 10px; }}
QCheckBox {{ color: #F5F5F7; font: 10pt '{FONT}'; }}
QScrollArea {{ border: none; background: transparent; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}
QScrollBar:vertical {{ background: transparent; width: 8px; }}
QScrollBar::handle:vertical {{ background: #3A3A3E; border-radius: 4px; min-height: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; }}
"""


class Window(QWidget):
    def __init__(self, app_state):
        super().__init__()
        self.s = app_state
        self.setObjectName("root")
        self.setWindowTitle("Voice Changer")
        self.setWindowIcon(QIcon(os.path.join(ASSETS, "voice_changer.ico")))
        self.resize(860, 900)
        self.setStyleSheet(STYLE)
        root = QVBoxLayout(self); root.setContentsMargins(28, 24, 28, 24); root.setSpacing(14)

        # header: title + main switch
        head = QHBoxLayout()
        tcol = QVBoxLayout(); tcol.setSpacing(2)
        title = QLabel("Voice Changer"); title.setObjectName("title")
        self.status = QLabel("Loading the AI voice engine…"); self.status.setObjectName("hint")
        tcol.addWidget(title); tcol.addWidget(self.status)
        head.addLayout(tcol, 1)
        self.power = Toggle(False)
        self.power.toggled.connect(self.s.set_live)
        head.addWidget(self.power, 0, Qt.AlignVCenter)
        root.addLayout(head)
        self.meter = Meter(lambda: self.s.engine.level if self.s.engine else 0.0)
        root.addWidget(self.meter)

        # voices
        vh = QHBoxLayout()
        sec = QLabel("Voices"); sec.setObjectName("section")
        vh.addWidget(sec); vh.addSpacing(12)
        self.filter = "all"
        self.tabs = {}
        for key, label in (("all", "All"), ("female", "F"), ("male", "M")):
            b = QPushButton(label); b.setObjectName("tab"); b.setCheckable(True); b.setChecked(key == "all")
            b.clicked.connect(lambda _=False, k=key: self.set_filter(k))
            self.tabs[key] = b; vh.addWidget(b)
        vh.addStretch()
        prev = QPushButton("Preview"); prev.clicked.connect(self.preview)
        prev.setToolTip("Play a few seconds of the selected voice on your headphones")
        add = QPushButton("Add a voice…"); add.clicked.connect(self.add_voice)
        vh.addWidget(prev); vh.addWidget(add)
        root.addLayout(vh)
        self.grid_host = QWidget()
        self.grid = QGridLayout(self.grid_host); self.grid.setSpacing(10); self.grid.setContentsMargins(0, 0, 4, 0)
        scroll = QScrollArea(); scroll.setWidgetResizable(True); scroll.setWidget(self.grid_host)
        scroll.setMinimumHeight(330)
        root.addWidget(scroll, 1)
        self.cards = {}
        self.build_cards()

        # settings
        sec2 = QLabel("Settings"); sec2.setObjectName("section"); root.addWidget(sec2)
        form = QGridLayout(); form.setHorizontalSpacing(14); form.setVerticalSpacing(10)
        c = self.s.cfg
        self.preset = QComboBox(); self.preset.addItems(PRESETS.keys()); self.preset.setCurrentText(c["preset"])
        self.preset.currentTextChanged.connect(lambda v: self.s.update(preset=v, restart=True))
        self.inp = QComboBox(); self.out = QComboBox(); self.mon = QComboBox()
        self.fill_devices()
        self.inp.currentIndexChanged.connect(lambda _: self.s.update(input=self.inp.currentData(), restart=True))
        self.out.currentIndexChanged.connect(lambda _: self.s.update(output=self.out.currentData(), restart=True))
        self.mon.currentIndexChanged.connect(lambda _: self.s.update(monitor_device=self.mon.currentData(), restart=True))
        self.mon_on = QCheckBox("Hear yourself"); self.mon_on.setChecked(c["monitor"])
        self.mon_on.toggled.connect(lambda v: self.s.update(monitor=v, restart=True))

        def slider(lo, hi, val, scale, key, restart=False):
            sl = QSlider(Qt.Horizontal); sl.setRange(lo, hi); sl.setValue(int(val * scale))
            sl.valueChanged.connect(lambda x: self.s.update(**{key: x / scale}, restart=restart))
            return sl

        rows = [("Mode", self.preset, "Lower delay uses less GPU; better quality sounds more natural."),
                ("Microphone", self.inp, "“Windows default” follows whatever mic Windows is using."),
                ("Send voice to", self.out, "Keep this on CABLE Input. In your apps pick “CABLE Output” as the mic."),
                ("Voice strength", slider(30, 100, c["strength"], 100, "strength"), "How strongly it sounds like the chosen voice."),
                ("Silence gate", slider(-70, -20, c["gate_db"], 1, "gate_db"), "Raise it if background noise turns into mumbling."),
                ("Mic volume", slider(25, 300, c["in_gain"], 100, "in_gain"), ""),
                ("Output volume", slider(25, 200, c["out_gain"], 100, "out_gain"), "")]
        for r, (label, w, hint) in enumerate(rows):
            form.addWidget(QLabel(label), r, 0)
            form.addWidget(w, r, 1)
            h = QLabel(hint); h.setObjectName("hint"); h.setWordWrap(True)
            form.addWidget(h, r, 2)
        r = len(rows)
        mrow = QHBoxLayout(); mrow.addWidget(self.mon_on); mrow.addWidget(self.mon, 1)
        form.addWidget(QLabel("Monitor"), r, 0); form.addLayout(mrow, r, 1, 1, 2)
        form.setColumnStretch(1, 2); form.setColumnStretch(2, 2)
        root.addLayout(form)
        foot = QLabel(f"Shortcut: {c['hotkey'].upper().replace('+', ' + ')} turns the voice changer on or off. "
                      "Voices: LibriVox (public domain) and LibriTTS-R (CC BY 4.0). Engine: Seed-VC (GPL-3.0).")
        foot.setObjectName("hint"); foot.setWordWrap(True)
        root.addWidget(foot)
        self.s.bridge.status.connect(self.set_status)

    def fill_devices(self):
        c = self.s.cfg
        for box, kind, cur, default_label in ((self.inp, "input", c["input"], "Windows default"),
                                              (self.out, "output", c["output"], None),
                                              (self.mon, "output", c["monitor_device"], "Windows default")):
            box.blockSignals(True); box.clear()
            if default_label:
                box.addItem(default_label, "")
            for _, n in wasapi_devices(kind):
                if box is self.inp and "CABLE" in n:
                    continue  # never listen to our own output
                if box is self.mon and "CABLE" in n:
                    continue
                box.addItem(n, n)
            idx = max(0, next((i for i in range(box.count()) if cur and cur.lower() in (box.itemData(i) or "").lower()), 0))
            box.setCurrentIndex(idx)
            box.blockSignals(False)

    def build_cards(self):
        for w in self.cards.values():
            w.setParent(None)
        self.cards = {}
        voices = [v for v in self.s.voices if self.filter == "all" or v.get("gender") == self.filter
                  or v.get("quality") == "custom"]
        if self.filter == "female":
            voices.sort(key=lambda v: -(v.get("pitch_hz") or 0))   # brightest first
        cols = 4
        bypass = {"key": "__bypass__", "name": "My voice", "kind": "Changer off"}
        for i, v in enumerate([bypass] + voices):
            card = VoiceCard(v)
            card.clicked.connect(self.s.select_voice)
            self.grid.addWidget(card, i // cols, i % cols)
            self.cards[v["key"]] = card
        self.mark(self.s.cfg["voice"])

    def set_filter(self, key):
        self.filter = key
        for k, b in self.tabs.items():
            b.setChecked(k == key)
        self.build_cards()

    def mark(self, key):
        for k, card in self.cards.items():
            card.set_selected(k == (key or "__bypass__"))

    def set_status(self, text):
        self.status.setText(text)

    def preview(self):
        """Plays 5 s of the selected voice's sample on your headphones (never into the call)."""
        v = self.s.voice_by_key(self.s.cfg["voice"])
        if not v:
            self.set_status("Pick a voice to preview.")
            return
        import soundfile as sf
        import sounddevice as sd
        y, sr = sf.read(v["path"], dtype="float32")
        idx, name = resolve("output", self.s.cfg["monitor_device"])
        if "CABLE" in name:
            idx, name = resolve("output", "")
        sd.play(y[: sr * 5], sr, device=idx)
        self.set_status(f"Previewing {v['name']} on {name.split(' (')[0]}")

    def add_voice(self):
        path, _ = QFileDialog.getOpenFileName(self, "Pick a clean 10–30 s recording of the voice",
                                              os.path.expanduser("~"), "Audio (*.wav *.mp3 *.flac *.m4a *.ogg)")
        if not path:
            return
        name, ok = QInputDialog.getText(self, "Name this voice", "Name:")
        if not ok or not name.strip():
            return
        import librosa
        import soundfile as sf
        y, sr = librosa.load(path, sr=22050)
        y, _ = librosa.effects.trim(y, top_db=35)
        key = "custom_" + "".join(ch for ch in name.lower() if ch.isalnum())[:24]
        sf.write(os.path.join(VOICES, key + ".wav"), y[: 22050 * 30], 22050)
        self.s.cfg["names"][key] = name.strip()
        save_cfg(self.s.cfg)
        self.s.voices = list_voices(self.s.cfg)
        self.build_cards()
        self.s.select_voice(key)

    def closeEvent(self, e):
        e.ignore(); self.hide()   # keeps running in the tray


def make_icon(live):
    """Tray / window icon: blue sound arcs when live, grey when off (drawn by tools/make_icons.py)."""
    path = os.path.join(ASSETS, "icon_live.png" if live else "icon_off.png")
    if os.path.exists(path):
        return QIcon(path)
    pm = QPixmap(64, 64); pm.fill(QColor(28, 28, 32))
    return QIcon(pm)


# ------------------------------------------------------------------ app state
class AppState:
    def __init__(self):
        self.cfg = load_cfg()
        self.voices = list_voices(self.cfg)
        save_cfg(self.cfg)
        self.engine = None
        self.live = False
        self.bridge = Bridge()
        self.window = None
        self.tray = None
        self.lock = threading.Lock()

    def load_engine(self):
        def work():
            try:
                from vc.engine import Engine
                e = Engine()
                e.load(progress=lambda m: self.bridge.status.emit(f"{m}…"))
                self.engine = e
                v = self.voice_by_key(self.cfg["voice"])
                if v is None and self.cfg["voice"] != "__bypass__" and self.voices:
                    v = self.voices[0]
                    self.cfg["voice"] = v["key"]; save_cfg(self.cfg)
                if v:
                    e.set_voice(v["path"])
                elif self.voices:
                    e.set_voice(self.voices[0]["path"])   # engine needs a voice loaded even in "My voice"
                self.apply_settings()
                self.bridge.status.emit("Warming up the GPU…")
                e.warmup()
                self.bridge.loaded.emit()
                self.bridge.status.emit("Ready. Turn it on with the switch.")
            except Exception as ex:
                log.exception("Engine failed to load")
                self.bridge.status.emit(f"Couldn't load the voice engine: {ex}")
        threading.Thread(target=work, daemon=True).start()

    def voice_by_key(self, key):
        return next((v for v in self.voices if v["key"] == key), None)

    def apply_settings(self):
        if not self.engine:
            return
        s = self.engine.settings
        s.block_time, s.diffusion_steps = PRESETS.get(self.cfg["preset"], PRESETS["Balanced"])
        s.inference_cfg_rate = self.cfg["strength"]
        s.gate_db = self.cfg["gate_db"]
        s.input_gain = self.cfg["in_gain"]
        s.output_gain = self.cfg["out_gain"]
        s.bypass = self.cfg["voice"] in (None, "__bypass__")

    def update(self, restart=False, **kw):
        self.cfg.update(kw)
        save_cfg(self.cfg)
        self.apply_settings()
        if restart and self.live:
            self.set_live(True)

    def select_voice(self, key):
        self.cfg["voice"] = key
        save_cfg(self.cfg)
        if self.window:
            self.window.mark(key)
        self.apply_settings()
        v = self.voice_by_key(key)
        if v and self.engine:
            self.engine.set_voice(v["path"])
        name = v["name"] if v else "your own voice"
        self.bridge.status.emit(f"{'Live' if self.live else 'Ready'}: {name}")

    def set_live(self, on):
        with self.lock:
            if not self.engine:
                self.bridge.status.emit("Still loading the voice engine…")
                if self.window:
                    self.window.power.set(False)
                return
            self.engine.stop()
            self.live = False
            if on:
                try:
                    if self.engine.voice_wav is None and self.voices:
                        self.engine.set_voice(self.voices[0]["path"])
                    i_idx, i_name = resolve("input", self.cfg["input"])
                    o_idx, o_name = resolve("output", self.cfg["output"])
                    if "CABLE" not in o_name:
                        log.warning("Output is %s, not the virtual cable", o_name)
                    m_idx = resolve("output", self.cfg["monitor_device"])[0] if self.cfg["monitor"] else None
                    self.engine.start(i_idx, o_idx, m_idx)
                    self.live = True
                    v = self.voice_by_key(self.cfg["voice"])
                    self.bridge.status.emit(f"Live: {v['name'] if v else 'your own voice'} · mic: {i_name}")
                except Exception as ex:
                    log.exception("Start failed")
                    self.bridge.status.emit(f"Couldn't start: {ex}")
            else:
                self.bridge.status.emit("Off. Your apps get silence from CABLE Output until you turn it on.")
            if self.window:
                self.window.power.set(self.live)
            if self.tray:
                self.tray.setIcon(make_icon(self.live))
                self.tray_toggle.setText("Turn off" if self.live else "Turn on")

    def toggle(self):
        self.set_live(not self.live)


def latency_timer(state):
    def tick():
        e = state.engine
        if e and state.live:
            delay = state.engine.settings.block_time * 1000 + e.last_ms + 200   # matches measured mic->app delay
            v = state.voice_by_key(state.cfg["voice"])
            state.window.status.setText(f"Live: {v['name'] if v else 'your own voice'} · delay ≈ {delay / 1000:.2f} s")
    t = QTimer(); t.timeout.connect(tick); t.start(1000)
    return t


def single_instance():
    import win32api
    import win32event
    import winerror
    h = win32event.CreateMutex(None, False, "Global\\VoiceChangerAppMutex")
    return None if win32api.GetLastError() == winerror.ERROR_ALREADY_EXISTS else h


def main():
    mutex = single_instance()
    if mutex is None:
        import win32event
        try:
            win32event.SetEvent(win32event.OpenEvent(win32event.EVENT_MODIFY_STATE, False, "Local\\VoiceChangerShow"))
        except Exception:
            pass
        return
    # Own taskbar identity: otherwise Windows groups us under pythonw.exe and shows the Python logo
    import ctypes
    ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("LocalApps.VoiceChanger")
    app = QApplication(sys.argv)
    app.setApplicationName("Voice Changer")
    app.setWindowIcon(QIcon(os.path.join(ASSETS, "voice_changer.ico")))
    app.setQuitOnLastWindowClosed(False)
    state = AppState()
    win = Window(state)
    state.window = win
    tray = QSystemTrayIcon(make_icon(False))
    tray.setToolTip("Voice Changer")
    menu = QMenu()
    menu.setStyleSheet("QMenu { background:#1C1C20; color:#F5F5F7; border:1px solid rgba(255,255,255,0.12); }"
                       " QMenu::item { padding:6px 22px; } QMenu::item:selected { background:#007AFF; }")
    open_act = QAction("Open Voice Changer", menu); open_act.triggered.connect(lambda: (win.show(), win.raise_(), win.activateWindow()))
    state.tray_toggle = QAction("Turn on", menu); state.tray_toggle.triggered.connect(state.toggle)
    quit_act = QAction("Quit", menu); quit_act.triggered.connect(lambda: (state.engine and state.engine.stop(), app.quit()))
    menu.addAction(open_act); menu.addAction(state.tray_toggle); menu.addSeparator(); menu.addAction(quit_act)
    tray.setContextMenu(menu)
    tray.activated.connect(lambda r: (win.show(), win.raise_(), win.activateWindow()) if r == QSystemTrayIcon.Trigger else None)
    tray.show()
    state.tray = tray

    # second launch (Start menu / shortcut) brings the window up
    import win32event
    show_ev = win32event.CreateEvent(None, False, False, "Local\\VoiceChangerShow")
    poll = QTimer(); poll.timeout.connect(lambda: win32event.WaitForSingleObject(show_ev, 0) == win32event.WAIT_OBJECT_0
                                          and (win.show(), win.raise_(), win.activateWindow()))
    poll.start(300)

    try:
        import keyboard
        state.bridge.toggle.connect(state.toggle)
        keyboard.add_hotkey(state.cfg["hotkey"], state.bridge.toggle.emit)
    except Exception:
        log.exception("hotkey failed")

    state.bridge.loaded.connect(lambda: (win.fill_devices(), win.mark(state.cfg["voice"])))
    state.load_engine()
    lt = latency_timer(state)
    if "--hidden" not in sys.argv:
        win.show()
    code = app.exec()
    _ = (mutex, poll, lt, show_ev)
    if state.engine:
        state.engine.stop()
    sys.exit(code)


if __name__ == "__main__":
    main()
