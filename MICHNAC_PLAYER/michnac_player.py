import sys, os, json, math, random, threading
import numpy as np
import miniaudio
import sounddevice as sd
from scipy.signal import sosfilt, sosfreqz
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt, QPointF, QRectF

APP_NAME = "MICHNAC_PLAYER_HUDBEzdar"
SR = 44100
BANDS = [31, 62, 125, 250, 500, 1000, 2000, 4000, 8000, 16000]
BAND_LBL = ["31", "62", "125", "250", "500", "1k", "2k", "4k", "8k", "16k"]
NBARS = 48
EXTS = (".mp3", ".wav", ".flac", ".ogg")
PRESET_FILE = os.path.join(os.path.expanduser("~"), ".michnac_player_presets.json")

PRESETS = {
    "Flat": [0] * 10,
    "Space (Cosmic)": [6, 5, 3, 0, -2, -1, 2, 4, 6, 5],
    "Bass Boost": [8, 7, 5, 3, 1, 0, 0, 0, 0, 0],
    "Treble Boost": [0, 0, 0, 0, 0, 1, 3, 5, 7, 8],
    "Vocal": [-3, -2, -1, 2, 4, 4, 3, 1, 0, -1],
    "Rock": [5, 4, 2, -1, -2, 0, 3, 4, 5, 5],
    "Techno": [7, 6, 2, 0, -2, 0, 1, 4, 6, 6],
    "Pop": [-1, 1, 3, 4, 3, 0, -1, -1, 1, 2],
    "Jazz": [3, 2, 1, 2, -2, -2, 0, 1, 2, 3],
    "Classical": [4, 3, 2, 1, -1, -1, 0, 2, 3, 4],
    "Loudness": [6, 4, 0, 0, -1, 0, -1, 0, 4, 2],
}


def res(p):
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base, p)


def make_sos(gains, q=1.4):
    rows = []
    for f, g in zip(BANDS, gains):
        A = 10 ** (g / 40.0)
        w0 = 2 * math.pi * f / SR
        al = math.sin(w0) / (2 * q)
        c = math.cos(w0)
        b0, b1, b2 = 1 + al * A, -2 * c, 1 - al * A
        a0, a1, a2 = 1 + al / A, -2 * c, 1 - al / A
        rows.append([b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0])
    return np.array(rows)


class Engine:
    def __init__(self):
        self.data = None
        self.pos = 0
        self.playing = False
        self.ended = False
        self.eq_on = True
        self.preamp = 0.0
        self.volume = 0.8
        self.lock = threading.Lock()
        self.sos = make_sos([0] * 10)
        self.zi = np.zeros((10, 2, 2))
        self.spec = np.zeros(NBARS)
        self.level = 0.0
        self.win = np.hanning(1024)
        fr = np.fft.rfftfreq(1024, 1 / SR)
        edges = np.geomspace(30, 16000, NBARS + 1)
        self.bins = []
        for i in range(NBARS):
            lo = int(np.searchsorted(fr, edges[i]))
            hi = max(lo + 1, int(np.searchsorted(fr, edges[i + 1])))
            self.bins.append((lo, hi))
        self.stream = sd.OutputStream(samplerate=SR, channels=2, dtype="float32",
                                      blocksize=1024, callback=self.cb)
        self.stream.start()

    def set_eq(self, gains, preamp):
        sos = make_sos(gains)
        with self.lock:
            self.sos = sos
            self.preamp = preamp

    def load(self, arr):
        with self.lock:
            self.playing = False
            self.data = arr
            self.pos = 0
            self.zi = np.zeros((10, 2, 2))
            self.ended = False
            self.playing = True

    def length(self):
        return 0 if self.data is None else len(self.data)

    def cb(self, out, frames, t, status):
        if not self.playing or self.data is None:
            out.fill(0)
            self.spec *= 0.85
            return
        with self.lock:
            end = min(self.pos + frames, len(self.data))
            x = self.data[self.pos:end].astype(np.float64)
            n = len(x)
            if n:
                if self.eq_on:
                    x = x * (10 ** (self.preamp / 20.0))
                    x, self.zi = sosfilt(self.sos, x, axis=0, zi=self.zi)
                x = np.clip(x * self.volume, -1.0, 1.0)
            self.pos = end
        out.fill(0)
        if n:
            out[:n] = x
            mono = np.zeros(1024)
            m = x.mean(axis=1)[:1024]
            mono[:len(m)] = m
            mag = np.abs(np.fft.rfft(mono * self.win)) / 256.0
            db = 20 * np.log10(mag + 1e-9)
            v = np.clip((db + 85) / 70.0, 0, 1)
            new = np.array([v[lo:hi].max() for lo, hi in self.bins])
            self.spec = np.maximum(new, self.spec * 0.82)
            self.level = 0.8 * self.level + 0.2 * float(self.spec[:8].mean())
        if self.pos >= len(self.data):
            self.playing = False
            self.ended = True


class Spectrum(QtWidgets.QWidget):
    def __init__(self, eng):
        super().__init__()
        self.eng = eng
        self.peaks = np.zeros(NBARS)
        self.setMinimumHeight(150)

    def paintEvent(self, e):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        w, h = self.width(), self.height()
        g = QtGui.QLinearGradient(0, h, 0, 0)
        for pos, col in [(0, (25, 211, 255)), (0.3, (60, 255, 150)), (0.55, (255, 230, 60)),
                         (0.78, (255, 140, 40)), (1, (255, 79, 216))]:
            g.setColorAt(pos, QtGui.QColor(*col))
        bw = w / NBARS
        spec = self.eng.spec
        for i in range(NBARS):
            v = float(spec[i])
            self.peaks[i] = max(self.peaks[i] - 0.012, v)
            bh = v * (h - 6)
            p.setPen(Qt.NoPen)
            p.setBrush(g)
            p.drawRoundedRect(QRectF(i * bw + 2, h - bh, bw - 4, bh), 2, 2)
            p.setBrush(QtGui.QColor(255, 255, 255, 200))
            p.drawRect(QRectF(i * bw + 2, h - self.peaks[i] * (h - 6) - 3, bw - 4, 2))


class EQCurve(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.gains = [0] * 10
        self.setMinimumHeight(90)

    def set_gains(self, g):
        self.gains = list(g)
        self.update()

    def paintEvent(self, e):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        w, h = self.width(), self.height()
        p.setPen(QtGui.QPen(QtGui.QColor(90, 200, 255, 60), 1))
        for db in (-12, -6, 0, 6, 12):
            y = h / 2 - db / 12.0 * (h / 2 - 6)
            p.drawLine(0, int(y), w, int(y))
        freqs = np.geomspace(20, 20000, 220)
        _, H = sosfreqz(make_sos(self.gains), worN=freqs, fs=SR)
        db = 20 * np.log10(np.abs(H) + 1e-9)
        path = QtGui.QPainterPath()
        for i, d in enumerate(db):
            x = i / (len(db) - 1) * w
            y = h / 2 - float(np.clip(d, -12, 12)) / 12.0 * (h / 2 - 6)
            path.moveTo(x, y) if i == 0 else path.lineTo(x, y)
        p.setPen(QtGui.QPen(QtGui.QColor(255, 79, 216), 2.5))
        p.drawPath(path)


class Planet(QtWidgets.QWidget):
    def __init__(self, eng):
        super().__init__()
        self.eng = eng
        self.pm = QtGui.QPixmap(res("assets/photo.jpg"))
        self.ang = 0.0
        self.setFixedSize(190, 190)

    def paintEvent(self, e):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        p.setRenderHint(QtGui.QPainter.SmoothPixmapTransform)
        c = QPointF(self.width() / 2, self.height() / 2)
        lv = self.eng.level
        r = 62 + lv * 10
        glow = QtGui.QRadialGradient(c, r + 28)
        glow.setColorAt(0.7, QtGui.QColor(25, 211, 255, 150))
        glow.setColorAt(1, QtGui.QColor(255, 79, 216, 0))
        p.setPen(Qt.NoPen)
        p.setBrush(glow)
        p.drawEllipse(c, r + 28, r + 28)
        path = QtGui.QPainterPath()
        path.addEllipse(c, r, r)
        p.setClipPath(path)
        p.drawPixmap(QRectF(c.x() - r, c.y() - r, 2 * r, 2 * r).toRect(), self.pm)
        p.setClipping(False)
        p.setBrush(Qt.NoBrush)
        cg = QtGui.QConicalGradient(c, -math.degrees(self.ang) * 2)
        for k in range(7):
            cg.setColorAt(k / 6.0, QtGui.QColor.fromHsv(int(k / 6.0 * 360) % 360, 200, 255))
        p.setPen(QtGui.QPen(QtGui.QBrush(cg), 4))
        p.drawEllipse(c, r, r)
        p.save()
        p.translate(c)
        p.rotate(-18)
        p.setPen(QtGui.QPen(QtGui.QColor(255, 79, 216, 170), 1.5, Qt.DashLine))
        p.drawEllipse(QPointF(0, 0), r + 20, 20 + r * 0.25)
        mx = (r + 20) * math.cos(self.ang)
        my = (20 + r * 0.25) * math.sin(self.ang)
        p.setPen(Qt.NoPen)
        p.setBrush(QtGui.QColor(255, 255, 255))
        p.drawEllipse(QPointF(mx, my), 4.5, 4.5)
        p.restore()


FONT_FAMILY = "Segoe UI"
PAL = [(130, 40, 220), (0, 170, 230), (230, 50, 150), (40, 200, 140), (255, 140, 40), (60, 80, 255)]
TINTS = [(255, 255, 255), (170, 200, 255), (255, 230, 170), (255, 170, 220), (160, 255, 230)]


def load_art_font():
    global FONT_FAMILY
    fid = QtGui.QFontDatabase.addApplicationFont(res("assets/artfont.ttf"))
    fams = QtGui.QFontDatabase.applicationFontFamilies(fid)
    if fams:
        FONT_FAMILY = fams[0]


def draw_planet(p, cx, cy, r, c1, c2, ring=None, bands=True):
    c = QPointF(cx, cy)
    p.setBrush(Qt.NoBrush)
    if ring:
        p.save()
        p.translate(c)
        p.rotate(-18)
        for rx, wd, col in ring:
            p.setPen(QtGui.QPen(QtGui.QColor(*col), wd))
            p.drawArc(QRectF(-rx, -rx * 0.28, 2 * rx, 2 * rx * 0.28), 0, 180 * 16)
        p.restore()
    rg = QtGui.QRadialGradient(cx - r * 0.4, cy - r * 0.4, r * 1.6)
    rg.setColorAt(0, QtGui.QColor(*c1))
    rg.setColorAt(0.55, QtGui.QColor(*c2))
    rg.setColorAt(1, QtGui.QColor(4, 3, 16))
    p.setPen(Qt.NoPen)
    p.setBrush(rg)
    p.drawEllipse(c, r, r)
    if bands:
        path = QtGui.QPainterPath()
        path.addEllipse(c, r, r)
        p.save()
        p.setClipPath(path)
        for k in range(-5, 6):
            p.setBrush(QtGui.QColor(255, 255, 255, 18) if k % 2 else QtGui.QColor(0, 0, 0, 38))
            p.drawRect(QRectF(cx - r, cy + k * r * 0.19, 2 * r, r * 0.09))
        p.restore()
    rim = QtGui.QRadialGradient(c, r * 1.3)
    rim.setColorAt(0.74, QtGui.QColor(*c1, 0))
    rim.setColorAt(0.80, QtGui.QColor(*c1, 80))
    rim.setColorAt(1, QtGui.QColor(*c1, 0))
    p.setBrush(rim)
    p.drawEllipse(c, r * 1.3, r * 1.3)
    if ring:
        p.save()
        p.translate(c)
        p.rotate(-18)
        p.setBrush(Qt.NoBrush)
        for rx, wd, col in ring:
            p.setPen(QtGui.QPen(QtGui.QColor(*col), wd))
            p.drawArc(QRectF(-rx, -rx * 0.28, 2 * rx, 2 * rx * 0.28), 180 * 16, 180 * 16)
        p.restore()


def build_space_bg(w, h, dpr=1.0):
    pm = QtGui.QPixmap(int(w * dpr), int(h * dpr))
    pm.setDevicePixelRatio(dpr)
    p = QtGui.QPainter(pm)
    p.setRenderHint(QtGui.QPainter.Antialiasing)
    rng = random.Random(11)
    sk = min(w, h) / 800.0
    g = QtGui.QLinearGradient(0, 0, 0, h)
    g.setColorAt(0, QtGui.QColor(3, 2, 14))
    g.setColorAt(0.5, QtGui.QColor(12, 6, 34))
    g.setColorAt(1, QtGui.QColor(2, 9, 26))
    p.fillRect(QRectF(0, 0, w, h), g)
    p.setPen(Qt.NoPen)
    # hmloviny
    for k in range(7):
        col = PAL[k % len(PAL)]
        cx, cy, R = rng.random() * w, rng.random() * h, (0.22 + rng.random() * 0.3) * w
        for _ in range(9):
            ox, oy = cx + rng.gauss(0, R * 0.35), cy + rng.gauss(0, R * 0.25)
            r = R * (0.25 + rng.random() * 0.5)
            c2 = PAL[(k + rng.randint(1, 3)) % len(PAL)] if rng.random() < 0.35 else col
            rg = QtGui.QRadialGradient(ox, oy, r)
            rg.setColorAt(0, QtGui.QColor(*c2, rng.randint(24, 52)))
            rg.setColorAt(0.6, QtGui.QColor(*c2, 12))
            rg.setColorAt(1, QtGui.QColor(*c2, 0))
            p.setBrush(rg)
            p.drawEllipse(QPointF(ox, oy), r, r)
    # galaxia
    gx, gy, sc = w * 0.80, h * 0.21, min(w, h) * 0.24
    p.save()
    p.translate(gx, gy)
    p.rotate(-25)
    core = QtGui.QRadialGradient(0, 0, sc * 0.35)
    core.setColorAt(0, QtGui.QColor(255, 235, 190, 150))
    core.setColorAt(1, QtGui.QColor(255, 180, 120, 0))
    p.setBrush(core)
    p.drawEllipse(QPointF(0, 0), sc * 0.35, sc * 0.2)
    for arm in range(2):
        for _ in range(1100):
            t = rng.random() ** 0.8 * 3.3 * math.pi
            fr = t / (3.3 * math.pi)
            a = t + arm * math.pi + rng.gauss(0, 0.16)
            x = sc * fr * math.cos(a) + rng.gauss(0, sc * 0.025)
            y = (sc * fr * math.sin(a) + rng.gauss(0, sc * 0.025)) * 0.42
            cc = (int(255 - 125 * fr), int(220 - 50 * fr), int(170 + 85 * fr))
            p.setBrush(QtGui.QColor(*cc, rng.randint(40, 150)))
            rr = rng.uniform(0.5, 1.5)
            p.drawEllipse(QPointF(x, y), rr, rr)
    p.restore()
    # prach hviezd
    for _ in range(int(w * h / 1500)):
        c = TINTS[rng.randrange(5)]
        p.setBrush(QtGui.QColor(*c, rng.randint(40, 150)))
        rr = rng.uniform(0.4, 1.1)
        p.drawEllipse(QPointF(rng.random() * w, rng.random() * h), rr, rr)
    # súhvezdia
    for _ in range(3):
        x, y = rng.uniform(0.05, 0.9) * w, rng.uniform(0.05, 0.9) * h
        pts = []
        for _k in range(rng.randint(5, 7)):
            x += rng.uniform(25, 70) * sk * (1 if rng.random() < 0.7 else -1)
            y += rng.uniform(-45, 45) * sk
            pts.append(QPointF(x, y))
        p.setPen(QtGui.QPen(QtGui.QColor(150, 200, 255, 55), 1))
        for a, b in zip(pts, pts[1:]):
            p.drawLine(a, b)
        p.setPen(Qt.NoPen)
        for q in pts:
            gl = QtGui.QRadialGradient(q, 9)
            gl.setColorAt(0, QtGui.QColor(190, 225, 255, 120))
            gl.setColorAt(1, QtGui.QColor(190, 225, 255, 0))
            p.setBrush(gl)
            p.drawEllipse(q, 9, 9)
            p.setBrush(QtGui.QColor(235, 245, 255, 230))
            p.drawEllipse(q, 1.8, 1.8)
    # jasné trblietavé hviezdy
    for _ in range(26):
        x, y = rng.random() * w, rng.random() * h
        c = TINTS[rng.randrange(5)]
        L = rng.uniform(6, 15)
        p.setPen(QtGui.QPen(QtGui.QColor(*c, 150), 1))
        p.drawLine(QPointF(x - L, y), QPointF(x + L, y))
        p.drawLine(QPointF(x, y - L), QPointF(x, y + L))
        p.setPen(Qt.NoPen)
        p.setBrush(QtGui.QColor(*c, 255))
        p.drawEllipse(QPointF(x, y), 1.8, 1.8)
    # planéty
    draw_planet(p, w * 0.925, h * 0.55, 46 * sk, (255, 225, 150), (200, 120, 50),
                ring=[(88 * sk, 7 * sk, (255, 220, 160, 120)), (104 * sk, 3 * sk, (255, 190, 120, 90))])
    draw_planet(p, w * 0.03, h * 0.60, 58 * sk, (120, 255, 220), (20, 110, 190), bands=False)
    draw_planet(p, w * 0.50, h * 0.045, 22 * sk, (255, 140, 120), (150, 40, 60))
    draw_planet(p, w * 0.70, h * 0.50, 16 * sk, (215, 225, 255), (110, 120, 170), bands=False)
    p.end()
    return pm


def draw_stars(p, stars, w, h, t, lv=0.0):
    p.setPen(Qt.NoPen)
    for s in stars:
        tw = 0.6 + 0.4 * math.sin(t * 2 + s[0] * 50)
        c = TINTS[s[3] % 5]
        a = int(255 * tw * (0.35 + 0.65 * s[2]))
        r = 0.6 + s[2] * (1.6 + lv * 2)
        pt = QPointF(s[0] * w, s[1] * h)
        if s[2] > 0.88:
            p.setBrush(QtGui.QColor(*c, 40))
            p.drawEllipse(pt, r * 3, r * 3)
        p.setBrush(QtGui.QColor(*c, a))
        p.drawEllipse(pt, r, r)


def draw_meteors(p, meteors, w, h):
    for m in meteors:
        x, y = m[0] * w, m[1] * h
        dx, dy = m[2] * w, m[3] * h
        L = math.hypot(dx, dy) or 1
        tx, ty = x - dx / L * 130 * m[4], y - dy / L * 130 * m[4]
        g = QtGui.QLinearGradient(x, y, tx, ty)
        g.setColorAt(0, QtGui.QColor(255, 255, 255, int(235 * m[4])))
        g.setColorAt(0.3, QtGui.QColor(120, 200, 255, int(130 * m[4])))
        g.setColorAt(1, QtGui.QColor(255, 120, 220, 0))
        p.setPen(QtGui.QPen(QtGui.QBrush(g), 2.4, Qt.SolidLine, Qt.RoundCap))
        p.drawLine(QPointF(x, y), QPointF(tx, ty))


def draw_art_title(p, text, rect, phase=0.0):
    font = QtGui.QFont(FONT_FAMILY, 60)
    path = QtGui.QPainterPath()
    path.addText(0, 0, font, text)
    br = path.boundingRect()
    sc = min((rect.width() - 18) / br.width(), (rect.height() - 14) / br.height())
    p.save()
    p.translate(rect.x() + (rect.width() - br.width() * sc) / 2 - 4,
                rect.y() + (rect.height() - br.height() * sc) / 2 - 3)
    p.scale(sc, sc)
    p.translate(-br.x(), -br.y())
    p.setBrush(Qt.NoBrush)
    for wd, col in [(30, (255, 60, 200, 18)), (18, (25, 211, 255, 34)), (9, (255, 225, 80, 46))]:
        pen = QtGui.QPen(QtGui.QColor(*col), wd / sc)
        pen.setJoinStyle(Qt.RoundJoin)
        p.setPen(pen)
        p.drawPath(path)
    p.setPen(Qt.NoPen)
    for i in range(8, 0, -1):
        p.save()
        p.translate(i * 1.2 / sc, i * 1.2 / sc)
        k = i / 8.0
        p.setBrush(QtGui.QColor(int(20 + 100 * (1 - k)), 10, int(60 + 110 * (1 - k))))
        p.drawPath(path)
        p.restore()
    grad = QtGui.QLinearGradient(br.left(), 0, br.right(), 0)
    N = 9
    for k in range(N + 1):
        grad.setColorAt(k / N, QtGui.QColor.fromHsv(int((k / N * 320 + phase * 50) % 360), 215, 255))
    pen = QtGui.QPen(QtGui.QColor(10, 6, 34), 3.2 / sc)
    pen.setJoinStyle(Qt.RoundJoin)
    p.setPen(pen)
    p.setBrush(grad)
    p.drawPath(path)
    shine = QtGui.QLinearGradient(0, br.top(), 0, br.bottom())
    shine.setColorAt(0, QtGui.QColor(255, 255, 255, 150))
    shine.setColorAt(0.5, QtGui.QColor(255, 255, 255, 0))
    p.setClipPath(path)
    p.fillRect(br, shine)
    p.setClipping(False)
    p.setBrush(Qt.NoBrush)
    p.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255, 170), 1.1 / sc))
    p.drawPath(path)
    p.restore()


class ArtTitle(QtWidgets.QWidget):
    def __init__(self, text):
        super().__init__()
        self.text = text
        self.phase = 0.0
        self.setFixedHeight(104)
        self.setMinimumWidth(520)

    def paintEvent(self, e):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        draw_art_title(p, self.text, QRectF(self.rect()), self.phase)


def read_tags(path):
    title = artist = album = cover = None
    try:
        import mutagen
        f = mutagen.File(path, easy=True)
        if f is not None and f.tags:
            g = lambda k: (f.tags.get(k) or [None])[0]
            title, artist, album = g("title"), g("artist"), g("album")
        raw = mutagen.File(path)
        if raw is not None:
            if getattr(raw, "pictures", None):
                cover = raw.pictures[0].data
            elif raw.tags:
                for k in raw.tags.keys():
                    if str(k).startswith("APIC"):
                        cover = raw.tags[k].data
                        break
    except Exception:
        pass
    return title, artist, album, cover


class VizWindow(QtWidgets.QWidget):
    """Celoobrazovkový vesmírny vizualizér (Esc / F / dvojklik = zavrieť)."""
    def __init__(self, main):
        super().__init__()
        self.m = main
        self.setWindowTitle(APP_NAME)
        self.setAttribute(Qt.WA_DeleteOnClose)
        self.rot = 0.0
        self.bg = self.bg_key = None
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.update)
        self.timer.start(33)

    def keyPressEvent(self, e):
        if e.key() in (Qt.Key_Escape, Qt.Key_F, Qt.Key_F11):
            self.close()

    def mouseDoubleClickEvent(self, e):
        self.close()

    def paintEvent(self, e):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        p.setRenderHint(QtGui.QPainter.SmoothPixmapTransform)
        w, h = self.width(), self.height()
        d = self.devicePixelRatioF()
        if self.bg is None or self.bg_key != (w, h, d):
            self.bg, self.bg_key = build_space_bg(w, h, d), (w, h, d)
        p.drawPixmap(0, 0, self.bg)
        eng, lv = self.m.eng, self.m.eng.level
        draw_stars(p, self.m.stars, w, h, self.m.t, lv)
        draw_meteors(p, self.m.meteors, w, h)
        c = QPointF(w / 2, h / 2)
        base = min(w, h) * 0.17 * (1 + lv * 0.25)
        self.rot += 0.004 + lv * 0.02
        n = NBARS * 2
        for i in range(n):
            idx = i if i < NBARS else n - 1 - i
            ang = self.rot + i / n * 2 * math.pi
            ln = float(eng.spec[idx]) * min(w, h) * 0.28 + 4
            col = QtGui.QColor.fromHsv(int((i / n * 300 + self.rot * 40) % 360), 200, 255)
            p.setPen(QtGui.QPen(col, max(3, w / 260), Qt.SolidLine, Qt.RoundCap))
            a, b = base + 14, base + 14 + ln
            p.drawLine(QPointF(c.x() + a * math.cos(ang), c.y() + a * math.sin(ang)),
                       QPointF(c.x() + b * math.cos(ang), c.y() + b * math.sin(ang)))
        path = QtGui.QPainterPath()
        path.addEllipse(c, base, base)
        p.setClipPath(path)
        p.drawPixmap(QRectF(c.x() - base, c.y() - base, 2 * base, 2 * base).toRect(), self.m.planet.pm)
        p.setClipping(False)
        p.setBrush(Qt.NoBrush)
        p.setPen(QtGui.QPen(QtGui.QColor(25, 211, 255), 4))
        p.drawEllipse(c, base, base)
        draw_art_title(p, APP_NAME, QRectF(w * 0.12, h * 0.02, w * 0.76, h * 0.16), self.m.title.phase)
        f2 = QtGui.QFont("Segoe UI", max(12, int(h / 40)))
        p.setFont(f2)
        p.setPen(QtGui.QColor(255, 155, 232))
        p.drawText(QRectF(0, h * 0.88, w, h * 0.08), Qt.AlignCenter, self.m.track_lbl.text())


def fmt(sec):
    sec = int(max(0, sec))
    return f"{sec // 60}:{sec % 60:02d}"


QSS = """
QWidget{color:#cfe8ff;font-family:'Segoe UI';font-size:10pt}
QFrame#panel{background:rgba(8,10,34,150);border:1px solid rgba(90,200,255,90);border-radius:14px}
QPushButton{background:rgba(30,40,90,210);border:1px solid #3fb7ff;border-radius:8px;padding:6px 12px}
QPushButton:hover{background:#27418f}
QPushButton:checked{background:#7a2bd6;border-color:#ff5fd2}
QSlider::groove:horizontal{height:6px;background:#162049;border-radius:3px}
QSlider::sub-page:horizontal{background:qlineargradient(x1:0,y1:0,x2:1,y2:0,stop:0 #19d3ff,stop:0.35 #4dffa0,stop:0.65 #ffd86b,stop:1 #ff4fd8);border-radius:3px}
QSlider::handle:horizontal{background:#fff;width:14px;margin:-5px 0;border-radius:7px;border:2px solid #19d3ff}
QSlider::groove:vertical{width:6px;background:#1b2a63;border-radius:3px}
QSlider::handle:vertical{background:#fff;height:14px;margin:0 -5px;border-radius:7px;border:2px solid #ff4fd8}
QListWidget{background:rgba(6,8,28,170);border:1px solid rgba(90,200,255,60);border-radius:10px}
QListWidget::item{padding:4px}
QListWidget::item:selected{background:#3a2a8f}
QComboBox{background:rgba(30,40,90,210);border:1px solid #3fb7ff;border-radius:8px;padding:5px 10px}
QComboBox QAbstractItemView{background:#0b1030;selection-background-color:#3a2a8f}
QCheckBox::indicator{width:16px;height:16px}
"""


class Main(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_NAME)
        self.setWindowIcon(QtGui.QIcon(res("assets/icon.ico")))
        self.resize(1200, 800)
        self.setMinimumSize(1020, 720)
        self.setAcceptDrops(True)
        self.setStyleSheet(QSS)
        self.eng = Engine()
        self.tracks, self.cur, self.seeking, self.t = [], -1, False, 0.0
        self.custom = self.load_custom()
        self.stars = [[random.random(), random.random(), random.random(), random.randrange(5)] for _ in range(230)]
        self.meteors, self.bg, self.bg_key = [], None, None
        self.build_ui()
        self.viz = None
        for key, fn in [("Space", self.toggle_play), ("Left", lambda: self.seek_rel(-5)),
                        ("Right", lambda: self.seek_rel(5)), ("Up", lambda: self.vol.setValue(self.vol.value() + 5)),
                        ("Down", lambda: self.vol.setValue(self.vol.value() - 5)), ("N", self.next),
                        ("P", self.prev), ("F", self.open_viz), ("F11", self.open_viz)]:
            QtGui.QShortcut(QtGui.QKeySequence(key), self, activated=fn)
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(33)

    # ---------- UI ----------
    def panel(self):
        f = QtWidgets.QFrame()
        f.setObjectName("panel")
        return f

    def build_ui(self):
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(18, 14, 18, 14)
        root.setSpacing(10)

        head = QtWidgets.QHBoxLayout()
        self.planet = Planet(self.eng)
        head.addWidget(self.planet)
        tb = QtWidgets.QVBoxLayout()
        self.title = ArtTitle(APP_NAME)
        self.track_lbl = QtWidgets.QLabel("— žiadna skladba —")
        self.track_lbl.setStyleSheet("font-size:13pt;color:#ff9be8;")
        self.album_lbl = QtWidgets.QLabel("")
        self.album_lbl.setStyleSheet("font-size:10pt;color:#8fd8ff;")
        tb.addStretch()
        tb.addWidget(self.title)
        tb.addWidget(self.track_lbl)
        tb.addWidget(self.album_lbl)
        tb.addStretch()
        head.addLayout(tb, 1)
        self.cover = QtWidgets.QLabel()
        self.cover.setFixedSize(130, 130)
        self.cover.setStyleSheet("border:2px solid #19d3ff;border-radius:10px;")
        self.cover.setScaledContents(True)
        self.cover.hide()
        head.addWidget(self.cover)
        root.addLayout(head)

        sp = self.panel()
        sl = QtWidgets.QVBoxLayout(sp)
        self.spec = Spectrum(self.eng)
        sl.addWidget(self.spec)
        root.addWidget(sp, 2)

        # seek
        seek = QtWidgets.QHBoxLayout()
        self.t_cur = QtWidgets.QLabel("0:00")
        self.t_tot = QtWidgets.QLabel("0:00")
        for _l in (self.t_cur, self.t_tot):
            _l.setStyleSheet("color:#ffd86b;font-weight:bold;")
        self.seek = QtWidgets.QSlider(Qt.Horizontal)
        self.seek.setRange(0, 1000)
        self.seek.sliderPressed.connect(lambda: setattr(self, "seeking", True))
        self.seek.sliderReleased.connect(self.do_seek)
        seek.addWidget(self.t_cur)
        seek.addWidget(self.seek, 1)
        seek.addWidget(self.t_tot)
        root.addLayout(seek)

        # transport
        tr = QtWidgets.QHBoxLayout()
        def btn(txt, fn, checkable=False, color="#3fb7ff"):
            b = QtWidgets.QPushButton(txt)
            qc = QtGui.QColor(color)
            rgb = f"{qc.red()},{qc.green()},{qc.blue()}"
            b.setStyleSheet(f"QPushButton{{border:1px solid {color};}} QPushButton:hover{{background:rgba({rgb},110);}}"
                            f" QPushButton:checked{{background:rgba({rgb},150);border-color:#fff;}}")
            b.setCheckable(checkable)
            b.setFocusPolicy(Qt.NoFocus)
            b.clicked.connect(fn)
            return b
        self.b_play = btn("▶ Play", self.toggle_play, color="#4dffa0")
        self.b_shuf = btn("🔀 Shuffle", lambda: None, True, "#ffd86b")
        self.b_rep = btn("🔁 Repeat", lambda: None, True, "#ff9a3c")
        for b in (btn("⏮", self.prev, color="#19d3ff"), self.b_play, btn("⏹", self.stop, color="#ff5f6d"), btn("⏭", self.next, color="#19d3ff"),
                  self.b_shuf, self.b_rep, btn("🌌 Vizualizér (F)", self.open_viz, color="#ff4fd8")):
            tr.addWidget(b)
        tr.addStretch()
        tr.addWidget(QtWidgets.QLabel("🔊"))
        self.vol = QtWidgets.QSlider(Qt.Horizontal)
        self.vol.setRange(0, 100)
        self.vol.setValue(80)
        self.vol.setFixedWidth(180)
        self.vol.valueChanged.connect(lambda v: setattr(self.eng, "volume", v / 100.0))
        tr.addWidget(self.vol)
        root.addLayout(tr)

        # bottom: EQ + playlist
        bottom = QtWidgets.QHBoxLayout()
        eqp = self.panel()
        el = QtWidgets.QVBoxLayout(eqp)
        top = QtWidgets.QHBoxLayout()
        eql = QtWidgets.QLabel("✦ EQUALIZÉR 10-pásmový")
        eql.setStyleSheet("color:#ffd86b;font-weight:bold;")
        top.addWidget(eql)
        self.eq_on = QtWidgets.QCheckBox("ZAP")
        self.eq_on.setChecked(True)
        self.eq_on.toggled.connect(lambda v: setattr(self.eng, "eq_on", v))
        top.addWidget(self.eq_on)
        top.addStretch()
        self.combo = QtWidgets.QComboBox()
        self.refresh_presets()
        self.combo.currentTextChanged.connect(self.apply_preset)
        top.addWidget(self.combo)
        top.addWidget(btn("💾 Uložiť", self.save_preset, color="#4dffa0"))
        top.addWidget(btn("Reset", lambda: self.set_gains([0] * 10, 0), color="#ff5f6d"))
        el.addLayout(top)
        self.curve = EQCurve()
        el.addWidget(self.curve)
        row = QtWidgets.QHBoxLayout()
        self.sliders, self.vals = [], []
        cols = [("PRE", None)] + list(zip(BAND_LBL, range(10)))
        for ci, (name, idx) in enumerate(cols):
            bc = QtGui.QColor.fromHsv(int(ci / 11 * 300), 190, 255).name()
            col = QtWidgets.QVBoxLayout()
            v = QtWidgets.QLabel("0.0")
            v.setAlignment(Qt.AlignCenter)
            v.setStyleSheet(f"color:{bc};font-weight:bold;")
            s = QtWidgets.QSlider(Qt.Vertical)
            s.setRange(-120, 120)
            s.setValue(0)
            s.setMinimumHeight(130)
            s.valueChanged.connect(self.on_eq)
            s.setStyleSheet(f"QSlider::handle:vertical{{border:2px solid {bc};}} "
                            f"QSlider::groove:vertical{{background:qlineargradient(x1:0,y1:1,x2:0,y2:0,stop:0 #162049,stop:1 {bc});}}")
            n = QtWidgets.QLabel(name + ("" if idx is None else " Hz"))
            n.setAlignment(Qt.AlignCenter)
            n.setStyleSheet(f"font-size:8pt;color:{bc};")
            col.addWidget(v)
            col.addWidget(s, 1, Qt.AlignHCenter)
            col.addWidget(n)
            row.addLayout(col)
            self.sliders.append(s)
            self.vals.append(v)
        el.addLayout(row, 1)
        bottom.addWidget(eqp, 3)

        plp = self.panel()
        pl = QtWidgets.QVBoxLayout(plp)
        self.listw = QtWidgets.QListWidget()
        self.listw.itemDoubleClicked.connect(lambda it: self.play_index(self.listw.row(it)))
        pll = QtWidgets.QLabel("✦ PLAYLIST  (môžeš pretiahnuť súbory myšou)")
        pll.setStyleSheet("color:#7dffb0;font-weight:bold;")
        pl.addWidget(pll)
        pl.addWidget(self.listw, 1)
        pb = QtWidgets.QHBoxLayout()
        pb.addWidget(btn("+ Súbory", self.add_files, color="#19d3ff"))
        pb.addWidget(btn("+ Priečinok", self.add_folder, color="#8f6bff"))
        pb.addWidget(btn("Odstrániť", self.remove_sel, color="#ff9a3c"))
        pb.addWidget(btn("Vymazať", self.clear_list, color="#ff5f6d"))
        pl.addLayout(pb)
        bottom.addWidget(plp, 2)
        root.addLayout(bottom, 4)

    # ---------- background ----------
    def paintEvent(self, e):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        w, h, d = self.width(), self.height(), self.devicePixelRatioF()
        if self.bg is None or self.bg_key != (w, h, d):
            self.bg, self.bg_key = build_space_bg(w, h, d), (w, h, d)
        p.drawPixmap(0, 0, self.bg)
        draw_stars(p, self.stars, w, h, self.t, self.eng.level)
        draw_meteors(p, self.meteors, w, h)

    def tick(self):
        self.t += 0.033
        boost = self.eng.level * 0.003
        for s in self.stars:
            s[0] -= 0.0002 + 0.0008 * s[2] + boost * s[2]
            if s[0] < 0:
                s[0], s[1] = 1.0, random.random()
        if random.random() < 0.012 + self.eng.level * 0.02:
            self.meteors.append([random.uniform(0.35, 1.0), random.uniform(0.0, 0.35),
                                 -random.uniform(0.012, 0.022), random.uniform(0.006, 0.014), 1.0])
        for m in self.meteors:
            m[0] += m[2]
            m[1] += m[3]
            m[4] -= 0.014
        self.meteors = [m for m in self.meteors if m[4] > 0]
        self.title.phase += 0.03
        self.title.update()
        self.planet.ang += 0.03 + self.eng.level * 0.1
        n = self.eng.length()
        if n and not self.seeking:
            self.seek.setValue(int(self.eng.pos / n * 1000))
            self.t_cur.setText(fmt(self.eng.pos / SR))
        if self.eng.ended:
            self.eng.ended = False
            self.next(auto=True)
        self.b_play.setText("⏸ Pauza" if self.eng.playing else "▶ Play")
        self.update()
        self.planet.update()
        self.spec.update()

    # ---------- EQ ----------
    def gains(self):
        return [s.value() / 10.0 for s in self.sliders[1:]], self.sliders[0].value() / 10.0

    def on_eq(self, *_):
        g, pre = self.gains()
        for v, s in zip(self.vals, self.sliders):
            v.setText(f"{s.value() / 10.0:+.1f}")
        self.eng.set_eq(g, pre)
        self.curve.set_gains(g)

    def set_gains(self, g, pre=0):
        for s in self.sliders:
            s.blockSignals(True)
        self.sliders[0].setValue(int(pre * 10))
        for s, v in zip(self.sliders[1:], g):
            s.setValue(int(v * 10))
        for s in self.sliders:
            s.blockSignals(False)
        self.on_eq()

    def all_presets(self):
        d = dict(PRESETS)
        d.update(self.custom)
        return d

    def refresh_presets(self):
        self.combo.blockSignals(True)
        self.combo.clear()
        self.combo.addItems(list(self.all_presets().keys()))
        self.combo.blockSignals(False)

    def apply_preset(self, name):
        if name in self.all_presets():
            self.set_gains(self.all_presets()[name], 0)

    def load_custom(self):
        try:
            with open(PRESET_FILE, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}

    def save_preset(self):
        name, ok = QtWidgets.QInputDialog.getText(self, "Uložiť preset", "Názov presetu:")
        if ok and name.strip():
            self.custom[name.strip()] = self.gains()[0]
            with open(PRESET_FILE, "w", encoding="utf-8") as f:
                json.dump(self.custom, f)
            self.refresh_presets()
            self.combo.setCurrentText(name.strip())

    # ---------- playlist ----------
    def add_paths(self, paths):
        for p in paths:
            if os.path.isdir(p):
                for r, _, fs in os.walk(p):
                    self.add_paths([os.path.join(r, f) for f in sorted(fs)])
            elif p.lower().endswith(EXTS) and p not in self.tracks:
                self.tracks.append(p)
                self.listw.addItem(os.path.splitext(os.path.basename(p))[0])
        if self.cur < 0 and self.tracks:
            self.listw.setCurrentRow(0)

    def add_files(self):
        fs, _ = QtWidgets.QFileDialog.getOpenFileNames(self, "Pridať hudbu", "", "Audio (*.mp3 *.wav *.flac *.ogg)")
        self.add_paths(fs)

    def add_folder(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Pridať priečinok")
        if d:
            self.add_paths([d])

    def remove_sel(self):
        r = self.listw.currentRow()
        if r >= 0:
            self.listw.takeItem(r)
            del self.tracks[r]
            if r < self.cur:
                self.cur -= 1
            elif r == self.cur:
                self.cur = -1

    def clear_list(self):
        self.stop()
        self.tracks.clear()
        self.listw.clear()
        self.cur = -1

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        self.add_paths([u.toLocalFile() for u in e.mimeData().urls()])

    # ---------- transport ----------
    def play_index(self, i):
        if not (0 <= i < len(self.tracks)):
            return
        QtWidgets.QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            d = miniaudio.decode_file(self.tracks[i], output_format=miniaudio.SampleFormat.SIGNED16,
                                      nchannels=2, sample_rate=SR)
            arr = np.frombuffer(d.samples, dtype=np.int16).astype(np.float32).reshape(-1, 2) / 32768.0
        except Exception as ex:
            QtWidgets.QApplication.restoreOverrideCursor()
            QtWidgets.QMessageBox.warning(self, APP_NAME, f"Nepodarilo sa načítať súbor:\n{ex}")
            return
        QtWidgets.QApplication.restoreOverrideCursor()
        self.cur = i
        self.eng.load(arr)
        self.listw.setCurrentRow(i)
        title, artist, album, cover = read_tags(self.tracks[i])
        name = self.listw.item(i).text()
        if title:
            name = f"{artist} — {title}" if artist else title
            self.listw.item(i).setText(name)
        self.track_lbl.setText("♪ " + name)
        self.album_lbl.setText(("💿 " + album) if album else "")
        pm = QtGui.QPixmap()
        if cover and pm.loadFromData(cover):
            self.cover.setPixmap(pm)
            self.cover.show()
        else:
            self.cover.hide()
        self.t_tot.setText(fmt(len(arr) / SR))

    def toggle_play(self):
        if self.eng.data is None:
            self.play_index(max(0, self.listw.currentRow()))
        else:
            self.eng.playing = not self.eng.playing

    def stop(self):
        self.eng.playing = False
        self.eng.pos = 0
        self.seek.setValue(0)
        self.t_cur.setText("0:00")

    def next(self, auto=False):
        n = len(self.tracks)
        if not n:
            return
        if self.b_shuf.isChecked():
            i = random.randrange(n)
        else:
            i = self.cur + 1
            if i >= n:
                if self.b_rep.isChecked() or not auto:
                    i = 0
                else:
                    self.stop()
                    return
        self.play_index(i)

    def prev(self):
        if self.tracks:
            if self.eng.pos / SR > 3:
                self.eng.pos = 0
            else:
                self.play_index((self.cur - 1) % len(self.tracks))

    def seek_rel(self, sec):
        n = self.eng.length()
        if n:
            self.eng.pos = int(min(max(0, self.eng.pos + sec * SR), n - 1))

    def open_viz(self):
        if self.viz is not None and self.viz.isVisible():
            self.viz.close()
            return
        self.viz = VizWindow(self)
        self.viz.showFullScreen()

    def do_seek(self):
        n = self.eng.length()
        if n:
            self.eng.pos = int(self.seek.value() / 1000.0 * (n - 1))
        self.seeking = False


if __name__ == "__main__":
    app = QtWidgets.QApplication(sys.argv)
    load_art_font()
    w = Main()
    w.show()
    sys.exit(app.exec())
