#!/usr/bin/env python3
"""The film of chapter 11: the hits become the numbers the front ends hold.

Nine scenes, narrated, no music. Every curve is a pulse shape or a formula of the release (release_DIGI.py) and every
number is our event (standalone_DIGI_*.json, plot_theory_DIGI.json, plot_avatar_DIGI.json, ../digis_*.npz):

  1 the recap     where chapter 10 ended: the hits of the family in the detector as Geant4 has it (the viewer of
                  ../../SIM/Standalone/g4view_SIM.py), tracker hits and shower deposits appearing in time
  2 Point 5       where the numbers are made and where they wait: the cavern a hundred metres down, the front end on
                  the detector, the memory, the wall and the FEDs behind it, the surface
  3 the pixel     one module; then a particle crosses its sensor: electron-hole pairs, the drift at the Lorentz
                  angle, charge per pixel against the threshold of the chip, the count
  4 the strip     one module; the pulse of the APV25, made short by deconvolution; the clock of the collider; which
                  bunch crossings the clear strips of our event belong to
  5 the crystal   light into photoelectrons, the pulse, ten samples 25 ns apart, the counts of the hottest crystal
                  of our jet; sixteen crossings under one pulse
  6 the tile      brass, tiles and fibres; a SiPM with its dark counts, the pulse in slices of 25 ns, the code of
                  the QIE11, the hottest tile
  7 the muons     briefly, the gas chambers outside the coil: where the four kinds sit and the hits behind the digis
                  of our event; a drift tube (a time for a distance, as a TDC count); five cathode strips crossed by
                  a muon (eight samples each); wire groups, GEM and RPC, which write a strip and a crossing
  8 the avatar    the hits and the numbers held for them, side by side: a square millimetre of pixels, 81 crystals,
                  the tiles of one azimuth (the panels of plot_avatar_DIGI.py)
  9 the wait      what the circle of our jet received from each bunch crossing and what the frames of our crossing
                  hold of it; the event, the family alone and with its crowd; every channel in its memory, waiting
                  for the answer of the first checkpoint (chapter 12)

Nothing is thrown away at this stop except the pixels below the threshold of their own chip. What is written, and
the trigger primitives that decide it, belong to the next stop (../../L1T/Standalone).

A word of electronics is explained on the screen when it is first used (WORDS).

Narration: as in the other chapter films (example/soundtrack.py): one line per phase (--print-script), edge-tts or
the macOS `say` voice, clips cached in build/narration/DIGI/, an .srt next to the .mp4.

  python3 animate_standalone_DIGI.py --print-script
  python3 animate_standalone_DIGI.py --stills animate_standalone_DIGI_stills.pdf --no-video     # the key frames
  python3 animate_standalone_DIGI.py --fast -o /tmp/preview.mp4                                 # a quick look
  python3 animate_standalone_DIGI.py --jobs 8                                                   # the film, 1920x1080
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent.parent
sys.path.insert(0, str(HERE))
import release_DIGI as rel  # noqa: E402
import standalone_DIGI as dg  # noqa: E402
import plot_avatar_DIGI as av  # noqa: E402

sys.path.insert(0, str(HERE.parent.parent))
import soundtrack as snd  # noqa: E402

sim = dg.sim
FIGSIZE = (12.8, 7.2)
ASPECT = 16 / 9
BG = "#0b0e14"
TXT, TXT2 = "#e8eaf0", "#aab2c0"
COL = {"signal": "#ff5555", "intime": "#6699ff", "early": "#cccc33", "late": "#ff9999", "noise": "#888888", "ecal": "#33cc66", "hcal": "#ff6644",
       "gold": "#ffcc33", "si": "#26364f"}
SCENE_NAMES = {1: "recap", 2: "p5", 3: "pixel", 4: "strip", 5: "crystal", 6: "tile", 7: "muon", 8: "avatar", 9: "clock"}
# a word of electronics, said once, when the narration first uses it
WORDS = {"p5_frontend": ("front end", "the first electronics, on the detector itself"),
         "p5_memory": ("pipeline", "a memory on the detector that keeps every crossing for 4 microseconds"),
         "p5_fed": ("FED", "front-end driver: the board behind the wall that collects a piece of the detector"),
         "pixel_module": ("readout chip", "one cell per pixel: amplifier, threshold, memory"),
         "pixel_count": ("threshold", "the cut a pixel must pass in its own chip, before any trigger"),
         "strip_pulse": ("pulse shape", "the answer of an amplifier to one instantaneous charge"),
         "strip_deco": ("deconvolution", "undoing the pulse shape with three samples"),
         "strip_window": ("zero suppression", "not writing the channels that hold only noise: done after the trigger's yes"),
         "crystal_samples": ("sample", "the voltage read at one tick of the 40 MHz clock"),
         "crystal_counts": ("pedestal", "the reading of an empty channel, set above zero on purpose"),
         "crystal_train": ("pile-up", "the pulses of other bunch crossings under our own"),
         "tile_sipm": ("dark count", "a cell of the SiPM fired by heat, not by light"),
         "tile_code": ("code", "8 bits: two for the range, six for the step, like an exponent and a mantissa"),
         "muon_tube": ("TDC", "time-to-digital converter: it writes a time as a count of clock steps"),
         "muon_strips": ("avalanche", "near the wire every electron frees thousands more: the gain of a gas chamber"),
         "avatar_pixel": ("digi", "the numbers of one channel: an address and a few whole numbers")}
BXS = np.arange(-12, 4)


def K(x: float) -> str:
    return snd.short_number(x)


class World:
    """Everything the scenes draw from."""

    def __init__(self):
        self.M = json.loads((HERE / "standalone_DIGI_mixed.json").read_text())
        self.S = json.loads((HERE / "standalone_DIGI_signal.json").read_text())
        self.Q = json.loads((HERE / "plot_theory_DIGI.json").read_text())
        self.T = json.loads((HERE / "tables_DIGI.json").read_text())
        self.D = dict(np.load(HERE.parent / "digis_mixed.npz"))
        self.pages = {s: plt.imread(HERE / "pages" / f"digis_{s}_11_DIGI_etaphi.png") for s in ("signal", "mixed")}
        self.A = json.loads((HERE / "plot_avatar_DIGI.json").read_text())
        self.rng = np.random.default_rng(3)


def stage(fig):
    fig.clf()
    fig.patch.set_facecolor(BG)
    ax = fig.add_axes([0, 0, 1, 1], facecolor=BG)
    ax.set_xlim(-ASPECT, ASPECT); ax.set_ylim(-1, 1); ax.axis("off")
    ax.add_patch(plt.Rectangle((-ASPECT, -1), 2 * ASPECT, 2, facecolor=BG, edgecolor="none", zorder=-5))
    return ax


def chrome(fig, number, title, caption=None, word=None):
    fig.text(0.015, 0.955, f"Scene {number}: {title}", fontsize=15, weight="bold", color=TXT, va="center")
    fig.text(0.985, 0.955, "the digitisers of CMSSW in NumPy (standalone_DIGI.py)", fontsize=9.5, color=TXT2, ha="right", va="center")
    if caption:
        fig.text(0.015, 0.03, caption, fontsize=11, color=TXT, va="bottom")
    w = WORDS.get(f"{SCENE_NAMES[number]}_{word}") if word else None
    if w:
        fig.text(0.985, 0.915, f"{w[0]}:  {w[1]}", fontsize=10.5, color=COL["gold"], ha="right", va="center", style="italic")


def panel(fig, rect, xlabel="", ylabel="", title=""):
    ax = fig.add_axes(rect, facecolor="#10141d")
    for s in ax.spines.values():
        s.set_color(TXT2)
    ax.tick_params(colors=TXT2, labelsize=9)
    ax.set_xlabel(xlabel, color=TXT2, fontsize=10); ax.set_ylabel(ylabel, color=TXT2, fontsize=10)
    if title:
        ax.set_title(title, color=TXT, fontsize=11.5)
    ax.grid(True, color="#2a3142", lw=0.5)
    return ax


def counter(fig, x, y, value, label, color=TXT):
    fig.text(x, y, value, fontsize=19, color=color, va="center", weight="bold")
    fig.text(x, y - 0.04, label, fontsize=10, color=TXT2, va="center")


def ease(u):
    u = min(max(u, 0.0), 1.0)
    return u * u * (3 - 2 * u)


def bitline(fig, x, y, label, groups, note="", fs=13, alpha=1.0):
    """A number as the bits that travel: a label, then one boxed group of bits per field (the first field of two in
    red: the gain of a crystal, the range of a QIE code), then a note."""
    fig.text(x, y, label, fontsize=fs - 1.5, color=TXT, va="center", alpha=alpha)
    xb = x + 0.0088 * (fs / 13) * (len(label) + 1.5)
    for j, g in enumerate(groups):
        head = len(groups) > 1 and j == 0
        fig.text(xb, y, g, fontsize=fs, color="#ff8888" if head else COL["gold"], va="center", family="monospace", weight="bold", alpha=alpha,
                 bbox=dict(boxstyle="square,pad=0.22", facecolor="#1a2030", edgecolor="#ff8888" if head else COL["gold"], lw=0.8, alpha=alpha))
        xb += 0.0102 * (fs / 13) * (len(g) + 1.6)
    if note:
        fig.text(xb + 0.004, y, note, fontsize=fs - 3, color=TXT2, va="center", alpha=alpha)


class Scene:
    number, title = 0, ""

    def __init__(self, W: World, segments):
        self.W = W
        self.seg, k = [], 0
        for key, a, b, seconds in segments:
            n = int(round(seconds * snd.NOMINAL_FPS))
            self.seg.append((key, k, k + n, a, b))
            k += n
        self.nframes = k

    def phases(self) -> List[Tuple[str, int, int]]:
        return [(key, k0, k1) for key, k0, k1, _, _ in self.seg]

    def at(self, k: float) -> Tuple[str, float, float]:
        for key, k0, k1, a, b in self.seg:
            if k < k1 or (key, k0, k1, a, b) == self.seg[-1]:
                u = min(max((k - k0) / max(k1 - 1 - k0, 1), 0.0), 1.0)
                return key, u, a + (b - a) * u
        raise RuntimeError("no segments")

    def order(self, key):
        return [s[0] for s in self.seg].index(key)

    def draw(self, fig, k: float):
        key, u, val = self.at(k)
        self.render(fig, key, u)


# ---------------------------------------------------------------------------------------------------- 1 the recap
class RecapScene(Scene):
    number, title = 1, "where the last stop ended: the hits"

    def __init__(self, W):
        super().__init__(W, [("hits", 0, 1, 9.0), ("numbers", 0, 1, 9.0)])
        simdir = str(dg.SIMDIR)
        if simdir not in sys.path:
            sys.path.insert(0, simdir)
        import g4view_SIM as gv
        self.gv = gv
        self.det, ev = gv.Detector(), gv.Event()
        self.cam = gv.Camera.orbit((0, -40, 0), 2500.0, 60.0, 20.0, fov=34.0, aspect=ASPECT)
        self.cut = gv.quadrant_cut(-35.0, 95.0)
        h = ev.hits
        self.trk = np.column_stack([h["trk_x"], h["trk_y"], h["trk_z"]]).astype(float)
        self.trk_t = h["trk_t"].astype(float)
        self.ncal = int(len(h["cal_code"]))
        v = ev.vox
        rng = np.random.default_rng(2)
        self.vox = {}
        for name, dets, lo, col in (("ecal", (dg.sim.EB, dg.sim.EE), 3e-3, COL["ecal"]), ("hcal", (dg.sim.HB, dg.sim.HE), 3e-5, COL["hcal"])):
            m = np.flatnonzero(np.isin(v[:, 0], dets) & (v[:, 4] > lo))
            if len(m) > 30000:
                m = rng.choice(m, 30000, replace=False)
            self.vox[name] = (v[m, 1:4].astype(float), v[m, 5].astype(float) - ev.t0, 1.0 + 5.0 * np.clip(np.log10(v[m, 4] / lo), 0, 3) / 3, col)
        self.t0 = ev.t0
        self._bg = None

    def background(self):
        if self._bg is None:
            fig = plt.figure(figsize=FIGSIZE, dpi=150, facecolor=BG)
            ax = fig.add_axes([0, 0, 1, 1], facecolor=BG)
            pt = self.gv.Painter(self.cam)
            for name, alpha, step in (("pix", 0.5, 1), ("trk", 0.16, 2), ("eb", 0.16, 3), ("ee", 0.16, 2), ("hb", 0.05, 1), ("he", 0.05, 1)):
                q = self.det.quads(name, None if name in ("pix", "trk") else self.cut)
                pt.surface(q[::step], self.gv.DET_COL[name], alpha, lw=0.0)
            pt.paint(ax)
            fig.canvas.draw()
            self._bg = np.asarray(fig.canvas.buffer_rgba()).copy()
            plt.close(fig)
        return self._bg

    def render(self, fig, key, u):
        ax = stage(fig)
        ax.imshow(self.background(), extent=(-ASPECT, ASPECT, -1, 1), aspect="auto", zorder=0, interpolation="bilinear")
        t = 22.0 * u if key == "hits" else 1e9
        pt = self.gv.Painter(self.cam)
        m = (self.trk_t - self.t0) <= t
        pt.dot(self.trk[m], "#bfe6ff", size=2.2, scale=False)
        for name in ("ecal", "hcal"):
            P, tt, sz, col = self.vox[name]
            mm = tt <= t
            pt.dot(P[mm], col, size=sz[mm], alpha=0.8, scale=False)
        pt.paint(ax)
        ax.set_xlim(-ASPECT, ASPECT); ax.set_ylim(-1, 1); ax.set_aspect("auto")
        cap = {"hits": "our event in the detector as Geant4 has it: every dot is energy a particle of the family left behind",
               "numbers": "energies, in keV and GeV. No detector reads energy: it collects charge and holds whole numbers"}[key]
        chrome(fig, self.number, self.title, cap, key)
        counter(fig, 0.015, 0.86, K(int(m.sum())), "hits in the silicon of the tracker", "#bfe6ff")
        if key == "numbers":
            counter(fig, 0.015, 0.75, K(self.ncal), "deposits in crystals and tiles", COL["ecal"])
            g = ease((u - 0.35) / 0.3)
            if g > 0:
                fig.text(0.985, 0.80, "hit", fontsize=22, color=TXT, ha="right", weight="bold", alpha=g)
                fig.text(0.985, 0.755, "an energy, a place, a time", fontsize=11, color=TXT2, ha="right", alpha=g)
                fig.text(0.985, 0.66, "digi", fontsize=22, color=COL["gold"], ha="right", weight="bold", alpha=g)
                fig.text(0.985, 0.615, "an address and a few whole numbers", fontsize=11, color=TXT2, ha="right", alpha=g)
                fig.text(0.985, 0.55, "the digital avatar of the hit", fontsize=11, color=COL["gold"], ha="right", alpha=g, style="italic")


# ---------------------------------------------------------------------------------------------------- 2 Point 5
class P5Scene(Scene):
    number, title = 2, "where the numbers are made, and where they wait"
    S, X0, Y0 = 0.225, -1.72, -0.78                                # the drawing of chapter/tikz/digi_p5.tex, in screen units

    def __init__(self, W):
        super().__init__(W, [("cavern", 0, 1, 8.0), ("frontend", 0, 1, 11.0), ("memory", 0, 1, 11.0), ("fed", 0, 1, 10.0), ("surface", 0, 1, 10.0)])

    def xy(self, x, y):
        return self.X0 + self.S * x, self.Y0 + self.S * y

    def box(self, ax, x0, y0, x1, y1, **kw):
        a, b = self.xy(x0, y0)
        ax.add_patch(plt.Rectangle((a, b), self.S * (x1 - x0), self.S * (y1 - y0), **kw))

    def path(self, ax, pts, color, u, n=5, ls="-", lw=2.0):
        """A line along pts, and n dots travelling on it (u in 0..1 shifts them)."""
        P = np.array([self.xy(*q) for q in pts])
        ax.plot(P[:, 0], P[:, 1], color=color, lw=lw, ls=ls, zorder=6)
        d = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
        for i in range(n):
            f = ((u * 3.0 + i / n) % 1.0) * d[-1]
            ax.plot(np.interp(f, d, P[:, 0]), np.interp(f, d, P[:, 1]), "o", color=color, ms=7, zorder=7, mec="white", mew=0.6)

    def render(self, fig, key, u):
        ax = stage(fig)
        i = {"cavern": 0, "frontend": 1, "memory": 1, "fed": 2, "surface": 3}[key]
        cap = {"cavern": "Point 5 of the LHC, Cessy: the detector stands in a cavern about 100 m underground (schematic, not to scale)",
               "frontend": "on the detector, charge becomes numbers, forty million times a second: the front end, the subject of this stop",
               "memory": "the numbers of every crossing wait in a memory; the level-1 trigger has 4 microseconds to say yes or no",
               "fed": "only on a yes do they cross 7 m of concrete on optical fibres, to the front-end drivers (FEDs): the next stop",
               "surface": "and later up the shaft: event builder, high-level trigger, the computing centre of CERN"}[key]
        chrome(fig, self.number, self.title, cap, key)
        rock, cav = "#3a2f25", "#141a26"
        self.box(ax, 0, 0, 11.5, 5.6, facecolor=rock, edgecolor="none", zorder=1)
        self.box(ax, 0, 5.6, 11.5, 5.75, facecolor="#3f6b3f", edgecolor="none", zorder=2)
        self.box(ax, 0.4, 0.4, 6.2, 3.6, facecolor=cav, edgecolor=TXT2, lw=1.0, zorder=2)
        self.box(ax, 6.9, 0.4, 11.1, 3.6, facecolor=cav, edgecolor=TXT2, lw=1.0, zorder=2)
        self.box(ax, 6.2, 0.4, 6.9, 3.6, facecolor="#555555", edgecolor="none", hatch="////", zorder=2)
        self.box(ax, 8.7, 3.6, 9.5, 5.6, facecolor=cav, edgecolor="none", zorder=2)
        self.box(ax, 7.6, 5.75, 10.6, 7.0, facecolor="#232b3b", edgecolor=TXT2, lw=1.0, zorder=2)
        ax.text(*self.xy(9.1, 6.38), "surface: event builder,\nhigh-level trigger", color=TXT if i == 3 else TXT2, fontsize=9.5, ha="center", va="center", zorder=8)
        ax.text(*self.xy(0.5, 3.75), "experimental cavern", color=TXT2, fontsize=9.5, zorder=8)
        ax.text(*self.xy(11.0, 3.75), "service cavern", color=TXT2, fontsize=9.5, ha="right", zorder=8)
        ax.text(*self.xy(6.55, 0.1), "7 m of concrete", color=TXT2, fontsize=8.5, ha="center", zorder=8)
        ax.annotate("", self.xy(0.2, 5.6), self.xy(0.2, 3.6), arrowprops=dict(arrowstyle="<->", color=TXT2, lw=1.0), zorder=8)
        ax.text(*self.xy(0.35, 4.6), "about 100 m of rock", color=TXT2, fontsize=9.5, va="center", zorder=8)
        ax.text(*self.xy(0.3, 6.1), "Point 5 of the LHC, Cessy (France)", color=TXT, fontsize=11, zorder=8)
        # the detector, seen along the beam
        c = self.xy(3.3, 1.95)
        g = ease(u * 1.6) if key == "cavern" else 1.0
        for r, col in ((1.42, "#7a2e2a"), (1.02, "#8a8f98"), (0.90, "#d9a13f"), (0.62, "#39c5a0"), (0.50, "#4f8fd9"), (0.11, "#bfe6ff")):
            ax.add_patch(plt.Circle(c, self.S * r * g, facecolor=col, edgecolor="none", zorder=3))
        for y, lab, col in ((3.25, "pixels", "#bfe6ff"), (2.85, "strips", "#4f8fd9"), (2.45, "crystals", "#39c5a0"), (2.05, "tiles", "#d9a13f"), (0.8, "magnet, muons", "#c06a64")):
            ax.text(*self.xy(0.55, y), lab, color=col, fontsize=9.5, va="center", zorder=8, alpha=g)
        from matplotlib.patches import Wedge
        ax.add_patch(Wedge(c, self.S * 0.95 * g, 203, 227, facecolor="#ff55ff", alpha=0.8, zorder=4))
        # the racks
        for x in (7.35, 8.05):
            self.box(ax, x, 1.9, x + 0.55, 3.15, facecolor="#2b3550" if i < 2 else "#3d5a9a", edgecolor=TXT2, lw=0.8, zorder=3)
        ax.text(*self.xy(7.98, 3.28), "FEDs", color=TXT if i >= 2 else TXT2, fontsize=10, ha="center", zorder=8, weight="bold" if i == 2 else "normal")
        for x in (9.65, 10.3):
            self.box(ax, x, 0.65, x + 0.55, 1.9, facecolor="#2b3550" if i < 1 else "#7a5a2a", edgecolor=TXT2, lw=0.8, zorder=3)
        ax.text(*self.xy(10.25, 2.05), "level-1\ntrigger", color=TXT if i >= 1 else TXT2, fontsize=9.5, ha="center", va="bottom", zorder=8)
        # the ways
        if i >= 1:
            self.path(ax, [(4.55, 1.25), (9.65, 1.25)], "#ffaa44", u, n=8, ls="--", lw=1.5)
            ax.text(*self.xy(5.3, 1.38), "a coarse copy for the trigger, 40 million a second", color="#ffaa44", fontsize=8.5, zorder=8)
            if key != "frontend" or u > 0.55:
                self.path(ax, [(9.65, 0.85), (4.3, 0.85)], COL["signal"], u, n=1, lw=1.5)
                ax.text(*self.xy(5.3, 0.55), "yes: 100 000 times a second", color=COL["signal"], fontsize=8.5, zorder=8)
        if i >= 2:
            self.path(ax, [(4.72, 2.35), (7.35, 2.35)], "#66aaff", u, n=3)
            ax.text(*self.xy(4.8, 2.5), "optical fibres", color="#66aaff", fontsize=8.5, zorder=8)
        if i >= 3:
            self.path(ax, [(8.6, 2.75), (9.1, 2.75), (9.1, 5.75)], "#66aaff", u, n=3)
            self.path(ax, [(10.6, 6.38), (11.5, 6.38)], "#66aaff", u, n=1)
        # the list on the right
        steps = [("on the detector: the front end", "charge → pulse → numbers, every 25 ns"), ("the level-1 trigger", "4 µs to say yes or no"),
                 ("behind the wall: the FEDs", "on a yes: several hundred boards write the raw data"), ("the surface", "event builder and high-level trigger"),
                 ("CERN computing centre", "storage and reconstruction")]
        shown = {0: 0, 1: 2, 2: 3, 3: 5}[i]
        for j, (a, b) in enumerate(steps[:shown]):
            last = j >= {1: 0, 2: 2, 3: 3}.get(i, 0)
            fig.text(0.765, 0.80 - 0.105 * j, a, fontsize=12, color=COL["gold"] if last else TXT, weight="bold")
            fig.text(0.765, 0.765 - 0.105 * j, b, fontsize=10, color=TXT2)
        if key == "surface" and u > 0.5:
            fig.text(0.765, 0.24, "this stop: the front end,\nfrom the sensor to the memory", fontsize=12, color=COL["gold"], va="top")
        if key == "memory":
            # the pipeline: a row of cells, one per bunch crossing, our crossing moving through it
            g = ease(u * 2.2)
            a, b = self.xy(6.3, 4.05)
            ax.add_patch(plt.Rectangle((a, b), self.S * 2.3, self.S * 1.38, facecolor="#1a2030", edgecolor=COL["gold"], lw=1.2, zorder=9, alpha=g))
            ax.text(*self.xy(7.45, 5.23), "the memory of one channel", color=TXT, fontsize=9, ha="center", va="center", zorder=10, alpha=g)
            ncell, pos = 32, int(31 * ease(u))
            for c_ in range(ncell):
                xa, ya = self.xy(6.42 + 2.06 * c_ / ncell, 4.62)
                ax.add_patch(plt.Rectangle((xa, ya), self.S * 2.06 / ncell * 0.8, self.S * 0.38, facecolor=COL["signal"] if c_ == pos else "#39507a", edgecolor="none", zorder=10, alpha=g))
            ax.text(*self.xy(7.45, 4.38), "one cell per bunch crossing; ours in red", color=TXT, fontsize=8.5, ha="center", va="center", zorder=10, alpha=g)
            ax.text(*self.xy(7.45, 4.17), "4 microseconds = 160 crossings", color=TXT2, fontsize=8, ha="center", va="center", zorder=10, alpha=g)
            ax.annotate("", self.xy(4.6, 2.6), self.xy(6.3, 4.2), arrowprops=dict(arrowstyle="->", color=COL["gold"], lw=1.6), zorder=10)
            t = self.W.M["totals"]
            fig.text(0.765, 0.50, "waiting in our crossing", fontsize=13, color=COL["gold"], weight="bold")
            if u > 0.35:
                fig.text(0.765, 0.455, f"{t['pixels']:,} pixels above threshold", fontsize=10.5, color=TXT)
                fig.text(0.765, 0.42, f"{t['strips_charged']:,} strips holding charge", fontsize=10.5, color=TXT)
                fig.text(0.765, 0.385, f"{t['calo_frames']:,} calorimeter frames", fontsize=10.5, color=TXT)
                fig.text(0.765, 0.35, f"{t['muon']:,} muon digis", fontsize=10.5, color=TXT)
            if u > 0.75:
                fig.text(0.765, 0.28, "nothing is written yet:\nthe yes belongs to the next stop", fontsize=12, color=COL["gold"], va="top")


def card(fig, x, y, lines, title=None):
    """A few lines about a piece of hardware."""
    if title:
        fig.text(x, y, title, fontsize=14, color=COL["gold"], weight="bold")
        y -= 0.065
    for k, l in enumerate(lines):
        fig.text(x, y - 0.052 * k, l, fontsize=12, color=TXT if k == 0 else TXT2)


def readout_row(fig, fe, fed, digi, cut_at):
    """The way of the data under a piece of hardware: front end, wall, FED, digi; cut_at: 0 front end, 1 FED."""
    ax = fig.add_axes([0.04, 0.10, 0.92, 0.20], facecolor=BG)
    ax.set_xlim(0, 10); ax.set_ylim(0, 1); ax.axis("off")
    for x, w, (head, body), col in ((0.0, 3.3, fe, "#1b2740"), (4.2, 3.0, fed, "#1b2740"), (7.9, 2.1, digi, "#1d3b33")):
        ax.add_patch(plt.Rectangle((x, 0.08), w, 0.84, facecolor=col, edgecolor=TXT2, lw=1.0))
        ax.text(x + w / 2, 0.70, head, color=COL["gold"], fontsize=11.5, ha="center", va="center", weight="bold")
        ax.text(x + w / 2, 0.36, body, color=TXT, fontsize=9.5, ha="center", va="center")
    ax.add_patch(plt.Rectangle((3.62, 0.0), 0.26, 1.0, facecolor="#555555", edgecolor="none", hatch="////"))
    ax.annotate("", (4.2, 0.5), (3.3, 0.5), arrowprops=dict(arrowstyle="->", color="#66aaff", lw=2))
    ax.annotate("", (7.9, 0.5), (7.2, 0.5), arrowprops=dict(arrowstyle="->", color=TXT, lw=2))
    xc = 1.65 if cut_at == 0 else 5.7
    ax.text(xc, -0.08, "the threshold is applied here, before any trigger" if cut_at == 0 else "what holds only noise is dropped here, after the trigger's yes: next stop",
            color=COL["signal"], fontsize=10, ha="center", va="top", style="italic")
    fig.text(0.04, 0.315, "on the detector", color=TXT2, fontsize=9.5)
    fig.text(0.43, 0.315, "behind the wall, in the service cavern", color=TXT2, fontsize=9.5)


# ---------------------------------------------------------------------------------------------------- 3 the pixel
class PixelScene(Scene):
    number, title = 3, "a pixel: from energy to charge to a count"

    def __init__(self, W):
        super().__init__(W, [("module", 0, 1, 9.0), ("track", 0, 1, 6.0), ("drift", 0, 1, 6.0), ("count", 0, 1, 7.0)])
        rng = np.random.default_rng(7)
        self.n = 240
        self.f = np.sort(rng.random(self.n))                       # depth of each pair along the path
        self.pitch = 0.36
        self.x0, self.x1 = -0.90, -0.84                             # where the track enters and leaves (it leans a little)
        self.ybot, self.ytop = -0.28, 0.20
        self.tanla = 0.27 * 0.9
        self.jit = 0.012 * rng.standard_normal(self.n)
        self.q = W.Q["pixel"]["q_perp"]

    def geometry(self, ax):
        ax.add_patch(plt.Rectangle((-1.62, self.ybot), 2.0, self.ytop - self.ybot, facecolor=COL["si"], edgecolor=TXT2, lw=1.0, zorder=1))
        ax.text(-1.60, self.ybot - 0.05, "silicon sensor, 285 µm thick", color=TXT2, fontsize=10, va="top")
        for i in range(5):
            xa = -1.52 + i * self.pitch
            ax.add_patch(plt.Rectangle((xa + 0.02, self.ytop), self.pitch - 0.04, 0.035, facecolor=COL["gold"], edgecolor="none", zorder=3))
            ax.text(xa + self.pitch / 2, self.ytop + 0.07, f"pixel {i + 1}", color=TXT2, fontsize=9, ha="center")
        ax.text(-1.52 + 2.5 * self.pitch, self.ytop + 0.14, "100 µm", color=TXT2, fontsize=9, ha="center")
        ax.annotate("", (-0.20, 0.10), (-0.20, -0.18), arrowprops=dict(arrowstyle="->", color="#88aaff", lw=1.5), zorder=4)
        ax.text(-0.16, -0.02, "electric field", color="#88aaff", fontsize=9.5, va="center")
        ax.text(-0.16, -0.20, "⊙  B = 3.8 T", color="#88aaff", fontsize=10.5, va="center")

    def module(self, fig, ax, u):
        g = ease(u * 2.0)
        x0, y0, w, h = -1.45, 0.08, 1.75, 0.44
        ax.add_patch(plt.Rectangle((x0, y0), w, h, facecolor=COL["si"], edgecolor=TXT2, lw=1.2, zorder=2, alpha=g))
        for k in range(1, 8):
            ax.plot([x0 + w * k / 8] * 2, [y0, y0 + h], color=TXT2, lw=0.5, ls="--", zorder=3, alpha=g)
        ax.plot([x0, x0 + w], [y0 + h / 2] * 2, color=TXT2, lw=0.5, ls="--", zorder=3, alpha=g)
        ax.add_patch(plt.Rectangle((x0 + 3 * w / 8, y0 + h / 2), w / 8, h / 2, facecolor=COL["gold"], alpha=0.45 * g, zorder=3))
        ax.annotate("", (x0 + w, y0 + h + 0.08), (x0, y0 + h + 0.08), arrowprops=dict(arrowstyle="<->", color=TXT2, lw=1.0))
        ax.text(x0 + w / 2, y0 + h + 0.12, "65 mm", color=TXT2, fontsize=10, ha="center")
        ax.text(x0 - 0.05, y0 + h / 2, "16 mm", color=TXT2, fontsize=10, va="center", ha="right")
        if u > 0.45:
            xs = x0 + 3.45 * w / 8
            ax.plot([xs - 0.10, xs + 0.02], [y0 + h + 0.24, y0 + 0.78 * h], color="white", lw=2.0, zorder=6)
            ax.scatter([xs + 0.02, xs + 0.035, xs + 0.05], [y0 + 0.78 * h] * 3, s=10, color=COL["signal"], marker="s", zorder=7)
            ax.text(xs - 0.12, y0 + h + 0.24, "a particle of our jet", color=TXT, fontsize=10, ha="right")
        card(fig, 0.60, 0.80, ["one of 1856 modules of the pixel detector", "66 560 pixels of 100 µm × 150 µm, 285 µm thick", "the sensor is soldered, pixel by pixel,",
                               "onto 16 readout chips (one is shaded)"], "the real thing: a pixel module")
        if u > 0.3:
            readout_row(fig, ("readout chip, under the sensor", "one cell per pixel: amplifier, threshold, memory\nkeeps address and pulse height until the trigger answers"),
                        ("FED", "collects the chips of many modules,\nchecks, writes the raw data"), ("digi", "an address and a count"), 0)

    def render(self, fig, key, u):
        ax = stage(fig)
        i = self.order(key) - 1
        cap = {"module": "the pixels apply their cut on the detector itself, in the chip under the sensor",
               "track": "a cut through half a millimetre of the sensor: one electron-hole pair for every 3.61 eV the particle loses",
               "drift": "the electrons drift to the pixels, pushed sideways by the magnetic field: the Lorentz angle",
               "count": "a pixel above 1600 electrons keeps its address and an 8-bit count: the only cut made before the trigger answers"}[key]
        chrome(fig, self.number, self.title, cap, key)
        if key == "module":
            self.module(fig, ax, u)
            return
        self.geometry(ax)
        prog = u if key == "track" else 1.0
        xs = self.x0 + (self.x1 - self.x0) * self.f
        ys = self.ybot + (self.ytop - self.ybot) * self.f
        ax.plot([self.x0 - 0.04, self.x0 + (self.x1 - self.x0) * prog * 1.0 + (0.04 if prog >= 1 else 0)],
                [self.ybot - 0.15, self.ybot + (self.ytop - self.ybot + 0.3) * prog - 0.15], color="white", lw=2.0, zorder=6)
        made = self.f <= (prog * 1.3 - 0.15)
        d = ease(u) if key == "drift" else (0.0 if key == "track" else 1.0)
        drift = (self.ytop - ys)
        xe = xs + self.jit + d * self.tanla * drift
        ye = ys + d * drift
        ax.scatter(xe[made], ye[made], s=7, color="#ffee66", zorder=7, lw=0)
        ax.scatter(xs[made] + self.jit[made], ys[made] - d * (ys[made] - self.ybot), s=6, facecolors="none", edgecolors="#66ccff", lw=0.6, zorder=5)
        q = self.q
        fig.text(0.60, 0.80, f"energy lost in the sensor: {q * 3.61e-3:.0f} keV", color=TXT, fontsize=13)
        fig.text(0.60, 0.74, f"{q * 3.61e-3:.0f} keV / 3.61 eV = {q:,.0f} pairs", color=COL["gold"], fontsize=13, weight="bold")
        if i >= 1:
            fig.text(0.60, 0.67, "sideways shift = drift distance × tan θ$_L$", color=TXT, fontsize=12)
            fig.text(0.60, 0.62, "tan θ$_L$ = 0.27 in the outer layers: up to 77 µm", color=TXT2, fontsize=11)
        if key == "count":
            edges = -1.52 + self.pitch * np.arange(6)
            share = np.histogram(xs + self.jit + self.tanla * drift, bins=edges)[0] / self.n * q
            a = panel(fig, [0.60, 0.16, 0.36, 0.38], "", "electrons", "charge collected by each pixel")
            show = share * ease(u * 2.0)
            cols = [COL["gold"] if s >= 1600 else "#666666" for s in share]
            a.bar(np.arange(1, 6), show, color=cols, width=0.7)
            a.axhline(1600, color=COL["signal"], lw=1.5); a.text(5.45, 1900, "threshold 1600 e", color=COL["signal"], fontsize=9, ha="right")
            a.set_ylim(0, max(share) * 1.42); a.set_xticks(range(1, 6)); a.set_xticklabels([f"pixel {j}" for j in range(1, 6)], color=TXT2, fontsize=8.5)
            if u > 0.55:
                for j, s in enumerate(share):
                    if s >= 1600:
                        a.text(j + 1, s + max(share) * 0.04, f"count {int(rel.pixel_adc(s))}", color=TXT, fontsize=11, ha="center", weight="bold")
                        if u > 0.7:
                            a.text(j + 1, s + max(share) * 0.16, av.bits(int(rel.pixel_adc(s)), 8), color=COL["gold"], fontsize=10, ha="center", family="monospace", weight="bold")
            t = self.W.S["tracker"]
            counter(fig, 0.60, 0.07, f"{t['pixels']['link']['signal']:,}", f"pixels above threshold for the {t['pixels']['in_window_by']['signal']:,} pixel hits of the family", COL["gold"])


# ---------------------------------------------------------------------------------------------------- 4 the strip
class StripScene(Scene):
    number, title = 4, "a strip: a pulse longer than the clock"

    def __init__(self, W):
        super().__init__(W, [("module", 0, 1, 9.0), ("pulse", 0, 1, 7.0), ("deco", 0, 1, 7.0), ("window", 0, 1, 9.0)])
        self.t = np.linspace(-60, 150, 600)

    def module(self, fig, ax, u):
        g = ease(u * 2.0)
        x0, y0, w, h = -1.55, 0.06, 1.35, 0.50
        ax.add_patch(plt.Rectangle((x0, y0), w, h, facecolor=COL["si"], edgecolor=TXT2, lw=1.2, zorder=2, alpha=g))
        for k in range(1, 24):
            ax.plot([x0, x0 + w], [y0 + h * k / 24] * 2, color="#5f7396", lw=0.5, zorder=3, alpha=g)
        ax.fill([x0 + w, x0 + w + 0.12, x0 + w + 0.12, x0 + w], [y0, y0 + 0.05, y0 + h - 0.05, y0 + h], color="#666666", zorder=2, alpha=g)
        ax.add_patch(plt.Rectangle((x0 + w + 0.12, y0 + 0.02), 0.26, h - 0.04, facecolor="#2f5a3a", edgecolor=TXT2, lw=1.0, zorder=2, alpha=g))
        for k in range(6):
            ax.add_patch(plt.Rectangle((x0 + w + 0.17, y0 + 0.05 + k * (h - 0.1) / 6), 0.09, (h - 0.1) / 6 * 0.7, facecolor="black", edgecolor=COL["gold"], lw=0.6, zorder=3, alpha=g))
        ax.text(x0 + w + 0.25, y0 + h + 0.03, "six APV25 chips", color=COL["gold"], fontsize=10, ha="center")
        ax.annotate("", (x0 + w, y0 + h + 0.08), (x0, y0 + h + 0.08), arrowprops=dict(arrowstyle="<->", color=TXT2, lw=1.0))
        ax.text(x0 + w / 2, y0 + h + 0.12, "12 cm", color=TXT2, fontsize=10, ha="center")
        if u > 0.45:
            for dy, lw in ((0.0, 1.8), (h / 24, 0.9), (-h / 24, 0.9)):
                ax.plot([x0, x0 + w], [y0 + h * 14 / 24 + dy] * 2, color=COL["signal"], lw=lw, zorder=4)
            ax.plot([x0 + 0.20, x0 + 0.32], [y0 + h + 0.26, y0 + h * 14 / 24], color="white", lw=2.0, zorder=6)
        card(fig, 0.60, 0.80, ["one of 15 148 modules of the strip tracker", "768 strips, 80 µm apart, 12 cm long", "each strip is wired to one channel of a chip",
                               "a long strip is a large capacitor: more noise"], "the real thing: a strip module")
        if u > 0.3:
            readout_row(fig, ("APV25 chip, on the module", "amplifier and a memory of 192 cells per strip\non a yes: sends every strip as an analogue flash of light"),
                        ("FED (440 boards)", "10-bit ADC, subtracts the pedestal,\ndrops the strips at noise level"), ("this stop", "an amplitude for every strip"), 1)

    def render(self, fig, key, u):
        ax0 = stage(fig)
        cap = {"module": "the strips do the opposite of the pixels: the chip keeps every strip in a memory and cuts nothing",
               "pulse": "the amplifier of a strip answers with a pulse 50 nanoseconds long; the collider sends a crossing every 25",
               "deco": "deconvolution: three samples, weighted and added, make the pulse as short as the clock",
               "window": "a hit of the crossing before ours is read at 12 % of its height, one of the crossing after at 7 %"}[key]
        chrome(fig, self.number, self.title, cap, key)
        if key == "module":
            self.module(fig, ax0, u)
            return
        i = self.order(key) - 1
        a = panel(fig, [0.07, 0.17, 0.50 if i == 2 else 0.86, 0.68], "time after the peak of our crossing's pulse [ns]", "pulse height")
        a.set_xlim(-60, 150); a.set_ylim(-0.3, 1.2)
        for b in range(-2, 7):
            a.axvline(25 * b, color="#ff5555" if b == 0 else "#553333", lw=1.6 if b == 0 else 0.9)
            a.text(25 * b, 1.13, f"bx {-b:+d}" if b else "ours", color="#ff8888" if b == 0 else "#aa6666", fontsize=8.5, ha="center")
        t = self.t
        peak, deco = rel.apv_peak(t + 50.0), rel.apv_deco(t)
        if key == "pulse":
            m = t <= -60 + 210 * u
            a.plot(t[m], peak[m], color=COL["gold"], lw=2.5)
        else:
            w = ease(u * 1.6) if key == "deco" else 1.0
            a.plot(t, peak, color=COL["gold"], lw=1.2, alpha=0.45)
            a.plot(t, (1 - w) * peak + w * deco, color="white", lw=2.8)
            if key == "deco":
                for dt_, lab in ((-25, "w$_1$"), (0, "w$_2$"), (25, "w$_3$")):
                    a.plot(dt_, float(rel.apv_peak(dt_ + 50.0)), "o", color=COL["gold"], ms=8)
                    a.text(dt_ + 2, float(rel.apv_peak(dt_ + 50.0)) + 0.06, lab, color=COL["gold"], fontsize=11)
        if key == "window":
            for bx, col in ((-1, COL["early"]), (1, COL["late"]), (-2, COL["early"])):
                x = -25.0 * bx
                y = float(rel.apv_deco(x))
                a.plot(x, y, "o", color=col, ms=10)
                a.text(x + 4, y + (0.10 if bx != -2 else -0.13), f"hit of bx {bx:+d}: {y:+.2f}", color=col, fontsize=11, weight="bold")
            a.plot(0, 1, "o", color=COL["signal"], ms=10)
            tr = self.W.M["tracker"]
            eb = {int(k): v for k, v in tr["strips_early_by_bx"].items()}
            lb = {}
            for nm in ("TIB", "TID", "TOB", "TEC"):
                for k_, v in tr[nm]["late_by_bx"].items():
                    lb[int(k_)] = lb.get(int(k_), 0) + v
            cnt = np.array([eb.get(int(x), 0) if x < 0 else (tr["strips"]["clear_by"]["intime"] if x == 0 else lb.get(int(x), 0)) for x in BXS], float)
            b = panel(fig, [0.65, 0.17, 0.32, 0.68], "bunch crossing of the hit", "", "strips five times above their noise")
            g = ease((u - 0.25) / 0.5)
            col = [COL["early"] if x < 0 else (COL["intime"] if x == 0 else COL["late"]) for x in BXS]
            b.bar(BXS, np.maximum(cnt, 1.0) ** g, color=col, width=0.8)
            b.set_yscale("log"); b.set_ylim(1, 2e6); b.set_xticks(BXS[::3])
            if g > 0.95:
                for x, v in zip(BXS, cnt):
                    if x in (-2, -1, 0, 1):
                        b.text(x, v * 1.4, K(v), color=TXT, fontsize=9, ha="center")


# ---------------------------------------------------------------------------------------------------- 5 the crystal
class CrystalScene(Scene):
    number, title = 5, "a crystal: light, a pulse, ten samples"

    def __init__(self, W):
        super().__init__(W, [("light", 0, 1, 7.0), ("samples", 0, 1, 7.0), ("counts", 0, 1, 8.0), ("train", 0, 1, 10.0)])
        self.F = W.Q["ecal_frame"]
        self.rng = np.random.default_rng(11)
        self.px = self.rng.random((300, 2))

    def render(self, fig, key, u):
        ax = stage(fig)
        F = self.F
        e = F["e_in"]["signal"]
        if key == "train":
            self.train(fig, u)
            return
        cap = {"light": "the shower makes light; the photodiode turns it into photoelectrons, 2250 for every GeV",
               "samples": "the pulse rises in 50 nanoseconds and falls slowly; the clock takes ten samples of it",
               "counts": "each sample is rounded to a count of 34 MeV, on a pedestal of 200 counts, with noise"}[key]
        chrome(fig, self.number, self.title, cap, key)
        i = self.order(key)
        # the crystal
        xs = np.array([-1.62, -0.62, -0.62, -1.62]); ys = np.array([0.10, 0.14, -0.14, -0.10]) + 0.25
        ax.fill(xs, ys, color="#1d3b33", ec=COL["ecal"], lw=1.5, zorder=2)
        ax.add_patch(plt.Rectangle((-0.62, 0.17), 0.06, 0.16, facecolor=COL["gold"], edgecolor="none", zorder=3))
        ax.text(-1.12, 0.47, "one of 61 200 barrel crystals: lead tungstate, 2.2 cm × 2.2 cm × 23 cm", color=TXT2, fontsize=10, ha="center")
        ax.text(-0.52, 0.25, "two photodiodes,\nthen amplifier and\n12-bit ADC on the detector", color=COL["gold"], fontsize=9, va="center")
        n = int(len(self.px) * (ease(u * 1.4) if key == "light" else 1.0))
        p = self.px[:n]
        glow_x = -1.55 + 0.75 * p[:, 0] ** 1.6
        glow_y = 0.25 + (p[:, 1] - 0.5) * 0.16 * (0.4 + p[:, 0])
        ax.scatter(glow_x, glow_y, s=9, color="#aaffcc", alpha=0.75, lw=0, zorder=4)
        ax.annotate("", (-1.60, 0.25), (-1.76, 0.25), arrowprops=dict(arrowstyle="->", color="white", lw=2))
        npe = e * 2250
        fig.text(0.04, 0.42, f"{e:.2f} GeV from the family in this crystal", color=TXT, fontsize=12.5)
        fig.text(0.04, 0.365, f"× 2250 = {npe:,.0f} photoelectrons  (± {math.sqrt(npe):.0f})", color=COL["gold"], fontsize=12.5, weight="bold")
        fig.text(0.04, 0.31, f"× {F['light']:.2f}: the light this crystal still gives in 2025", color=TXT2, fontsize=11.5)
        if i >= 2:
            fig.text(0.04, 0.24, f"sample 6: {F['samples'][rel.ECAL_SOI] - 200} counts above the pedestal = {F['e_soi']:.2f} GeV", color=COL["ecal"], fontsize=13, weight="bold")
            fig.text(0.04, 0.19, "(the crowd of sixteen crossings is in the samples too)", color=TXT2, fontsize=10.5)
        a = panel(fig, [0.50, 0.17, 0.46, 0.68], "time after the peak [ns]", "counts above the pedestal", "the hottest crystal of our jet")
        t = np.linspace(-140, 110, 500)
        pk = F["peak_counts"]
        y = pk * rel.ecal_shape("EB", t)
        m = t <= (-140 + 250 * (u * 1.3 if key == "light" else 1.0))
        a.plot(t[m], y[m], color="white", lw=2.6)
        a.set_xlim(-140, 110); a.set_ylim(-0.12 * pk, 1.3 * pk)
        s = np.arange(10)
        ts = (s - rel.ECAL_SOI) * 25.0
        if i >= 1:
            ns = int(round(10 * ease(u * 1.5))) if key == "samples" else 10
            for k_ in range(ns):
                a.axvline(ts[k_], color="#553333", lw=0.9)
                a.plot(ts[k_], pk * F["shape"][k_], "o", color=COL["gold"], ms=8, zorder=5)
                a.text(ts[k_], -0.08 * pk, str(k_ + 1), color=TXT2, fontsize=9, ha="center")
        if i >= 2:
            adc = np.array(F["samples"], float)
            g = ease(u * 1.6)
            yy = (1 - g) * pk * np.array(F["shape"]) + g * (adc - 200.0)
            a.plot(ts, yy, "s", color=COL["ecal"], ms=9, zorder=6)
            if g > 0.9:
                for k_ in range(10):
                    a.text(ts[k_], yy[k_] + 0.07 * pk, str(int(adc[k_])), color=TXT, fontsize=10.5, ha="center", weight="bold")
            if u > 0.62:
                pk6 = int(adc[rel.ECAL_SOI])
                bitline(fig, 0.04, 0.125, f"sample 6 in the memory: {pk6} =", ["01", av.bits(pk6, 12)], fs=12.5)
                fig.text(0.04, 0.08, "2 bits for the gain (01: the finest of three), 12 for the count: 140 bits a frame", color=TXT2, fontsize=10)


    def train(self, fig, u):
        W = self.W
        chrome(fig, self.number, self.title, "a crystal still carries the pulses of the crossings before ours: sixteen crossings lie under one frame", "train")
        a = panel(fig, [0.07, 0.17, 0.52, 0.68], "sample", "pulse height", "one crystal, the same energy in every crossing")
        t = np.linspace(-130, 110, 500)
        x = t / 25.0 + 6.0
        nb = int(round(16 * ease(u * 1.6)))
        tot = np.zeros_like(t)
        for b in BXS[:nb]:
            y = rel.ecal_shape("EB", t - 25.0 * b)
            tot += y
            a.plot(x, y, color=COL["signal"] if b == 0 else (COL["early"] if b < 0 else COL["late"]), lw=1.8 if b == 0 else 0.9, alpha=1.0 if b == 0 else 0.7)
        a.plot(x, tot, color="white", lw=2.6)
        a.axvline(6, color=COL["gold"], lw=1.2, ls="--")
        a.set_xlim(0.8, 10.4); a.set_ylim(0, 5.6); a.set_xticks(range(1, 11))
        a.text(1.0, 5.25, "white: the sum the electronics see", color=TXT, fontsize=10.5)
        we = dict(zip([int(b) for b in BXS], W.Q["clock"]["w_ecal"]))
        eb = W.M["ecal"]["EB"]
        fig.text(0.66, 0.78, "sample 6 of our crossing still holds", color=TXT, fontsize=13)
        for j, b in enumerate((-1, -2, -4, -12)):
            if u > 0.25 + 0.08 * j:
                fig.text(0.66, 0.71 - 0.05 * j, f"{100 * we[b]:.0f} %  of a pulse of bx {b:+d}" if we[b] >= 0.1 else f"{100 * we[b]:.1f} %  of a pulse of bx {b:+d}", color=COL["early"], fontsize=12.5)
        if u > 0.6:
            fig.text(0.66, 0.46, f"barrel crystals of our event received\n{sum(eb['e_in'].values()):,.0f} GeV,  {eb['e_in']['signal']:.0f} of it from the family", color=TXT2, fontsize=12, va="top")
        if u > 0.75:
            fig.text(0.66, 0.33, f"their sample 6 holds {sum(eb['e_soi'].values()):,.0f} GeV", color=COL["gold"], fontsize=13, weight="bold", va="top")
            fig.text(0.66, 0.27, "undoing this is the work of the next stops", color=TXT2, fontsize=11, va="top")


# ---------------------------------------------------------------------------------------------------- 6 the tile
class TileScene(Scene):
    number, title = 6, "a tile of the HCAL: a SiPM and a code"

    def __init__(self, W):
        super().__init__(W, [("tower", 0, 1, 9.0), ("sipm", 0, 1, 8.0), ("slices", 0, 1, 7.0), ("code", 0, 1, 8.0)])
        self.F = W.Q["hcal_frame"]
        rng = np.random.default_rng(5)
        self.n = 40
        self.order_sig = rng.permutation(self.n * self.n)
        self.dark = [rng.choice(self.n * self.n, 9, replace=False) for _ in range(40)]

    def tower(self, fig, ax, u):
        g = ease(u * 2.0)
        x0, y0, h = -1.55, 0.10, 0.52
        rng = np.random.default_rng(4)
        for k in range(4):
            xa = x0 + 0.34 * k
            ax.add_patch(plt.Rectangle((xa, y0), 0.26, h, facecolor="#8a6a3a", edgecolor=TXT2, lw=0.8, zorder=2, alpha=g))
            ax.add_patch(plt.Rectangle((xa + 0.27, y0), 0.06, h, facecolor="#e8e060", edgecolor="none", zorder=3, alpha=g))
            if u > 0.4:
                yf = y0 + h + 0.16 - 0.035 * k
                ax.plot([xa + 0.30, xa + 0.30, x0 + 1.62], [y0 + 0.04, yf, yf], color="#55dd66", lw=1.6, zorder=4)
        n = int(60 * ease(u * 1.5))
        ax.scatter(x0 + 1.3 * rng.random(60)[:n] ** 0.8, y0 + h / 2 + 0.16 * rng.standard_normal(60)[:n] * 0.5, s=14, color=COL["hcal"], alpha=0.8, zorder=5, lw=0)
        ax.annotate("", (x0, y0 + h / 2), (x0 - 0.18, y0 + h / 2), arrowprops=dict(arrowstyle="->", color="white", lw=2))
        ax.add_patch(plt.Rectangle((x0 + 1.62, y0 + h - 0.02), 0.2, 0.24, facecolor="#333a4a", edgecolor=COL["gold"], lw=1.0, zorder=4))
        ax.text(x0 + 1.72, y0 + h - 0.05, "SiPM", color=COL["gold"], fontsize=10, ha="center", va="top")
        ax.text(x0 + 0.13, y0 - 0.06, "brass, 5 cm", color="#c79a45", fontsize=10, ha="center", va="top")
        ax.text(x0 + 0.64, y0 - 0.06, "tile, 4 mm", color="#e8e060", fontsize=10, ha="center", va="top")
        card(fig, 0.60, 0.80, ["one tower of the hadron calorimeter", "the shower grows in the brass, which is not read", "the tiles see a few per cent of its energy",
                               "a green fibre in each tile carries the light out"], "the real thing: brass and tiles")
        if u > 0.3:
            readout_row(fig, ("readout box, on the calorimeter", "SiPM, then the QIE11 chip: adds up the charge\nof every 25 ns and writes an 8-bit code"),
                        ("back-end boards (FEDs)", "on a yes keep ten codes;\ndrop the channels at pedestal"), ("this stop", "ten codes for every channel"), 1)

    def render(self, fig, key, u):
        ax = stage(fig)
        F = self.F
        nm = F["det"]
        r = self.W.M["hcal"][nm]
        cap = {"tower": "the tiles of one tower and one depth share one photodetector, a silicon photomultiplier",
               "sipm": "a silicon photomultiplier: thousands of tiny cells; one photon fires one cell, and heat fires cells too",
               "slices": "the light of a tile takes fifty nanoseconds; the electronics add it up in slices of twenty-five",
               "code": "the charge of a slice becomes an 8-bit code whose steps grow with the charge"}[key]
        chrome(fig, self.number, self.title, cap, key)
        if key == "tower":
            self.tower(fig, ax, u)
            return
        i = self.order(key) - 1
        # the SiPM on the left
        n = self.n
        gx, gy = np.meshgrid(np.arange(n), np.arange(n))
        x0, y0, sz = -1.62, -0.52, 1.0
        px = x0 + (gx.ravel() + 0.5) / n * sz; py = y0 + (gy.ravel() + 0.5) / n * sz
        ax.scatter(px, py, s=5, color="#1c2536", marker="s", lw=0, zorder=2)
        pe_sig = int(sum(F["pe_signal"][rel.HCAL_SOI:rel.HCAL_SOI + 1]))
        nfire = int(pe_sig * ease(u * 1.6)) if key == "sipm" else pe_sig
        fire = self.order_sig[:nfire]
        ax.scatter(px[fire], py[fire], s=8, color="#ffee66", marker="s", lw=0, zorder=4)
        dk = self.dark[int(u * 39) % 40]
        ax.scatter(px[dk], py[dk], s=8, color="#ff6644", marker="s", lw=0, zorder=3)
        ax.text(x0, y0 + sz + 0.06, f"SiPM of an {nm} channel of our jet (1600 of its 27 370 cells drawn)", color=TXT2, fontsize=10)
        ax.text(x0, y0 - 0.04, f"yellow: {pe_sig} cells fired by light in one slice\nred: dark counts, {r['dark_pe_per_slice']:.1f} per slice", color=TXT2, fontsize=10, va="top")
        fig.text(0.42, 0.80, f"{F['e_in']['signal']:.1f} GeV of shower energy × 40 = {F['e_in']['signal'] * 40:.0f} photoelectrons", color=COL["gold"], fontsize=13, weight="bold")
        if i >= 1:
            a = panel(fig, [0.44, 0.44 if i == 2 else 0.17, 0.52, 0.30 if i == 2 else 0.56], "time after the slice of interest opens [ns]", "", "the pulse of a tile")
            t, f = rel.hcal_shape()
            a.plot(t - rel.HCAL_PHASE, f / f.max(), color="white", lw=2.4)
            fr = self.W.Q["hcal_pulse"]["fractions"]
            ns = int(round(5 * ease(u * 1.5))) if key == "slices" else 5
            for k_ in range(ns):
                a.axvspan(25 * k_, 25 * (k_ + 1), color=COL["hcal"], alpha=0.30 if k_ % 2 == 0 else 0.15)
                a.text(25 * k_ + 12.5, 1.05, f"{100 * fr[k_]:.0f} %", color=TXT, fontsize=11, ha="center", weight="bold")
            a.set_xlim(-10, 125); a.set_ylim(0, 1.22)
        if i >= 2:
            b = panel(fig, [0.44, 0.13, 0.52, 0.22], "time slice", "QIE11 code", "")
            codes = np.array(F["codes"], float)
            g = ease(u * 1.6)
            b.bar(np.arange(1, 11), codes * g, color=[COL["signal"] if k_ in (5, 6) else "#777777" for k_ in range(10)], width=0.7)
            b.set_ylim(0, codes.max() * 1.35); b.set_xticks(range(1, 11))
            if g > 0.9:
                for k_, c in enumerate(codes):
                    b.text(k_ + 1, c + codes.max() * 0.05, str(int(c)), color=TXT, fontsize=10, ha="center")
                fig.text(0.42, 0.86, f"two slices hold {F['e_read']:.2f} GeV", color=COL["hcal"], fontsize=13, weight="bold")
            if u > 0.6:
                c6 = int(codes[rel.HCAL_SOI])
                b.text(0.02, 0.80, f"slice 6:  {c6} = {av.bits(c6 >> 6, 2)} {av.bits(c6 & 63, 6)}", transform=b.transAxes, color=COL["gold"], fontsize=11.5, family="monospace", weight="bold")
                b.text(0.02, 0.58, f"range {c6 >> 6}, step {c6 & 63}", transform=b.transAxes, color=TXT2, fontsize=9.5)


# ---------------------------------------------------------------------------------------------------- 7 the muon chambers
class MuonScene(Scene):
    number, title = 7, "the muon chambers: a time, a share, a crossing"
    KINDS = (("DT", "#8fb8ff"), ("CSC", "#66cc88"), ("CSCwire", "#66cc88"), ("RPC", "#ff9a3c"), ("GEM", "#33d6d6"))
    LINK = {0: COL["signal"], 1: COL["early"], 2: COL["intime"], 3: COL["late"]}

    def __init__(self, W):
        super().__init__(W, [("chambers", 0, 1, 9.0), ("tube", 0, 1, 9.0), ("strips", 0, 1, 9.0), ("stamp", 0, 1, 9.0)])
        D = W.D
        self.pts = {}
        for k, _ in self.KINDS:                                       # where the hit behind each digi was, in the quarter (|z|, r)
            m = D[f"mu_{k}_link"] < 4
            self.pts[k] = (np.abs(D[f"mu_{k}_z"][m]).astype(float), np.hypot(D[f"mu_{k}_x"][m], D[f"mu_{k}_y"][m]).astype(float), D[f"mu_{k}_link"][m])
        self.ex = W.M["examples"]
        self.mu = W.M["muon"]
        w = D["mu_CSCwire_word"]
        self.wire_bins = np.concatenate([np.flatnonzero([(int(v) >> b) & 1 for b in range(16)]) for v in w]) - rel.CSC_WIRE_BX0
        self.rng = np.random.default_rng(13)
        self.order_pts = {k: self.rng.permutation(len(v[0])) for k, v in self.pts.items()}

    # the quarter of CMS in (|z|, r), in centimetres (schematic: where the four kinds of chamber sit)
    @staticmethod
    def zr(z, r):
        return -1.66 + 0.00140 * np.asarray(z, float), -0.66 + 0.00140 * np.asarray(r, float)

    def rect(self, ax, z0, z1, r0, r1, **kw):
        (a, b), (c, d) = self.zr(z0, r0), self.zr(z1, r1)
        ax.add_patch(plt.Rectangle((a, b), c - a, d - b, **kw))

    def chambers(self, fig, ax, u):
        g = ease(u * 2.5)
        self.rect(ax, 0, 661, 380, 745, facecolor="#3a1f1f", edgecolor="none", zorder=1)             # the iron of the barrel
        self.rect(ax, 570, 1065, 90, 700, facecolor="#3a1f1f", edgecolor="none", zorder=1)           # and of the endcap
        self.rect(ax, 0, 560, 0, 290, facecolor="#1b2433", edgecolor=TXT2, lw=0.6, zorder=2)
        self.rect(ax, 0, 645, 295, 378, facecolor="#555b66", edgecolor="none", zorder=2)
        ax.text(*self.zr(280, 145), "tracker and\ncalorimeters", color=TXT2, fontsize=9.5, ha="center", va="center", zorder=5)
        ax.text(*self.zr(320, 336), "coil", color=BG, fontsize=9, ha="center", va="center", zorder=5)
        for r0 in (402, 490, 597, 700):
            for z0, z1 in ((0, 127), (149, 395), (420, 661)):
                self.rect(ax, z0, z1, r0, r0 + 38, facecolor="#8fb8ff", alpha=0.55 * g, edgecolor="none", zorder=3)
            self.rect(ax, 0, 661, r0 - 9, r0 - 4, facecolor="#ff9a3c", alpha=0.8 * g, edgecolor="none", zorder=3)
        for z0, r0, r1 in ((585, 100, 270), (690, 275, 465), (700, 505, 695), (815, 140, 345), (830, 357, 695), (925, 160, 345), (935, 357, 695),
                           (1015, 180, 345), (1030, 357, 695)):
            self.rect(ax, z0, z0 + 22, r0, r1, facecolor="#66cc88", alpha=0.6 * g, edgecolor="none", zorder=3)
            if r0 > 250:
                self.rect(ax, z0 + 26, z0 + 31, r0, r1, facecolor="#ff9a3c", alpha=0.8 * g, edgecolor="none", zorder=3)
        self.rect(ax, 562, 572, 130, 250, facecolor="#33d6d6", alpha=0.9 * g, edgecolor="none", zorder=4)
        for eta in (1.2, 2.4):
            t = 1.0 / math.sinh(eta)                                  # r / z
            z1 = min(1075.0, 750.0 / t)
            ax.plot(*self.zr([0, z1], [0, z1 * t]), color=TXT2, lw=0.8, ls=":", zorder=5)
            ax.text(*self.zr(z1 + 8, z1 * t + (12 if eta > 2 else 0)), f"η = {eta}", color=TXT2, fontsize=8.5, va="center", zorder=5)
        ax.text(*self.zr(330, 770), "drift tubes (DT)", color="#8fb8ff", fontsize=11, ha="center", weight="bold")
        ax.text(*self.zr(880, 725), "cathode strip\nchambers (CSC)", color="#66cc88", fontsize=11, ha="center", va="bottom", weight="bold")
        ax.text(*self.zr(672, 772), "RPC", color="#ff9a3c", fontsize=10.5, ha="left", weight="bold")
        ax.annotate("GEM", self.zr(566, 190), self.zr(455, 250), color="#33d6d6", fontsize=10.5, weight="bold", ha="center", zorder=6,
                    arrowprops=dict(arrowstyle="-", color="#33d6d6", lw=1.0))
        ax.annotate("", self.zr(1085, 0), self.zr(0, 0), arrowprops=dict(arrowstyle="->", color=TXT2, lw=1.0))
        ax.text(*self.zr(1090, 22), "beam", color=TXT2, fontsize=9, ha="right")
        gh = ease((u - 0.30) / 0.45)                                  # the hits behind the digis of our event
        for k, _ in self.KINDS:
            z, r, link = self.pts[k]
            sel = self.order_pts[k][:int(len(z) * gh)]
            ax.scatter(*self.zr(z[sel], r[sel]), s=9, c=[self.LINK[int(v)] for v in link[sel]], lw=0, zorder=7)
        card(fig, 0.60, 0.80, ["gas chambers between the plates of the iron yoke", "drift tubes in the barrel: a time",
                               "cathode strip chambers in the endcaps: a share", "RPC and GEM, for the trigger: a strip and a crossing"], "the muon chambers")
        if u > 0.35:
            hs = sum(self.mu[k]["hits"]["signal"] for k in ("DT", "CSC", "RPC", "GEM"))
            counter(fig, 0.60, 0.50, f"{self.mu['total']['hits']:,}", "hits offered by chapter 10 (dots: early, ours, late crossings)")
            counter(fig, 0.60, 0.39, f"{hs}", "of them from the family: no muon, the debris of a leaking shower", COL["signal"])
        if u > 0.6:
            fig.text(0.60, 0.26, "one quarter of CMS, schematic", fontsize=10, color=TXT2)

    def tube(self, fig, ax, u):
        e = self.ex["DT"]
        d_mm = 10 * e["dist_cm"]
        drift = e["dist_cm"] / rel.DT_VDRIFT
        along = e["time"] - rel.DT_OFFSET - 25.0 * e["bx"] - drift
        x0, y0, w, h = -1.60, 0.14, 1.30, 0.40
        ax.add_patch(plt.Rectangle((x0, y0), w, h, facecolor="#141c2b", edgecolor=TXT2, lw=1.2, zorder=2))
        xw, yw = x0 + w / 2, y0 + h / 2
        ax.plot(xw, yw, "o", color=COL["gold"], ms=6, zorder=6)
        ax.text(xw - 0.03, yw + 0.06, "wire", color=COL["gold"], fontsize=10, ha="right")
        ax.annotate("", (x0 + w, y0 - 0.06), (x0, y0 - 0.06), arrowprops=dict(arrowstyle="<->", color=TXT2, lw=1.0))
        ax.text(xw, y0 - 0.10, "one cell: 42 mm wide, 13 mm high, filled with gas", color=TXT2, fontsize=10, ha="center", va="top")
        xm = xw + d_mm / 42.0 * w
        ax.plot([xm - 0.02, xm + 0.02], [y0 - 0.04, y0 + h + 0.10], color="white", lw=2.0, zorder=5)
        ax.text(xm + 0.04, y0 + h + 0.08, "a muon of the crowd", color=TXT, fontsize=10)
        g = min(max((u - 0.05) / 0.55, 0.0), 1.0)                     # the drift, at constant speed
        f = np.linspace(0.08, 0.92, 9)
        xs, ys = xm - 0.02 + 0.04 * (0.04 + f * h) / (h + 0.14), y0 + f * h
        ax.scatter(xs + g * (xw - xs), ys + g * (yw - ys), s=16, color="#ffee66", zorder=7, lw=0)
        ax.annotate("", (xm, y0 + 0.045), (xw, y0 + 0.045), arrowprops=dict(arrowstyle="<->", color="#88aaff", lw=1.0))
        ax.text((xw + xm) / 2, y0 + 0.06, "d", color="#88aaff", fontsize=10, ha="center")
        fig.text(0.04, 0.44, f"d = {d_mm:.1f} mm, drift at 55 µm per ns:  {drift * g:.0f} ns", color=COL["gold"], fontsize=13, weight="bold")
        if u > 0.62:
            fig.text(0.04, 0.385, f"+ 500 ns offset  {25 * e['bx']:+d} ns (bx {e['bx']:+d})  + {along:.0f} ns along the wire  =  {e['time']:.0f} ns", color=TXT, fontsize=11.5)
        if u > 0.72:
            bitline(fig, 0.04, 0.315, f"the digi: count {e['tdc']} =", [e["bits"]], "12 bits; one count is 25/32 ns", fs=12.5)
        if u > 0.85:
            fig.text(0.04, 0.25, f"from the edge of a cell the drift takes {self.mu['DT']['drift_max']:.0f} ns: fifteen bunch crossings.\nThe count does not say which crossing it belongs to",
                     color=TXT2, fontsize=11, va="top")
        D = self.W.D
        a = panel(fig, [0.58, 0.17, 0.38, 0.68], "distance of the hit from the wire [mm]", "time written [ns]", f"the {self.mu['DT']['digis']} drift-tube digis of our event")
        x = np.array([0.0, 21.0])
        for b in BXS:
            a.plot(x, rel.DT_OFFSET + 25.0 * b + x / (10 * rel.DT_VDRIFT), color="#ff5555" if b == 0 else "#39445a", lw=1.4 if b == 0 else 0.7, zorder=1)
        a.text(21.3, rel.DT_OFFSET + 21.0 / (10 * rel.DT_VDRIFT), "ours", color="#ff8888", fontsize=9, va="center")
        a.text(21.3, rel.DT_OFFSET - 300 + 21.0 / (10 * rel.DT_VDRIFT), "bx −12", color=TXT2, fontsize=9, va="center")
        dd, tt, link = 10 * D["mu_DT_dist"], D["mu_DT_tdc"] * rel.DT_TDC_NS, D["mu_DT_link"]
        n = int(len(dd) * ease((u - 0.15) / 0.5))
        sel = self.order_pts["DT"][:n]
        a.scatter(dd[sel], tt[sel], s=22, c=[self.LINK[int(v)] for v in link[sel]], lw=0, zorder=4)
        if u > 0.72:
            a.plot(d_mm, e["tdc"] * rel.DT_TDC_NS, "o", mfc="none", mec=COL["gold"], ms=14, mew=2.0, zorder=5)
        a.set_xlim(0, 25.5); a.set_ylim(150, 1150)
        a.text(0.03, 0.95, "one line per bunch crossing", transform=a.transAxes, color=TXT2, fontsize=9.5, va="top")

    def strips(self, fig, ax, u):
        c = self.ex["CSC"]
        strips = sorted(int(k) for k in c["neighbours"])
        A = np.array([c["neighbours"][str(k)] for k in strips], float)
        ped = rel.CSC_PEDESTAL
        peak = A.max(axis=1) - ped
        fig.text(0.05, 0.865, "five neighbouring strips of one layer, crossed by a muon: eight samples each, 50 ns apart", fontsize=13, color=TXT)
        a = fig.add_axes([0.07, 0.36, 0.42, 0.44], facecolor="#10141d")
        for s_ in a.spines.values():
            s_.set_color(TXT2)
        ncol = int(round(8 * ease(u * 1.6)))
        for i in range(A.shape[0]):
            for k in range(8):
                v = A[i, k] - ped
                on = k < ncol
                a.add_patch(plt.Rectangle((k - 0.5, i - 0.5), 1, 1, facecolor=COL["gold"] if on and v >= 8 else "#10141d", alpha=min(1.0, 0.25 + 0.75 * v / peak.max()) if on and v >= 8 else 1.0,
                                          edgecolor="#2a3142", lw=0.8))
                if on:
                    a.text(k, i, str(int(A[i, k])), ha="center", va="center", fontsize=11, color=BG if v > 0.45 * peak.max() else (TXT if v >= 8 else TXT2), weight="bold" if v >= 8 else "normal")
        a.set_xlim(-0.5, 7.5); a.set_ylim(-0.5, A.shape[0] - 0.5)
        a.set_xticks(range(8)); a.set_xticklabels([str(k + 1) for k in range(8)]); a.set_yticks(range(len(strips))); a.set_yticklabels(strips)
        a.tick_params(colors=TXT2, labelsize=9.5, length=0)
        a.set_xlabel("sample", color=TXT2, fontsize=10); a.set_ylabel("strip", color=TXT2, fontsize=10)
        fig.text(0.07, 0.245, f"12-bit counts on a pedestal of {ped:.0f}; the muon lost {c['de_kev']:.1f} keV in the gas", color=TXT2, fontsize=11)
        if u > 0.5:
            sh = 100 * np.sort(peak)[::-1][:3] / peak.sum()
            fig.text(0.07, 0.195, f"three strips share the charge: {sh[0]:.0f}, {sh[1]:.0f} and {sh[2]:.0f} %", color=COL["gold"], fontsize=12, weight="bold")
        if u > 0.7:
            bitline(fig, 0.07, 0.135, f"the peak, {int(A.max())} =", [rel.bits(int(A.max()), 12)], "12 bits a sample", fs=12.5)
        b = panel(fig, [0.58, 0.17, 0.38, 0.63], "time [ns]", "counts above the pedestal", "the pulse on each strip")
        t = 50.0 * np.arange(8)
        order = np.argsort(peak)
        for i in order:
            if peak[i] < 8:
                continue
            top = peak[i] == peak.max()
            b.plot(t[:max(ncol, 1)], (A[i] - ped)[:max(ncol, 1)], "-o", color=COL["gold"] if top else "#66cc88", lw=2.6 if top else 1.6, ms=7 if top else 5)
            if ncol == 8:
                b.text(t[4] + 12, peak[i] + 0.03 * peak.max(), f"strip {strips[i]}", color=COL["gold"] if top else "#66cc88", fontsize=10)
        b.set_xlim(-15, 365); b.set_ylim(-0.05 * peak.max(), 1.18 * peak.max())

    def stamp(self, fig, ax, u):
        D, mu = self.W.D, self.mu
        a = panel(fig, [0.07, 0.17, 0.44, 0.68], "bunch crossing written in the digi", "digis", "the chambers that only stamp a crossing")
        bins = np.arange(-12.5, 8.5, 1.0)
        bottom = np.zeros(len(bins) - 1)
        g = ease(u * 1.8)
        rpc = np.concatenate([D["mu_RPC_bx"], D["mu_RPC_noise_bx"]]).astype(int)                # the noise strips are digis too
        for lab, v, col in ((f"CSC wire groups: {mu['CSCwire']['digis']}", self.wire_bins, "#66cc88"), (f"GEM strips: {mu['GEM']['digis']}", D["mu_GEM_bx"].astype(int), "#33d6d6"),
                            (f"RPC strips: {mu['RPC']['digis']}", rpc, "#ff9a3c")):
            hh, _ = np.histogram(v, bins)
            a.bar(bins[:-1] + 0.5, hh * g, bottom=bottom * g, width=0.86, color=col, label=lab, lw=0)
            bottom += hh
        a.axvline(0.0, color="#ff5555", lw=1.2)
        a.set_xlim(-12.6, 7.6); a.set_ylim(0, bottom.max() * 1.25); a.set_xticks(range(-12, 8, 2))
        a.legend(facecolor="#10141d", edgecolor=TXT2, labelcolor=TXT, fontsize=10, loc="upper left")
        fig.text(0.57, 0.80, "a wire group of the CSC: sixteen time bins of 25 ns", fontsize=12, color=TXT)
        bitline(fig, 0.57, 0.745, "", [self.ex["CSCwire"]["bits"]], "the 1 is our crossing", fs=12.5)
        if u > 0.25:
            ge = self.ex["GEM"]
            fig.text(0.57, 0.665, f"a GEM strip: number {ge['strip']} of {rel.GEM_STRIPS}, crossing {ge['bx']}", fontsize=12, color=TXT)
            bitline(fig, 0.57, 0.61, "", [ge["bits"]], "nine bits for the strip", fs=12.5)
        if u > 0.45:
            counter(fig, 0.57, 0.49, f"{mu['total']['digis']:,}", f"muon digis from {mu['total']['hits']:,} hits")
        if u > 0.6:
            counter(fig, 0.57, 0.38, f"{mu['CSC']['pedestal_only']:,}", "of them CSC strips at the pedestal: read with their board of sixteen", TXT2)
        if u > 0.75:
            counter(fig, 0.57, 0.27, f"{mu['CSC']['link']['signal']} + {mu['CSCwire']['link']['signal']}", "strips and wire groups with a pulse of the family", COL["signal"])

    def render(self, fig, key, u):
        ax = stage(fig)
        cap = {"chambers": "outside the coil: four kinds of gas chamber, and each writes what it is built for",
               "tube": "a drift tube of the barrel: the time the electrons take to reach the wire is the distance of the particle",
               "strips": "a cathode strip chamber of the endcap: the avalanche at a wire induces charge on the strips beneath it",
               "stamp": "wire groups, GEM and RPC write a strip and a time bin; like every channel, they wait for the trigger"}[key]
        chrome(fig, self.number, self.title, cap, key)
        getattr(self, key)(fig, ax, u)


# ---------------------------------------------------------------------------------------------------- 8 the avatar
class AvatarScene(Scene):
    number, title = 8, "the hits and their digital avatar, side by side"
    ROW = {"pixel": ("a square millimetre of the first pixel layer", "energy loss [keV]", "8-bit count"),
           "crystal": ("81 barrel crystals in the core of our jet", "energy received [GeV]", "sample 6 of 10 [counts]"),
           "tile": ("HCAL channels of one azimuth: tower against depth", "shower energy [GeV]", "QIE11 code, slice 6 of 10")}

    def __init__(self, W):
        super().__init__(W, [("pixel", 0, 1, 10.0), ("crystal", 0, 1, 10.0), ("tile", 0, 1, 11.0)])

    def render(self, fig, key, u):
        stage(fig)
        A, n = self.W.A, self.W.A["numbers"]
        cap = {"pixel": f"{n['pixel_hits']} particles lose {n['pixel_kev']:.0f} keV; {n['pixel_digis_signal']} pixels pass the threshold, each with a whole number",
               "crystal": f"the family left {n['crystal_gev']:.1f} GeV in these crystals; every one has a frame, {n['crystal_visible_signal']} pulses stand out (in colour)",
               "tile": f"{n['tile_gev']:.1f} GeV of shower in {n['tile_cells']} channels; every one has a frame, {n['tile_visible_signal']} pulses stand out (in colour)"}[key]
        chrome(fig, self.number, self.title, cap, key)
        th = av.THEMES["film"]
        fig.text(0.05, 0.865, self.ROW[key][0], fontsize=13, color=TXT)
        g1, g2 = ease((u - 0.22) / 0.18), ease((u - 0.62) / 0.18)
        for c, (stg, title, alpha) in enumerate((("hits", "the hits of the family", 1.0), ("signal", "the avatar: the family alone", g1), ("mixed", "the avatar: with its crowd", g2))):
            ax = fig.add_axes([0.05 + 0.32 * c, 0.19, 0.27, 0.62] if key != "tile" else [0.05 + 0.32 * c, 0.25, 0.27, 0.48])
            av.DRAW[key](ax, A[key], stg, th, title if alpha > 0.05 or c == 0 else "", fs=9.5 if key == "pixel" else 8.0, alpha=max(alpha, 0.0))
            ax.title.set_fontsize(11.5)
            ax.tick_params(labelsize=7.5)
            ax.xaxis.label.set_fontsize(9); ax.yaxis.label.set_fontsize(9)
            if alpha > 0.05 or c == 0:
                fig.text(0.05 + 0.32 * c, 0.105 if key != "tile" else 0.165, self.ROW[key][1 if c == 0 else 2], fontsize=9.5, color=COL["gold"] if c else TXT2)
        gb = ease((u - 0.42) / 0.15)
        if gb > 0.02:
            lab = {"pixel": "in the memory, 8 bits a pixel:", "crystal": "in the memory, gain + count:", "tile": "in the memory, range + step:"}[key]
            fig.text(0.05, 0.072 if key != "tile" else 0.115, lab, fontsize=10.5, color=TXT, va="center", alpha=gb)
            for j, e in enumerate(A["bits"][key]):
                bitline(fig, 0.27 + 0.235 * j, 0.072 if key != "tile" else 0.115, f"{e['value']} =", [g_[0] for g_ in e["groups"]], fs=11.5, alpha=gb)


# ---------------------------------------------------------------------------------------------------- 9 the wait
class ClockScene(Scene):
    number, title = 9, "one clock, and the wait"

    def __init__(self, W):
        super().__init__(W, [("received", 0, 1, 8.0), ("held", 0, 1, 9.0), ("alone", 0, 1, 7.0), ("event", 0, 1, 8.0), ("wait", 0, 1, 10.0)])

    def render(self, fig, key, u):
        ax = stage(fig)
        W = self.W
        Qc = W.Q["clock"]
        k = W.T["takeaway"]
        cap = {"received": "the circle of our jet: what its crystals and tiles received from each of the sixteen bunch crossings",
               "held": "what the frames of our crossing hold of it: the pulse height at sample 6 in the crystals, two slices in the tiles",
               "alone": "what the front ends hold of the family alone; drawn: only the channels that stand out",
               "event": "and with its crowd: from here on, every stop sees only this",
               "wait": "every channel of our crossing sits in a memory on the detector: nothing is written until the first checkpoint says yes"}[key]
        chrome(fig, self.number, self.title, cap, key)
        if key in ("received", "held"):
            ec, hc = np.array(Qc["ecal_bx"]), np.array(Qc["hcal_bx"])
            we, wh = np.array(Qc["w_ecal"]), np.array(Qc["w_hcal"])
            g = ease(u * 1.4)
            if key == "received":
                e_, h_ = ec * g, hc * g
            else:
                e_, h_ = ec * ((1 - g) + g * we), hc * ((1 - g) + g * wh)
            a = panel(fig, [0.07, 0.17, 0.60, 0.68], "bunch crossing", "transverse energy in the circle of our jet [GeV]")
            a.bar(BXS - 0.2, e_, width=0.4, color=COL["ecal"], label="crystals")
            a.bar(BXS + 0.2, h_, width=0.4, color=COL["hcal"], label="HCAL tiles")
            a.axhline(0, color=TXT2, lw=0.8)
            a.set_ylim(0, 16); a.set_xticks(BXS)
            a.legend(facecolor="#10141d", edgecolor=TXT2, labelcolor=TXT, fontsize=10, loc="upper left")
            counter(fig, 0.72, 0.76, f"{k['family_in']:.0f} GeV", "received from the family", COL["signal"])
            counter(fig, 0.72, 0.63, f"{k['crowd_in']:.0f} GeV", "received from the crowd, sixteen crossings", COL["early"])
            if key == "held" and u > 0.5:
                counter(fig, 0.72, 0.47, f"{k['family_held']:.0f} GeV", "of the family in the frames", COL["signal"])
                counter(fig, 0.72, 0.34, f"{k['crowd_held']:.0f} GeV", "of the crowd in the frames", COL["early"])
                counter(fig, 0.72, 0.19, f"{k['received']:.0f} → {k['held']:.0f} GeV", "the transverse momentum of the circle")
        elif key in ("alone", "event"):
            g = ease(u * 1.5) if key == "event" else 0.0
            ax.imshow(W.pages["signal"], extent=(-ASPECT * 0.93, ASPECT * 0.93, -0.86, 0.86), aspect="auto", zorder=1)
            if g > 0:
                ax.imshow(W.pages["mixed"], extent=(-ASPECT * 0.93, ASPECT * 0.93, -0.86, 0.86), aspect="auto", zorder=2, alpha=g)
        else:
            ax.imshow(W.pages["mixed"], extent=(-ASPECT * 0.93, ASPECT * 0.93, -0.86, 0.86), aspect="auto", zorder=1)
            ax.add_patch(plt.Rectangle((-ASPECT, -1), 2 * ASPECT, 2, facecolor=BG, edgecolor="none", alpha=0.86 * ease(u * 3.0), zorder=2))
            t = W.M["totals"]
            fig.text(0.5, 0.80, "our crossing, on the detector, waiting", fontsize=20, color=TXT, ha="center", weight="bold")
            rows = ((f"{t['pixels']:,}", "pixels above the threshold of their chip", "#bfe6ff"), (f"{t['strips_charged']:,}", "strips holding charge, an amplitude each", "#4f8fd9"),
                    (f"{t['calo_frames']:,}", "calorimeter frames, one for every crystal and tile", COL["ecal"]), (f"{t['muon']:,}", "digis of the muon chambers", "#c06a64"))
            for j, (v, lab, col) in enumerate(rows):
                if u > 0.08 + 0.09 * j:
                    fig.text(0.47, 0.68 - 0.085 * j, v, fontsize=19, color=col, ha="right", va="center", weight="bold")
                    fig.text(0.49, 0.68 - 0.085 * j, lab, fontsize=12, color=TXT2, va="center")
            # the memory: 160 cells, our crossing moving towards the end
            pa = fig.add_axes([0.10, 0.20, 0.80, 0.07], facecolor=BG)
            pa.set_xlim(0, 160); pa.set_ylim(0, 1); pa.axis("off")
            pos = int(159 * min(u / 0.85, 1.0))
            pa.bar(np.arange(160) + 0.5, np.ones(160), width=0.8, color=["#39507a"] * 160)
            pa.bar([pos + 0.5], [1.0], width=0.8, color=COL["signal"])
            fig.text(0.10, 0.285, "the memory of a channel: one cell per bunch crossing", fontsize=10.5, color=TXT2)
            fig.text(0.90, 0.285, "4 microseconds", fontsize=10.5, color=TXT2, ha="right")
            if u > 0.6:
                fig.text(0.5, 0.125, "the first checkpoint must answer before our crossing falls off the end", fontsize=14, color=COL["gold"], ha="center", weight="bold")


def build_scenes(W) -> List[Scene]:
    return [RecapScene(W), P5Scene(W), PixelScene(W), StripScene(W), CrystalScene(W), TileScene(W), MuonScene(W), AvatarScene(W), ClockScene(W)]


# ---------------------------------------------------------------------------------------------------- narration
def narration(W) -> Dict[str, str]:
    M, S, Q, T = W.M, W.S, W.Q, W.T
    t, ts = M["tracker"], S["tracker"]
    k = T["takeaway"]
    F, H = Q["ecal_frame"], Q["hcal_frame"]
    eb = M["ecal"]["EB"]
    early1 = Q["strip"]["early_bx1"]
    n = W.A["numbers"]
    tot, tots = M["totals"], S["totals"]
    we = dict(zip([int(b) for b in BXS], Q["clock"]["w_ecal"]))
    lines = {
        "recap_hits": "Stop eleven. This is where the last stop ended: our event inside the detector, as Geant4 left it. "
                      "Every dot is a hit: energy that a particle of our family lost in silicon, in a crystal, or in a tile.",
        "recap_numbers": f"{K(S['mix']['trk_hits'])} hits in the tracker, and {K(S['mix']['cal_hits'])} deposits in the calorimeters. But these are energies, and no detector reads energy. "
                         "A detector collects charge, and holds whole numbers. This stop is that translation. The numbers of one channel are called a digi: the digital avatar of the hit.",
        "p5_cavern": "First: where does this happen? CMS stands in a cavern, one hundred metres under the village of Cessy, at Point 5 of the Large Hadron Collider.",
        "p5_frontend": "The first electronics sit on the detector itself, right next to the sensors. They are called the front end. They turn charge into numbers, forty million times a second. "
                       "This stop is the front end, and nothing else.",
        "p5_memory": "The front end cannot send all of it out. So every channel keeps its numbers in a memory, one cell for every bunch crossing, and waits. "
                     "Meanwhile a coarse copy of the calorimeters and the muon chambers goes to the level one trigger, which has four microseconds to say yes or no.",
        "p5_fed": "Only on a yes do the numbers of that crossing leave, on optical fibres, through seven metres of concrete, to the service cavern. "
                  "There, several hundred boards called front-end drivers, or FEDs, decide what is worth writing. That is the next stop.",
        "p5_surface": "And later still, the surface: the high-level trigger, and the computing centre of CERN. "
                      "Today we stay on the detector. Let us look at one sensor of each kind.",
        "pixel_module": "The pixel detector. This is one of its eighteen hundred modules: a piece of silicon the size of a stick of chewing gum, with sixty-six thousand pixels. "
                        "Every pixel is soldered to its own cell of a readout chip, with an amplifier, a threshold, and a memory. Let us cut through the sensor.",
        "pixel_track": f"Watch one particle of our family cross it. "
                       f"For every three point six electron volts it loses, it frees one electron and one hole: about {K(Q['pixel']['q_perp'])} pairs.",
        "pixel_drift": "The electric field pulls the electrons to the pixels. The magnetic field pushes them sideways on the way, by the Lorentz angle, "
                       "so the charge is shared by neighbouring pixels.",
        "pixel_count": f"A pixel that collects more than sixteen hundred electrons keeps its address and an eight-bit count: a whole number from zero to two hundred and fifty-five. "
                       f"A pixel below the threshold keeps nothing. This is the only cut that the detector makes before the trigger has answered. "
                       f"The family alone gives {K(ts['pixels']['link']['signal'])} pixels. And the pixels listen for one bunch crossing only.",
        "strip_module": "The strip tracker is the same silicon, cut into long strips. This module has seven hundred and sixty-eight of them, twelve centimetres long, read by six chips at one end. "
                        "A long strip is a large capacitor, and that means noise. The cure is patience: an amplifier that averages for a longer time. "
                        "And the chip has no threshold at all: it keeps every strip.",
        "strip_pulse": "So the strips are slow. Their amplifier answers with a pulse fifty nanoseconds long, while the collider sends a new crossing every twenty-five.",
        "strip_deco": "So the chip stores three samples of the pulse and adds them with weights. This is called deconvolution. It makes the pulse as short as the clock.",
        "strip_window": f"Not quite as short. A hit of the crossing before ours is still read at twelve percent of its height. "
                        f"In our event {K(t['strips']['charged'])} strips hold some charge. {K(t['strips']['clear'])} of them stand clearly above their noise: "
                        f"{K(early1)} for the crossing before ours, and {K(t['strips']['clear_by']['intime'])} for our own.",
        "crystal_light": f"Now a crystal of our jet: twenty-three centimetres of lead tungstate, as heavy as steel and as clear as glass. The family left {F['e_in']['signal']:.1f} GeV in it. The light becomes photoelectrons, "
                         "two thousand two hundred and fifty for every GeV. After years of radiation, this crystal gives two thirds of the light it once gave.",
        "crystal_samples": "The pulse rises in fifty nanoseconds and falls slowly. The clock takes ten samples of it, twenty-five nanoseconds apart, with the peak in the sixth.",
        "crystal_counts": f"Each sample is rounded to a count of thirty-four MeV, on a pedestal of two hundred counts. The pedestal is simply the reading of an empty channel, "
                          f"set above zero so that the noise can swing below it. These ten numbers are the digi of the crystal. "
                          f"Each of them is fourteen bits: two for the gain, twelve for the count. "
                          f"The sixth sample alone says {F['e_soi']:.1f} GeV.",
        "crystal_train": f"But a pulse lasts longer than ten crossings. So the sixth sample still holds {100 * we[-1]:.0f} percent of a pulse from the crossing before ours, and {100 * we[-4]:.0f} percent of one from four crossings ago. "
                         f"The barrel received {K(sum(eb['e_in'].values()))} GeV in all, and only {eb['e_in']['signal']:.0f} of them from the family. "
                         f"Its frames hold {K(sum(eb['e_soi'].values()))}. Every crystal has a frame. None is thrown away here.",
        "tile_tower": "Behind the crystals, the hadron calorimeter: plates of brass, five centimetres thick, with thin tiles of plastic scintillator between them. "
                      "The shower grows in the brass, which nobody reads. A fibre in each tile carries its light out of the calorimeter.",
        "tile_sipm": f"The fibres end on a silicon photomultiplier: thousands of tiny cells, and each photon fires one of them. That makes forty photoelectrons for every GeV. "
                     f"Heat fires cells too: these dark counts are the noise of the calorimeter.",
        "tile_slices": "The light of a tile takes fifty nanoseconds to arrive. The electronics integrate it in slices of twenty-five. "
                       "Two thirds fall in the slice of our crossing, a quarter in the next.",
        "tile_code": "Each slice becomes an eight-bit code, with small steps for small charges and large steps for large ones, like a number written with an exponent: "
                     "two bits for the range, six for the step. Ten codes are the digi of the tile.",
        "muon_chambers": f"One kind of detector is left: the muon chambers, outside the coil, between the plates of the iron. They are filled with gas, not silicon. "
                         f"No muon of our family reaches them: its {sum(M['muon'][c]['hits']['signal'] for c in ('DT', 'CSC', 'RPC', 'GEM'))} hits are the debris of a shower that leaked out of the endcap. "
                         f"With the crowd, the chambers receive {K(M['muon']['total']['hits'])} hits.",
        "muon_tube": "In the barrel, a drift tube: a cell four centimetres wide, with a wire in the middle. The electrons drift to the wire at a constant speed, "
                     "so the time of the pulse measures the distance of the particle. The digi is that time, as a count of twelve bits. "
                     "But a drift can take fifteen bunch crossings, and the count does not say which crossing it belongs to.",
        "muon_strips": "In the endcaps, a cathode strip chamber. The avalanche at a wire induces charge on the strips beneath it, and three strips share it. "
                       "Each strip is sampled eight times, fifty nanoseconds apart. From the shares, the position follows to a fraction of a strip.",
        "muon_stamp": f"The wires of the same chambers, and the fast chambers built for the trigger, write least of all: a strip, and a bunch crossing. "
                      f"In all, {K(M['muon']['total']['digis'])} muon digis, most of them empty strips that are read along with a neighbour. They wait in a memory too.",
        "avatar_pixel": f"Now put the hits and their avatar side by side. A square millimetre of the first pixel layer, inside our jet. On the left, {n['pixel_hits']} particles of the family, "
                        f"and the energy each one lost. In the middle, what the chip holds: {n['pixel_digis_signal']} pixels, each with a whole number. On the right, the same with the crowd. "
                        f"And below, three of the numbers as the memory keeps them: bits.",
        "avatar_crystal": f"Eighty-one crystals in the core of our jet. The family left energy in every one, and every one has its frame. "
                          f"In {n['crystal_visible_signal']} of them a pulse stands out: they hold {n['crystal_gev_visible_signal']:.0f} of its {n['crystal_gev']:.0f} GeV. "
                          f"The others sit near the pedestal of two hundred, some a little below it.",
        "avatar_tile": f"And the tiles behind them, tower by tower and depth by depth. {n['tile_cells']} channels, {n['tile_visible_signal']} pulses that stand out. "
                       f"Add the crowd, and only {n['tile_visible_mixed']} still do. The numbers move. But nothing in them says who moved them.",
        "clock_received": f"Now the whole circle of our jet, on one clock. Its crystals and tiles received {k['family_in']:.0f} GeV from the family, "
                          f"and {k['crowd_in']:.0f} from the crowd of sixteen bunch crossings.",
        "clock_held": f"This is what the frames of our crossing hold of it. In the crystals the early crossings fade slowly. In the tiles they have almost left. "
                      f"Of the {k['crowd_in']:.0f} GeV of the crowd, {k['crowd_held']:.0f} are still there.",
        "clock_alone": f"And this is the event as the front ends hold it. The family alone: {K(tots['pixels'])} pixels, charge on {K(tots['strips_charged'])} strips, "
                       f"and a frame for every crystal and every tile. The page shows only what stands out.",
        "clock_event": f"With its crowd: {K(tot['pixels'])} pixels, and charge on {K(tot['strips_charged'])} strips. Of what stands out in the tracker, the family owns {100 * T['signal_share']:.0f} percent.",
        "clock_wait": "Energy has become numbers, and the numbers are bits. Nothing in them says whose they are. And nothing has been written. "
                      "Every channel sits in its memory, on the detector, for four microseconds.",
        "outro": "Whether our family leaves the cavern at all is decided at the next stop: the first checkpoint.",
    }
    return lines


_LAST: Dict[int, Tuple[int, float]] = {}


def draw(fig, sc, k, t):
    key = (sc.number, round(float(k), 3))
    if _LAST.get(id(fig)) != key:
        sc.draw(fig, k)
        _LAST[id(fig)] = key


STILLS = [(1, "numbers", 1.0), (2, "memory", 1.0), (3, "count", 1.0), (4, "window", 1.0), (5, "counts", 1.0), (5, "train", 1.0), (6, "code", 1.0), (7, "strips", 1.0),
          (9, "held", 1.0), (9, "wait", 1.0)]


def write_stills(scenes, out: Path, dpi: int = 85, quality: int = 88):
    """Ten key frames of the film on one page, stored as a JPEG inside the PDF."""
    from PIL import Image
    by = {sc.number: sc for sc in scenes}
    imgs = []
    fig = plt.figure(figsize=FIGSIZE, dpi=dpi)
    for number, key, u in STILLS:
        sc = by[number]
        _, k0, k1, _, _ = [s for s in sc.seg if s[0] == key][0]
        sc.draw(fig, k0 + (k1 - 1 - k0) * u)
        fig.canvas.draw()
        imgs.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    plt.close(fig)
    h, w = imgs[0].shape[:2]
    gap = 8
    rows = (len(imgs) + 1) // 2
    page = np.full((rows * h + (rows + 1) * gap, 2 * w + 3 * gap, 3), 255, np.uint8)
    for i, im in enumerate(imgs):
        y, x = gap + (i // 2) * (h + gap), gap + (i % 2) * (w + gap)
        page[y:y + h, x:x + w] = im
    Image.fromarray(page).save(out, "PDF", resolution=170.0, quality=quality)
    print(f"{out} written ({len(imgs)} key frames, {out.stat().st_size / 1e6:.2f} MB)")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-o", "--output", type=Path, default=HERE / "animate_standalone_DIGI.mp4")
    p.add_argument("--scene", default="all", help="all, or numbers like 1,4")
    p.add_argument("--fps", type=int, default=24)
    p.add_argument("--dpi", type=int, default=150)
    p.add_argument("--step", type=int, default=1)
    p.add_argument("--fast", action="store_true", help="a preview: every fourth frame at 60 dpi")
    p.add_argument("--stills", type=Path, default=None)
    p.add_argument("--no-video", action="store_true")
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--cache-dir", type=Path, default=REPO / "build" / "narration" / "DIGI")
    snd.add_narration_args(p)
    args = p.parse_args()
    if args.fast:
        args.step, args.dpi = max(args.step, 4), min(args.dpi, 60)
    snd.narration_defaults(args)
    W = World()
    lines = narration(W)
    if args.print_script:
        snd.print_script(lines)
        return
    scenes = build_scenes(W)
    if args.stills is not None:
        write_stills(scenes, args.stills)
    if args.no_video:
        return
    if args.scene != "all":
        want = {int(s) for s in args.scene.split(",")}
        scenes = [sc for sc in scenes if sc.number in want]
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None and not args.no_narration:
        sys.exit("ffmpeg not found on PATH (needed for the narration clips)")
    clips = snd.load_narration(lines, args, args.cache_dir, ffmpeg) if ffmpeg else {}
    film = snd.Film(scenes, snd.clip_lengths(clips), SCENE_NAMES, slow_max=4.0)
    print(f"film: {film.describe()}")
    audio = None
    tmp = tempfile.TemporaryDirectory(prefix="jitjet_digi_")
    if ffmpeg and clips:
        audio = Path(tmp.name) / "soundtrack.wav"
        snd.mix_audio(film.duration, film.voice_at, clips, None, args.music_db, audio)       # the voice alone: no music
        snd.write_srt(film.voice_at, clips, lines, args.output.with_suffix(".srt"))
    snd.render_video(film, args.output, args.fps / args.step, args.dpi, audio, draw, FIGSIZE, "b bbar event digitised: the hits become counts that wait", jobs=args.jobs)
    print(f"wrote {args.output} ({film.duration:.1f} s)")


if __name__ == "__main__":
    main()
