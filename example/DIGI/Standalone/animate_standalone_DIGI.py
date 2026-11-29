#!/usr/bin/env python3
"""The film of chapter 11: the hits become what the electronics write.

Six scenes, narrated, no music. Every curve is a pulse shape or a formula of the release (release_DIGI.py) and every
number is our event (standalone_DIGI_*.json, plot_theory_DIGI.json, ../digis_*.npz):

  1 the pixel     a particle crosses a sensor: electron-hole pairs, the drift at the Lorentz angle, charge per
                  pixel against the threshold, the count
  2 the strip     the pulse of the APV25, made short by deconvolution; the clock of the collider; which bunch
                  crossings the strips of our event were written for
  3 the crystal   light into photoelectrons, the pulse, ten samples 25 ns apart, the counts of the hottest crystal
                  of our jet
  4 the filter    sixteen crossings under one pulse; weights that sum to zero; the selective readout of the barrel
  5 the tile      a SiPM with its dark counts, the pulse in slices of 25 ns, the code of the QIE11, the hottest tile
  6 the clock     what the circle of our jet received from each bunch crossing and what the electronics read back;
                  then the event, the family alone and with its crowd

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

sys.path.insert(0, str(HERE.parent.parent))
import soundtrack as snd  # noqa: E402

sim = dg.sim
FIGSIZE = (12.8, 7.2)
ASPECT = 16 / 9
BG = "#0b0e14"
TXT, TXT2 = "#e8eaf0", "#aab2c0"
COL = {"signal": "#ff5555", "intime": "#6699ff", "early": "#cccc33", "late": "#ff9999", "noise": "#888888", "ecal": "#33cc66", "hcal": "#ff6644",
       "gold": "#ffcc33", "si": "#26364f"}
SCENE_NAMES = {1: "pixel", 2: "strip", 3: "crystal", 4: "filter", 5: "tile", 6: "clock"}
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
        self.rng = np.random.default_rng(3)
        # the barrel map of scene 4
        code = self.D["EB_code"] % sim.CODE
        self.eb_ie, self.eb_ip = code // 360, code % 360
        self.eb_written = self.D["EB_written"]
        self.eb_full = self.D["EB_full"][self.D["EB_tt"]]
        self.eb_amp = np.clip(self.D["EB_a_zs"], 0, None)


def stage(fig):
    fig.clf()
    fig.patch.set_facecolor(BG)
    ax = fig.add_axes([0, 0, 1, 1], facecolor=BG)
    ax.set_xlim(-ASPECT, ASPECT); ax.set_ylim(-1, 1); ax.axis("off")
    ax.add_patch(plt.Rectangle((-ASPECT, -1), 2 * ASPECT, 2, facecolor=BG, edgecolor="none", zorder=-5))
    return ax


def chrome(fig, number, title, caption=None):
    fig.text(0.015, 0.955, f"Scene {number}: {title}", fontsize=15, weight="bold", color=TXT, va="center")
    fig.text(0.985, 0.955, "the digitisers of CMSSW in NumPy (standalone_DIGI.py)", fontsize=9.5, color=TXT2, ha="right", va="center")
    if caption:
        fig.text(0.015, 0.03, caption, fontsize=11, color=TXT, va="bottom")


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


# ---------------------------------------------------------------------------------------------------- 1 the pixel
class PixelScene(Scene):
    number, title = 1, "a pixel: from energy to charge to a count"

    def __init__(self, W):
        super().__init__(W, [("track", 0, 1, 6.0), ("drift", 0, 1, 6.0), ("count", 0, 1, 7.0)])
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

    def render(self, fig, key, u):
        ax = stage(fig)
        i = self.order(key)
        cap = {"track": "one electron-hole pair for every 3.61 eV the particle loses",
               "drift": "the electrons drift to the pixels, pushed sideways by the magnetic field: the Lorentz angle",
               "count": "a pixel above 1600 electrons is written, with an 8-bit count"}[key]
        chrome(fig, self.number, self.title, cap)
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
            a.set_ylim(0, max(share) * 1.3); a.set_xticks(range(1, 6)); a.set_xticklabels([f"pixel {j}" for j in range(1, 6)], color=TXT2, fontsize=8.5)
            if u > 0.55:
                for j, s in enumerate(share):
                    if s >= 1600:
                        a.text(j + 1, s + max(share) * 0.04, f"count {int(rel.pixel_adc(s))}", color=TXT, fontsize=11, ha="center", weight="bold")
            t = self.W.S["tracker"]
            counter(fig, 0.60, 0.07, f"{t['pixels']['link']['signal']:,}", f"pixels written for the {t['pixels']['in_window_by']['signal']:,} pixel hits of the family", COL["gold"])


# ---------------------------------------------------------------------------------------------------- 2 the strip
class StripScene(Scene):
    number, title = 2, "a strip: a pulse longer than the clock"

    def __init__(self, W):
        super().__init__(W, [("pulse", 0, 1, 7.0), ("deco", 0, 1, 7.0), ("window", 0, 1, 9.0)])
        self.t = np.linspace(-60, 150, 600)

    def render(self, fig, key, u):
        stage(fig)
        cap = {"pulse": "the amplifier of a strip answers with a pulse 50 nanoseconds long; the collider sends a crossing every 25",
               "deco": "deconvolution: three samples, weighted and added, make the pulse as short as the clock",
               "window": "a hit of the crossing before ours is read at 12 % of its height, one of the crossing after at 7 %"}[key]
        chrome(fig, self.number, self.title, cap)
        i = self.order(key)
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
            cnt = np.array([eb.get(int(x), 0) if x < 0 else (tr["strips"]["link"]["intime"] if x == 0 else lb.get(int(x), 0)) for x in BXS], float)
            b = panel(fig, [0.65, 0.17, 0.32, 0.68], "bunch crossing of the hit", "", "strips written, by bunch crossing")
            g = ease((u - 0.25) / 0.5)
            col = [COL["early"] if x < 0 else (COL["intime"] if x == 0 else COL["late"]) for x in BXS]
            b.bar(BXS, np.maximum(cnt, 1.0) ** g, color=col, width=0.8)
            b.set_yscale("log"); b.set_ylim(1, 2e6); b.set_xticks(BXS[::3])
            if g > 0.95:
                for x, v in zip(BXS, cnt):
                    if x in (-2, -1, 0, 1):
                        b.text(x, v * 1.4, K(v), color=TXT, fontsize=9, ha="center")


# ---------------------------------------------------------------------------------------------------- 3 the crystal
class CrystalScene(Scene):
    number, title = 3, "a crystal: light, a pulse, ten samples"

    def __init__(self, W):
        super().__init__(W, [("light", 0, 1, 7.0), ("samples", 0, 1, 7.0), ("counts", 0, 1, 8.0)])
        self.F = W.Q["ecal_frame"]
        self.rng = np.random.default_rng(11)
        self.px = self.rng.random((300, 2))

    def render(self, fig, key, u):
        ax = stage(fig)
        F = self.F
        e = F["e_in"]["signal"]
        cap = {"light": "the shower makes light; the photodiode turns it into photoelectrons, 2250 for every GeV",
               "samples": "the pulse rises in 50 nanoseconds and falls slowly; the clock takes ten samples of it",
               "counts": "each sample is rounded to a count of 34 MeV, on a pedestal of 200 counts, with noise"}[key]
        chrome(fig, self.number, self.title, cap)
        i = self.order(key)
        # the crystal
        xs = np.array([-1.62, -0.62, -0.62, -1.62]); ys = np.array([0.10, 0.14, -0.14, -0.10]) + 0.25
        ax.fill(xs, ys, color="#1d3b33", ec=COL["ecal"], lw=1.5, zorder=2)
        ax.add_patch(plt.Rectangle((-0.62, 0.17), 0.06, 0.16, facecolor=COL["gold"], edgecolor="none", zorder=3))
        ax.text(-1.12, 0.47, "lead tungstate crystal, 23 cm", color=TXT2, fontsize=10, ha="center")
        ax.text(-0.52, 0.25, "photodiode", color=COL["gold"], fontsize=9.5, va="center")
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
            fig.text(0.04, 0.24, f"read back: {F['a_zs']:.0f} counts = {F['e_read']:.2f} GeV", color=COL["ecal"], fontsize=13, weight="bold")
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


# ---------------------------------------------------------------------------------------------------- 4 the filter
class FilterScene(Scene):
    number, title = 4, "the filter that forgets the past, and what is written"

    def __init__(self, W):
        super().__init__(W, [("train", 0, 1, 8.0), ("weights", 0, 1, 9.0), ("readout", 0, 1, 9.0)])

    def render(self, fig, key, u):
        stage(fig)
        cap = {"train": "a crystal still carries the pulses of the crossings before ours: sixteen crossings lie under one frame",
               "weights": "weights that add up to zero: a steady crowd cancels, only what changes in our crossing is left",
               "readout": "the towers flagged by the trigger primitives are read in full; elsewhere a crystal must pass the threshold"}[key]
        chrome(fig, self.number, self.title, cap)
        W = self.W
        if key in ("train", "weights"):
            a = panel(fig, [0.07, 0.17, 0.52, 0.68], "sample", "pulse height", "one crystal, the same energy in every crossing")
            t = np.linspace(-130, 110, 500)
            x = t / 25.0 + 6.0
            nb = int(round(16 * ease(u * 1.4))) if key == "train" else 16
            tot = np.zeros_like(t)
            for j, b in enumerate(BXS[:nb] if key == "train" else BXS):
                y = rel.ecal_shape("EB", t - 25.0 * b)
                tot += y
                a.plot(x, y, color=COL["signal"] if b == 0 else (COL["early"] if b < 0 else COL["late"]), lw=1.8 if b == 0 else 0.9, alpha=1.0 if b == 0 else 0.7)
            a.plot(x, tot, color="white", lw=2.6)
            a.set_xlim(0.8, 10.4); a.set_ylim(-0.7 if key == "weights" else 0, 4.4); a.set_xticks(range(1, 11))
            a.text(1.0, 4.1, "white: the sum the electronics see", color=TXT, fontsize=10.5)
            if key == "weights":
                wts = rel.ECAL_TP_W
                g = ease(u * 2.0)
                a.bar(np.arange(3, 8), wts * g, color=["#ff6666" if w_ < 0 else "#66dd88" for w_ in wts], width=0.5, alpha=0.9, zorder=5)
                for j, w_ in enumerate(wts):
                    a.text(3 + j, w_ * g + (0.08 if w_ > 0 else -0.16), f"{w_:+.2f}", color=TXT, fontsize=10, ha="center", zorder=6)
                b = panel(fig, [0.66, 0.17, 0.31, 0.68], "bunch crossing of the pulse", "", "what the filter returns")
                r = W.Q["filter"]["tp"]
                vals = np.array([r[str(int(v))] for v in BXS])
                g2 = ease((u - 0.3) / 0.4)
                b.bar(BXS, vals * g2, color=[COL["early"] if v < 0 else (COL["signal"] if v == 0 else COL["late"]) for v in BXS], width=0.8)
                b.axhline(0, color=TXT2, lw=0.8); b.set_ylim(-0.7, 1.15); b.set_xticks(BXS[::3])
                if u > 0.75:
                    b.text(-12.3, 0.95, f"early: {W.Q['filter']['tp_early']:+.2f}\nlate: {W.Q['filter']['tp_late']:+.2f}\nall sixteen: {1 + W.Q['filter']['tp_early'] + W.Q['filter']['tp_late']:.2f}",
                           color=TXT, fontsize=11, va="top")
            else:
                fig.text(0.66, 0.70, "the pulse of one crossing lasts\nmore than ten", color=TXT, fontsize=13)
                fig.text(0.66, 0.52, f"barrel crystals of our event received\n{sum(W.M['ecal']['EB']['e_in'].values()):,.0f} GeV:\n{W.M['ecal']['EB']['e_in']['signal']:.0f} from the family,\n"
                         f"{W.M['ecal']['EB']['e_in']['intime']:.0f} from its own crossing,\n{W.M['ecal']['EB']['e_in']['early'] + W.M['ecal']['EB']['e_in']['late']:,.0f} from the fifteen others", color=TXT2, fontsize=12, va="top")
        else:
            a = panel(fig, [0.07, 0.17, 0.62, 0.68], "crystal index along the beam (η)", "crystal index around the beam (φ)", "the barrel: 61 200 crystals")
            a.grid(False)
            g = ease(u * 1.5)
            m = W.eb_written
            a.scatter(W.eb_ie[m & W.eb_full], W.eb_ip[m & W.eb_full], s=5, color=COL["gold"], lw=0, marker="s", alpha=g)
            mz = m & ~W.eb_full
            a.scatter(W.eb_ie[mz], W.eb_ip[mz], s=10, color=COL["ecal"], lw=0, marker="s", alpha=g)
            a.set_xlim(-1, 171); a.set_ylim(-1, 361)
            r = W.M["ecal"]["EB"]
            counter(fig, 0.74, 0.76, f"{r['tp_n']}", "towers of 25 crystals send a primitive")
            counter(fig, 0.74, 0.64, f"{r['towers_full']}", "towers read in full (gold)", COL["gold"])
            counter(fig, 0.74, 0.52, f"{r['frames_zs']}", "crystals pass the threshold (green)", COL["ecal"])
            counter(fig, 0.74, 0.40, f"{r['frames']:,} of 61 200", "frames written")
            f = W.M["jet"]["ecal"]
            counter(fig, 0.74, 0.26, f"{f['et_lost_signal']:.0f} GeV", f"of the family's {f['et_read'][0]:.0f} GeV in the circle\nof our jet are in frames not written", COL["signal"])


# ---------------------------------------------------------------------------------------------------- 5 the tile
class TileScene(Scene):
    number, title = 5, "a tile of the HCAL: a SiPM and a code"

    def __init__(self, W):
        super().__init__(W, [("sipm", 0, 1, 8.0), ("slices", 0, 1, 7.0), ("code", 0, 1, 8.0)])
        self.F = W.Q["hcal_frame"]
        rng = np.random.default_rng(5)
        self.n = 40
        self.order_sig = rng.permutation(self.n * self.n)
        self.dark = [rng.choice(self.n * self.n, 9, replace=False) for _ in range(40)]

    def render(self, fig, key, u):
        ax = stage(fig)
        F = self.F
        nm = F["det"]
        r = self.W.M["hcal"][nm]
        cap = {"sipm": "a silicon photomultiplier: thousands of tiny cells; one photon fires one cell, and heat fires cells too",
               "slices": "the light of a tile takes fifty nanoseconds; the electronics add it up in slices of twenty-five",
               "code": "the charge of a slice is written as an 8-bit code whose steps grow with the charge"}[key]
        chrome(fig, self.number, self.title, cap)
        i = self.order(key)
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
        ax.text(x0, y0 - 0.07, f"yellow: {pe_sig} cells fired by light in one slice   red: dark counts, {r['dark_pe_per_slice']:.1f} per slice", color=TXT2, fontsize=10)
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
                fig.text(0.42, 0.86, f"two slices → {F['e_read']:.2f} GeV read back", color=COL["hcal"], fontsize=13, weight="bold")


# ---------------------------------------------------------------------------------------------------- 6 the clock
class ClockScene(Scene):
    number, title = 6, "one clock: what the electronics keep of the crowd"

    def __init__(self, W):
        super().__init__(W, [("received", 0, 1, 8.0), ("read", 0, 1, 9.0), ("alone", 0, 1, 6.0), ("event", 0, 1, 8.0)])

    def render(self, fig, key, u):
        ax = stage(fig)
        W = self.W
        Qc = W.Q["clock"]
        k = W.T["takeaway"]
        cap = {"received": "the circle of our jet: what its crystals and tiles received from each of the sixteen bunch crossings",
               "read": "what the electronics read back: the early crossings count negative in the crystals and almost nothing in the tiles",
               "alone": "the event as the detector writes it: first the family alone",
               "event": "and with its crowd: from here on, every stop sees only this"}[key]
        chrome(fig, self.number, self.title, cap)
        if key in ("received", "read"):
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
            a.set_ylim(-8, 16); a.set_xticks(BXS)
            a.legend(facecolor="#10141d", edgecolor=TXT2, labelcolor=TXT, fontsize=10, loc="upper left")
            counter(fig, 0.72, 0.76, f"{k['family_in']:.0f} GeV", "received from the family", COL["signal"])
            counter(fig, 0.72, 0.63, f"{k['crowd_in']:.0f} GeV", "received from the crowd, sixteen crossings", COL["early"])
            if key == "read" and u > 0.5:
                counter(fig, 0.72, 0.47, f"{k['family_read']:.0f} GeV", "of the family read back", COL["signal"])
                counter(fig, 0.72, 0.34, f"{k['crowd_read']:.0f} GeV", "of the crowd read back", COL["early"])
                counter(fig, 0.72, 0.19, f"{k['received']:.0f} → {k['read']:.0f} GeV", "the transverse momentum of the circle")
        else:
            g = ease(u * 1.5) if key == "event" else 0.0
            ax.imshow(W.pages["signal"], extent=(-ASPECT * 0.93, ASPECT * 0.93, -0.86, 0.86), aspect="auto", zorder=1)
            if g > 0:
                ax.imshow(W.pages["mixed"], extent=(-ASPECT * 0.93, ASPECT * 0.93, -0.86, 0.86), aspect="auto", zorder=2, alpha=g)


def build_scenes(W) -> List[Scene]:
    return [PixelScene(W), StripScene(W), CrystalScene(W), FilterScene(W), TileScene(W), ClockScene(W)]


# ---------------------------------------------------------------------------------------------------- narration
def narration(W) -> Dict[str, str]:
    M, S, Q, T = W.M, W.S, W.Q, W.T
    t, ts = M["tracker"], S["tracker"]
    k = T["takeaway"]
    F, H = Q["ecal_frame"], Q["hcal_frame"]
    eb = M["ecal"]["EB"]
    early1 = Q["strip"]["early_bx1"]
    lines = {
        "pixel_track": f"Stop eleven. The last stop left energy in the detector. But no detector reads energy. Watch one particle of our family cross a pixel sensor. "
                       f"For every three point six electron volts it loses, it frees one electron and one hole: about {K(Q['pixel']['q_perp'])} pairs.",
        "pixel_drift": "The electric field pulls the electrons to the pixels. The magnetic field pushes them sideways on the way, by the Lorentz angle, "
                       "so the charge is shared by neighbouring pixels.",
        "pixel_count": f"A pixel that collects more than sixteen hundred electrons is written, as an address and an eight-bit count. "
                       f"That is a digi. The family alone gives {K(ts['pixels']['link']['signal'])} of them. And the pixels listen for one bunch crossing only.",
        "strip_pulse": "The strips are slower. Their amplifier answers with a pulse fifty nanoseconds long, while the collider sends a new crossing every twenty-five.",
        "strip_deco": "So the chip stores three samples of the pulse and adds them with weights. This is called deconvolution. It makes the pulse as short as the clock.",
        "strip_window": f"Not quite as short. A hit of the crossing before ours is still read at twelve percent of its height. "
                        f"In our event, {K(early1)} strips are written for the crossing before ours, and {K(t['strips']['link']['intime'])} for our own.",
        "crystal_light": f"Now a crystal of our jet. The family left {F['e_in']['signal']:.1f} GeV in it. The light becomes photoelectrons, "
                         "two thousand two hundred and fifty for every GeV. After years of radiation, this crystal gives two thirds of the light it once gave.",
        "crystal_samples": "The pulse rises in fifty nanoseconds and falls slowly. The clock takes ten samples of it, twenty-five nanoseconds apart, with the peak in the sixth.",
        "crystal_counts": f"Each sample is rounded to a count of thirty-four MeV, on a pedestal of two hundred counts, with noise. These ten numbers are the digi of the crystal. "
                          f"Read back, they say {F['e_read']:.1f} GeV.",
        "filter_train": f"But a pulse lasts longer than ten crossings. So every crystal carries the crossings before ours. The barrel received {K(sum(eb['e_in'].values()))} GeV in all, "
                        f"and only {eb['e_in']['signal']:.0f} of them from the family.",
        "filter_weights": "The electronics answer with weights that add up to zero. Early samples count negative, late ones positive. "
                          "A crowd that is the same in every crossing cancels, to six percent of one crossing.",
        "filter_readout": f"Then most crystals are not written at all. A tower is read in full only if its trigger primitive is large. Elsewhere a crystal must pass a threshold. "
                          f"Of sixty-one thousand barrel crystals, {K(eb['frames'])} are written.",
        "tile_sipm": f"Behind the crystals, the tiles of the hadron calorimeter. Their light goes to a silicon photomultiplier, forty photoelectrons for every GeV. "
                     f"Heat fires its cells too: these dark counts are the noise of the calorimeter.",
        "tile_slices": "The light of a tile takes fifty nanoseconds to arrive. The electronics integrate it in slices of twenty-five. "
                       "Two thirds fall in the slice of our crossing, a quarter in the next.",
        "tile_code": "Each slice is written as an eight-bit code, with small steps for small charges and large steps for large ones. Ten codes are the digi of the tile.",
        "clock_received": f"Now the whole circle of our jet, on one clock. Its crystals and tiles received {k['family_in']:.0f} GeV from the family, "
                          f"and {k['crowd_in']:.0f} from the crowd of sixteen bunch crossings.",
        "clock_read": f"This is what the electronics read back. In the crystals the early crossings count negative. In the tiles they have almost left. "
                      f"Of the {k['crowd_in']:.0f} GeV of the crowd, {k['crowd_read']:.0f} remain.",
        "clock_alone": f"And this is the event as the detector writes it. The family alone: {K(S['totals']['digis'])} digis, "
                       f"and {K(ts['total']['noise'])} of them are strips that nobody crossed.",
        "clock_event": f"With its crowd: {K(M['totals']['digis'])} digis. In the tracker the family owns {100 * T['signal_share']:.0f} percent of them.",
        "outro": "Energy has become numbers. Nothing in them says whose they are. The next stop reads these numbers in a hurry: the first checkpoint.",
    }
    return lines


_LAST: Dict[int, Tuple[int, float]] = {}


def draw(fig, sc, k, t):
    key = (sc.number, round(float(k), 3))
    if _LAST.get(id(fig)) != key:
        sc.draw(fig, k)
        _LAST[id(fig)] = key


STILLS = [(1, "count", 1.0), (2, "window", 1.0), (3, "counts", 1.0), (4, "weights", 1.0), (4, "readout", 1.0), (5, "code", 1.0), (6, "read", 1.0), (6, "event", 1.0)]


def write_stills(scenes, out: Path, dpi: int = 85, quality: int = 88):
    """Eight key frames of the film on one page, stored as a JPEG inside the PDF."""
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
    snd.render_video(film, args.output, args.fps / args.step, args.dpi, audio, draw, FIGSIZE, "b bbar event digitised: the hits become counts", jobs=args.jobs)
    print(f"wrote {args.output} ({film.duration:.1f} s)")


if __name__ == "__main__":
    main()
