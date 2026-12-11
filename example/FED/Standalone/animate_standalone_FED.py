#!/usr/bin/env python3
"""The film of chapter 13: the avatar at the cavern. After the yes, the front-end drivers write the event, and not all of it.

Eight scenes, narrated, no music. Every rule is a parameter of the release (release_FED.py, release_DIGI.py) and every
number is our event (standalone_FED_*.json, validate_FED.json, ../fed_mixed.npz, ../../DIGI/digis_mixed.npz):

  1 the yes        the first checkpoint said yes; every number still waits in a memory at the front end
  2 the cavern     where the FEDs stand (the drawing of scene 2 of the film of chapter 11): the yes travels back through
                   the wall, the avatar crosses it on fibres, complete; only what is not suppressed leaves the cavern
  3 the tracker    the pixels are cut already; the rule of the strip FED: five sigma, or two with a neighbour
  4 the crystals   the selective readout: the trigger towers decide; elsewhere six weights and a threshold
  5 tiles, muons   the level of every HB and HE channel; the muon chambers are read by their own trigger
  6 the cost       what leaves, of what was held; the circle of our jet before and after: the energy that is lost
  7 the bytes      DIGI2RAW: a pixel in 32 bits, a strip cluster, a crystal; a header and a trailer of 64 bits around the
                   block of every FED; the raw event by subsystem
  8 the way out    the blocks go up the shaft; what was dropped stays behind for good

The unpacking (RAW2DIGI) is the first step of the second checkpoint and belongs to the film of chapter 14.
A word of the readout is explained on the screen when it is first used (WORDS).

Narration: as in the other chapter films (example/soundtrack.py): one line per phase (--print-script), edge-tts or
the macOS `say` voice, clips cached in build/narration/FED/, an .srt next to the .mp4.

  python3 animate_standalone_FED.py --print-script
  python3 animate_standalone_FED.py --stills animate_standalone_FED_stills.pdf --no-video     # the key frames
  python3 animate_standalone_FED.py --fast -o /tmp/preview.mp4                                # a quick look
  python3 animate_standalone_FED.py --jobs 8                                                  # the film, 1920x1080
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
import release_FED as rf  # noqa: E402
rl, rd = rf.rl, rf.rd
import animate_standalone_L1T as al  # noqa: E402  the stage, the panels and the Scene class of the film of chapter 12
ds, sim, snd = al.ds, al.sim, al.snd
import animate_standalone_DIGI as ad  # noqa: E402  the cavern of Point 5, scene 2 of the film of chapter 11
stage, panel, counter, ease, bitline, box, Scene, K, G = al.stage, al.panel, al.counter, al.ease, al.bitline, al.box, al.Scene, al.K, al.G

LSB = rl.TOWER_LSB
FIGSIZE, BG, TXT, TXT2 = al.FIGSIZE, al.BG, al.TXT, al.TXT2
COL = dict(al.COL)
SCENE_NAMES = {1: "yes", 2: "cavern", 3: "tracker", 4: "crystals", 5: "tiles", 6: "cost", 7: "bytes", 8: "leave"}
WORDS = {"cavern_fibres": ("FED", "front-end driver: the board behind the wall that collects a piece of the detector"),
         "tracker_strips": ("zero suppression", "not writing the channels that hold only noise"),
         "crystals_towers": ("selective readout", "the trigger towers decide which crystals are written in full"),
         "tiles_muons": ("stub", "a piece of track that the trigger found in one muon chamber"),
         "bytes_word": ("DIGI2RAW", "packing the digis of a FED into words of bits, as the board does"),
         "bytes_envelope": ("checksum", "sixteen bits computed from all the others: a single flipped bit is noticed"),
         "leave_shaft": ("raw event", "the blocks of all FEDs for one crossing: what the second checkpoint receives")}
SYSCOL = dict(strips="#6699ff", pixels="#99ccff", HCAL="#ff6644", ES="#88dd88", CSC="#bb88dd", ECAL="#33cc66", trigger="#e8eaf0", DT="#888888", RPC="#888888", GEM="#888888")


class World:
    """Everything the scenes draw from."""

    def __init__(self):
        self.M = json.loads((HERE / "standalone_FED_mixed.json").read_text())
        self.S = json.loads((HERE / "standalone_FED_signal.json").read_text())
        self.I = json.loads((HERE / "standalone_FED_intime.json").read_text())
        self.V = json.loads((HERE / "validate_FED.json").read_text())
        self.GD = json.loads((rl.DIGIDIR / "standalone_DIGI_mixed.json").read_text())
        F = np.load(HERE.parent / "fed_mixed.npz")
        D = np.load(HERE.parent.parent / "DIGI" / "digis_mixed.npz")
        key, amp, link, det = D["str_key"], D["str_amp"].astype(float), D["str_link"], D["str_det"]
        sg = float(D["free_TOB_sigma"])
        tob = det == sim.TOB
        sel = np.flatnonzero(tob & (link == 0) & (amp > 12 * sg) & (amp < 30 * sg))
        rng = np.random.default_rng(4)
        best = None
        for i in sel[::37]:
            k0 = int(key[i]) - 11
            j0, j1 = np.searchsorted(key, k0), np.searchsorted(key, k0 + 24)
            ks = key[j0:j1] - k0
            if len(ks) < 4 or len(ks) > 9 or not tob[j0:j1].all():
                continue
            row = rng.standard_normal(24)
            row[ks] = amp[j0:j1] / sg
            if np.sum((row >= 2) & (row < 5)) >= 2 and row.max() < 30:
                best = row
                break
        self.strip_row = best if best is not None else rng.standard_normal(24)
        code = D["EB_code"] % sim.CODE
        self.eb_ie, self.eb_ip = code // 360, code % 360
        self.eb_written, self.eb_full = F["EB_written"], F["EB_full"]
        C = __import__("standalone_FED").csc_chambers(D)
        ch, w = C["ch_s"], F["mu_CSC_written"]
        u = np.unique(ch)
        n = np.array([int((ch == k).sum()) for k in u]); r = np.array([bool(w[ch == k].any()) for k in u])
        o = np.argsort(-n)
        self.csc_n, self.csc_read = n[o], r[o]


def chrome(fig, number, title, caption=None, word=None):
    fig.text(0.015, 0.955, f"Scene {number}: {title}", fontsize=15, weight="bold", color=TXT, va="center")
    fig.text(0.985, 0.955, "the readout of CMSSW in NumPy (standalone_FED.py)", fontsize=9.5, color=TXT2, ha="right", va="center")
    if caption:
        fig.text(0.015, 0.03, caption, fontsize=11, color=TXT, va="bottom")
    w = WORDS.get(f"{SCENE_NAMES[number]}_{word}") if word else None
    if w:
        fig.text(0.985, 0.915, f"{w[0]}:  {w[1]}", fontsize=10.5, color=COL["gold"], ha="right", va="center", style="italic")


class Cavern:
    """Point 5 in section: the drawing of scene 2 of the film of chapter 11 (chapter/tikz/digi_p5.tex), in screen units."""
    S, X0, Y0 = ad.P5Scene.S, ad.P5Scene.X0, ad.P5Scene.Y0
    xy, cbox, path = ad.P5Scene.xy, ad.P5Scene.box, ad.P5Scene.path

    def backdrop(self, ax, trigger=False, feds=False, surface=False, grow=1.0):
        rock, cav = "#3a2f25", "#141a26"
        self.cbox(ax, 0, 0, 11.5, 5.6, facecolor=rock, edgecolor="none", zorder=1)
        self.cbox(ax, 0, 5.6, 11.5, 5.75, facecolor="#3f6b3f", edgecolor="none", zorder=2)
        self.cbox(ax, 0.4, 0.4, 6.2, 3.6, facecolor=cav, edgecolor=TXT2, lw=1.0, zorder=2)
        self.cbox(ax, 6.9, 0.4, 11.1, 3.6, facecolor=cav, edgecolor=COL["gold"] if feds else TXT2, lw=1.6 if feds else 1.0, zorder=2)
        self.cbox(ax, 6.2, 0.4, 6.9, 3.6, facecolor="#555555", edgecolor="none", hatch="////", zorder=2)
        self.cbox(ax, 8.7, 3.6, 9.5, 5.6, facecolor=cav, edgecolor="none", zorder=2)
        self.cbox(ax, 7.6, 5.75, 10.6, 7.0, facecolor="#232b3b", edgecolor=TXT2, lw=1.0, zorder=2)
        ax.text(*self.xy(9.1, 6.38), "surface: event builder,\nsecond checkpoint", color=TXT if surface else TXT2, fontsize=9.5, ha="center", va="center", zorder=8)
        ax.text(*self.xy(0.5, 3.75), "experimental cavern", color=TXT2, fontsize=9.5, zorder=8)
        ax.text(*self.xy(11.0, 3.75), "service cavern", color=COL["gold"] if feds else TXT2, fontsize=9.5, ha="right", zorder=8)
        ax.text(*self.xy(6.55, 0.1), "7 m of concrete", color=TXT2, fontsize=8.5, ha="center", zorder=8)
        ax.annotate("", self.xy(0.2, 5.6), self.xy(0.2, 3.6), arrowprops=dict(arrowstyle="<->", color=TXT2, lw=1.0), zorder=8)
        ax.text(*self.xy(0.35, 4.6), "about 100 m of rock", color=TXT2, fontsize=9.5, va="center", zorder=8)
        ax.text(*self.xy(0.3, 6.1), "Point 5 of the LHC, Cessy (France)", color=TXT, fontsize=11, zorder=8)
        c = self.xy(3.3, 1.95)                                         # the detector, seen along the beam
        for r, col in ((1.42, "#7a2e2a"), (1.02, "#8a8f98"), (0.90, "#d9a13f"), (0.62, "#39c5a0"), (0.50, "#4f8fd9"), (0.11, "#bfe6ff")):
            ax.add_patch(plt.Circle(c, self.S * r * grow, facecolor=col, edgecolor="none", zorder=3))
        for y, lab, col in ((3.25, "pixels", "#bfe6ff"), (2.85, "strips", "#4f8fd9"), (2.45, "crystals", "#39c5a0"), (2.05, "tiles", "#d9a13f"), (0.8, "magnet, muons", "#c06a64")):
            ax.text(*self.xy(0.55, y), lab, color=col, fontsize=9.5, va="center", zorder=8, alpha=grow)
        from matplotlib.patches import Wedge
        ax.add_patch(Wedge(c, self.S * 0.95 * grow, 203, 227, facecolor="#ff55ff", alpha=0.8, zorder=4))
        for x in (7.35, 8.05):                                         # the racks
            self.cbox(ax, x, 1.9, x + 0.55, 3.15, facecolor="#3d5a9a" if feds else "#2b3550", edgecolor=COL["gold"] if feds else TXT2, lw=1.4 if feds else 0.8, zorder=3)
        ax.text(*self.xy(7.98, 3.28), "FEDs", color=COL["gold"] if feds else TXT2, fontsize=11 if feds else 10, ha="center", zorder=8, weight="bold" if feds else "normal")
        for x in (9.65, 10.3):
            self.cbox(ax, x, 0.65, x + 0.55, 1.9, facecolor="#7a5a2a" if trigger else "#4a3c26", edgecolor=TXT2, lw=0.8, zorder=3)
        ax.text(*self.xy(10.25, 2.05), "level-1\ntrigger", color=TXT if trigger else TXT2, fontsize=9.5, ha="center", va="bottom", zorder=8)

    def side(self, fig, steps, new):
        """The list on the right; the last `new` entries in gold."""
        for j, (a, b) in enumerate(steps):
            fig.text(0.765, 0.80 - 0.105 * j, a, fontsize=12, color=COL["gold"] if j >= len(steps) - new else TXT, weight="bold")
            fig.text(0.765, 0.765 - 0.105 * j, b, fontsize=10, color=TXT2)


class YesScene(Scene):
    number, title = 1, "the first checkpoint said yes"

    def __init__(self, W):
        super().__init__(W, [("recap", 0, 1, 9.0)])

    def render(self, fig, key, u):
        stage(fig)
        W = self.W
        A, inp = W.M["accept"], W.M["input"]
        chrome(fig, self.number, self.title, "the first checkpoint said yes, and changed nothing", key)
        g = ease(u * 1.5)
        fig.text(0.08, 0.74, f"{A['n_fired']} of {A['algorithms']} algorithms said", color=TXT2, fontsize=15)
        fig.text(0.08, 0.60, "YES", color=COL["yes"], fontsize=60, weight="bold", alpha=g)
        fig.text(0.08, 0.50, f"our jet at Level-1: {A['best_jet']:.1f} GeV", color=COL["gold"], fontsize=14)
        if u > 0.45:
            fig.text(0.50, 0.74, "still in the memories of the front ends:", color=TXT2, fontsize=13)
            counter(fig, 0.50, 0.64, f"{inp['pixels']:,}", "pixel digis", COL["intime"])
            counter(fig, 0.50, 0.52, K(W.M["readout"]["strips"]["all"]["strips"]), "strips, each with a number", COL["intime"])
            counter(fig, 0.50, 0.40, f"{inp['calo_frames']:,}", "calorimeter frames", COL["ecal"])
            counter(fig, 0.50, 0.28, f"{inp['muon']:,}", "muon digis", COL["hcal"])


class CavernScene(Cavern, Scene):
    number, title = 2, "where the avatar goes on a yes: the FEDs behind the wall"

    def __init__(self, W):
        super().__init__(W, [("where", 0, 1, 9.0), ("yes", 0, 1, 10.0), ("fibres", 0, 1, 11.0), ("out", 0, 1, 10.0)])

    def render(self, fig, key, u):
        ax = stage(fig)
        W = self.W
        ro, raw = W.M["readout"], W.M["raw"]
        i = [s_[0] for s_ in self.seg].index(key)
        cap = {"where": "Point 5 again (schematic, not to scale): the detector in one cavern, the trigger and the FEDs in the other",
               "yes": f"the yes arrives {rl.L1_LATENCY_BX} crossings after the collision: each chip sends the cell of its memory that it wrote then",
               "fibres": f"the avatar crosses 7 m of concrete on optical fibres, complete: {ro['held'] / 1e6:.1f} million numbers for {raw['feds']} front-end drivers (FEDs)",
               "out": "each board writes what its rule keeps; only that leaves the cavern, up the shaft to the second checkpoint"}[key]
        chrome(fig, self.number, self.title, cap, key)
        self.backdrop(ax, trigger=i <= 1, feds=i >= 2, surface=i == 3)
        if i <= 1:
            self.path(ax, [(4.55, 1.25), (9.65, 1.25)], "#ffaa44", u, n=8, ls="--", lw=1.5)
            ax.text(*self.xy(5.3, 1.38), "the coarse copy the trigger decided on (chapter 12)", color="#ffaa44", fontsize=8.5, zorder=8)
        if i >= 1:
            if i == 1:
                self.path(ax, [(9.65, 0.85), (4.3, 0.85)], COL["yes"], u / 3.0, n=1, lw=2.0)     # once across in the phase
            else:
                ax.plot(*np.array([self.xy(9.65, 0.85), self.xy(4.3, 0.85)]).T, color=COL["yes"], lw=1.2, alpha=0.5, zorder=6)
            ax.text(*self.xy(5.3, 0.55), "yes", color=COL["yes"], fontsize=11, weight="bold", zorder=8)
        if i >= 2:
            self.path(ax, [(4.72, 2.35), (7.35, 2.35)], "#66aaff", u, n=6, lw=2.4)
            ax.text(*self.xy(4.8, 2.5), "optical fibres: every channel", color="#66aaff", fontsize=8.5, zorder=8)
        if i >= 3:
            self.path(ax, [(8.6, 2.75), (9.1, 2.75), (9.1, 5.75)], COL["yes"], u, n=2, lw=1.6)
            ax.text(*self.xy(9.25, 4.6), "what is\nwritten", color=COL["yes"], fontsize=9, va="center", zorder=8)
        steps = [("the first checkpoint", "said yes, in 4 microseconds"), ("the yes travels back", "each chip sends one cell of its memory"),
                 ("behind the wall: the FEDs", f"{raw['feds']} boards, each with a rule of its own"), ("out of the cavern", "only what a board does not suppress")]
        self.side(fig, steps[:i + 1], 1)
        if key == "fibres" and u > 0.5:
            fig.text(0.765, 0.44, "arriving at the boards", fontsize=12, color=TXT2)
            fig.text(0.765, 0.385, f"{ro['held'] / 1e6:.1f} million", fontsize=22, color=TXT, weight="bold")
            fig.text(0.765, 0.345, "numbers, not zero suppressed", fontsize=10.5, color=TXT2)
        if key == "out" and u > 0.5:
            fig.text(0.765, 0.33, "this stop: what the boards keep,\nand what it costs our jet", fontsize=12, color=COL["gold"], va="top")


class TrackerScene(Scene):
    number, title = 3, "the tracker: the rule of the strip FED"

    def __init__(self, W):
        super().__init__(W, [("pixels", 0, 1, 7.0), ("strips", 0, 1, 12.0)])

    def render(self, fig, key, u):
        stage(fig)
        W = self.W
        ro = W.M["readout"]
        s = ro["strips"]["all"]
        chrome(fig, self.number, self.title, {"pixels": "the pixels cut in their own chip, before the trigger was asked",
                                              "strips": f"the rule of the strip FED: {s['written']:,} of {s['strips']:,} strips are written"}[key], key)
        if key == "pixels":
            counter(fig, 0.10, 0.66, f"{ro['pixels']['digis']:,}", "pixels above the threshold of their chip (chapter 11): written as they are", COL["intime"], fs=26)
            if u > 0.4:
                fig.text(0.10, 0.44, "a strip chip keeps every strip of every crossing in its memory.", color=TXT, fontsize=13.5)
                fig.text(0.10, 0.37, f"On a yes it sends all of them: {K(s['strips'])} pulse heights. Almost all are noise.", color=TXT, fontsize=13.5)
            if u > 0.75:
                fig.text(0.10, 0.25, "the board that receives them decides which are worth writing", color=COL["gold"], fontsize=13.5)
            return
        row = W.strip_row
        a = panel(fig, [0.07, 0.20, 0.56, 0.60], "strip", "pulse height / noise of the strip", "a row of strips crossed by a particle of the family")
        g = ease(u * 1.8 - 0.6)
        lo, hi = rd.STRIP_LOW, rd.STRIP_HIGH
        nb = np.zeros(len(row), bool); nb[1:] |= row[:-1] >= lo; nb[:-1] |= row[1:] >= lo
        wr = (row >= hi) | ((row >= lo) & nb)
        cols = [(COL["yes"] if w_ else "#555c70") if g > 0.5 else "#8892a8" for w_ in wr]
        a.bar(np.arange(len(row)), row, color=cols, width=0.8)
        a.axhline(hi, color=COL["gold"], lw=1.3); a.axhline(lo, color=COL["intime"], lw=1.3, ls="--"); a.axhline(0, color=TXT2, lw=0.6)
        a.text(-1.2, hi + 0.3, "5 × noise: written", color=COL["gold"], fontsize=10, ha="left")
        a.text(-1.2, lo + 0.3, "2 × noise: written with a neighbour", color=COL["intime"], fontsize=10, ha="left")
        a.set_ylim(min(-3, row.min() - 0.5), row.max() * 1.15)
        counter(fig, 0.69, 0.74, f"{s['five']:,}", "strips above five times their noise", COL["gold"])
        if u > 0.4:
            counter(fig, 0.69, 0.60, f"{s['pair']:,}", "between two and five, with a neighbour", COL["intime"])
        if u > 0.6:
            counter(fig, 0.69, 0.46, f"{s['noise']:,}", "strips nobody crossed: pure noise", COL["noise"])
        if u > 0.8:
            counter(fig, 0.69, 0.30, f"{s['written']:,}", f"written, of {K(s['strips'])}", COL["yes"])
            fig.text(0.69, 0.19, f"the family: {s['by']['signal']:,}", color=COL["signal"], fontsize=11.5)


class CrystalScene(Scene):
    number, title = 4, "the crystals: the trigger decides once more"

    def __init__(self, W):
        super().__init__(W, [("towers", 0, 1, 13.0), ("filter", 0, 1, 11.0)])

    def render(self, fig, key, u):
        stage(fig)
        W = self.W
        ro = W.M["readout"]
        eb = ro["EB"]
        chrome(fig, self.number, self.title, {"towers": f"the barrel crystals: {eb['frames']:,} of {eb['cells']:,} frames are written",
                                              "filter": "outside the flagged towers: six weights and a threshold"}[key], key)
        if key == "towers":
            eb = ro["EB"]
            a = fig.add_axes([0.07, 0.17, 0.56, 0.64], facecolor="#10141d")
            img = np.zeros((170, 360))
            g1, g2 = ease(u * 2.5), ease(u * 2.5 - 1.0)
            if g1 > 0.3:
                img[W.eb_ie[W.eb_full], W.eb_ip[W.eb_full]] = 1.0
            if g2 > 0.3:
                zs = W.eb_written & ~W.eb_full
                img[W.eb_ie[zs], W.eb_ip[zs]] = 2.0
                # a single crystal is too small to see at this size: mark it with a dot as well
                a.plot(W.eb_ip[zs] * (2 * math.pi / 360) - math.pi, (W.eb_ie[zs] - 85 + 0.5) * 0.0174, ".", color=COL["gold"], ms=3)
            from matplotlib.colors import ListedColormap
            a.imshow(img, origin="lower", extent=(-math.pi, math.pi, -1.479, 1.479), aspect="auto", cmap=ListedColormap(["#10141d", COL["ecal"], COL["gold"]]), vmin=0, vmax=2,
                     interpolation="nearest")
            for sp in a.spines.values():
                sp.set_color(TXT2)
            a.tick_params(colors=TXT2, labelsize=9)
            a.set_xlabel("azimuth", color=TXT2, fontsize=10); a.set_ylabel("pseudorapidity", color=TXT2, fontsize=10)
            a.set_title("the barrel, unrolled: 61 200 crystals", color=TXT, fontsize=11.5)
            counter(fig, 0.69, 0.74, f"{eb['towers_high']} + {eb['towers_mid']} towers", f"with a primitive of {rd.ECAL_TT_HIGH:.0f} GeV or more, or of {rd.ECAL_TT_MID:.0f}", COL["ecal"])
            if g1 > 0.3:
                counter(fig, 0.69, 0.60, f"{eb['units_full']} towers in full", f"with the neighbours of the high ones: {eb['frames_full']:,} frames", COL["ecal"])
            if g2 > 0.3:
                counter(fig, 0.69, 0.46, f"{eb['frames_zs']} more", "pass a filter of six weights and a threshold", COL["gold"])
            if u > 0.8:
                counter(fig, 0.69, 0.30, f"{eb['frames']:,}", f"written, of {eb['cells']:,}", COL["yes"])
            return
        rz = {int(k): v for k, v in W.V["EB_zs"]["by_bx"].items()}
        rz[0] = 1.0
        bx = np.array(sorted(rz))
        a = panel(fig, [0.08, 0.20, 0.50, 0.60], "bunch crossing of the pulse", "answer of the six weights, relative to our crossing", "a crystal outside the flagged towers")
        n = int(ease(u * 1.4) * len(bx) + 0.999)
        a.bar(bx[:n], [rz[k] for k in bx[:n]], color=[COL["yes"] if k == 0 else (COL["early"] if k < 0 else COL["late"]) for k in bx[:n]], width=0.7)
        a.axhline(0, color=TXT2, lw=0.8); a.set_xlim(bx.min() - 0.7, bx.max() + 0.7); a.set_ylim(-0.75, 1.15)
        counter(fig, 0.64, 0.72, f"{eb['zs_adc']} counts", f"the threshold of the barrel: {eb['zs_gev']:.2f} GeV", COL["gold"])
        if u > 0.45:
            counter(fig, 0.64, 0.56, f"{100 * W.V['EB_zs']['steady']:.0f} percent", "of a crowd that is the same in every crossing is left", COL["early"])
        if u > 0.7:
            counter(fig, 0.64, 0.40, f"{eb['frames_zs']} crystals pass", f"{W.V['ecal_noise']['EB']['expected']:.0f} of them would on noise alone", COL["yes"])
            fig.text(0.64, 0.26, f"in 2024 the threshold was 6.5 counts", color=TXT2, fontsize=11.5)


class TileScene(Scene):
    number, title = 5, "the tiles and the muon chambers"

    def __init__(self, W):
        super().__init__(W, [("tiles", 0, 1, 9.0), ("muons", 0, 1, 12.0)])

    def render(self, fig, key, u):
        stage(fig)
        W = self.W
        ro = W.M["readout"]
        mu = ro["muon"]
        chrome(fig, self.number, self.title, {"tiles": "the tiles: each channel has its own level",
                                              "muons": f"the muon chambers are read by their own trigger: {mu['written_all']:,} of {mu['held_all']:,} digis"}[key], key)
        if key == "tiles":
            a = panel(fig, [0.10, 0.20, 0.46, 0.60], "", "channels", "HB and HE")
            g = ease(u * 1.6)
            names = ["HB", "HE"]
            a.bar([0, 1], [ro[n]["cells"] for n in names], color="#555c70", width=0.6, label="hold a frame")
            a.bar([0, 1], [ro[n]["frames"] * g for n in names], color=COL["hcal"], width=0.6, label="written")
            a.set_xticks([0, 1]); a.set_xticklabels(names, color=TXT, fontsize=13)
            a.legend(facecolor="#10141d", edgecolor=TXT2, labelcolor=TXT, fontsize=10)
            for k_, n in enumerate(names):
                a.text(k_, ro[n]["frames"] * g + 150, f"{ro[n]['frames']:,}", color=TXT, fontsize=12, ha="center", weight="bold")
            fig.text(0.62, 0.70, "a channel is written if the code of its\nslice of interest reaches its level", color=TXT, fontsize=12.5, va="top")
            fig.text(0.62, 0.55, f"mean level: {ro['HB']['level_mean']:.1f} codes in HB, {ro['HE']['level_mean']:.1f} in HE", color=TXT2, fontsize=11.5)
            if u > 0.5:
                counter(fig, 0.62, 0.40, f"{ro['HB']['frames'] + ro['HE']['frames']:,}", f"written, of {ro['HB']['cells'] + ro['HE']['cells']:,}", COL["yes"])
                fig.text(0.62, 0.27, f"{ro['HB']['frames_empty'] + ro['HE']['frames_empty']} of them received nothing: dark counts", color=TXT2, fontsize=11)
            return
        a = panel(fig, [0.08, 0.20, 0.52, 0.60], "CSC chambers with strip digis, the fullest first", "strip digis held", "106 chambers of the endcaps")
        g = ease(u * 1.6 - 0.3)
        cols = [(COL["yes"] if r else "#555c70") if g > 0.5 else "#8892a8" for r in W.csc_read]
        a.bar(np.arange(len(W.csc_n)), W.csc_n, color=cols, width=1.0)
        c = mu["csc"]
        counter(fig, 0.66, 0.74, f"{mu['held']['CSC']:,}", "strip digis held, most of them noise and old crossings", TXT2)
        if u > 0.35:
            counter(fig, 0.66, 0.60, f"{c['chambers_read']} of {c['chambers']} chambers", "have a stub of the trigger near our crossing", COL["yes"])
        if u > 0.6:
            counter(fig, 0.66, 0.46, f"{mu['written']['CSC']:,}", "strip digis are written; the rest is not read at all", COL["yes"])
        if u > 0.8:
            fig.text(0.66, 0.32, f"GEM {mu['written']['GEM']} of {mu['held']['GEM']}, RPC {mu['written']['RPC']} of {mu['held']['RPC']}: a window of crossings", color=TXT2, fontsize=11.5)
            fig.text(0.66, 0.26, f"drift tubes {mu['written']['DT']} of {mu['held']['DT']}", color=TXT2, fontsize=11.5)


class CostScene(Scene):
    number, title = 6, "what leaves, and what it costs"

    def __init__(self, W):
        super().__init__(W, [("event", 0, 1, 10.0), ("circle", 0, 1, 12.0)])

    def render(self, fig, key, u):
        stage(fig)
        W = self.W
        ro, inp = W.M["readout"], W.M["input"]
        s = ro["strips"]["all"]
        c = W.M["circle"]["rows"]
        held_c = W.GD["jet"]["rows"]["pt_frames"]
        chrome(fig, self.number, self.title, {"event": f"{ro['total']:,} digis leave for the second checkpoint",
                                              "circle": "the circle of our jet: transverse momentum in its calorimeter frames"}[key], key)
        if key == "event":
            rows = [("pixels", ro["pixels"]["digis"], ro["pixels"]["digis"]), ("strips", s["strips"], s["written"]), ("crystals", ro["EB"]["cells"] + ro["EE"]["cells"], ro["EB"]["frames"] + ro["EE"]["frames"]),
                    ("preshower", ro["ES"]["hit"], ro["ES"]["frames"]), ("HB, HE", ro["HB"]["cells"] + ro["HE"]["cells"], ro["HB"]["frames"] + ro["HE"]["frames"]),
                    ("HF", ro["HF"]["frames"], ro["HF"]["frames"]), ("muon chambers", ro["muon"]["held_all"], ro["muon"]["written_all"])]
            a = panel(fig, [0.16, 0.17, 0.46, 0.64], "channels (logarithmic)", "", "held at the front end, and written")
            g = ease(u * 1.5)
            y = np.arange(len(rows))
            a.barh(y - 0.2, [r[1] for r in rows], height=0.38, color="#555c70", label="held")
            a.barh(y + 0.2, [max(r[2] ** g, 1) for r in rows], height=0.38, color=COL["yes"], label="written")
            a.set_xscale("log"); a.set_xlim(10, 3e7)
            a.set_yticks(y); a.set_yticklabels([r[0] for r in rows], color=TXT, fontsize=12); a.invert_yaxis()
            a.legend(facecolor="#10141d", edgecolor=TXT2, labelcolor=TXT, fontsize=10, loc="lower right")
            if g > 0.95:
                for k_, r in enumerate(rows):
                    a.text(r[2] * 1.15, k_ + 0.2, f"{r[2]:,}", color=TXT, fontsize=9.5, va="center")
            counter(fig, 0.68, 0.70, K(ro["held"]), "channels held a number for this crossing", TXT2)
            if u > 0.5:
                counter(fig, 0.68, 0.52, f"{ro['total']:,}", "digis are written", COL["yes"], fs=24)
                fig.text(0.68, 0.38, f"{ro['tracker']:,} of them in the tracker", color=TXT2, fontsize=11.5)
            return
        vals = [("the frames hold", held_c, "#8892a8"), ("the readout filters say", c["pt_frames"], COL["intime"]), ("the written frames say", c["pt_written"], COL["yes"])]
        a = panel(fig, [0.24, 0.20, 0.46, 0.60], "GeV", "", "")
        n = int(ease(u * 1.3) * 3 + 0.999)
        a.barh(range(n), [v for _, v, _ in vals[:n]], color=[c_ for _, _, c_ in vals[:n]], height=0.55)
        a.set_yticks(range(3)); a.set_yticklabels([l for l, _, _ in vals], color=TXT, fontsize=12.5); a.set_ylim(2.6, -0.6); a.set_xlim(0, held_c * 1.25)
        for k_, (l, v, c_) in enumerate(vals[:n]):
            a.text(v + 2, k_, f"{v:.1f} GeV", color=TXT, fontsize=14, va="center", weight="bold")
        true = next(x for x in W.M["jet_list"] if x["tag"] == "ours")["true_pt"]
        fig.text(0.74, 0.70, f"the true jet: {true:.1f} GeV", color=COL["jet"], fontsize=13)
        fig.text(0.74, 0.63, f"at Level-1: {W.M['accept']['best_jet']:.1f} GeV", color=COL["gold"], fontsize=13)
        if u > 0.6:
            fig.text(0.74, 0.50, "the filters take off the early\ncrossings; the thresholds take\noff the small frames", color=TXT2, fontsize=11.5, va="top")
        if u > 0.85:
            fig.text(0.74, 0.30, f"{c['pt_frames'] - c['pt_written']:.1f} GeV are not written:\nthe one stop where\nenergy is lost", color=COL["no"], fontsize=13, weight="bold", va="top")


class BytesScene(Scene):
    number, title = 7, "from digis to bytes"

    def __init__(self, W):
        super().__init__(W, [("word", 0, 1, 13.0), ("envelope", 0, 1, 10.0), ("sizes", 0, 1, 11.0)])

    def render(self, fig, key, u):
        stage(fig)
        W = self.W
        raw, x = W.M["raw"], W.M["words"]
        chrome(fig, self.number, self.title, {"word": "every board packs what it kept into words of bits",
                                              "envelope": "the block of one FED: a header, the words, a trailer",
                                              "sizes": f"the raw event: {raw['feds']} FEDs, {raw['kb']:,.0f} kilobytes"}[key], key)
        if key == "word":
            p = x["pixel"]
            bitline(fig, 0.05, 0.78, "a pixel of the family, 32 bits:", p["groups"], "", fs=12.5)
            fig.text(0.05, 0.725, f"link {p['link']}, chip {p['roc']}, double column {p['dcol']}, pixel {p['pxid']}, pulse height {p['adc']}", color=TXT2, fontsize=11)
            if u > 0.33:
                q = x["strip_cluster"]
                bitline(fig, 0.05, 0.60, "a strip cluster, one byte each:", q["bytes"], "", fs=12.5)
                fig.text(0.05, 0.545, f"first strip {q['first']}, {q['width']} strips, pulse heights {', '.join(str(v) for v in q['adc'])}: {2 + q['width']} bytes for {q['width']} strips", color=TXT2, fontsize=11)
            if u > 0.66:
                cr = x["crystal"]
                bitline(fig, 0.05, 0.42, "a crystal, ten samples of 16 bits:", [b[:2] + " " + b[2:4] + " " + b[4:] for b in cr["bits"][4:7]], "...", fs=12.5)
                fig.text(0.05, 0.365, f"the hottest crystal of our jet ({cr['e_in']:.2f} GeV): gain, then twelve bits of pulse height; 24 bytes with its address", color=TXT2, fontsize=11)
                by = raw["by"]
                fig.text(0.05, 0.22, f"per digi, headers included: a strip {by['strips']['bytes_per_digi']:.1f} bytes, a pixel {by['pixels']['bytes_per_digi']:.1f}, "
                         f"a crystal {by['ECAL']['bytes_per_digi']:.0f}", color=COL["gold"], fontsize=13.5)
            return
        if key == "envelope":
            ax = fig.add_axes([0.05, 0.46, 0.90, 0.22], facecolor=BG)
            ax.set_xlim(0, 10); ax.set_ylim(0, 1); ax.axis("off")
            box(ax, 0.0, 0.1, 2.2, 0.8, "header, 64 bits", "event number, crossing, FED number", "#1b2740")
            box(ax, 2.4, 0.1, 5.0, 0.8, "the words of this FED", "clusters, frames, pixels: as many as it kept", "#1d3b33")
            box(ax, 7.6, 0.1, 2.4, 0.8, "trailer, 64 bits", "length, checksum of 16 bits", "#1b2740")
            big = raw["largest"][0]
            counter(fig, 0.06, 0.34, f"{raw['feds']} blocks", f"one per FED, {16 * raw['feds']:,} bytes of headers and trailers", TXT)
            if u > 0.4:
                counter(fig, 0.40, 0.34, f"{big[1]:,} bytes", f"the largest: FED {big[0]}, {rf.SYSTEM_NAME[rf.system_of(big[0])]}", COL["gold"])
            if u > 0.7:
                counter(fig, 0.72, 0.34, "0xAEE7", "the checksum of the test string: ours agrees", COL["yes"])
            fig.text(0.06, 0.78, "everything between the header and the trailer belongs to the subsystem; the frame around it is the same for all", color=TXT2, fontsize=12)
            return
        keys = ["strips", "pixels", "ES", "HCAL", "ECAL", "CSC", "trigger"]
        a = panel(fig, [0.20, 0.18, 0.44, 0.62], "kilobytes", "", "")
        g = ease(u * 1.5)
        y = np.arange(len(keys))
        a.barh(y, [raw["by"][k]["kb"] * g for k in keys], color=[SYSCOL[k] for k in keys], height=0.6)
        a.set_yticks(y); a.set_yticklabels([rf.SYSTEM_NAME[k].replace(" (HB, HE, HF)", "").replace("ECAL preshower", "preshower") for k in keys], color=TXT, fontsize=12); a.invert_yaxis()
        a.set_xlim(0, raw["by"]["strips"]["kb"] * 1.25)
        if g > 0.95:
            for k_, k in enumerate(keys):
                a.text(raw["by"][k]["kb"] + 12, k_, f"{raw['by'][k]['kb']:,.0f}  ({100 * raw['by'][k]['share']:.0f} %)", color=TXT, fontsize=10.5, va="center")
        counter(fig, 0.70, 0.70, f"{raw['kb'] / 1024:.1f} megabytes", "one bunch crossing, written", COL["yes"], fs=22)
        if u > 0.5:
            counter(fig, 0.70, 0.52, f"{W.V['unsuppressed']['total'] / 1024 ** 2:.0f} megabytes", "without any zero suppression", COL["no"])
        if u > 0.75:
            counter(fig, 0.70, 0.36, f"{W.V['unsuppressed']['per_s_l1_written'] / 1e9:.0f} gigabytes a second", f"at {rl.L1_RATE_HZ / 1e3:.0f} thousand accepted crossings", TXT2)


class LeaveScene(Cavern, Scene):
    number, title = 8, "the avatar leaves the cavern"

    def __init__(self, W):
        super().__init__(W, [("shaft", 0, 1, 11.0), ("lost", 0, 1, 11.0)])

    def render(self, fig, key, u):
        ax = stage(fig)
        W = self.W
        ro, raw, c = W.M["readout"], W.M["raw"], W.M["circle"]
        chrome(fig, self.number, self.title, {"shaft": f"{raw['feds']} sealed blocks go up the shaft: the raw event of our crossing",
                                              "lost": "what was written will be read again, bit for bit; what was dropped never will"}[key], key)
        if key == "shaft":
            self.backdrop(ax, feds=True, surface=True)
            self.path(ax, [(4.72, 2.35), (7.35, 2.35)], "#66aaff", u, n=6, lw=2.4)
            self.path(ax, [(8.6, 2.75), (9.1, 2.75), (9.1, 5.75)], COL["yes"], u, n=2, lw=1.8)
            self.path(ax, [(10.6, 6.38), (11.5, 6.38)], COL["yes"], u, n=1)
            ax.text(*self.xy(9.25, 4.6), "the raw\nevent", color=COL["yes"], fontsize=9, va="center", zorder=8)
            fig.text(0.765, 0.80, "arrived at the boards", fontsize=12, color=TXT2)
            fig.text(0.765, 0.745, f"{ro['held'] / 1e6:.1f} million", fontsize=22, color=TXT, weight="bold")
            fig.text(0.765, 0.705, "numbers", fontsize=10.5, color=TXT2)
            if u > 0.3:
                fig.text(0.765, 0.61, "leaving the cavern", fontsize=12, color=COL["gold"], weight="bold")
                fig.text(0.765, 0.555, f"{ro['total']:,}", fontsize=22, color=COL["yes"], weight="bold")
                fig.text(0.765, 0.515, f"digis, in {raw['feds']} blocks", fontsize=10.5, color=TXT2)
            if u > 0.55:
                fig.text(0.765, 0.435, f"{raw['kb'] / 1024:.1f} megabytes", fontsize=22, color=COL["yes"], weight="bold")
                fig.text(0.765, 0.395, f"where {W.V['unsuppressed']['total'] / 1024 ** 2:.0f} megabytes came in", fontsize=10.5, color=TXT2)
            if u > 0.8:
                fig.text(0.765, 0.31, "next: the second checkpoint\nopens the blocks again", fontsize=12, color=COL["gold"], va="top")
            return
        rows = c["rows"]
        lost = c["ecal"]["et_lost_signal"] + c["hcal"]["et_lost_signal"]
        counter(fig, 0.08, 0.72, f"{ro['total']:,} digis", f"written, of {ro['held'] / 1e6:.1f} million numbers that waited at the front end", COL["yes"], fs=24)
        if u > 0.35:
            counter(fig, 0.08, 0.54, f"{rows['pt_frames']:.1f}  →  {rows['pt_written']:.1f} GeV", "the circle of our jet, before and after the boards behind the wall", COL["gold"], fs=24)
        if u > 0.6:
            counter(fig, 0.08, 0.36, f"{lost:.1f} GeV of the family", f"sits in {c['ecal']['cells'] + c['hcal']['cells'] - c['ecal']['written'] - c['hcal']['written']:,} frames of the circle that nobody will ever read", COL["no"], fs=24)
        if u > 0.85:
            fig.text(0.08, 0.20, "next: the second checkpoint, with software and with time", color=TXT, fontsize=14)


def build_scenes(W) -> List[Scene]:
    return [YesScene(W), CavernScene(W), TrackerScene(W), CrystalScene(W), TileScene(W), CostScene(W), BytesScene(W), LeaveScene(W)]


# ---------------------------------------------------------------------------------------------------- narration
def narration(W) -> Dict[str, str]:
    M, V = W.M, W.V
    A, inp, ro, raw = M["accept"], M["input"], M["readout"], M["raw"]
    s, eb, mu = ro["strips"]["all"], ro["EB"], ro["muon"]
    rows = M["circle"]["rows"]
    c = M["circle"]
    held = W.GD["jet"]["rows"]["pt_frames"]
    lost = c["ecal"]["et_lost_signal"] + c["hcal"]["et_lost_signal"]
    by = raw["by"]
    lines = {
        "yes_recap": f"The first checkpoint has said yes. {A['n_fired']} algorithms fired, and one was enough. But nothing has happened to the event yet. "
                     f"Every number still waits in a memory at the front end: {K(inp['pixels'])} pixel digis, {K(s['strips'])} strips, {K(inp['calo_frames'])} calorimeter frames.",
        "cavern_where": "Where are we? Still at Point 5, one hundred metres under the ground. The detector stands in the experimental cavern. "
                        "Behind seven metres of concrete there is a second cavern, the service cavern. The trigger that just said yes lives there. So do the boards of this stop.",
        "cavern_yes": f"The yes travels back through the wall to the detector. It arrives {rl.L1_LATENCY_BX} crossings after the collision. "
                      "Every chip sends the one cell of its memory that it wrote at that moment. All other crossings are forgotten.",
        "cavern_fibres": f"So the avatar of our family leaves the detector as it was made: complete, not zero suppressed, {K(ro['held'])} numbers. "
                         f"On optical fibres it crosses the wall to {raw['feds']} boards: the front-end drivers, or FEDs. Each collects one piece of the detector. And each has a rule for what is worth writing.",
        "cavern_out": "Only what the boards do not suppress will leave the cavern, up the shaft, to the second checkpoint at the surface. Everything else stays behind for good. "
                      "Let us watch the boards, one kind at a time.",
        "tracker_pixels": f"The pixels are the exception. Their chips cut on a threshold long ago, so their {K(ro['pixels']['digis'])} digis are written as they are. "
                          "A strip chip is different. It sends every strip, and almost every strip holds nothing but noise.",
        "tracker_strips": f"So the board applies a rule. It keeps a strip that stands five times above its noise. It also keeps a strip above twice its noise, if a neighbour is above twice too. "
                          f"Everything else is dropped. Of {K(s['strips'])} strips, {K(s['written'])} are written.",
        "crystals_towers": f"The crystals listen to the trigger once more. A tower with a large primitive is written in full, with its neighbours: {eb['units_full']} towers of the barrel. "
                           f"Anywhere else, a crystal must pass a filter of six weights and a threshold: {eb['frames_zs']} more. "
                           f"Of sixty-one thousand barrel crystals, {K(eb['frames'])} are written.",
        "crystals_filter": "That filter is a cousin of the one in the trigger. Its weights add up to zero, so the pedestal drops out, and early crossings count negative. "
                           f"A crowd that is the same in every crossing leaves only {100 * V['EB_zs']['steady']:.0f} percent of one crossing. "
                           f"Whatever is left must reach {eb['zs_adc']} counts, about {eb['zs_gev']:.2f} GeV. A small deposit of our jet, in a quiet tower, does not.",
        "tiles_tiles": f"The tiles are simpler. Each channel has a level, and it is written if the code of its own slice reaches it: "
                       f"{K(ro['HB']['frames'] + ro['HE']['frames'])} of {K(ro['HB']['cells'] + ro['HE']['cells'])} channels.",
        "tiles_muons": f"The muon chambers ask their own trigger. An endcap chamber is read only if the trigger found a stub in it, near our crossing: "
                       f"{mu['csc']['chambers_read']} chambers of {mu['csc']['chambers']}. The others held noise and old crossings, and are not read at all. "
                       f"Of {K(mu['held_all'])} muon digis, {K(mu['written_all'])} are written.",
        "cost_event": f"So this is what leaves. The front ends held {K(ro['held'])} channels. {K(ro['total'])} digis are written.",
        "cost_circle": f"And our jet? The frames of its circle held {G(held)} GeV. Through the filters of the readout, which forget the past, they say {G(rows['pt_frames'])}. "
                       f"The frames that are written say {G(rows['pt_written'])}. The difference is not a matter of calibration. It is gone. This is the one stop of the journey where energy is lost.",
        "bytes_word": "What is written must become bytes. Every board packs its digis into words. A pixel is one word of thirty-two bits: its link, its chip, its place, and its pulse height. "
                      "A strip cluster is an address, a width, and one byte for each strip. A crystal is ten samples of sixteen bits. "
                      f"With all headers, a strip costs about {by['strips']['bytes_per_digi']:.0f} bytes, a pixel {by['pixels']['bytes_per_digi']:.0f}, and a crystal {by['ECAL']['bytes_per_digi']:.0f}.",
        "bytes_envelope": f"Each board wraps its words in the same envelope: a header of sixty-four bits with the event number, and a trailer with the length and a checksum. "
                          f"There are {raw['feds']} such blocks. Together they are the raw event.",
        "bytes_sizes": f"It weighs {raw['kb'] / 1024:.1f} megabytes. More than half is the strip tracker. Without the cuts of the boards, it would be {V['unsuppressed']['total'] / 1024 ** 2:.0f} megabytes, "
                       f"{V['unsuppressed']['ratio']:.0f} times more. Even so, a hundred and ten thousand of these every second are {V['unsuppressed']['per_s_l1_written'] / 1e9:.0f} gigabytes a second.",
        "leave_shaft": f"So the avatar leaves the cavern: {raw['feds']} sealed blocks, {K(ro['total'])} digis, {raw['kb'] / 1024:.1f} megabytes, up the shaft to the surface. "
                       "There the second checkpoint will open the blocks again, and it will find every digi that was written, bit for bit. The packing loses nothing.",
        "leave_lost": f"The cut is another matter. What a board dropped is not sent later, and it is not stored anywhere. Of our family, {G(lost)} GeV sits in frames of the circle that nobody will ever read. "
                      "The avatar has left the cavern. It is lighter than it was.",
    }
    return lines


_LAST: Dict[int, Tuple[int, float]] = {}


def draw(fig, sc, k, t):
    key = (sc.number, round(float(k), 3))
    if _LAST.get(id(fig)) != key:
        sc.draw(fig, k)
        _LAST[id(fig)] = key


STILLS = [(1, "recap", 1.0), (2, "fibres", 1.0), (3, "strips", 1.0), (4, "towers", 1.0), (4, "filter", 1.0), (5, "muons", 1.0), (6, "circle", 1.0), (7, "word", 1.0),
          (7, "sizes", 1.0), (8, "shaft", 1.0)]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-o", "--output", type=Path, default=HERE / "animate_standalone_FED.mp4")
    p.add_argument("--scene", default="all", help="all, or numbers like 1,4")
    p.add_argument("--fps", type=int, default=24)
    p.add_argument("--dpi", type=int, default=150)
    p.add_argument("--step", type=int, default=1)
    p.add_argument("--fast", action="store_true", help="a preview: every fourth frame at 60 dpi")
    p.add_argument("--stills", type=Path, default=None)
    p.add_argument("--all-phases", action="store_true", help="with --stills: the last frame of every phase (a check of the layout)")
    p.add_argument("--no-video", action="store_true")
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--cache-dir", type=Path, default=REPO / "build" / "narration" / "FED")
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
        which = [(sc.number, key, 1.0) for sc in scenes for key, _, _ in sc.phases()] if args.all_phases else STILLS
        al.write_stills(scenes, args.stills, which=which)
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
    tmp = tempfile.TemporaryDirectory(prefix="jitjet_fed_")
    if ffmpeg and clips:
        audio = Path(tmp.name) / "soundtrack.wav"
        snd.mix_audio(film.duration, film.voice_at, clips, None, args.music_db, audio)       # the voice alone: no music
        snd.write_srt(film.voice_at, clips, lines, args.output.with_suffix(".srt"))
    snd.render_video(film, args.output, args.fps / args.step, args.dpi, audio, draw, FIGSIZE, "b bbar event at the front-end drivers: the avatar at the cavern", jobs=args.jobs)
    print(f"wrote {args.output} ({film.duration:.1f} s)")


if __name__ == "__main__":
    main()
