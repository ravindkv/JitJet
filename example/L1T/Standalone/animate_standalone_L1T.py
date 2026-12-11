#!/usr/bin/env python3
"""The film of chapter 12: the first checkpoint. The Level-1 trigger decides; it changes nothing in the event.

Six scenes, narrated, no music. Every curve is a table or a formula of the release (release_L1T.py, release_DIGI.py)
and every number is our event (standalone_L1T_*.json, validate_L1T.json, ../l1t_mixed.npz, ../../DIGI/digis_mixed.npz):

  1 the clock     where the last stop ended: every channel of one crossing in a memory at the front end; the ring of
                  the collider with its empty places (40 million ticks, 27 million crossings); the belt: 160
                  crossings inside the trigger at once, each to its own answer; the memory of a strip chip
  2 the message   a trigger tower inside the detector (plot_towers3d_L1T.py), its strips of five crystals, five
                  weights that sum to zero (the filter that forgets the past), 8 bits of 0.5 GeV; the tiles; the map
                  of the 8856 towers
  3 Layer-1       a factor for every primitive by ring and by energy; ECAL + HCAL = a tower of 9 bits
  4 the jet       a seed that is the largest of its 9 x 9 towers, the sum of the 81, minus nine rings x 9/72, times
                  the table; the family alone; the ten jets of the event and the six true jets
  5 sums, muons   the sums of the event; the muon detectors and their three track finders; two soft muons of the
                  crowd through the four endcap stations
  6 the menu      465 algorithms, the single-jet ladder and our jet on it, the OR

What the yes sets in motion (the readout, the zero suppression, the raw event) is the film of chapter 13
(../../FED/Standalone/animate_standalone_FED.py).

A word of the trigger is explained on the screen when it is first used (WORDS).

Narration: as in the other chapter films (example/soundtrack.py): one line per phase (--print-script), edge-tts or
the macOS `say` voice, clips cached in build/narration/L1T/, an .srt next to the .mp4.

  python3 animate_standalone_L1T.py --print-script
  python3 animate_standalone_L1T.py --stills animate_standalone_L1T_stills.pdf --no-video     # the key frames
  python3 animate_standalone_L1T.py --fast -o /tmp/preview.mp4                                # a quick look
  python3 animate_standalone_L1T.py --jobs 8                                                  # the film, 1920x1080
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
from matplotlib.colors import LogNorm

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent.parent
sys.path.insert(0, str(HERE))
import release_L1T as rl  # noqa: E402
rd = rl.rd
import standalone_DIGI as ds  # noqa: E402  (release_L1T.py put its folder on the path)
sim = ds.sim

sys.path.insert(0, str(HERE.parent.parent))
import soundtrack as snd  # noqa: E402

LSB = rl.TOWER_LSB
FIGSIZE = (12.8, 7.2)
ASPECT = 16 / 9
BG = "#0b0e14"
TXT, TXT2 = "#e8eaf0", "#aab2c0"
COL = {"signal": "#ff5555", "intime": "#6699ff", "early": "#cccc33", "late": "#ff9999", "noise": "#888888", "ecal": "#33cc66", "hcal": "#ff6644",
       "gold": "#ffcc33", "si": "#26364f", "yes": "#44dd77", "no": "#ff5555", "jet": "#ff66ff"}
SCENE_NAMES = {1: "recap", 2: "message", 3: "layer", 4: "jet", 5: "sums", 6: "menu"}
# a word of the trigger, said once, when the narration first uses it
WORDS = {"recap_forty": ("bunch crossing", "two bunches meet in the detector; only a filled place of the ring gives one"),
         "recap_belt": ("latency", "the fixed delay between a collision and the answer of the Level-1 trigger"),
         "message_where": ("trigger tower", "5 x 5 crystals and the tiles behind them: 0.087 x 0.087 in the barrel"),
         "message_tower": ("trigger primitive", "8 bits per calorimeter tower and bunch crossing: its transverse energy"),
         "message_weights": ("filter", "a weighted sum of samples: after minus before"),
         "layer_factors": ("Layer-1", "the first layer of the calorimeter trigger: it calibrates and adds"),
         "jet_seed": ("seed", "the tower a jet is built around: the largest of its neighbourhood"),
         "jet_rings": ("pile-up subtraction", "taking off what the crowd leaves in a region of that size"),
         "jet_calib": ("calibration", "a table that turns the energy seen into the energy of the true jet, on average"),
         "sums_chambers": ("track finder", "electronics that link stubs of several stations to a muon and measure its turn"),
         "sums_muons": ("stub", "a piece of track in one chamber: hits in at least four of its layers"),
         "menu_menu": ("menu", "the list of algorithms; the event is kept if any of them fires"),
         "menu_or": ("prescale", "keeping only one in N of the events an algorithm accepts")}


def K(x: float) -> str:
    return snd.short_number(x)


def G(x: float) -> str:
    """A number of GeV as it is said: 86 for 86.0, 17.5 for 17.5."""
    return f"{x:.1f}".rstrip("0").rstrip(".") if abs(x - round(x)) < 0.05 else f"{x:.1f}"


# the 80 rings of the trigger in pseudorapidity: edges for a colour mesh (the unused ring 29 goes with the first HF ring)
_E = np.concatenate([rl.TOWER_ETA[:29], rl.TOWER_ETA[30:42]])
ETA_EDGES = np.concatenate([-_E[::-1], _E[1:]])
PHI_EDGES = -math.pi + np.arange(73) * (2 * math.pi / 72)


class World:
    """Everything the scenes draw from."""

    def __init__(self):
        self.M = json.loads((HERE / "standalone_L1T_mixed.json").read_text())
        self.S = json.loads((HERE / "standalone_L1T_signal.json").read_text())
        self.I = json.loads((HERE / "standalone_L1T_intime.json").read_text())
        self.V = json.loads((HERE / "validate_L1T.json").read_text())
        self.GD = json.loads((rl.DIGIDIR / "standalone_DIGI_mixed.json").read_text())
        L = dict(np.load(HERE.parent / "l1t_mixed.npz"))
        self.L = L
        self.tow = L["tow"].astype(float) * LSB
        # the primitives on the same grid: ECAL + HCAL as sent, the HF spread over its width in phi
        prim = (L["ecal_raw"] + L["hcal_raw"]).astype(float)
        col = np.where(L["mp_of_col"] < 0, L["mp_of_col"] + 40, L["mp_of_col"] + 39)
        mp = rl.calo_to_mp(L["tp_HF_ieta"].astype(int))
        c = np.where(mp < 0, mp + 40, mp + 39)
        for k in range(4):
            m = k < L["tp_HF_wphi"]
            prim[c[m], (L["tp_HF_iphi"][m].astype(int) + k) % 72] += L["tp_HF_count"][m] / L["tp_HF_wphi"][m]
        self.prim = prim * LSB


def stage(fig):
    fig.clf()
    fig.patch.set_facecolor(BG)
    ax = fig.add_axes([0, 0, 1, 1], facecolor=BG)
    ax.set_xlim(-ASPECT, ASPECT); ax.set_ylim(-1, 1); ax.axis("off")
    ax.add_patch(plt.Rectangle((-ASPECT, -1), 2 * ASPECT, 2, facecolor=BG, edgecolor="none", zorder=-5))
    return ax


def chrome(fig, number, title, caption=None, word=None):
    fig.text(0.015, 0.955, f"Scene {number}: {title}", fontsize=15, weight="bold", color=TXT, va="center")
    fig.text(0.985, 0.955, "the Level-1 trigger of CMSSW in NumPy (standalone_L1T.py)", fontsize=9.5, color=TXT2, ha="right", va="center")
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


def counter(fig, x, y, value, label, color=TXT, fs=19):
    fig.text(x, y, value, fontsize=fs, color=color, va="center", weight="bold")
    fig.text(x, y - 0.04, label, fontsize=10, color=TXT2, va="center")


def ease(u):
    u = min(max(u, 0.0), 1.0)
    return u * u * (3 - 2 * u)


def bitline(fig, x, y, label, groups, note="", fs=13, alpha=1.0):
    fig.text(x, y, label, fontsize=fs - 1.5, color=TXT, va="center", alpha=alpha)
    xb = x + 0.0088 * (fs / 13) * (len(label) + 1.5)
    for j, g in enumerate(groups):
        fig.text(xb, y, g, fontsize=fs, color=COL["gold"], va="center", family="monospace", weight="bold", alpha=alpha,
                 bbox=dict(boxstyle="square,pad=0.22", facecolor="#1a2030", edgecolor=COL["gold"], lw=0.8, alpha=alpha))
        xb += 0.0102 * (fs / 13) * (len(g) + 1.6)
    if note:
        fig.text(xb + 0.004, y, note, fontsize=fs - 3, color=TXT2, va="center", alpha=alpha)


def box(ax, x, y, w, h, head, body, col="#1b2740", edge=TXT2, fs=11.5):
    ax.add_patch(plt.Rectangle((x, y), w, h, facecolor=col, edgecolor=edge, lw=1.0))
    ax.text(x + w / 2, y + 0.70 * h, head, color=COL["gold"], fontsize=fs, ha="center", va="center", weight="bold")
    ax.text(x + w / 2, y + 0.32 * h, body, color=TXT, fontsize=fs - 2, ha="center", va="center")


def tower_map(fig, rect, A, title, vmax=32.0, xlim=5.2):
    ax = fig.add_axes(rect, facecolor="#10141d")
    Z = np.ma.masked_less(A, 0.25).T
    ax.pcolormesh(ETA_EDGES, PHI_EDGES, Z, cmap="inferno", norm=LogNorm(0.25, vmax), rasterized=True)
    ax.set_xlim(-xlim, xlim); ax.set_ylim(-math.pi, math.pi)
    for s in ax.spines.values():
        s.set_color(TXT2)
    ax.tick_params(colors=TXT2, labelsize=9)
    ax.set_xlabel("pseudorapidity", color=TXT2, fontsize=10); ax.set_ylabel("azimuth", color=TXT2, fontsize=10)
    ax.set_title(title, color=TXT, fontsize=11.5)
    for x in (-3.0, -1.479, 1.479, 3.0):
        ax.axvline(x, color="#556", lw=0.6, ls=":")
    return ax


def circle(ax, eta, phi, r=0.4, **kw):
    t = np.linspace(0, 2 * math.pi, 80)
    for sh in (-2 * math.pi, 0.0, 2 * math.pi):
        ax.plot(eta + r * np.cos(t), phi + sh + r * np.sin(t), **kw)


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

    def draw(self, fig, k: float):
        key, u, val = self.at(k)
        self.render(fig, key, u)


# ---------------------------------------------------------------------------------------------------- 1 the recap
class RecapScene(Scene):
    number, title = 1, "the clock: forty million ticks, and a belt of 160 crossings"
    # one turn of the ring, drawn with 132 places: trains of filled places, the gaps of the kickers, the long gap of the dump
    RING = np.array([0 if (j % 11) >= 9 or j >= 126 else 1 for j in range(132)], bool)

    def __init__(self, W):
        super().__init__(W, [("memory", 0, 1, 9.0), ("forty", 0, 1, 13.0), ("belt", 0, 1, 15.0), ("budget", 0, 1, 10.0)])
        # the belt: 160 places; which are filled follows the same pattern of trains; a yes every 364 ticks on average
        self.pattern = np.array([0 if (j % 27) >= 18 else 1 for j in range(2000)], bool)
        self.yes = {150, 420}

    def render(self, fig, key, u):
        ax = stage(fig)
        M, c = self.W.M, self.W.V["clock"]
        inp = M["input"]
        cap = {"memory": "one bunch crossing, as the front ends hold it: nothing has left the detector",
               "forty": "forty million is the clock; a third of its ticks are empty places of the ring",
               "belt": "the trigger is a belt, not a desk: every crossing gets its own answer, 160 ticks after it stepped on",
               "budget": "meanwhile the data wait on the detector, one cell per crossing"}[key]
        chrome(fig, self.number, self.title, cap, key)
        if key == "memory":
            a = fig.add_axes([0.05, 0.30, 0.90, 0.48], facecolor=BG); a.set_xlim(0, 10); a.set_ylim(0, 1); a.axis("off")
            items = [("pixels", f"{inp['pixels']:,}", "digis, already cut in the chip"), ("strips", K(inp["strips_charged"]), "strips with charge, none cut yet"),
                     ("calorimeters", f"{inp['calo_frames']:,}", "frames: every crystal, every tile"), ("muon chambers", f"{inp['muon']:,}", "digis")]
            for j, (h, v, b) in enumerate(items):
                g = ease(u * 5 - j)
                if g <= 0.02:
                    continue
                x = 0.1 + 2.5 * j
                a.add_patch(plt.Rectangle((x, 0.1), 2.2, 0.8, facecolor="#1b2740", edgecolor=TXT2, lw=1.0, alpha=g))
                a.text(x + 1.1, 0.76, h, color=COL["gold"], fontsize=13, ha="center", weight="bold", alpha=g)
                a.text(x + 1.1, 0.50, v, color=TXT, fontsize=22, ha="center", weight="bold", alpha=g)
                a.text(x + 1.1, 0.26, b, color=TXT2, fontsize=10, ha="center", alpha=g)
            fig.text(0.5, 0.18, "each number waits in a memory on the detector, next to its sensor", color=TXT2, fontsize=12.5, ha="center")
            return
        if key == "forty":
            a = fig.add_axes([0.04, 0.12, 0.42, 0.42 * ASPECT], facecolor=BG); a.set_xlim(-1.25, 1.25); a.set_ylim(-1.25, 1.25); a.axis("off")
            n = len(self.RING)
            turn = u * 1.5                                               # the ring turns under the detector
            for j in range(n):
                t0, t1 = 2 * math.pi * (j / n + turn) + math.pi / 2, 2 * math.pi * ((j + 0.82) / n + turn) + math.pi / 2
                tt = np.linspace(t0, t1, 4)
                xy = np.concatenate([np.stack([0.92 * np.cos(tt), 0.92 * np.sin(tt)], 1), np.stack([1.08 * np.cos(tt[::-1]), 1.08 * np.sin(tt[::-1])], 1)])
                a.add_patch(plt.Polygon(xy, facecolor=COL["intime"] if self.RING[j] else "#1b2740", edgecolor="none"))
            a.plot([0, 0], [1.12, 1.24], color=COL["gold"], lw=3)
            a.text(0, 1.29, "CMS", color=COL["gold"], fontsize=11, ha="center", weight="bold")
            at_cms = self.RING[int(round((-turn) * n)) % n]
            a.text(0, 0.12, "collisions" if at_cms else "empty tick", color=COL["intime"] if at_cms else TXT2, fontsize=15, ha="center", weight="bold")
            a.text(0, -0.12, f"one turn: {c['of']:,} places, 25 ns apart", color=TXT2, fontsize=10.5, ha="center")
            a.text(0, -0.30, "blue: both beams have a bunch", color=COL["intime"], fontsize=10, ha="center")
            a.text(0, -0.46, "dark: gaps for the kickers", color=TXT2, fontsize=10, ha="center")
            g = [ease(u * 4.2 - 0.4 - j) for j in range(4)]
            if g[0] > 0.02:
                counter(fig, 0.52, 0.76, f"{c['bunch_hz'] / 1e6:.2f} million", f"ticks of the clock per second: {c['of']:,} places × {int(c['orbit_hz']):,} turns   (the “40 MHz”)", TXT)
            if g[1] > 0.02:
                counter(fig, 0.52, 0.60, f"{c['crossings_hz'] / 1e6:.1f} million", f"crossings with collisions per second: {c['filled']:,} filled places   ({100 * c['empty_fraction']:.0f} % are empty)", COL["gold"])
            if g[2] > 0.02:
                counter(fig, 0.52, 0.44, f"{c['l1_hz'] / 1e3:.0f} thousand", "per second: all the readout can follow", COL["yes"])
            if g[3] > 0.02:
                counter(fig, 0.52, 0.28, f"1 in {c['keep_one_in']:.0f}", "filled crossings can be kept", TXT)
                fig.text(0.52, 0.15, f"written without a trigger: {c['bytes_per_s_untriggered'] / 1e12:.0f} terabytes every second", color=TXT2, fontsize=12)
            return
        if key == "belt":
            nb = c["queue"]
            a = fig.add_axes([0.05, 0.50, 0.90, 0.22], facecolor=BG); a.set_xlim(-8, nb + 8); a.set_ylim(0, 1); a.axis("off")
            shift = 30 + u * 520.0                                        # ticks gone by: the film shows 520 ticks, 13 microseconds
            k0 = int(math.floor(shift)); frac = shift - k0
            out_id = k0 - nb                                              # the crossing that has just stepped off
            for j in range(nb + 1):
                cid = k0 - j                                              # the crossing at step j
                x = j + frac - 1
                if x < -0.5 or x > nb - 0.2:
                    continue
                col = COL["gold"] if cid in self.yes else (COL["intime"] if self.pattern[cid % len(self.pattern)] else "#1b2740")
                a.add_patch(plt.Rectangle((x + 0.1, 0.30), 0.8, 0.40, facecolor=col, edgecolor="none"))
            a.plot([0, 0], [0.18, 0.82], color=TXT2, lw=1.5); a.plot([nb, nb], [0.18, 0.82], color=COL["yes"], lw=2.5)
            a.text(0, 0.90, "a crossing steps on", color=TXT2, fontsize=11, ha="center")
            last_yes = max([y for y in self.yes if y <= out_id], default=None)
            said_yes = last_yes is not None and out_id - last_yes < 60
            a.text(nb + 7, 0.90, "the answer: YES" if said_yes else "the answer: no, no, no ...", color=COL["yes"] if said_yes else COL["no"], fontsize=12, ha="right", weight="bold")
            a.annotate("", xy=(nb * 0.62, 0.12), xytext=(nb * 0.38, 0.12), arrowprops=dict(arrowstyle="->", color=TXT2, lw=1.2))
            a.text(nb * 0.5, 0.0, "one step every 25 ns, for all of them at once", color=TXT2, fontsize=10.5, ha="center")
            b = fig.add_axes([0.05, 0.32, 0.90, 0.13], facecolor=BG); b.set_xlim(-8, nb + 8); b.set_ylim(0, 1); b.axis("off")
            stages = [(0, 30, "on the detector", "pulses rise, charge drifts"), (30, 52, "fibres", "to the cavern"), (52, 112, "calorimeter trigger, track finders", "calibrate, add, sort"),
                      (112, 132, "global trigger", f"{M['menu']['algorithms']} algorithms"), (132, 160, "the way back", "to every front end")]
            for x0, x1, h, t in stages:
                box(b, x0 + 0.6, 0.05, x1 - x0 - 1.2, 0.9, h, t, fs=10.5)
            g = [ease(u * 4.5 - 0.3 - j) for j in range(3)]
            if g[0] > 0.02:
                counter(fig, 0.08, 0.22, f"{nb} crossings", f"inside the trigger at any instant: {c['latency_us']:.0f} microseconds of beam", TXT)
            if g[1] > 0.02:
                counter(fig, 0.42, 0.22, f"{c['queue_filled']:.0f} of them", "with collisions", COL["intime"])
            if g[2] > 0.02:
                counter(fig, 0.62, 0.22, f"{c['queue_yes']:.2f} on average", f"will get a yes; none of them in {100 * c['queue_p0']:.0f} % of the time", COL["gold"])
            fig.text(0.5, 0.80, "nobody waits and nobody overtakes: each crossing is judged, in the order of arrival", color=TXT, fontsize=13, ha="center")
            return
        a2 = fig.add_axes([0.05, 0.30, 0.90, 0.22], facecolor=BG); a2.set_xlim(0, c["pipeline"]); a2.set_ylim(0, 1); a2.axis("off")
        pos = ease(u * 1.2) * c["latency_bx"]
        for j in range(c["pipeline"]):
            a2.add_patch(plt.Rectangle((j + 0.08, 0.3), 0.84, 0.4, facecolor=COL["gold"] if abs(j - pos) < 1.2 else ("#1b2740" if j < c["latency_bx"] else "#1f3a2a"),
                                       edgecolor="none"))
        a2.plot([c["latency_bx"]] * 2, [0.15, 0.85], color=COL["yes"], lw=2)
        a2.text(c["latency_bx"], 0.95, f"the answer: {c['latency_bx']} crossings later", color=COL["yes"], fontsize=11, ha="right")
        a2.text(0, 0.05, f"the memory of a strip chip: {c['pipeline']} cells, one per crossing", color=TXT2, fontsize=11)
        a2.text(c["pipeline"], 0.05, f"{c['buffer']} cells: kept after a yes, until read", color=COL["yes"], fontsize=11, ha="right")
        counter(fig, 0.10, 0.70, f"{c['latency_bx']} crossings", f"= {c['latency_us']:.0f} microseconds: the wait for the answer", COL["yes"])
        counter(fig, 0.45, 0.70, f"{c['pipeline']} cells", f"in the memory of a strip chip: {c['latency_bx']} + {c['buffer']}", COL["gold"])
        if u > 0.6:
            fig.text(0.10, 0.18, "a cell that gets no yes is simply overwritten", color=TXT2, fontsize=12.5)


# ---------------------------------------------------------------------------------------------------- 2 the message
class MessageScene(Scene):
    number, title = 2, "the message to the checkpoint: trigger primitives"

    def __init__(self, W):
        super().__init__(W, [("where", 0, 1, 12.0), ("tower", 0, 1, 10.0), ("weights", 0, 1, 11.0), ("hcal", 0, 1, 8.0), ("map", 0, 1, 9.0)])
        f = HERE / "towers3d_L1T_dark.png"
        self.img = plt.imread(f) if f.exists() else None
        ja = W.M["our_jet"]["jet"]
        self.count = int(ja["seed_ecal"])

    def render(self, fig, key, u):
        ax = stage(fig)
        W = self.W
        tp, V = W.M["tp"], W.V
        cap = {"where": "a trigger tower inside CMS: 25 crystals, and the tiles of the HCAL behind them",
               "tower": "25 crystals make a trigger tower; five crystals make a strip; the tower sends one number per crossing",
               "weights": "five weights that sum to zero: a pulse of an earlier crossing counts negative",
               "hcal": "the tiles: the depths of a tower added, and a share of the slice before taken off",
               "map": f"the message of this crossing: {tp['all']['n']:,} of {tp['all']['towers']:,} towers send a primitive above zero"}[key]
        chrome(fig, self.number, self.title, cap, key)
        if key == "where":
            if self.img is None:
                fig.text(0.5, 0.5, "run plot_towers3d_L1T.py --dark -o towers3d_L1T_dark.png", color=TXT2, fontsize=14, ha="center")
                return
            h, w = self.img.shape[:2]
            cut = int(0.60 * w)                                           # the left panel is the detector, the right one the tower
            a = fig.add_axes([0.02, 0.10, 0.56, 0.78], facecolor=BG); a.imshow(self.img[:, :cut]); a.axis("off")
            g = ease(u * 2.2 - 0.9)
            if g > 0.02:
                b = fig.add_axes([0.59, 0.10, 0.39, 0.78], facecolor=BG); b.imshow(self.img[:, cut:], alpha=g); b.axis("off")
            return
        if key == "tower":
            a = fig.add_axes([0.06, 0.16, 0.36, 0.64], facecolor=BG); a.set_xlim(-0.3, 5.3); a.set_ylim(-0.3, 5.3); a.axis("off"); a.set_aspect("equal")
            ns = int(ease(u * 1.6) * 5 + 0.001)
            for i in range(5):
                for j in range(5):
                    a.add_patch(plt.Rectangle((i + 0.04, j + 0.04), 0.92, 0.92, facecolor=COL["ecal"] if i < ns else "#1b2740", edgecolor=TXT2, lw=0.8, alpha=0.85 if i < ns else 1))
            for i in range(ns):
                a.add_patch(plt.Rectangle((i + 0.0, 0.0), 1.0, 5.0, facecolor="none", edgecolor=COL["gold"], lw=2.0))
            a.text(2.5, 5.15, "a trigger tower: 5 × 5 crystals", color=TXT, fontsize=12, ha="center")
            a.text(2.5, -0.25, "a strip: five crystals, added sample by sample", color=COL["gold"], fontsize=11, ha="center")
            steps = ["each sample of a crystal → transverse energy", "five crystals → one strip", "five weights on the strip, negative → zero",
                     "keep only a peak in time", "five strips → the tower", "8 bits, steps of 0.5 GeV"]
            for j, s in enumerate(steps):
                if ease(u * 7 - j) > 0.3:
                    fig.text(0.50, 0.76 - 0.075 * j, f"{j + 1}   {s}", color=TXT if j < 5 else COL["gold"], fontsize=13)
            if u > 0.8:
                fig.text(0.50, 0.29, "the seed tower of our jet, ECAL", color=TXT2, fontsize=11)
                bitline(fig, 0.50, 0.24, f"{self.count} =", [rl.bits(self.count, 8)], note=f"= {self.count * LSB:.1f} GeV", fs=13)
        elif key == "weights":
            a = panel(fig, [0.06, 0.48, 0.52, 0.36], "time [ns], 0 = the peak of our crossing", "", "one crystal: pulses of sixteen crossings, one on top of the other")
            t = np.linspace(-330, 130, 600)
            nb = int(ease(u * 1.5) * 12 + 0.001)
            for b in range(-nb, 4):
                y = rd.ecal_shape("EB", t - 25.0 * b)
                a.plot(t, y * (1.0 if b == 0 else 0.45), color=COL["signal"] if b == 0 else (COL["early"] if b < 0 else COL["late"]), lw=2.4 if b == 0 else 1.0, alpha=1 if b == 0 else 0.7)
            ts = (np.arange(10) - rd.ECAL_SOI) * 25.0
            a.plot(ts, rd.ecal_shape("EB", ts), "o", color="white", ms=5)
            a.set_xlim(-330, 130); a.set_ylim(0, 1.15)
            b_ = panel(fig, [0.06, 0.12, 0.52, 0.24], "sample", "weight", "")
            w = rd.ECAL_TP_W
            xs = np.arange(rd.ECAL_TP_FIRST + 1, rd.ECAL_TP_FIRST + 6)
            b_.bar(xs, w, color=[COL["early"] if v < 0 else COL["ecal"] for v in w], width=0.7)
            for x, v in zip(xs, w):
                b_.text(x, v + (0.06 if v > 0 else -0.16), f"{int(round(v * 64))}/64", color=TXT, fontsize=10, ha="center")
            b_.set_xlim(0.4, 10.6); b_.set_xticks(range(1, 11)); b_.set_ylim(-0.85, 0.75); b_.axhline(0, color=TXT2, lw=0.8)
            r = {int(k): v for k, v in V["EB_tp"]["by_bx"].items()}
            c_ = panel(fig, [0.66, 0.30, 0.30, 0.54], "bunch crossing of the pulse", "answer of the filter", "what a pulse of each crossing counts")
            bx = np.arange(-12, 4)
            g = ease(u * 1.6 - 0.4)
            vals = np.array([r[b] for b in bx]) * g
            c_.bar(bx, vals, color=[COL["signal"] if b == 0 else (COL["early"] if b < 0 else COL["late"]) for b in bx], width=0.75)
            c_.axhline(0, color=TXT2, lw=0.8); c_.set_ylim(-0.7, 1.15)
            if u > 0.75:
                fig.text(0.66, 0.19, f"early crossings: {V['EB_tp']['early']:+.2f}     late: {V['EB_tp']['late']:+.2f}", color=TXT, fontsize=12)
                fig.text(0.96, 0.135, f"a steady crowd counts as {V['EB_tp']['steady']:.2f} of one", color=COL["gold"], fontsize=12, weight="bold", ha="right")
        elif key == "hcal":
            h = V["hcal_tp"]
            bx = np.arange(-4, 2)
            a = panel(fig, [0.08, 0.20, 0.50, 0.60], "bunch crossing of the pulse", "what it adds to the primitive of our crossing", "an HCAL tower")
            g = ease(u * 1.8 - 0.5)
            plain = np.array([h["plain"][str(b)] for b in bx]); resp = np.array([h["response"][str(b)] for b in bx])
            a.bar(bx - 0.2, plain, width=0.4, color="#777777", label="the slice of our crossing alone")
            a.bar(bx + 0.2, plain + (resp - plain) * g, width=0.4, color=COL["hcal"], label=f"minus {rd.HCAL_TP_WEIGHT[0]}/256 of the slice before")
            a.axhline(0, color=TXT2, lw=0.8); a.set_ylim(-0.25, 1.15)
            a.legend(facecolor="#10141d", edgecolor=TXT2, labelcolor=TXT, fontsize=10, loc="upper left")
            hb = W.M["tp"]["HBHE"]
            counter(fig, 0.66, 0.70, f"{h['plain']['-1']:.2f} → {h['response']['-1']:+.2f}", "what a pulse of the crossing before counts", COL["hcal"])
            if u > 0.55:
                counter(fig, 0.66, 0.52, f"{hb['sum_no_subtraction']:.0f} → {hb['sum']:.0f} GeV", "all HB and HE primitives of our event", TXT)
                counter(fig, 0.66, 0.34, f"{h['steady_plain']:.2f} → {h['steady']:.2f}", "a crowd equal in every crossing, in units of one", COL["gold"])
        else:
            g = ease(u * 1.5)
            a = tower_map(fig, [0.07, 0.15, 0.58, 0.68], W.prim * (g > 0.02), "the primitives of our crossing [GeV]")
            circle(a, *W.M["axis"], color=COL["jet"], lw=1.5)
            a.text(W.M["axis"][0], W.M["axis"][1] + 0.5, "our jet", color=COL["jet"], fontsize=10, ha="center")
            y = 0.76
            for nm in ("EB", "EE", "HB", "HE", "HF"):
                t = tp[nm]
                fig.text(0.70, y, f"{nm}", color=COL["gold"], fontsize=13, weight="bold")
                fig.text(0.75, y, f"{t['n']:,} of {t['towers']:,} towers,  {t['sum']:,.1f} GeV", color=TXT, fontsize=12)
                y -= 0.065
            counter(fig, 0.70, 0.36, f"{tp['all']['n']:,} of {tp['all']['towers']:,}", "towers send a primitive above zero", COL["gold"])
            counter(fig, 0.70, 0.22, f"{tp['all']['sum']:,.1f} GeV", "in all, in steps of 0.5 GeV", TXT)


# ---------------------------------------------------------------------------------------------------- 3 Layer-1
class LayerScene(Scene):
    number, title = 3, "Layer-1: calibrate each primitive, add ECAL and HCAL"

    def __init__(self, W):
        super().__init__(W, [("factors", 0, 1, 10.0), ("towers", 0, 1, 10.0)])

    def render(self, fig, key, u):
        stage(fig)
        W = self.W
        l1 = W.M["layer1"]
        cap = {"factors": "a factor for every primitive, by its ring and by its energy, read from a table of the release",
               "towers": f"{l1['towers']['n']:,} towers of {l1['towers']['of']:,} above zero: this grid is all the jet trigger will see"}[key]
        chrome(fig, self.number, self.title, cap, key)
        if key == "factors":
            for j, (det, rings, title) in enumerate((("ECal", (1, 17, 20, 25, 27), "ECAL"), ("HCal", (1, 15, 16, 20, 28), "HCAL"))):
                a = panel(fig, [0.07 + 0.31 * j, 0.20, 0.26, 0.60], "transverse energy of the primitive [GeV]", "calibrated / sent" if j == 0 else "", title)
                lut = rl.layer1_lut(det)
                c = np.arange(1, 81)
                n = int(ease(u * 1.6) * len(rings) + 0.999)
                for k_, r in enumerate(rings[:n]):
                    a.step(c * LSB, lut[r - 1, c] / c, where="mid", lw=1.8, label=f"ring {r}", color=plt.cm.viridis(0.15 + 0.2 * k_))
                a.set_xlim(0, 40); a.set_ylim(-0.05, 1.5)
                a.legend(facecolor="#10141d", edgecolor=TXT2, labelcolor=TXT, fontsize=9, loc="lower right")
            if u > 0.5:
                e, h = l1["ECal"], l1["HCal"]
                counter(fig, 0.70, 0.72, f"{e['before']:.1f} → {e['after']:.1f} GeV", f"ECAL: {e['zeroed']} primitives set to zero", COL["ecal"], fs=16)
                counter(fig, 0.70, 0.56, f"{h['before']:.1f} → {h['after']:.1f} GeV", f"HCAL: {h['zeroed']} primitives set to zero", COL["hcal"], fs=16)
                counter(fig, 0.70, 0.40, f"{l1['HF']['before']:,.1f} → {l1['HF']['after']:,.1f} GeV", "HF", TXT, fs=16)
                fig.text(0.70, 0.25, "a barrel tile primitive of one count,\n0.5 GeV, is mostly noise: its factor is zero", color=TXT2, fontsize=11, va="top")
        else:
            g = ease(u * 1.4)
            a = tower_map(fig, [0.07, 0.15, 0.58, 0.68], W.prim * (1 - g) + W.tow * g, "the towers after Layer-1 [GeV]")
            circle(a, *W.M["axis"], color=COL["jet"], lw=1.5)
            t = l1["towers"]
            counter(fig, 0.70, 0.72, f"{t['before']:,.1f} GeV", "the primitives held", TXT2)
            counter(fig, 0.70, 0.58, f"{t['sum']:,.1f} GeV", "the towers hold", COL["gold"])
            w = W.M["our_jet"]["jet"]["seed_word"]
            fig.text(0.70, 0.44, "a tower travels as 16 bits:", color=TXT, fontsize=12)
            bitline(fig, 0.70, 0.38, "", [w["bits"][:3], w["bits"][3:7], w["bits"][7:]], fs=12)
            fig.text(0.70, 0.32, f"9 bits of energy: {w['et']} counts = {w['et'] * LSB:.1f} GeV", color=TXT2, fontsize=10)
            fig.text(0.70, 0.29, "(the seed tower of our jet)", color=TXT2, fontsize=10)
            fig.text(0.70, 0.25, "and 7 bits on how ECAL and HCAL share it", color=TXT2, fontsize=10)


# ---------------------------------------------------------------------------------------------------- 4 the jet
class JetScene(Scene):
    number, title = 4, "a Level-1 jet: 81 towers around a seed"

    def __init__(self, W):
        super().__init__(W, [("seed", 0, 1, 10.0), ("sum", 0, 1, 7.0), ("rings", 0, 1, 11.0), ("calib", 0, 1, 10.0), ("alone", 0, 1, 9.0), ("all", 0, 1, 11.0)])

    def grid(self, fig, rect, j, u_mask=0.0, show_sum=False):
        a = fig.add_axes(rect, facecolor=BG); a.set_xlim(-0.2, 9.2); a.set_ylim(-0.2, 9.2); a.axis("off"); a.set_aspect("equal")
        w = np.array(j["window"], float) * LSB
        vmax = w.max()
        for i in range(9):
            for k in range(9):
                v = w[i, k]
                seed = (i == 4 and k == 4)
                fc = plt.cm.inferno(0.15 + 0.75 * (v / vmax) ** 0.5) if v > 0 else "#141926"
                a.add_patch(plt.Rectangle((k + 0.03, 8 - i + 0.03), 0.94, 0.94, facecolor=fc, edgecolor=COL["gold"] if seed else "#39415a", lw=2.5 if seed else 0.6))
                if v > 0:
                    a.text(k + 0.5, 8 - i + 0.5, f"{v:.1f}", color="black" if v / vmax > 0.45 else TXT, fontsize=9.5, ha="center", va="center", weight="bold" if seed else "normal")
                if u_mask > 0 and not seed:
                    m = rl.JET_MASK[8 - k][i]
                    a.text(k + 0.86, 8 - i + 0.82, "≥" if m == 2 else ">", color=COL["gold"], fontsize=7.5, ha="center", va="center", alpha=u_mask)
        a.text(4.5, 9.12, "azimuth →", color=TXT2, fontsize=9, ha="center")
        a.text(-0.12, 4.5, "pseudorapidity →", color=TXT2, fontsize=9, ha="center", va="center", rotation=90)
        return a

    def render(self, fig, key, u):
        stage(fig)
        W = self.W
        M, S = W.M, W.S
        j, ja = M["our_jet"]["jet"], S["our_jet"]["jet"]
        js = M["jets"]
        true = next(x for x in M["jet_list"] if x["tag"] == "ours")["true_pt"]
        cap = {"seed": f"a seed: a tower of at least {rl.JET_SEED * LSB:.0f} GeV that is the largest of the 9 × 9 towers around it",
               "sum": "the energy of the jet: the sum of the 81 towers",
               "rings": "the crowd: what the same nine rings hold all around the beam, scaled to the size of the jet",
               "calib": "the calibration: a table, by ring and by energy, tuned on simulated jets",
               "alone": "the same jet without the crowd",
               "all": f"the event at the checkpoint: {js['jets']} jets; the {len(M['true_jets'])} true jets of the family above 30 GeV are among them"}[key]
        chrome(fig, self.number, self.title, cap, key)
        i = [s[0] for s in self.seg].index(key)
        if key == "all":
            a = tower_map(fig, [0.07, 0.15, 0.58, 0.68], W.tow, "towers, Level-1 jets (squares) and true jets (circles)")
            n = int(ease(u * 1.3) * len(M["jet_list"]) + 0.999)
            for t in M["true_jets"]:
                circle(a, t["eta"], t["phi"], color=COL["jet"], lw=1.3)
            for q in M["jet_list"][:n]:
                c = COL["gold"] if q["tag"] == "ours" else (COL["signal"] if q["tag"] == "family" else COL["intime"])
                a.plot([q["eta"]], [q["phi"]], "s", mfc="none", mec=c, ms=13, mew=2)
                a.text(q["eta"] + 0.22, q["phi"] + 0.12, G(q["hw"] * LSB), color=c, fontsize=10, weight="bold")
            fig.text(0.69, 0.80, "Level-1      true jet", color=TXT2, fontsize=11)
            y = 0.75
            for q in M["jet_list"][:n]:
                c = COL["gold"] if q["tag"] == "ours" else (COL["signal"] if q["tag"] == "family" else COL["intime"])
                fig.text(0.69, y, f"{q['hw'] * LSB:6.1f} GeV", color=c, fontsize=12, family="monospace")
                fig.text(0.80, y, f"{q['true_pt']:5.1f} GeV" if q["true_pt"] else "the crowd", color=TXT if q["true_pt"] else TXT2, fontsize=12, family="monospace")
                y -= 0.052
            fig.text(0.69, 0.19, f"{js['seed_candidates']} towers reach the seed threshold, {js['seeds']} are seeds,\n{js['dropped']} have nothing left after the subtraction", color=TXT2, fontsize=10.5, va="top")
            return
        if key == "alone":
            self.grid(fig, [0.03, 0.14, 0.40, 0.70], ja)
            fig.text(0.23, 0.875, "the family alone", color=COL["signal"], fontsize=13, ha="center", weight="bold")
            rows = [("", "alone", "with its crowd"), ("81 towers", ja["raw"], j["raw"]), ("pile-up estimate", ja["pu"], j["pu"]), ("left", ja["net"], j["net"]), ("Level-1 jet", ja["hw"], j["hw"])]
            y = 0.72
            for k_, (lab, a_, b_) in enumerate(rows):
                if ease(u * 6 - k_) < 0.3:
                    break
                big = k_ == len(rows) - 1
                fig.text(0.50, y, lab, color=TXT2 if not big else COL["gold"], fontsize=13)
                fig.text(0.70, y, a_ if k_ == 0 else f"{a_ * LSB:.1f} GeV", color=COL["signal"], fontsize=15 if big else 13, weight="bold" if big else "normal")
                fig.text(0.84, y, b_ if k_ == 0 else f"{b_ * LSB:.1f} GeV", color=TXT, fontsize=15 if big else 13, weight="bold" if big else "normal")
                y -= 0.085
            if u > 0.85:
                fig.text(0.50, 0.25, f"the crowd adds {(j['raw'] - ja['raw']) * LSB:.1f} GeV to the towers, and the subtraction takes {(j['pu'] - ja['pu']) * LSB:.1f} more", color=TXT2, fontsize=11.5)
            return
        self.grid(fig, [0.03, 0.14, 0.40, 0.70], j, u_mask=ease(u * 2 - 0.8) if key == "seed" else 0.0)
        if key == "seed":
            fig.text(0.50, 0.74, f"the seed of our jet: {j['seed'] * LSB:.1f} GeV", color=COL["gold"], fontsize=15, weight="bold")
            if u > 0.4:
                fig.text(0.50, 0.63, "two equal towers must not both be seeds:", color=TXT, fontsize=12.5)
                fig.text(0.50, 0.57, "on one side the seed must be larger ( > ),", color=TXT2, fontsize=12)
                fig.text(0.50, 0.52, "on the other larger or equal ( ≥ )", color=TXT2, fontsize=12)
            if u > 0.75:
                fig.text(0.50, 0.40, f"{js['seed_candidates']} towers of the event reach {rl.JET_SEED * LSB:.0f} GeV", color=TXT, fontsize=12.5)
                fig.text(0.50, 0.34, f"{js['seeds']} of them are the largest of their window", color=TXT, fontsize=12.5)
            return
        lines = [(f"81 towers", f"{j['raw'] * LSB:.1f} GeV", TXT)]
        if i >= 2:
            lines.append((f"− nine rings {j['rings'] * LSB:.1f} GeV × 9/72", f"{j['pu'] * LSB:.1f} GeV", COL["intime"]))
            lines.append(("left", f"{j['net'] * LSB:.1f} GeV", TXT))
        if i >= 3:
            lines.append((f"× {j['mult']}/512  + {j['add'] * LSB:.1f} GeV", f"{j['hw'] * LSB:.1f} GeV", COL["gold"]))
        y = 0.80
        nshow = len(lines) if i > 1 and key != "rings" and key != "calib" else len(lines)
        for k_, (lab, v, c) in enumerate(lines):
            last_new = (key == "rings" and k_ >= 1) or (key == "calib" and k_ == 3) or (key == "sum" and k_ == 0)
            if last_new and u < (0.55 if key != "sum" else 0.3):
                continue
            fig.text(0.47, y, lab, color=TXT2, fontsize=12.5); fig.text(0.74, y, v, color=c, fontsize=15, weight="bold")
            y -= 0.06
        if key == "rings":
            a = panel(fig, [0.47, 0.13, 0.48, 0.40], "ring of towers (pseudorapidity →)", "sum of the 72 towers [GeV]", "")
            rs = W.L["ring_sum"].astype(float) * LSB
            g = ease(u * 1.5)
            colc = np.where(W.L["mp_of_col"] < 0, W.L["mp_of_col"] + 40, W.L["mp_of_col"] + 39)
            c0 = int(j["mp"] + 40 if j["mp"] < 0 else j["mp"] + 39)
            cols = [COL["intime"] if abs(k_ - c0) <= 4 else "#555c70" for k_ in range(80)]
            a.bar(np.arange(80), rs * g, color=cols, width=0.85)
            a.set_xlim(-1, 80); a.set_xticks([0, 12, 40, 67, 79]); a.set_xticklabels(["−5.2", "−3", "0", "3", "5.2"])
            a.text(c0, rs.max() * 0.9, "the nine rings\nof our jet", color=COL["intime"], fontsize=10, ha="center", va="top")
        if key == "calib":
            a = panel(fig, [0.47, 0.13, 0.48, 0.40], "left after the subtraction [GeV]", "Level-1 jet [GeV]", "")
            x = np.arange(2, 400)
            for mp, c, lab in ((abs(j["mp"]), COL["gold"], f"ring {abs(j['mp'])}: our jet"), (5, "#8899bb", "ring 5"), (33, "#667799", "ring 33 (HF)")):
                a.plot(x * LSB, rl.jet_calibration(x, np.full(len(x), mp))[0] * LSB, color=c, lw=2.2 if c == COL["gold"] else 1.3, label=lab)
            a.plot(x * LSB, x * LSB, color=TXT2, lw=0.8, ls="--", label="no calibration")
            if u > 0.5:
                a.plot([j["net"] * LSB], [j["hw"] * LSB], "o", color=COL["signal"], ms=10)
                a.axhline(true, color=COL["jet"], lw=1.2, ls=":")
                a.text(195, true + 4, f"the true jet: {true:.1f} GeV", color=COL["jet"], fontsize=10.5, ha="right")
            a.set_xlim(0, 200); a.set_ylim(0, 260)
            a.legend(facecolor="#10141d", edgecolor=TXT2, labelcolor=TXT, fontsize=9.5, loc="lower right")


# ---------------------------------------------------------------------------------------------------- 5 sums and muons
class SumsScene(Scene):
    number, title = 5, "the rest of the checkpoint: sums and muons"

    def __init__(self, W):
        super().__init__(W, [("sums", 0, 1, 9.0), ("chambers", 0, 1, 13.0), ("muons", 0, 1, 13.0)])

    def render(self, fig, key, u):
        stage(fig)
        W = self.W
        S, mu = W.M["sums"], W.M["muons"]
        cap = {"sums": "four numbers for the whole event, from the same towers and jets",
               "chambers": "the muon detectors send pieces of track; three track finders share the detector",
               "muons": f"{mu['digis_all']:,} digis in the muon chambers; {len(mu['stubs'])} stubs; {mu['stubs_now']} of them in our crossing"}[key]
        chrome(fig, self.number, self.title, cap, key)
        if key == "sums":
            items = [("ETT", "all transverse energy in the towers, barrel and endcaps", TXT), ("HTT", f"the jets above {rl.HTT_JET_MIN * LSB:.0f} GeV, added", COL["gold"]),
                     ("ETMHF", "missing transverse energy: the towers do not balance", COL["intime"]), ("HTMHF", "the same from the jets", COL["hcal"])]
            a = panel(fig, [0.30, 0.18, 0.62, 0.62], "GeV", "", "")
            g = ease(u * 1.5)
            vals = [S[k_]["gev"] for k_, _, _ in items]
            a.barh(range(4), np.array(vals) * g, color=[c for _, _, c in items], height=0.55)
            a.set_yticks(range(4)); a.set_yticklabels([k_ for k_, _, _ in items], color=TXT, fontsize=13); a.invert_yaxis()
            a.set_xlim(0, max(vals) * 1.25)
            for k_, (nm, lab, c) in enumerate(items):
                a.text(vals[k_] * g + max(vals) * 0.015, k_, f"{vals[k_]:.1f} GeV", color=TXT, fontsize=13, va="center", weight="bold")
                a.text(max(vals) * 1.23, k_ + 0.38, lab, color=TXT2, fontsize=10, ha="right")
            fig.text(0.04, 0.60, "the towers:", color=TXT2, fontsize=12); fig.text(0.04, 0.54, f"{W.M['layer1']['towers']['n']:,} above zero", color=TXT, fontsize=14, weight="bold")
            fig.text(0.04, 0.40, "the jets:", color=TXT2, fontsize=12); fig.text(0.04, 0.34, f"{S['HTT']['jets']} count for HTT", color=TXT, fontsize=14, weight="bold")
            return
        cands = mu["candidates"]
        now = [s for s in mu["stubs"] if s["bx"] == 0]
        if key == "chambers":
            a = fig.add_axes([0.05, 0.14, 0.50, 0.70], facecolor=BG); a.set_xlim(-0.3, 11.6); a.set_ylim(-0.4, 8.2); a.axis("off"); a.set_aspect("equal")
            a.add_patch(plt.Polygon([(0, 0), (7.15, 7.7), (0, 7.7)], facecolor="#3a1f24", edgecolor="none"))
            a.add_patch(plt.Polygon([(0, 0), (11, 6.95), (11, 7.7), (7.15, 7.7)], facecolor="#3a2f1a", edgecolor="none"))
            a.add_patch(plt.Polygon([(0, 0), (11, 2.01), (11, 6.95)], facecolor="#1c3524", edgecolor="none"))
            a.add_patch(plt.Rectangle((0, 0), 5.54, 2.95, facecolor="#26364f", edgecolor="none")); a.text(2.7, 1.5, "tracker,\ncalorimeters", color=TXT2, fontsize=10, ha="center", va="center")
            a.add_patch(plt.Rectangle((0, 2.95), 6.3, 0.85, facecolor="#555b6b", edgecolor="none")); a.text(3.1, 3.37, "solenoid", color=TXT, fontsize=9, ha="center", va="center")
            g = ease(u * 3.0)
            for j, (r0, r1) in enumerate(((3.8, 4.2), (4.8, 5.2), (5.8, 6.2), (6.7, 7.05))):
                a.add_patch(plt.Rectangle((0, r0), 6.5, r1 - r0, facecolor=COL["signal"], edgecolor="none", alpha=g))
                a.text(0.5, 0.5 * (r0 + r1), f"MB{j + 1}", color="white", fontsize=8, ha="center", va="center", alpha=g)
            for j, (z0, z1) in enumerate(((6.7, 7.0), (7.7, 8.0), (8.7, 9.0), (9.7, 10.0))):
                a.add_patch(plt.Rectangle((z0, 1.0), z1 - z0, 5.9, facecolor=COL["ecal"], edgecolor="none", alpha=g))
                a.text(0.5 * (z0 + z1), 0.65, f"ME{j + 1}", color=COL["ecal"], fontsize=8, ha="center", va="center", alpha=g)
            for (x1, y1, lab) in ((7.15, 7.7, "0.83"), (11, 6.95, "1.24"), (11, 2.01, "2.4")):
                a.plot([0, x1], [0, y1], color=TXT2, lw=0.8, ls="--"); a.text(x1 + 0.1, y1 + 0.1, lab, color=TXT2, fontsize=9)
            if u > 0.45:
                a.text(2.0, 7.95, "barrel finder", color=COL["signal"], fontsize=11, weight="bold", ha="center")
                a.text(9.4, 7.95, "overlap", color=COL["gold"], fontsize=11, weight="bold", ha="center")
                a.text(10.85, 3.2, "endcap\nfinder", color=COL["ecal"], fontsize=10, weight="bold", ha="center")
            a.plot([0], [0], "o", color=TXT, ms=4); a.text(5.5, -0.3, "the beam", color=TXT2, fontsize=9, ha="center")
            dg = mu["digis"]
            fig.text(0.60, 0.78, "barrel: drift tubes", color=COL["signal"], fontsize=13, weight="bold")
            fig.text(0.60, 0.735, "slow, up to fifteen crossings; staggered layers find the right one", color=TXT2, fontsize=10.5)
            fig.text(0.60, 0.66, "endcaps: cathode strip chambers", color=COL["ecal"], fontsize=13, weight="bold")
            fig.text(0.60, 0.615, "wires give the crossing, strips the azimuth to half a strip", color=TXT2, fontsize=10.5)
            fig.text(0.60, 0.54, "RPC and GEM", color=COL["intime"], fontsize=13, weight="bold")
            fig.text(0.60, 0.495, "fast chambers that confirm the time and add points", color=TXT2, fontsize=10.5)
            if u > 0.6:
                n_dt = sum(1 for s in mu["stubs"] if s["det"] == "DT")
                counter(fig, 0.60, 0.36, f"{mu['digis_all']:,} digis", f"{dg['DT']} drift tubes, {dg['CSC']:,} strips, {dg['CSCwire']} wire groups, {dg['RPC']} RPC, {dg['GEM']} GEM", TXT)
                counter(fig, 0.60, 0.22, f"{len(mu['stubs'])} stubs", f"{n_dt} in the barrel, {len(mu['stubs']) - n_dt} in the endcaps", COL["gold"])
            return
        for j, c in enumerate(cands[:2]):
            a = panel(fig, [0.07 + 0.31 * j, 0.20, 0.25, 0.58], "endcap station", "azimuth of the stub [rad]", f"endcap, pseudorapidity {c['eta']:+.2f}")
            st = sorted([s for s in now if (s["eta"] > 0) == (c["eta"] > 0) and abs(s["eta"] - c["eta"]) < 0.3 and abs(s["phi"] - c["phi"]) < 0.3], key=lambda s: s["station"])
            n = int(ease(u * 1.6 - 0.3 * j) * len(st) + 0.999)
            a.plot([s["station"] for s in st[:n]], [s["phi"] for s in st[:n]], "o-", color=COL["intime"], ms=11, lw=1.5)
            a.set_xlim(0.5, 4.5); a.set_xticks([1, 2, 3, 4])
            ph = [s["phi"] for s in st]
            a.set_ylim(min(ph) - 0.08, max(ph) + 0.08)
            if n == len(st):
                a.text(0.5, 0.06, f"turn {abs(c['turn']):.2f} rad → {c['et']:.1f} GeV", transform=a.transAxes, color=COL["gold"], fontsize=11.5, ha="center", weight="bold")
        counter(fig, 0.72, 0.72, f"{len(mu['stubs'])} stubs", "four layers of one chamber, in one crossing", TXT)
        if u > 0.35:
            counter(fig, 0.72, 0.58, f"{mu['stubs_now']} in our crossing", "the others belong to earlier and later ones", COL["intime"])
        if u > 0.6:
            counter(fig, 0.72, 0.44, f"{len(cands)} muon candidates", "stubs of four stations in a row", COL["gold"])
            fig.text(0.72, 0.31, "both come from collisions of the crowd,\nnot from our family", color=TXT2, fontsize=11.5, va="top")
        if u > 0.8:
            tr = W.V.get("muon_truth", [])
            if tr:
                fig.text(0.72, 0.20, "true transverse momenta: " + " and ".join(f"{t['pt_first']:.1f}" for t in tr) + " GeV\none constant for the turn is a crude ruler", color=TXT2, fontsize=10.5, va="top")


# ---------------------------------------------------------------------------------------------------- 6 the menu
class MenuScene(Scene):
    number, title = 6, "the global trigger: a menu of 465 questions"
    LADDER = ("L1_SingleJet35", "L1_SingleJet60", "L1_SingleJet90", "L1_SingleJet120", "L1_SingleJet180")

    def __init__(self, W):
        super().__init__(W, [("menu", 0, 1, 10.0), ("ladder", 0, 1, 11.0), ("alone", 0, 1, 11.0), ("or", 0, 1, 10.0)])
        self.thr = {s: {r["name"]: r for r in N["ladder"]} for s, N in (("mixed", W.M), ("signal", W.S))}

    def render(self, fig, key, u):
        stage(fig)
        W = self.W
        Gm = W.M["menu"]
        kinds = W.V["menu"]["kinds"]
        best = W.M["jet_list"][0]["hw"] * LSB
        alone = next(x for x in W.S["jet_list"] if x["tag"] == "ours")["hw"] * LSB
        cap = {"menu": f"{Gm['algorithms']} algorithms: each asks one question of the jets, the sums, the muons, the electrons and the taus",
               "ladder": "the single-jet ladder: is there a jet above this threshold?",
               "alone": "without the crowd our jet would have been one rung higher",
               "or": "the event is kept if any algorithm says yes"}[key]
        chrome(fig, self.number, self.title, cap, key)
        if key == "menu":
            a = panel(fig, [0.24, 0.20, 0.44, 0.60], "algorithms", "", "by the first kind of object they ask for")
            names = list(kinds)
            g = ease(u * 1.5)
            a.barh(range(len(names)), [kinds[n] * g for n in names], color=COL["intime"], height=0.6)
            a.set_yticks(range(len(names))); a.set_yticklabels(names, color=TXT, fontsize=12); a.invert_yaxis()
            for k_, n in enumerate(names):
                a.text(kinds[n] * g + 3, k_, str(kinds[n]), color=TXT, fontsize=12, va="center")
            a.set_xlim(0, max(kinds.values()) * 1.15)
            counter(fig, 0.74, 0.70, f"{Gm['algorithms']}", "algorithms in the menu of 2025", COL["gold"])
            if u > 0.6:
                counter(fig, 0.74, 0.52, f"{Gm['n_unknown']}", "ask for electrons, photons or taus:\n", TXT2)
                fig.text(0.74, 0.445, "this script does not build those", color=TXT2, fontsize=10)
            return
        if key in ("ladder", "alone"):
            a = fig.add_axes([0.08, 0.30, 0.84, 0.36], facecolor=BG); a.set_xlim(0, 210); a.set_ylim(-1, 1.6); a.axis("off")
            a.plot([0, 205], [0, 0], color=TXT2, lw=1.5)
            sample = "mixed" if key == "ladder" else "signal"
            val = best if key == "ladder" else alone
            g = ease(u * 1.6)
            x = val * g
            for nm in self.LADDER:
                r = self.thr[sample][nm]
                ok = r["threshold"] <= x
                a.plot([r["threshold"]] * 2, [-0.25, 0.25], color=COL["yes"] if ok else COL["no"], lw=5)
                a.text(r["threshold"], -0.55, f"{r['threshold']:.0f}", color=COL["yes"] if ok else COL["no"], fontsize=15, ha="center", weight="bold")
            a.text(205, -0.55, "GeV", color=TXT2, fontsize=11)
            a.plot([x], [0.42], "v", color=COL["gold"], ms=18)
            a.text(x, 0.85, f"{val:.1f} GeV" if g > 0.97 else "", color=COL["gold"], fontsize=17, ha="center", weight="bold")
            if key == "alone":
                a.plot([best], [0.42], "v", color=TXT2, ms=13)
                a.text(best, 1.25, f"with the crowd: {best:.1f}", color=TXT2, fontsize=11, ha="right")
            if g > 0.97:
                r60, r90 = self.thr[sample]["L1_SingleJet60"], self.thr[sample]["L1_SingleJet90"]
                fig.text(0.10, 0.22, f"SingleJet60: yes, by {r60['margin']:.1f} GeV", color=COL["yes"], fontsize=14, weight="bold")
                fig.text(0.50, 0.22, f"SingleJet90: {'yes, by' if r90['fired'] else 'no, short by'} {abs(r90['margin']):.1f} GeV", color=COL["yes"] if r90["fired"] else COL["no"], fontsize=14, weight="bold")
                fig.text(0.50, 0.16, "SingleJet90 is the seed of the 110 and 140 GeV jet paths of the second checkpoint", color=TXT2, fontsize=10.5)
            fig.text(0.08, 0.74, "our jet at Level-1" if key == "ladder" else "our jet at Level-1, the family alone", color=COL["gold"], fontsize=14)
            return
        g = ease(u * 1.4)
        a = panel(fig, [0.08, 0.34, 0.50, 0.24], "algorithms", "", "")
        n1, n2, n3 = Gm["n_fired"], Gm["n_false"], Gm["n_unknown"]
        a.barh([0], [n1 * g], color=COL["yes"], height=0.6); a.barh([0], [n2 * g], left=[n1 * g], color=COL["no"], height=0.6); a.barh([0], [n3 * g], left=[(n1 + n2) * g], color="#666c7c", height=0.6)
        a.set_yticks([]); a.set_xlim(0, Gm["algorithms"])
        fig.text(0.08, 0.70, f"{n1} say yes", color=COL["yes"], fontsize=17, weight="bold")
        fig.text(0.24, 0.70, f"{n2} say no", color=COL["no"], fontsize=17, weight="bold")
        fig.text(0.39, 0.70, f"{n3} not asked", color="#9aa0b0", fontsize=17, weight="bold")
        fig.text(0.08, 0.63, f"{Gm['n_fired_objects']} of the yes are on objects of this event, {Gm['n_fired_muon']} of them with a muon", color=TXT2, fontsize=11.5)
        if u > 0.5:
            fig.text(0.66, 0.60, "the OR of all:", color=TXT2, fontsize=14)
            fig.text(0.66, 0.46, "YES", color=COL["yes"], fontsize=54, weight="bold")
            fig.text(0.66, 0.36, "the event is accepted", color=TXT, fontsize=14)
        if u > 0.75:
            fig.text(0.08, 0.20, "at the collider a loose algorithm fires too often: it is prescaled, one event kept in N.", color=TXT2, fontsize=12)
            fig.text(0.08, 0.15, "The simulation runs every algorithm with a prescale of one.", color=TXT2, fontsize=12)


def build_scenes(W) -> List[Scene]:
    return [RecapScene(W), MessageScene(W), LayerScene(W), JetScene(W), SumsScene(W), MenuScene(W)]


# ---------------------------------------------------------------------------------------------------- narration
def narration(W) -> Dict[str, str]:
    M, S, V = W.M, W.S, W.V
    inp, tp, l1, js, Sm, mu, Gm = M["input"], M["tp"], M["layer1"], M["jets"], M["sums"], M["muons"], M["menu"]
    c = V["clock"]
    j, ja = M["our_jet"]["jet"], S["our_jet"]["jet"]
    ours = next(x for x in M["jet_list"] if x["tag"] == "ours")
    lad = {r["name"]: r for r in M["ladder"]}
    lada = {r["name"]: r for r in S["ladder"]}
    h = V["hcal_tp"]
    cands = mu["candidates"]
    best = M["jet_list"][0]["hw"] * LSB
    n_true = len(M["true_jets"])
    lines = {
        "recap_memory": f"This is where the last stop ended. One bunch crossing, turned into numbers: {K(inp['pixels'])} pixel digis, charge on {K(inp['strips_charged'])} strips, "
                        f"and {K(inp['calo_frames'])} calorimeter frames. And nothing of it has left the detector. Every number waits in a memory, right next to its sensor.",
        "recap_forty": f"It cannot wait long. But how often does a crossing come? Most people say forty million times a second. That is the clock, not the collisions. "
                       f"The ring has {c['of']:,} places for a bunch, and they pass by eleven thousand times a second: forty million ticks. "
                       f"But a third of the places are empty, because the magnets that inject and dump the beam need gaps. With {c['filled']:,} filled places, "
                       f"there are {c['crossings_hz'] / 1e6:.0f} million crossings with collisions per second. The readout can follow {c['l1_hz'] / 1e3:.0f} thousand. "
                       f"So one filled crossing in {c['keep_one_in']:.0f} can be kept, and somebody has to choose. That somebody is the level one trigger: the first checkpoint.",
        "recap_belt": f"Its answer comes {c['latency_bx']} ticks after the collision. Why not at once? Because pulses must rise, signals must travel a hundred metres of fibre and back, "
                      "and every addition takes a tick. So what about the crossings that arrive in the meantime? Do they wait in a queue? No. The trigger is a belt, not a desk. "
                      f"At every tick a new crossing steps on, and the one that stepped on {c['latency_bx']} ticks ago steps off, with its own answer. "
                      f"So {c['latency_bx']} crossings are inside the trigger at once, {c['queue_filled']:.0f} of them with collisions, each at a different step. "
                      "Nobody waits, nobody overtakes, and every crossing is judged. A yes is rare: on average, less than one of those on the belt will get it.",
        "recap_budget": f"Meanwhile the data wait on the detector. The memory of a strip chip has {c['pipeline']} cells, one per crossing: {c['latency_bx']} for the wait, "
                        f"and {c['buffer']} to keep the crossings that got a yes until they are read. A cell that gets no yes is simply overwritten.",
        "message_where": "In so little time, nobody can read a hundred million channels. So the calorimeters send a summary, tower by tower. Here is one trigger tower inside the detector: "
                         "the seed of our jet. Twenty-five crystals, and behind them the tiles of the hadron calorimeter. On the face of the crystals you see the nine by nine towers of our jet. "
                         "Enlarged, the tower is five strips of five crystals, and three depths of tiles.",
        "message_tower": "Twenty-five crystals make one trigger tower. "
                         "Inside it, five crystals side by side make a strip. The strips are filtered, added, and the tower sends eight bits: its transverse energy, in steps of half a GeV. "
                         "This is a trigger primitive.",
        "message_weights": "The filter is the clever part. A pulse of a crystal lasts longer than ten crossings, so every crystal still carries the past. "
                           "The electronics take five samples, and weights that add up to zero: the early samples count negative, the late ones positive. "
                           f"A pulse of our own crossing counts as one. A pulse of an earlier crossing counts negative. "
                           f"And a crowd that is the same in every crossing almost cancels: {100 * V['EB_tp']['steady']:.0f} percent of one crossing is left. It is a filter that forgets the past.",
        "message_hcal": f"The tiles do the same with less. The depths of a tower are added, and {rd.HCAL_TP_WEIGHT[0]} parts in two hundred and fifty-six of the slice before are taken off. "
                        f"A pulse of the crossing before ours would count {100 * h['plain']['-1']:.0f} percent. After the subtraction, almost nothing.",
        "message_map": f"Here is the message of our crossing. Of {K(tp['all']['towers'])} towers, {K(tp['all']['n'])} send a primitive above zero: {K(tp['all']['sum'])} GeV in all, "
                       "most of it in the forward calorimeter. The circle is our jet.",
        "layer_factors": "The first layer of the trigger calibrates. Every primitive is multiplied by a factor, read from a table: one factor for each ring of towers and each energy. "
                         f"Some factors are zero. A barrel tile that sends a single count is mostly noise, and it is dropped: {l1['HCal']['zeroed']} of them in our event.",
        "layer_towers": f"Then the crystals and the tiles of a tower are added. The primitives held {K(l1['towers']['before'])} GeV. The towers hold {K(l1['towers']['sum'])}. "
                        f"{K(l1['towers']['n'])} towers are above zero, and each one travels as sixteen bits. From here on, the trigger sees only this grid.",
        "jet_seed": f"Now, a jet. The trigger looks for a seed: a tower of at least {rl.JET_SEED * LSB:.0f} GeV that is the largest of the nine by nine towers around it. "
                    f"Ties are broken by position, so that two equal towers are never both a seed. The seed of our jet holds {G(j['seed'] * LSB)} GeV.",
        "jet_sum": f"The energy of the jet is the sum of these eighty-one towers: {G(j['raw'] * LSB)} GeV.",
        "jet_rings": "But the crowd is in there too. To estimate it, the trigger takes the nine rings of towers that the jet covers, all the way around the beam, "
                     f"and scales their sum to the size of the jet: nine parts in seventy-two. That is {G(j['pu'] * LSB)} GeV. Taken off, {G(j['net'] * LSB)} GeV are left.",
        "jet_calib": f"That is far below the true jet, because towers lose energy and thresholds cut. So a last table multiplies and adds, by ring and by energy. "
                     f"Our jet becomes {G(j['hw'] * LSB)} GeV. The true jet, from the family photograph, has {ours['true_pt']:.1f}.",
        "jet_alone": f"And without the crowd? The same family, alone in the detector, gives {G(ja['hw'] * LSB)} GeV. "
                     f"The crowd adds a little to the towers, but the subtraction takes more: the crowd made our jet smaller.",
        "jet_all": f"The whole event has {js['jets']} such jets. The {n_true} true jets of the family above thirty GeV are all found, some too high, some too low. "
                   "The others are made of the crowd.",
        "sums_sums": f"The same towers give the sums of the event. The total transverse energy: {G(Sm['ETT']['gev'])} GeV. The jets above thirty, added: {G(Sm['HTT']['gev'])}. "
                     f"And the missing transverse energy, the part that does not balance: {G(Sm['ETMHF']['gev'])} GeV.",
        "sums_chambers": "The muon detectors send their own message. Not an energy: a piece of track. In the barrel, drift tubes. They are slow, but their layers are staggered, "
                         "and that tells the electronics which crossing a track belongs to. In the endcaps, cathode strip chambers: the wires give the time, the strips the position. "
                         "Fast chambers confirm the time. A straight piece of track in one chamber is called a stub. "
                         "Three track finders, for the barrel, the endcaps and the overlap between them, link the stubs from station to station.",
        "sums_muons": f"In our event there are {len(mu['stubs'])} stubs, but only {mu['stubs_now']} belong to our crossing. "
                      f"The track finder links them, and finds {len(cands)} muons. The iron between two stations bends a muon, and the weaker the turn, the larger its momentum. "
                      f"Both are soft, {' and '.join(G(x['et']) for x in sorted(cands, key=lambda x: -x['et']))} GeV by our simple ruler, and less in truth. "
                      "And both come from the crowd, not from our family.",
        "menu_menu": f"Now the decision. The global trigger holds a menu of {Gm['algorithms']} algorithms. Each one asks a simple question about the jets, the sums, the muons, the electrons, or the taus.",
        "menu_ladder": f"For jets, the questions form a ladder: is there a jet above thirty-five GeV? Above sixty? Ninety? One hundred and twenty? "
                       f"Our jet, at {G(best)}, passes sixty by {G(lad['L1_SingleJet60']['margin'])} GeV. And it misses ninety, by {G(-lad['L1_SingleJet90']['margin'])} GeV.",
        "menu_alone": f"Remember the family alone: {G(ja['hw'] * LSB)} GeV. It would have passed ninety, by {G(lada['L1_SingleJet90']['margin'])}. "
                      "That rung matters. It is the one that opens the hundred and ten and hundred and forty GeV jet paths of the next checkpoint. The crowd has cost our jet that key.",
        "menu_or": f"Still, {Gm['n_fired']} algorithms say yes, and one is enough. The event is accepted. "
                   "At the real collider, an algorithm that fires too often is prescaled: only one of its events in so many is kept.",
        "outro": "So the answer is yes. And notice what has not happened: not one number of the event has changed. Every channel still waits in its memory, exactly as before. "
                 "The checkpoint only looked, and decided. What happens to the numbers now is the business of the next stop: the boards behind the wall.",
    }
    return lines


_LAST: Dict[int, Tuple[int, float]] = {}


def draw(fig, sc, k, t):
    key = (sc.number, round(float(k), 3))
    if _LAST.get(id(fig)) != key:
        sc.draw(fig, k)
        _LAST[id(fig)] = key


STILLS = [(1, "forty", 1.0), (1, "belt", 0.31), (2, "where", 1.0), (2, "weights", 1.0), (3, "factors", 1.0), (4, "calib", 1.0), (4, "all", 1.0), (5, "muons", 1.0),
          (6, "ladder", 1.0), (6, "or", 1.0)]


def write_stills(scenes, out: Path, dpi: int = 85, quality: int = 88, which=None):
    """Ten key frames of the film on one page, stored as a JPEG inside the PDF."""
    from PIL import Image
    by = {sc.number: sc for sc in scenes}
    imgs = []
    fig = plt.figure(figsize=FIGSIZE, dpi=dpi)
    for number, key, u in (which or STILLS):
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
    if out.suffix.lower() == ".pdf":
        Image.fromarray(page).save(out, "PDF", resolution=170.0, quality=quality)
    else:
        Image.fromarray(page).save(out)
    print(f"{out} written ({len(imgs)} key frames, {out.stat().st_size / 1e6:.2f} MB)")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-o", "--output", type=Path, default=HERE / "animate_standalone_L1T.mp4")
    p.add_argument("--scene", default="all", help="all, or numbers like 1,4")
    p.add_argument("--fps", type=int, default=24)
    p.add_argument("--dpi", type=int, default=150)
    p.add_argument("--step", type=int, default=1)
    p.add_argument("--fast", action="store_true", help="a preview: every fourth frame at 60 dpi")
    p.add_argument("--stills", type=Path, default=None)
    p.add_argument("--all-phases", action="store_true", help="with --stills: the last frame of every phase (a check of the layout)")
    p.add_argument("--no-video", action="store_true")
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--cache-dir", type=Path, default=REPO / "build" / "narration" / "L1T")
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
        which = [(sc.number, key, 1.0) for sc in scenes for key, _, _ in sc.phases()] if args.all_phases else None
        write_stills(scenes, args.stills, which=which)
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
    tmp = tempfile.TemporaryDirectory(prefix="jitjet_l1t_")
    if ffmpeg and clips:
        audio = Path(tmp.name) / "soundtrack.wav"
        snd.mix_audio(film.duration, film.voice_at, clips, None, args.music_db, audio)       # the voice alone: no music
        snd.write_srt(film.voice_at, clips, lines, args.output.with_suffix(".srt"))
    snd.render_video(film, args.output, args.fps / args.step, args.dpi, audio, draw, FIGSIZE, "b bbar event at the Level-1 trigger: the first checkpoint", jobs=args.jobs)
    print(f"wrote {args.output} ({film.duration:.1f} s)")


if __name__ == "__main__":
    main()
