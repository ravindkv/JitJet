#!/usr/bin/env python3
"""The film of chapter 14: the second checkpoint. The parcels are opened, the event is reconstructed in a hurry, and decided.

Eight scenes, narrated, no music. Every rule is a parameter of release_HLT.py and every number is our event
(standalone_HLT_*.json, validate_HLT.json, ../hlt_mixed.npz, standalone_HLT.log):

  1 the parcels     the raw event arrives at the surface; RAW2DIGI opens the blocks; every collection comes back
  2 a path          a path is a chain of modules, the cheap ones first; the Level-1 seeds: eleven paths end there
  3 a pulse         ten samples of a crystal become one energy: the fit that removes the other crossings
  4 a first jet     towers around the axis of our jet; the calorimeter jet, cheap, and good enough for a first cut
  5 the tracks      pixel tracks, vertices on the beam line, three are kept; only their tracks are followed
  6 the particles   tracks and towers become particles; the jet is made a second time
  7 the correction  the crowd is subtracted, the response restored: the jet of the second checkpoint
  8 the decision    eighteen jet paths; six accept; the stamp the family carries into the archive

This is the "online" reconstruction, a lite version of the "offline" one of the next films. A word of the trigger is
explained on the screen when it is first used (WORDS).

Narration: as in the other chapter films (example/soundtrack.py): one line per phase (--print-script), edge-tts or
the macOS `say` voice, clips cached in build/narration/HLT/, an .srt next to the .mp4.

  python3 animate_standalone_HLT.py --print-script
  python3 animate_standalone_HLT.py --stills animate_standalone_HLT_stills.pdf --no-video     # the key frames
  python3 animate_standalone_HLT.py --fast -o /tmp/preview.mp4                                # a quick look
  python3 animate_standalone_HLT.py --jobs 8                                                  # the film, 1920x1080
"""
from __future__ import annotations

import argparse
import json
import math
import re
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
import release_HLT as rh  # noqa: E402
sys.path.insert(0, str(HERE.parent.parent / "L1T" / "Standalone"))
import animate_standalone_L1T as al  # noqa: E402  the stage, the panels and the Scene class of the film of chapter 12
snd = al.snd
stage, panel, counter, ease, box, Scene, K, G = al.stage, al.panel, al.counter, al.ease, al.box, al.Scene, al.K, al.G

FIGSIZE, BG, TXT, TXT2 = al.FIGSIZE, al.BG, al.TXT, al.TXT2
COL = dict(al.COL)
KCOL = ["#ff5555", "#33cc66", "#6699ff", "#ff9944", "#ff9944"]           # charged hadron, photon, neutral hadron, HF, HF
SCENE_NAMES = {1: "parcels", 2: "path", 3: "pulse", 4: "calo", 5: "tracks", 6: "particles", 7: "correct", 8: "decision"}
WORDS = {"parcels_unpack": ("RAW2DIGI", "unpacking: the blocks of bytes become digis again, the first module of every reconstruction"),
         "path_path": ("path", "a list of modules run in order; it ends at the first filter that says no"),
         "path_seeds": ("seed", "the Level-1 algorithms a path accepts; if none fired, the path never starts"),
         "pulse_fit": ("rec-hit", "the energy of one channel in our crossing, reconstructed from its samples"),
         "calo_towers": ("tower", "one tile of the hadron calorimeter and the crystals in front of it"),
         "tracks_vertices": ("vertex", "a point on the beam line where tracks meet: one collision"),
         "particles_flow": ("particle flow", "deciding which particle made the signals, and measuring each kind where it is measured best"),
         "correct_crowd": ("rho", "the energy the crowd puts into a unit of area, the median over the detector"),
         "decision_stamp": ("online", "reconstructed in the trigger, in a hurry; offline is the same again, with time")}


class World:
    """Everything the scenes draw from."""

    def __init__(self):
        self.M = json.loads((HERE / "standalone_HLT_mixed.json").read_text())
        self.S = json.loads((HERE / "standalone_HLT_signal.json").read_text())
        self.A = json.loads((HERE / "standalone_HLT_mixedallvtx_allvtx.json").read_text())
        self.V = json.loads((HERE / "validate_HLT.json").read_text())
        self.Z = dict(np.load(HERE.parent / "hlt_mixed.npz"))
        log = (HERE / "standalone_HLT.log").read_text()
        m = re.search(r"EB crystal: samples above pedestal ([-\d ]+); amplitudes of crossings -5\.\.\+4: ([-\d ]+); x ([\d.]+) MeV = ([\d.]+) GeV \(the one sample: ([\d.]+); received ([\d.]+)\)", log)
        self.samples = np.array(m.group(1).split(), float); self.amps = np.array(m.group(2).split(), float)
        self.xtal = dict(fit=float(m.group(4)), one=float(m.group(5)), received=float(m.group(6)), mev=float(m.group(3)))
        Z = self.Z
        self.ax_eta, self.ax_phi = (float(v) for v in Z["axis"])
        self.dp = lambda p: self.ax_phi + (p - self.ax_phi + math.pi) % (2 * math.pi) - math.pi
        self.tow_near = (np.abs(Z["tow_eta"] - self.ax_eta) < 0.8) & (np.abs(self.dp(Z["tow_phi"]) - self.ax_phi) < 0.8)
        self.trk_near = (np.abs(Z["trk_eta"] - self.ax_eta) < 0.8) & (np.abs(self.dp(Z["trk_phi"]) - self.ax_phi) < 0.8)
        self.pf_in = np.hypot(Z["pf_eta"] - self.ax_eta, self.dp(Z["pf_phi"]) - self.ax_phi) < 0.4
        rc = self.M["calo"]["rechits"]
        self.sum_simple = sum(rc[k]["simple"] for k in ("EB", "EE", "HB", "HE")); self.sum_fit = sum(rc[k]["fit"] for k in ("EB", "EE", "HB", "HE"))
        self.sum_true = sum(rc[k]["true"] for k in ("EB", "EE", "HB", "HE"))


def chrome(fig, number, title, caption=None, word=None):
    fig.text(0.015, 0.955, f"Scene {number}: {title}", fontsize=15, weight="bold", color=TXT, va="center")
    fig.text(0.985, 0.955, "the High-Level Trigger in NumPy (standalone_HLT.py)", fontsize=9.5, color=TXT2, ha="right", va="center")
    if caption:
        fig.text(0.015, 0.03, caption, fontsize=11, color=TXT, va="bottom")
    w = WORDS.get(f"{SCENE_NAMES[number]}_{word}") if word else None
    if w:
        fig.text(0.985, 0.915, f"{w[0]}:  {w[1]}", fontsize=10.5, color=COL["gold"], ha="right", va="center", style="italic")


def zoom(fig, W, rect, title, towers=True, tracks=0.0, particles=0.0, jet=None):
    """The neighbourhood of our jet in (eta, phi): towers, tracks (the first fraction of them), particles."""
    Z = W.Z
    a = panel(fig, rect, "pseudorapidity", "azimuth", title)
    if towers:
        m = W.tow_near
        a.scatter(Z["tow_eta"][m], W.dp(Z["tow_phi"][m]), c=np.maximum(Z["tow_et"][m], 0.2), s=210, marker="s", cmap="inferno", norm=LogNorm(0.2, 20, clip=True), linewidths=0, alpha=0.9 if particles < 0.5 else 0.35)
    t = np.linspace(0, 2 * math.pi, 90)
    a.plot(W.ax_eta + 0.4 * np.cos(t), W.ax_phi + 0.4 * np.sin(t), color=COL["jet"], ls="--", lw=1.4)
    if tracks > 0:
        idx = np.flatnonzero(W.trk_near)
        idx = idx[np.argsort(-Z["trk_pt"][idx])][:max(1, int(round(tracks * len(idx))))]
        first = Z["trk_vertex"][idx] == 0
        a.scatter(Z["trk_eta"][idx], W.dp(Z["trk_phi"][idx]), s=18 + 22 * np.sqrt(Z["trk_pt"][idx]), color=np.where(first, "#ffffff", "#8fa0c0"), edgecolors="k", linewidths=0.5, zorder=4)
    if particles > 0:
        idx = np.flatnonzero(W.pf_in)
        idx = idx[np.argsort(Z["pf_kind"][idx], kind="stable")]
        idx = idx[:max(1, int(round(particles * len(idx))))]
        a.scatter(Z["pf_eta"][idx], W.dp(Z["pf_phi"][idx]), s=40 + 40 * np.sqrt(Z["pf_pt"][idx]), color=[KCOL[k] for k in Z["pf_kind"][idx]], edgecolors="w", linewidths=0.6, zorder=5)
    if jet:
        a.plot(jet[0], W.dp(np.array([jet[1]]))[0], "+", color=COL["gold"], ms=22, mew=2.5, zorder=6)
    a.set_xlim(W.ax_eta - 0.8, W.ax_eta + 0.8); a.set_ylim(W.ax_phi - 0.8, W.ax_phi + 0.8)
    a.grid(False)
    return a


# ---------------------------------------------------------------------------------------------------- 1 the parcels
class ParcelScene(Scene):
    number, title = 1, "the parcels are opened"

    def __init__(self, W):
        super().__init__(W, [("arrive", 0, 1, 10.0), ("unpack", 0, 1, 12.0)])

    def render(self, fig, key, u):
        stage(fig)
        W = self.W
        R = W.M["raw2digi"]
        chrome(fig, self.number, self.title, {"arrive": "the raw event of chapter 13 arrives at the surface, in a hall of computers",
                                              "unpack": "RAW2DIGI: every block is opened, its checksum verified, its words turned into digis again"}[key], key)
        if key == "arrive":
            counter(fig, 0.08, 0.74, f"{R['feds']} sealed blocks", "the raw event of our crossing, as it left the cavern", COL["yes"], fs=26)
            if u > 0.3:
                counter(fig, 0.08, 0.58, f"{R['kb'] / 1024:.1f} megabytes", "of bytes: nothing in it is an energy, a track or a jet yet", TXT, fs=26)
            if u > 0.55:
                fig.text(0.08, 0.42, "The second checkpoint is software, on a farm of computers.", color=TXT, fontsize=14)
                fig.text(0.08, 0.36, "It has a few hundred milliseconds for each crossing the first guard let through.", color=TXT, fontsize=14)
            if u > 0.8:
                fig.text(0.08, 0.24, "online reconstruction: a lite version of the offline one", color=COL["gold"], fontsize=15, weight="bold")
            return
        C = R["collections"]
        names = list(C)
        a = panel(fig, [0.26, 0.14, 0.40, 0.70], "digis unpacked", "", "what comes out of the blocks")
        n = max(1, int(math.ceil(ease(u * 1.4) * len(names))))
        vals = [C[k]["unpacked"] for k in names]
        a.barh(range(n), vals[:n], color=COL["ecal"], height=0.7)
        a.set_xscale("log"); a.set_xlim(5, 1.5e7); a.set_ylim(len(names) - 0.4, -0.6)
        a.set_yticks(range(len(names))); a.set_yticklabels(names, fontsize=9, color=TXT)
        for i in range(n):
            a.text(vals[i] * 1.25, i, "identical", color=COL["yes"], fontsize=8.5, va="center")
        a.grid(False)
        counter(fig, 0.72, 0.72, f"{len(names)}", "collections come back", TXT)
        if u > 0.6:
            counter(fig, 0.72, 0.56, "identical", "every digi, channel and content,\nas the boards packed it", COL["yes"])
        if u > 0.8:
            fig.text(0.72, 0.36, "the packing lost nothing;\nwhat the boards dropped\nbefore stays lost", color=COL["gold"], fontsize=12.5, va="top")


# ---------------------------------------------------------------------------------------------------- 2 a path
class PathScene(Scene):
    number, title = 2, "a path, and its seed"

    def __init__(self, W):
        super().__init__(W, [("path", 0, 1, 13.0), ("seeds", 0, 1, 12.0)])

    def render(self, fig, key, u):
        ax = stage(fig)
        W = self.W
        D, o = W.M["decision"], W.M["our_jet"]
        chrome(fig, self.number, self.title, {"path": "one path, HLT_PFJet80: the cheap modules first, the expensive ones only if a filter says yes",
                                              "seeds": f"the seeds: {D['n_seed']} of the {len(D['paths'])} jet paths end before any reconstruction"}[key], key)
        if key == "path":
            steps = [("seed", "a Level-1\nalgorithm fired?", "#1b2740"), ("calo jets", "towers,\nmilliseconds", "#1b2740"), ("filter", "calo jet\nabove 50?", "#27335a"),
                     ("tracks", "pixel tracks,\nvertices", "#3a2a1b"), ("particles", "particle flow,\njets, corrections", "#3a2a1b"), ("filter", "jet above\n80 GeV?", "#27335a"), ("accept", "written to\nthe archive", "#1b3a27")]
            n = max(1, int(math.ceil(ease(u * 1.25) * len(steps))))
            w, h, x0, y = 0.40, 0.42, -1.66, 0.05
            for i, (head, body, col) in enumerate(steps[:n]):
                x = x0 + i * 0.475
                box(ax, x, y, w, h, head, body, col=col, fs=10.5)
                if i:
                    ax.annotate("", xy=(x, y + h / 2), xytext=(x - 0.075, y + h / 2), arrowprops=dict(arrowstyle="->", color=TXT2, lw=1.4))
            if n >= 3:
                ax.text(x0 + 1.5 * 0.475 + 0.2, y - 0.12, "cheap: on every seeded event", color=TXT2, fontsize=11, ha="center")
            if n >= 6:
                ax.text(x0 + 4.5 * 0.475 + 0.2, y - 0.12, "expensive: most of the time of the farm", color="#ffaa66", fontsize=11, ha="center")
            if u > 0.85:
                ax.text(0, -0.55, "a no at any filter ends the path; one accepting path keeps the event", color=COL["gold"], fontsize=13.5, ha="center")
            return
        a = panel(fig, [0.08, 0.30, 0.52, 0.42], "transverse energy of the Level-1 jet [GeV]", "", "our jet at the first checkpoint, against the seeds")
        g = ease(u * 1.6)
        a.barh([0], [o["l1"] * g], color=TXT, height=0.35)
        for thr, name in ((60, "L1_SingleJet60"), (90, "L1_SingleJet90"), (120, "L1_SingleJet120"), (180, "L1_SingleJet180")):
            c = COL["yes"] if o["l1"] >= thr else COL["no"]
            a.axvline(thr, color=c, lw=1.6, ls="--"); a.text(thr + 1.5, 0.52, name, color=c, fontsize=9, rotation=90, va="top")
        a.set_xlim(0, 200); a.set_ylim(-0.6, 0.6); a.set_yticks([]); a.grid(False)
        if g > 0.95:
            a.text(o["l1"] - 2, 0, f"{o['l1']:.1f}", color=BG, fontsize=13, weight="bold", ha="right", va="center")
        counter(fig, 0.66, 0.70, f"{o['l1']:.1f} GeV", "the Level-1 jet of chapter 12", TXT)
        if u > 0.45:
            counter(fig, 0.66, 0.56, "4 GeV short", "of L1_SingleJet90, the seed of HLT_PFJet110", COL["no"])
        if u > 0.65:
            counter(fig, 0.66, 0.42, f"{D['n_seed']} paths", "stop at their seed", COL["noise"])
        if u > 0.8:
            counter(fig, 0.66, 0.28, f"{len(D['paths']) - D['n_seed']} paths", "start their reconstruction", COL["yes"])


# ---------------------------------------------------------------------------------------------------- 3 a pulse
class PulseScene(Scene):
    number, title = 3, "ten samples become one energy"

    def __init__(self, W):
        super().__init__(W, [("samples", 0, 1, 11.0), ("fit", 0, 1, 13.0)])

    def render(self, fig, key, u):
        stage(fig)
        W = self.W
        x = W.xtal
        chrome(fig, self.number, self.title, {"samples": "a crystal of our jet: ten samples, 25 nanoseconds apart; a pulse lasts longer than the gap between bunches",
                                              "fit": "the fit: one pulse for each crossing, no amplitude below zero; the amplitude of our crossing is the rec-hit"}[key], key)
        a = panel(fig, [0.07, 0.18, 0.52, 0.62], "sample", "counts above pedestal", "the samples of one crystal")
        n = 10 if key == "fit" else max(1, int(math.ceil(ease(u * 1.5) * 10)))
        a.bar(np.arange(n), W.samples[:n], color="#5fae7a", width=0.8)
        a.set_xlim(-0.6, 9.6); a.set_ylim(-8, 118); a.set_xticks(range(10))
        if key == "fit":
            g = ease(u * 1.8)
            for b, amp in enumerate(W.amps):
                a.plot([b, b], [0, amp * g], color=COL["gold"], lw=3)
                a.plot([b], [amp * g], "o", color=COL["gold"], ms=8)
            a.text(5.3, W.amps.max() * g + 6, "our crossing", color=COL["gold"], fontsize=10.5)
            if u > 0.3:
                a.text(0.2, 100, "the nine other crossings: amplitude zero", color=TXT2, fontsize=10)
            counter(fig, 0.65, 0.74, f"{x['fit']:.2f} GeV", f"fitted; the crystal received {x['received']:.2f} (chapter 11)", COL["gold"])
            if u > 0.45:
                fig.text(0.65, 0.58, "all crystals and tiles of the event:", color=TXT2, fontsize=12)
                counter(fig, 0.65, 0.50, f"{K(W.sum_simple)} GeV", "with the simple estimate: every crossing counted", COL["no"])
            if u > 0.65:
                counter(fig, 0.65, 0.36, f"{K(W.sum_fit)} GeV", "with the fit", COL["yes"])
            if u > 0.82:
                counter(fig, 0.65, 0.22, f"{K(W.sum_true)} GeV", "received from our crossing", TXT)
        else:
            counter(fig, 0.65, 0.72, "10 samples", "is all the unpacker returns for a crystal", TXT)
            if u > 0.5:
                fig.text(0.65, 0.52, "in them: our crossing,\nthe tails of earlier ones,\nthe rise of later ones", color=TXT, fontsize=13, va="top")
            if u > 0.8:
                fig.text(0.65, 0.30, "the same method runs offline", color=COL["gold"], fontsize=12.5)


# ---------------------------------------------------------------------------------------------------- 4 a first jet
class CaloScene(Scene):
    number, title = 4, "a first jet, from the calorimeters alone"

    def __init__(self, W):
        super().__init__(W, [("towers", 0, 1, 11.0), ("jet", 0, 1, 13.0)])

    def render(self, fig, key, u):
        stage(fig)
        W = self.W
        M, o = W.M, W.M["our_jet"]
        chrome(fig, self.number, self.title, {"towers": f"{M['calo']['n_rechits']:,} rec-hits are added in {M['calo']['towers']['n']:,} towers; the dashed circle is our jet",
                                              "jet": "the towers are clustered exactly as the particles were in chapter 7: the calorimeter jet"}[key], key)
        zoom(fig, W, [0.07, 0.14, 0.44, 0.72], "towers around the axis of our jet", jet=(o["calo"]["eta"], o["calo"]["phi"]) if key == "jet" else None)
        if key == "towers":
            counter(fig, 0.58, 0.72, f"{M['calo']['towers']['n']:,} towers", f"with {K(M['calo']['towers']['et'])} GeV of transverse energy", TXT)
            if u > 0.4:
                counter(fig, 0.58, 0.56, f"{o['towers']['n']} towers, {o['towers']['et']:.1f} GeV", "in the circle of our jet", COL["gold"])
            if u > 0.7:
                fig.text(0.58, 0.38, "no tracks yet: this costs milliseconds", color=TXT, fontsize=13)
            return
        counter(fig, 0.58, 0.74, f"{o['calo']['raw']:.1f} GeV", f"the calorimeter jet, raw: {o['calo']['n']} towers", TXT)
        if u > 0.3:
            fig.text(0.58, 0.60, f"the true jet has {o['true_pt']:.1f} GeV:", color=TXT2, fontsize=12)
            fig.text(0.58, 0.55, "a hadron leaves two thirds of its energy as signal,\nthe magnet sweeps soft particles away,\nthresholds were applied three times", color=TXT, fontsize=11.5, va="top")
        if u > 0.6:
            counter(fig, 0.58, 0.36, f"{o['calo']['pt']:.1f} GeV", "corrected (a stand-in table)", COL["gold"])
        if u > 0.8:
            counter(fig, 0.58, 0.22, "above 50: yes", "the first filter of HLT_PFJet80 lets the path go on", COL["yes"])


# ---------------------------------------------------------------------------------------------------- 5 the tracks
class TrackScene(Scene):
    number, title = 5, "tracks and vertices, as few as possible"

    def __init__(self, W):
        super().__init__(W, [("pixels", 0, 1, 12.0), ("vertices", 0, 1, 13.0), ("strips", 0, 1, 13.0)])

    def render(self, fig, key, u):
        stage(fig)
        W = self.W
        T, Z = W.M["tracking"], W.Z
        P, Vx = T["pixel_tracks"], T["vertices"]
        chrome(fig, self.number, self.title, {"pixels": "pixel tracks: pairs of hits, a circle through three, a fourth hit on the circle",
                                              "vertices": "the pixel tracks meet on the beam line: vertices, ranked by the sum of squared transverse momenta",
                                              "strips": "only the pixel tracks of the kept vertices are followed through the strips"}[key], key)
        if key == "pixels":
            a = panel(fig, [0.07, 0.16, 0.40, 0.66], "x [cm]", "y [cm]", "across the beam: four pixel layers and one track")
            t = np.linspace(0, 2 * math.pi, 200)
            for r in (2.9, 6.8, 10.9, 16.0):
                a.plot(r * np.cos(t), r * np.sin(t), color="#3a4560", lw=1.0)
            R = 60.0                                                     # a circle through the beam line: a track of about 0.7 GeV, bent for the eye
            s = np.linspace(0, 0.30, 60); xs, ys = R * np.sin(s), R * (1 - np.cos(s))
            hits = [(R * math.sin(math.asin(r / (2 * R)) * 2), R * (1 - math.cos(math.asin(r / (2 * R)) * 2))) for r in (2.9, 6.8, 10.9, 16.0)]
            n = 1 + int(min(3, math.floor(ease(u * 1.3) * 4)))
            rng = np.random.default_rng(5)
            noise = rng.uniform(-17, 17, (60, 2)); rr = np.hypot(*noise.T)
            for r in (2.9, 6.8, 10.9, 16.0):
                sel = np.abs(rr - r) < 1.6
                a.scatter(noise[sel, 0] * r / rr[sel], noise[sel, 1] * r / rr[sel], s=10, color="#56617a")
            if n >= 3:
                a.plot(xs, ys, color=COL["gold"], lw=1.6)
            elif n == 2:
                a.plot([hits[0][0], hits[1][0]], [hits[0][1], hits[1][1]], color=COL["gold"], lw=1.6)
            a.scatter(*np.array(hits[:n + (1 if n >= 3 and u > 0.75 else 0)]).T, s=60, color=COL["signal"], zorder=5)
            a.plot([0], [0], "+", color=TXT, ms=12)
            a.set_xlim(-18, 18); a.set_ylim(-18, 18); a.set_aspect("equal"); a.grid(False)
            counter(fig, 0.55, 0.74, f"{K(T['pixel_clusters'])} pixel clusters", "in four layers", TXT)
            if u > 0.3:
                counter(fig, 0.55, 0.60, f"{K(P['doublets'])} pairs", "of hits in neighbouring layers that point to the beam", COL["intime"])
            if u > 0.55:
                counter(fig, 0.55, 0.46, f"{K(P['triplet_roads'])} circles", "through three hits: a circle is a momentum", COL["intime"])
            if u > 0.78:
                counter(fig, 0.55, 0.32, f"{P['tracks']:,} pixel tracks", f"{P['quadruplets']} with four hits, {P['triplets']} with three", COL["gold"])
            return
        lim = 1.2 if key == "strips" else 12.0 - 10.8 * ease(u * 1.6 - 0.5)
        a = panel(fig, [0.07, 0.18, 0.52, 0.62], "z on the beam line [cm]", "sum of squared pT per bin", "where the pixel tracks point")
        a.hist(Z["pix_z0"], bins=np.linspace(-lim, lim, 121), weights=np.clip(Z["pix_pt"], 1, 20) ** 2, color=COL["intime"])
        top = a.get_ylim()[1]
        kept = Z["vtx_kept"].astype(bool); vis = np.abs(Z["vtx_z"]) < lim
        a.plot(Z["vtx_z"][~kept & vis], np.full((~kept & vis).sum(), 1.04 * top), "v", color=COL["noise"], ms=7)
        if key == "strips" or u > 0.55:
            a.plot(Z["vtx_z"][kept], np.full(kept.sum(), 1.04 * top), "v", color=COL["gold"], ms=13)
        a.set_xlim(-lim, lim); a.set_ylim(0, 1.15 * top); a.grid(False)
        if key == "vertices":
            counter(fig, 0.66, 0.74, f"{W.V['vertices']['collisions']} collisions", "in our crossing", TXT)
            if u > 0.3:
                counter(fig, 0.66, 0.60, f"{Vx['n']} vertices", "found from the pixel tracks", COL["intime"])
            if u > 0.55:
                counter(fig, 0.66, 0.46, f"{Vx['kept']} kept", "the first, and those with at least 0.3 of its sum", COL["gold"])
            if u > 0.8:
                counter(fig, 0.66, 0.32, f"{abs(W.V['vertices']['dz_um']):.0f} micrometres", "from the first vertex to the family's collision", COL["yes"])
            return
        for z in Z["vtx_z"][kept]:
            a.axvspan(z - 0.3, z + 0.3, color=COL["gold"], alpha=0.10 * ease(u * 2))
        F = T["full"]
        counter(fig, 0.66, 0.74, f"{F['seeds']} of {P['tracks']:,}", "pixel tracks lie within 3 millimetres of a kept vertex", COL["gold"])
        if u > 0.35:
            counter(fig, 0.66, 0.60, f"{F['tracks']} tracks", f"followed through the strips: {F['npix']:.1f} pixel and {F['nstrip']:.1f} strip hits", COL["yes"])
        if u > 0.6:
            counter(fig, 0.66, 0.46, f"{Vx['n'] - Vx['kept']} vertices", "are not reconstructed any further", COL["noise"])
        if u > 0.8:
            counter(fig, 0.66, 0.32, f"{W.A['tracking']['full']['tracks']} tracks", "is what following every vertex would take: the offline way", TXT)


# ---------------------------------------------------------------------------------------------------- 6 the particles
class ParticleScene(Scene):
    number, title = 6, "tracks and towers become particles"

    def __init__(self, W):
        super().__init__(W, [("tracks", 0, 1, 11.0), ("flow", 0, 1, 14.0)])

    def render(self, fig, key, u):
        stage(fig)
        W = self.W
        M, o = W.M, W.M["our_jet"]
        chrome(fig, self.number, self.title, {"tracks": "the tracks in the circle of our jet; white: from the first vertex, grey: from the two other kept vertices",
                                              "flow": "a track is a charged hadron; calorimeter energy the tracks do not explain is a photon or a neutral hadron"}[key], key)
        if key == "tracks":
            zoom(fig, W, [0.07, 0.14, 0.44, 0.72], "tracks on the towers", tracks=ease(u * 1.4))
            counter(fig, 0.58, 0.72, f"{o['tracks']['n']} tracks, {o['tracks']['pt']:.1f} GeV", "in the circle of our jet", TXT)
            if u > 0.45:
                counter(fig, 0.58, 0.56, f"{o['tracks']['n_pv']} tracks, {o['tracks']['pt_pv']:.1f} GeV", "from the first vertex", COL["gold"])
            if u > 0.75:
                fig.text(0.58, 0.40, "a track measures a charged hadron\nto a few percent; a calorimeter\nto several tens", color=TXT, fontsize=12.5, va="top")
            return
        zoom(fig, W, [0.07, 0.14, 0.44, 0.72], "the particles of our jet", tracks=0, particles=ease(u * 1.5))
        pb = o["pf"]["pt_by"]
        rows = [("true", [68.3, 22.8, 9.0]), ("online", [pb["charged hadron"], pb["photon"], pb["neutral hadron"]])]
        a = panel(fig, [0.62, 0.52, 0.33, 0.24], "sum of pT in our jet [GeV]", "", "")
        for i, (lab, v) in enumerate(rows):
            left = 0.0
            for val, c in zip(v, KCOL[:3]):
                a.barh(i, val, left=left, color=c, height=0.6)
                if val > 5:
                    a.text(left + val / 2, i, f"{val:.1f}", color="k", fontsize=9.5, ha="center", va="center", weight="bold")
                left += val
        a.set_yticks([0, 1]); a.set_yticklabels(["true", "online"], color=TXT, fontsize=10); a.set_ylim(1.5, -0.5); a.set_xlim(0, 105); a.grid(False)
        fig.text(0.62, 0.82, "charged hadrons", color=KCOL[0], fontsize=11, weight="bold"); fig.text(0.755, 0.82, "photons", color=KCOL[1], fontsize=11, weight="bold")
        fig.text(0.83, 0.82, "neutral hadrons", color=KCOL[2], fontsize=11, weight="bold")
        if u > 0.5:
            counter(fig, 0.62, 0.34, f"{o['pf']['n']} particles, {o['pf']['raw']:.1f} GeV", f"the particle-flow jet, raw; the calorimeter jet had {o['calo']['raw']:.1f}", COL["gold"])
        if u > 0.8:
            counter(fig, 0.62, 0.20, f"{M['pf']['cands']['n']:,} particles", "in the whole event", TXT)


# ---------------------------------------------------------------------------------------------------- 7 the correction
class CorrectScene(Scene):
    number, title = 7, "the correction: paying off the crowd"

    def __init__(self, W):
        super().__init__(W, [("crowd", 0, 1, 13.0), ("response", 0, 1, 12.0)])

    def render(self, fig, key, u):
        stage(fig)
        W = self.W
        M, o, s = W.M, W.M["our_jet"], W.S["our_jet"]
        pf = o["pf"]
        after = pf["raw"] * pf["l1"]
        chrome(fig, self.number, self.title, {"crowd": f"rho, the energy of the crowd per unit of area: {M['pf']['jets']['rho']:.1f} GeV; the first level subtracts what reaches a jet here",
                                              "response": "the second level restores what the detector lost; online both tables come from simulation"}[key], key)
        a = panel(fig, [0.17, 0.20, 0.43, 0.58], "transverse momentum of our jet [GeV]", "", "our jet, step by step")
        rows = [("true (chapter 7)", o["true_pt"], "#8892a8"), ("Level-1", o["l1"], TXT), ("calorimeter jet", o["calo"]["pt"], "#ff9944"), ("particle flow, raw", pf["raw"], COL["signal"])]
        if key == "crowd":
            rows.append(("minus the crowd", pf["raw"] + (after - pf["raw"]) * ease(u * 1.6 - 0.3), COL["intime"]))
        else:
            rows.append(("minus the crowd", after, COL["intime"]))
            rows.append(("the HLT jet", after + (pf["pt"] - after) * ease(u * 1.6 - 0.2), COL["gold"]))
        for i, (lab, v, c) in enumerate(rows):
            a.barh(i, v, color=c, height=0.62)
            a.text(v + 1.5, i, f"{v:.1f}", color=TXT, fontsize=11, va="center", bbox=dict(facecolor="#10141d", edgecolor="none", pad=1.5))
        a.set_yticks(range(len(rows))); a.set_yticklabels([r[0] for r in rows], color=TXT, fontsize=10.5)
        a.set_ylim(5.6, -0.6); a.set_xlim(0, 125); a.axvline(80, color=COL["yes"], lw=1.3, ls="--"); a.text(81, 5.45, "80", color=COL["yes"], fontsize=10)
        a.grid(False)
        if key == "crowd":
            counter(fig, 0.66, 0.72, f"× {pf['l1']:.3f}", f"the offset level: {pf['raw']:.1f} becomes {after:.1f} GeV", COL["intime"])
            if u > 0.5:
                counter(fig, 0.66, 0.56, f"{s['pf']['raw']:.1f} GeV", "is what the family alone gives, raw", TXT)
            if u > 0.75:
                fig.text(0.66, 0.40, f"the crowd added {pf['raw'] - s['pf']['raw']:.1f} GeV;\nthe table took {pf['raw'] - after:.1f} away,\nthe average, not this crossing", color=TXT, fontsize=12.5, va="top")
            return
        counter(fig, 0.66, 0.72, f"× {pf['l2']:.3f}", "the response level", COL["gold"])
        if u > 0.45:
            counter(fig, 0.66, 0.56, f"{pf['pt']:.1f} GeV", f"the jet of the second checkpoint; the true jet: {o['true_pt']:.1f}", COL["gold"], fs=24)
        if u > 0.75:
            fig.text(0.66, 0.38, "offline, four more chapters\nand collision data go\ninto this one number", color=TXT, fontsize=12.5, va="top")


# ---------------------------------------------------------------------------------------------------- 8 the decision
class DecisionScene(Scene):
    number, title = 8, "the decision"

    def __init__(self, W):
        super().__init__(W, [("paths", 0, 1, 13.0), ("stamp", 0, 1, 13.0)])

    def render(self, fig, key, u):
        stage(fig)
        W = self.W
        D, o = W.M["decision"], W.M["our_jet"]
        chrome(fig, self.number, self.title, {"paths": f"the last filter of every path: {D['n_accept']} of {len(D['paths'])} jet paths accept",
                                              "stamp": "the raw event is written to the archive, unchanged, with the stamps of both checkpoints"}[key], key)
        P = D["paths"]
        n = len(P) if key == "stamp" else max(1, int(math.ceil(ease(u * 1.3) * len(P))))
        for i, p in enumerate(P[:n]):
            x, y = (0.05, 0.84 - 0.082 * i) if i < 9 else (0.37, 0.84 - 0.082 * (i - 9))
            c = COL["yes"] if p["accept"] else (COL["noise"] if p["stage"] == "seed" else COL["no"])
            verdict = f"accept  {p['margin']:+.1f}" if p["accept"] else ("no seed" if p["stage"] == "seed" else f"filter  {p['margin']:+.1f}")
            fig.text(x, y, p["name"], color=c, fontsize=11.5, family="monospace", weight="bold" if p["accept"] else "normal", va="center")
            fig.text(x + 0.185, y, verdict, color=c, fontsize=10.5, va="center")
        if key == "paths":
            if u > 0.6:
                counter(fig, 0.70, 0.70, f"{D['n_accept']} accept", "one would have been enough", COL["yes"])
            if u > 0.8:
                counter(fig, 0.70, 0.54, f"{D['n_seed']} never started", "their seed did not fire at Level-1", COL["noise"])
            return
        counter(fig, 0.70, 0.74, "HLT_PFJet80", f"keeps the event: {o['pf']['pt']:.1f} GeV, {o['pf']['pt'] - 80:.1f} above", COL["gold"], fs=24)
        if u > 0.3:
            counter(fig, 0.70, 0.58, "HLT_PFJet110", "never asked: lost at Level-1, by 4 GeV", COL["noise"])
        if u > 0.55:
            counter(fig, 0.70, 0.42, f"{D['datasets'][0]}, {D['datasets'][1]}", "the datasets the event is written to", TXT)
        if u > 0.8:
            fig.text(0.70, 0.26, "next: the census. Offline,\nthe same parcels are opened\nagain, with time", color=COL["gold"], fontsize=12.5, va="top")


def build_scenes(W) -> List[Scene]:
    return [ParcelScene(W), PathScene(W), PulseScene(W), CaloScene(W), TrackScene(W), ParticleScene(W), CorrectScene(W), DecisionScene(W)]


# ---------------------------------------------------------------------------------------------------- narration
def narration(W) -> Dict[str, str]:
    M, S, V = W.M, W.S, W.V
    R, D, o, T = M["raw2digi"], M["decision"], M["our_jet"], M["tracking"]
    P, Vx, F = T["pixel_tracks"], T["vertices"], T["full"]
    pf, x = o["pf"], W.xtal
    after = pf["raw"] * pf["l1"]
    lines = {
        "parcels_arrive": f"The parcels have left the cavern. {R['feds']} sealed blocks, {R['kb'] / 1024:.1f} megabytes, arrive at the surface, in a hall full of computers. "
                          "This is the second checkpoint, the High-Level Trigger. It is software, and it has a few hundred milliseconds for each crossing. "
                          "What it does is called online reconstruction. It is a lite version of the offline reconstruction that the rest of this journey is about.",
        "parcels_unpack": f"First, the parcels are opened. Each block is read, its checksum is verified, and its words become digis again. "
                          f"{len(R['collections'])} collections come back, and every one is identical to what the boards packed. The packing lost nothing. "
                          "What the boards dropped before stays lost.",
        "path_path": "The trigger is organised in paths. A path is a list of modules, run in order, and it ends at the first filter that says no. "
                     "The order is an order of cost. First the seed. Then calorimeter jets, which take milliseconds. "
                     "Only if one of them passes a loose cut does the path pay for tracks and particles, which take most of the time of the farm. The last filter asks the question in the name of the path.",
        "path_seeds": f"The seed is a Level-1 algorithm. The first checkpoint measured our jet at {G(o['l1'])} GeV. That is enough for the seed at sixty, "
                      f"and 4 GeV short of the seed at ninety. So the path with a threshold of one hundred and ten never starts. "
                      f"Of the {len(D['paths'])} jet paths we follow, {D['n_seed']} end here, before anything is reconstructed.",
        "pulse_samples": "The cheapest jet is made of calorimeter energy. But the parcels hold no energies. For a crystal they hold ten samples, twenty-five nanoseconds apart. "
                         "A pulse lasts longer than the gap between two bunches. So the samples carry our crossing, the tails of earlier crossings, and the rise of later ones.",
        "pulse_fit": f"The answer is a fit. The samples are written as a sum of pulses, one for each crossing, and no amplitude may be negative. "
                     f"For this crystal one pulse is enough: our crossing, {x['fit']:.2f} GeV, where {x['received']:.2f} were received. "
                     f"Over the whole event the simple estimate would give {K(W.sum_simple)} GeV. The fit gives {K(W.sum_fit)}. "
                     "This is the first step that the trigger shares with the offline reconstruction, unchanged.",
        "calo_towers": f"The energies are added in towers: one tile of the hadron calorimeter, and the crystals in front of it. "
                       f"There are {K(M['calo']['towers']['n'])} towers. In the circle of our jet there are {o['towers']['n']}, with {G(o['towers']['et'])} GeV.",
        "calo_jet": f"The towers are clustered exactly as the particles were for the family photograph. The calorimeter jet on our axis has {G(o['calo']['raw'])} GeV. "
                    f"The true jet has {G(o['true_pt'])}. A hadron leaves only two thirds of its energy as signal, the magnet has swept soft particles away, and thresholds were applied three times. "
                    f"After a correction the jet has {G(o['calo']['pt'])} GeV. It is not precise. It is cheap, and it is above fifty. The path goes on.",
        "tracks_pixels": f"Now the expensive part. The tracker holds {K(T['pixel_clusters'])} pixel clusters. The search starts in the pixels alone. "
                         f"Pairs of hits that point to the beam are joined: {K(P['doublets'])} pairs. A third hit makes a circle, and in a magnetic field a circle is a momentum. "
                         f"A fourth hit confirms it. {K(P['tracks'])} pixel tracks remain.",
        "tracks_vertices": f"The pixel tracks meet on the beam line, at vertices. Our crossing had {V['vertices']['collisions']} collisions, and {Vx['n']} are found. "
                           f"They are ranked by the sum of the squared momenta of their tracks, so that one hard collision beats many soft ones. {Vx['kept']} are kept. "
                           f"The first is the collision of our family, found within {abs(V['vertices']['dz_um']):.0f} micrometres.",
        "tracks_strips": f"And here is the largest saving of the trigger. Only the pixel tracks that come from a kept vertex are followed through the strips: {F['seeds']} of {K(P['tracks'])}. "
                         f"They become {F['tracks']} tracks. The other {Vx['n'] - Vx['kept']} vertices are not reconstructed any further. "
                         f"Offline, every vertex is followed. Here that would be {W.A['tracking']['full']['tracks']} tracks.",
        "particles_tracks": f"In the circle of our jet there are {o['tracks']['n']} tracks, with {G(o['tracks']['pt'])} GeV. {o['tracks']['n_pv']} of them come from the first vertex. "
                            "A track measures a charged hadron to a few percent. A calorimeter measures it to several tens.",
        "particles_flow": "So the trigger does not add up signals. It decides which particle made them. This is particle flow. A track is a charged hadron. "
                          "Where the towers behind the tracks hold more than the tracks explain, the rest is a photon or a neutral hadron. "
                          f"Our jet becomes {pf['n']} particles with {G(pf['raw'])} GeV, where the calorimeter jet had {G(o['calo']['raw'])}. "
                          f"Our pocket version finds {G(pf['pt_by']['photon'])} GeV of photons where the true jet has 22.8. The full algorithm, with clusters of crystals, is the census of a later stop.",
        "correct_crowd": f"The jet is still wrong, in two directions. The crowd has added energy. Its measure is rho: {G(M['pf']['jets']['rho'])} GeV for every unit of area. "
                         f"The first level of the correction scales the jet by {pf['l1']:.2f}, from {G(pf['raw'])} to {G(after)} GeV. "
                         f"The family alone gives {G(S['our_jet']['pf']['raw'])}. So the crowd added {G(pf['raw'] - S['our_jet']['pf']['raw'])} GeV, and the table removed {G(pf['raw'] - after)}: the average, not this crossing.",
        "correct_response": f"The second level restores what the detector lost. It multiplies by {pf['l2']:.2f}. The jet of the second checkpoint has {G(pf['pt'])} GeV. "
                            f"The true jet has {G(o['true_pt'])}. Online, both tables come from simulation. Offline, collision data will be used to correct them.",
        "decision_paths": f"Now every path asks its last question. The paths at forty, sixty and eighty are seeded by every crossing, and they accept. "
                          f"The forward path fails on its last filter. {D['n_accept']} of {len(D['paths'])} jet paths say yes. One would have been enough.",
        "decision_stamp": f"The highest single-jet path that keeps our family is HLT PF Jet 80, by {G(pf['pt'] - 80)} GeV. The path at one hundred and ten was lost at the first checkpoint, before this one began. "
                          "The raw event is written to the archive, unchanged, with the stamps of both checkpoints. Everything the trigger reconstructed was done in a hurry. "
                          "At the next stop the census takers open the same parcels again, offline, and take their time.",
    }
    return lines


_LAST: Dict[int, Tuple[int, float]] = {}


def draw(fig, sc, k, t):
    key = (sc.number, round(float(k), 3))
    if _LAST.get(id(fig)) != key:
        sc.draw(fig, k)
        _LAST[id(fig)] = key


STILLS = [(1, "unpack", 1.0), (2, "path", 1.0), (2, "seeds", 1.0), (3, "fit", 1.0), (4, "jet", 1.0), (5, "vertices", 1.0), (5, "strips", 1.0), (6, "flow", 1.0),
          (7, "response", 1.0), (8, "stamp", 1.0)]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-o", "--output", type=Path, default=HERE / "animate_standalone_HLT.mp4")
    p.add_argument("--scene", default="all", help="all, or numbers like 1,4")
    p.add_argument("--fps", type=int, default=24)
    p.add_argument("--dpi", type=int, default=150)
    p.add_argument("--step", type=int, default=1)
    p.add_argument("--fast", action="store_true", help="a preview: every fourth frame at 60 dpi")
    p.add_argument("--stills", type=Path, default=None)
    p.add_argument("--all-phases", action="store_true", help="with --stills: the last frame of every phase (a check of the layout)")
    p.add_argument("--no-video", action="store_true")
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--cache-dir", type=Path, default=REPO / "build" / "narration" / "HLT")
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
    tmp = tempfile.TemporaryDirectory(prefix="jitjet_hlt_")
    if ffmpeg and clips:
        audio = Path(tmp.name) / "soundtrack.wav"
        snd.mix_audio(film.duration, film.voice_at, clips, None, args.music_db, audio)       # the voice alone: no music
        snd.write_srt(film.voice_at, clips, lines, args.output.with_suffix(".srt"))
    snd.render_video(film, args.output, args.fps / args.step, args.dpi, audio, draw, FIGSIZE, "b bbar event at the High-Level Trigger: the second checkpoint", jobs=args.jobs)
    print(f"wrote {args.output} ({film.duration:.1f} s)")


if __name__ == "__main__":
    main()
