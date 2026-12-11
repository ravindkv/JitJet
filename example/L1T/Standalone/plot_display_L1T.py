#!/usr/bin/env python3
"""The event as the first checkpoint sees it, in the (eta, phi) plane: towers, Level-1 jets, muon candidates.

  python3 plot_display_L1T.py                    # pages/l1t_mixed_12_L1T_etaphi.png and pages/l1t_signal_12_L1T_etaphi.png
  python3 plot_display_L1T.py --sample intime

What is drawn is what standalone_L1T.py made of the trigger primitives, nothing else. Not one digi is on this page:
the checkpoint never sees them, and it changes none of them.
  towers    the 5 760 trigger towers of Layer-1 (80 rings x 72 in phi), coloured by their transverse energy; white: zero.
            The rings beyond |eta| = 3 are the HF.
  jets      open black squares: the Level-1 jets on their seed tower, with their transverse energy, and for the largest
            ones the frame of their 9 x 9 towers; magenta circles of radius 0.4: the true jets of the family above
            30 GeV (chapter 7).
  muons     cyan diamonds: the candidates of the pocket track finder; small crosses: its stubs in our crossing.
  sums      the arrow at the right edge points along the missing transverse energy with the HF (ETMHF).

The pages are PNG; ../../compress_png.sh reduces them to 256 colours.
Dependencies: numpy, matplotlib; release_L1T.py.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

import release_L1T as rl

HERE = Path(__file__).resolve().parent
LSB = rl.TOWER_LSB
TITLE = {"signal": "the family alone", "intime": "the family and its own bunch crossing", "mixed": "the family and sixteen bunch crossings"}


def eta_edges():
    """Edges of the 80 rings in an array of 82 columns: the two unused rings 29 stay empty."""
    pos = rl.TOWER_ETA[:42]                                    # edges of ieta 1..41
    return np.concatenate([-pos[::-1], pos[1:]])                # 83 edges: 41 rings on each side


def page(sample: str, out: Path):
    W = np.load(HERE.parent / f"l1t_{sample}.npz")
    N = json.loads((HERE / f"standalone_L1T_{sample}.json").read_text())
    G = json.loads((rl.DIGIDIR / f"standalone_DIGI_{sample}.json").read_text())
    tow = W["tow"].astype(float) * LSB                          # (80 rings, 72)
    full = np.full((82, 72), np.nan)
    ieta = rl.mp_to_calo(np.concatenate([np.arange(-40, 0), np.arange(1, 41)]))
    col = np.where(ieta < 0, ieta + 41, ieta + 40)
    full[col] = np.where(tow > 0, tow, np.nan)
    fig = plt.figure(figsize=(13.96, 8.7))
    ax = fig.add_axes([0.065, 0.09, 0.64, 0.80])
    pe = np.linspace(-math.pi, math.pi, 73)
    cmap = plt.get_cmap("YlOrRd").copy(); cmap.set_bad("white")
    im = ax.pcolormesh(eta_edges(), pe, full.T, cmap=cmap, norm=LogNorm(0.5, 64.0, clip=True), rasterized=True)
    cax = fig.add_axes([0.065, 0.045, 0.30, 0.012])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal"); cb.set_ticks([0.5, 1, 2, 4, 8, 16, 32, 64]); cb.set_ticklabels(["0.5", "1", "2", "4", "8", "16", "32", "64"])
    cb.ax.tick_params(labelsize=8); fig.text(0.375, 0.043, r"$E_T$ of a tower [GeV]", fontsize=9)
    for e in (-3.139, 3.139, -1.479, 1.479):
        ax.axvline(e, color="0.6", lw=0.6, ls=":")
    t = np.linspace(0, 2 * math.pi, 200)
    for j in N["true_jets"]:
        for sh in (-2 * math.pi, 0.0, 2 * math.pi):
            ax.plot(j["eta"] + 0.4 * np.cos(t), j["phi"] + sh + 0.4 * np.sin(t), color="#cc00cc", lw=2.0, zorder=40)
    E = eta_edges()
    for n, j in enumerate(N["jet_list"]):
        ax.plot(j["eta"], j["phi"], "s", mfc="none", mec="black", mew=1.8, ms=13, zorder=45)
        up = j["phi"] < 2.7
        ax.text(j["eta"], j["phi"] + (0.17 if up else -0.17), f"{j['hw'] * LSB:.1f}", ha="center", va="bottom" if up else "top", fontsize=10.5, fontweight="bold", zorder=46,
                bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.8))
        if n < 4:                                               # the frame of the 81 towers
            c0 = int(np.where(j["ieta"] < 0, j["ieta"] + 41, j["ieta"] + 40))
            lo, hi = E[max(c0 - 4, 0)], E[min(c0 + 5, 82)]
            p0 = -math.pi + (j["iphi"] - 4) * (2 * math.pi / 72)
            for sh in (-2 * math.pi, 0.0, 2 * math.pi):
                ax.plot([lo, hi, hi, lo, lo], np.array([p0, p0, p0 + 9 * 2 * math.pi / 72, p0 + 9 * 2 * math.pi / 72, p0]) + sh, color="black", lw=0.9, ls="--", zorder=44)
    mu = N["muons"]
    for s in mu["stubs"]:
        if s["bx"] == 0 and "eta" in s:
            ax.plot(s["eta"], s["phi"], "x", color="#008899", ms=5, mew=0.9, zorder=42)
    for c in mu["candidates"]:
        ax.plot(c["eta"], c["phi"], "D", mfc="#00bbcc", mec="black", ms=9, zorder=47)
        ax.text(c["eta"] + 0.12, c["phi"], f"$\\mu$ {c['et']:.1f}", fontsize=9.5, va="center", zorder=47, bbox=dict(fc="white", ec="none", pad=0.5, alpha=0.8))
    S = N["sums"]
    ax.annotate("", xy=(5.15, S["ETMHF"]["phi"]), xytext=(4.45, S["ETMHF"]["phi"]), arrowprops=dict(arrowstyle="-|>", color="#3333aa", lw=2), zorder=48)
    ax.set_xlim(-5.2, 5.2); ax.set_ylim(-math.pi, math.pi)
    ax.set_xlabel(r"$\eta$", fontsize=18, loc="right"); ax.set_ylabel(r"$\varphi$", fontsize=18, loc="top")
    ax.tick_params(labelsize=14); ax.grid(False)
    fig.text(0.065, 0.93, f"what the first checkpoint sees: {TITLE[sample]}", fontsize=16)
    x0, y = 0.725, 0.925

    def line(txt, col="0.15", size=8.6, dy=0.027, bold=False):
        nonlocal y
        fig.text(x0, y, txt, fontsize=size, color=col, fontweight="bold" if bold else "normal")
        y -= dy
    c = G["mix"]
    line("chapter 12_L1T, standalone (seed 1)", bold=True)
    line(r"$b\bar{b}$, $\hat{p}_T$ > 100 GeV; 2025 conditions, 13.6 TeV")
    line("no pileup" if sample == "signal" else f"{c['collisions']} pileup collisions, bx {c['bx'][0]:+d} .. {c['bx'][1]:+d}", dy=0.034)
    tp = N["tp"]
    line(f"trigger primitives: {tp['all']['n']:,} of {tp['all']['towers']:,}", size=9.6, bold=True)
    line(f"   {tp['all']['sum']:,.1f} GeV; " + ", ".join(f"{k} {tp[k]['n']}" for k in ("EB", "EE", "HB", "HE", "HF")), col="0.4", size=7.6, dy=0.034)
    tw = N["layer1"]["towers"]
    line(f"towers after Layer-1: {tw['n']:,} of {tw['of']:,}", col="#aa3300", size=9.6, bold=True)
    line(f"   {tw['sum']:,.1f} GeV; the largest {tow.max():.1f} GeV", col="0.4", size=7.6, dy=0.034)
    jl = N["jet_list"]
    line(f"Level-1 jets: {len(jl)} (open squares, $E_T$ in GeV)", size=9.6, bold=True)
    for j in jl[:4]:
        tr = f", true {j['true_pt']:.1f}" if j["true_pt"] else ""
        line(f"   {j['hw'] * LSB:5.1f} GeV at ({j['eta']:+.2f}, {j['phi']:+.2f}): 81 towers {j['raw'] * LSB:.1f}, pile-up {j['pu'] * LSB:.1f}{tr}", col="0.4", size=7.2, dy=0.021)
    y -= 0.013
    line("sums", size=9.6, bold=True)
    line(f"   HTT {S['HTT']['gev']:.1f}, ETT {S['ETT']['gev']:.1f} GeV", col="0.4", size=7.6, dy=0.021)
    line(f"   ETM {S['ETM']['gev']:.1f}, ETMHF {S['ETMHF']['gev']:.1f} GeV (blue arrow)", col="0.4", size=7.6, dy=0.034)
    line(f"muon chambers: {len(mu['stubs'])} stubs, {mu['stubs_now']} in our crossing", col="#008899", size=9.6, bold=True)
    line(f"   {len(mu['candidates'])} muon candidates (diamonds, $p_T$ in GeV)", col="0.4", size=7.6, dy=0.034)
    M = N["menu"]
    line(f"the menu: {M['n_fired']} of {M['algorithms']} algorithms fire", size=9.6, bold=True)
    lad = {r["name"]: r for r in N["ladder"]}
    for nm in ("L1_SingleJet60", "L1_SingleJet90", "L1_SingleJet120"):
        r = lad[nm]
        line(f"   {nm}: {'yes' if r['fired'] else 'no'}, by {r['margin']:+.1f} GeV", col="#007700" if r["fired"] else "#aa0000", size=7.6, dy=0.021)
    y -= 0.013
    line(f"the answer: {'yes' if M['final_or'] else 'no'}; no digi was touched", size=9.6, bold=True, dy=0.034)
    line(r"circles: true jets of the family, $p_T$ > 30 GeV", col="#cc00cc", size=7.6, dy=0.022)
    line("dashed frames: the 9 x 9 towers of the four largest jets", col="0.4", size=7.6, dy=0.021)
    line("dotted lines: the ends of the barrel and of the endcaps", col="0.4", size=7.6)
    fig.savefig(out, dpi=100)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", choices=["signal", "intime", "mixed"])
    ap.add_argument("-o", "--outdir", type=Path, default=HERE / "pages")
    a = ap.parse_args()
    a.outdir.mkdir(exist_ok=True)
    for s in ([a.sample] if a.sample else ["mixed", "signal"]):
        out = a.outdir / f"l1t_{s}_12_L1T_etaphi.png"
        page(s, out)
        print(out.name)


if __name__ == "__main__":
    main()
