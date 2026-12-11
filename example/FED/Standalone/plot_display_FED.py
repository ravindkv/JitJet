#!/usr/bin/env python3
"""The event as it is read out after the accept, in the (eta, phi) plane, in the layout of the CMSSW DigiAnalyzer page.

  python3 plot_display_FED.py                    # pages/fed_mixed_13_FED_etaphi.png and pages/fed_signal_13_FED_etaphi.png
  python3 plot_display_FED.py --sample intime

What is drawn is what standalone_FED.py decided to write of ../../DIGI/digis_<sample>.npz, nothing else:
  tracker   one dot per pixel, and per strip the FED writes (5 sigma, or 2 sigma with a neighbour), at the direction of
            the hit that gave it its charge. The colour is the link, which only a simulation has: black for the family,
            blue for the collisions of its own bunch crossing, olive for the early crossings, light red for the late
            ones, grey for a noise strip (drawn at a random place of the tracker). At most 12 000 dots per colour.
  ECAL      a green square per frame written by the selective readout, its area growing with log(1 + largest sample
            above the pedestal); light green: the preshower strips above their threshold.
  HCAL      a red triangle per HB or HE channel at or above its level; dark red, pointing down: the HF (all written;
            those with a positive amplitude are drawn).
  muons     a cross per written muon digi that belongs to a hit; a faint cross: held by its chamber and not read.
  jets      magenta circles of radius 0.4: the true jets of the family above 30 GeV (chapter 7); open black squares:
            the Level-1 jets, on their seed tower, with their transverse energy.

The pages are PNG; ../../compress_png.sh reduces them to 256 colours.
Dependencies: numpy, matplotlib; standalone_FED.py and through it the geometry of chapters 10 and 11.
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

import release_FED as rf
import standalone_FED as fed

rl, rd, l1, ds, sim = rf.rl, rf.rd, fed.l1, fed.ds, fed.sim
HERE = Path(__file__).resolve().parent
LSB = rl.TOWER_LSB
COL = {0: "black", 1: "#999900", 2: "#6699ff", 3: "#ff6666", 4: "0.6"}
NAME = {0: "the family", 1: "early crossings (bx < 0)", 2: "in time (bx 0)", 3: "late crossings (bx > 0)", 4: "no link (noise)"}
KEY = {0: "signal", 1: "early", 2: "intime", 3: "late"}
TITLE = {"signal": "the family alone", "intime": "the family and its own bunch crossing", "mixed": "the family and sixteen bunch crossings"}
MAXDOTS = 12000


def eta_phi(x, y, z):
    r = np.hypot(x, y)
    return np.arcsinh(z / np.maximum(r, 1e-9)), np.arctan2(y, x)


def size_of(a, s0=7.0):
    return s0 * np.log1p(np.maximum(a, 0.0)) ** 2 / 4.0 + 1.0


def page(sample: str, out: Path):
    D = dict(np.load(HERE.parent.parent / "DIGI" / f"digis_{sample}.npz"))
    W = np.load(HERE.parent / f"fed_{sample}.npz")
    N = json.loads((HERE / f"standalone_FED_{sample}.json").read_text())
    G = json.loads((rl.DIGIDIR / f"standalone_DIGI_{sample}.json").read_text())
    ro = N["readout"]
    rng = np.random.default_rng(5)
    fig = plt.figure(figsize=(13.96, 8.7))
    ax = fig.add_axes([0.065, 0.09, 0.64, 0.80])
    ax.set_xlim(-5.2, 5.2); ax.set_ylim(-math.pi, math.pi)
    sw = W["str_written"]
    e1, p1 = eta_phi(D["pix_x"], D["pix_y"], D["pix_z"])
    e2, p2 = eta_phi(D["str_x"][sw], D["str_y"][sw], D["str_z"][sw])
    nnoise = ro["strips"]["all"]["noise"]
    eta = np.concatenate([e1, e2, rng.uniform(-2.5, 2.5, nnoise)]); phi = np.concatenate([p1, p2, rng.uniform(-math.pi, math.pi, nnoise)])
    link = np.concatenate([D["pix_link"], D["str_link"][sw], np.full(nnoise, 4, np.int8)])
    for o in (4, 1, 3, 2, 0):
        m = np.flatnonzero(link == o)
        if len(m) > MAXDOTS:
            m = rng.choice(m, MAXDOTS, replace=False)
        ax.scatter(eta[m], phi[m], s=2.2 if o else 3.0, color=COL[o], lw=0, zorder=5 + (10 if o == 0 else 0), rasterized=True)
    for nm in ("EB", "EE"):
        w = W[f"{nm}_written"]
        det, x, y, z = sim.cell_position(D[f"{nm}_code"][w])
        e, p = eta_phi(x, y, z)
        amp = (D[f"{nm}_adc"][w].astype(float) - rd.ECAL_PEDESTAL).max(axis=1)
        ax.scatter(e, p, s=size_of(amp), marker="s", color="#009900", lw=0, zorder=20, alpha=0.9)
    k = W["ES_written"]
    det, x, y, z = sim.cell_position(D["ES_code"][k])
    e, p = eta_phi(x, y, z)
    ax.scatter(e, p, s=size_of(D["ES_adc"][k][:, 1].astype(float) - rd.ES_PEDESTAL, 2.0), marker="s", color="#66dd66", lw=0, zorder=8, alpha=0.8)
    for nm in ("HB", "HE"):
        kk = W[f"{nm}_written"]
        det, x, y, z = sim.cell_position(D[f"{nm}_code"][kk])
        e, p = eta_phi(x, y, z)
        q = D[f"{nm}_qie"][kk].astype(float)
        amp = q[:, rd.HCAL_SOI] + q[:, rd.HCAL_SOI + 1] - 2 * q[:, :rd.HCAL_SOI].mean(axis=1)
        pos = amp > 0
        ax.scatter(e[pos], p[pos], s=size_of(amp[pos], 4.0), marker="^", color="#dd0000", lw=0, zorder=18, alpha=0.85)
    det, x, y, z = sim.cell_position(D["HF_code"])
    e, p = eta_phi(x, y, z)
    q = D["HF_qie"].astype(float)
    amp = q[:, rd.HF_SOI] - q[:, 0]
    pos = amp > 0
    ax.scatter(e[pos], p[pos], s=size_of(amp[pos], 4.0), marker="v", color="#880000", lw=0, zorder=18, alpha=0.9)
    C = fed.csc_chambers(D)
    kept = dict(DT=np.ones(len(D["mu_DT_x"]), bool), CSC=W["mu_CSC_written"], CSCwire=W["mu_CSCwire_written"], RPC=W["mu_RPC_written"], GEM=W["mu_GEM_written"])
    for nm in ("DT", "CSC", "CSCwire", "RPC", "GEM"):
        if not len(D[f"mu_{nm}_x"]):
            continue
        m = (D[f"mu_{nm}_link"] < 4) & np.isfinite(D[f"mu_{nm}_x"])
        k = kept[nm][:len(m)] if len(kept[nm]) >= len(m) else np.ones(len(m), bool)
        for sel, alpha, lw in ((m & ~k, 0.25, 0.5), (m & k, 0.95, 0.9)):
            e, p = eta_phi(D[f"mu_{nm}_x"][sel], D[f"mu_{nm}_y"][sel], D[f"mu_{nm}_z"][sel])
            ax.scatter(e, p, s=16, marker="x", color="#008899", lw=lw, zorder=22, alpha=alpha)
    t = np.linspace(0, 2 * math.pi, 200)
    for j in N["true_jets"]:
        for sh in (-2 * math.pi, 0.0, 2 * math.pi):
            ax.plot(j["eta"] + 0.4 * np.cos(t), j["phi"] + sh + 0.4 * np.sin(t), color="#cc00cc", lw=2.0, zorder=40)
    for j in N["jet_list"]:
        ax.plot(j["eta"], j["phi"], "s", mfc="none", mec="black", mew=1.8, ms=13, zorder=45)
        up = j["phi"] < 2.7
        ax.text(j["eta"], j["phi"] + (0.17 if up else -0.17), f"{j['hw'] * LSB:.1f}", ha="center", va="bottom" if up else "top", fontsize=10.5, fontweight="bold", zorder=46,
                bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.8))
    ax.set_xlabel(r"$\eta$", fontsize=18, loc="right"); ax.set_ylabel(r"$\varphi$", fontsize=18, loc="top")
    ax.tick_params(labelsize=14)
    ax.grid(False)
    fig.text(0.065, 0.93, f"read out after the accept: {TITLE[sample]}", fontsize=16)
    x0, y = 0.725, 0.925

    def line(txt, col="0.15", size=8.6, dy=0.027, bold=False):
        nonlocal y
        fig.text(x0, y, txt, fontsize=size, color=col, fontweight="bold" if bold else "normal")
        y -= dy
    c = G["mix"]
    st = ro["strips"]
    npx = np.bincount(D["pix_link"].astype(int), minlength=4)
    line("chapter 13_FED, standalone (seed 1)", bold=True)
    line(r"$b\bar{b}$, $\hat{p}_T$ > 100 GeV; 2025 conditions, 13.6 TeV")
    line("no pileup" if sample == "signal" else f"{c['collisions']} pileup collisions, bx {c['bx'][0]:+d} .. {c['bx'][1]:+d}")
    M = N["accept"]
    line(f"after the accept: {M['n_fired']} of {M['algorithms']} algorithms fire", dy=0.034)
    line(f"tracker (pixel + strip): {ro['tracker']:,} digis", size=9.6, bold=True)
    for o in (0, 2, 1, 3):
        n = int(npx[o]) + st["all"]["by"][KEY[o]]
        if n or sample != "signal":
            line(f"   {NAME[o]}: {n:,}", col=COL[o] if o else "black")
    line(f"   {NAME[4]}: {st['all']['noise']:,}", col="0.45")
    line(f"   pixels {ro['pixels']['digis']:,}, " + ", ".join(f"{k} {st[k]['written'] + st[k]['noise']:,}" for k in ("TIB", "TID")), col="0.4", size=7.6, dy=0.021)
    line("   " + ", ".join(f"{k} {st[k]['written'] + st[k]['noise']:,}" for k in ("TOB", "TEC")) + f"; of {st['all']['charged']:,} strips with charge", col="0.4", size=7.6, dy=0.034)
    line(f"ECAL (EB, EE, ES): {ro['EB']['frames'] + ro['EE']['frames'] + ro['ES']['frames']:,} digis", col="#008800", size=9.6, bold=True)
    line(f"   EB {ro['EB']['frames']:,}, EE {ro['EE']['frames']:,}, ES {ro['ES']['frames']:,}", col="0.4", size=7.6, dy=0.021)
    line(f"   read in full: {ro['EB']['units_full']} towers (EB), {ro['EE']['units_full']} supercrystals (EE)", col="0.4", size=7.6, dy=0.021)
    line(f"   the written frames hold {ro['EB']['e_written'] + ro['EE']['e_written']:,.0f} GeV", col="0.4", size=7.6, dy=0.034)
    line(f"HCAL (HB, HE, HF): {ro['HB']['frames'] + ro['HE']['frames'] + ro['HF']['frames']:,} digis", col="#cc0000", size=9.6, bold=True)
    line(f"   HB {ro['HB']['frames']:,} of {ro['HB']['cells']:,}, HE {ro['HE']['frames']:,} of {ro['HE']['cells']:,}, HF {ro['HF']['frames']:,}", col="0.4", size=7.6, dy=0.021)
    line(f"   written with no deposit: HB {ro['HB']['frames_empty']:,}, HE {ro['HE']['frames_empty']:,}", col="0.4", size=7.6, dy=0.034)
    mu = ro["muon"]
    line(f"muon chambers: {mu['written_all']:,} of {mu['held_all']:,} digis", col="#008899", size=9.6, bold=True)
    line(f"   CSC: {mu['csc']['chambers_read']} of {mu['csc']['chambers']} chambers read (a stub of the trigger)", col="0.4", size=7.6, dy=0.034)
    line(f"in all {ro['total']:,} digis written of {ro['held']:,} held", size=9.6, bold=True, dy=0.034)
    raw = N["raw"]
    line(f"raw event: {raw['feds']} FEDs, {raw['kb']:,.0f} kB", size=9.6, bold=True)
    line(f"   strips {raw['by']['strips']['kb']:,.0f}, pixels {raw['by']['pixels']['kb']:,.0f}, calorimeters {raw['by']['ECAL']['kb'] + raw['by']['ES']['kb'] + raw['by']['HCAL']['kb']:,.0f} kB", col="0.4", size=7.6, dy=0.021)
    cc = N["circle"]["rows"]
    line(f"   circle of our jet: {cc['pt_frames']:.1f} GeV in the frames, {cc['pt_written']:.1f} written", col="0.4", size=7.6, dy=0.034)
    jl = N["jet_list"]
    line(f"Level-1 jets: {len(jl)} (open squares, $E_T$ in GeV)", size=9.6, bold=True, dy=0.034)
    line(r"circles: true jets of the family, $p_T$ > 30 GeV", col="#cc00cc", size=7.6, dy=0.022)
    line("calorimeter marker size: log(1 + amplitude);", col="0.4", size=7.6, dy=0.021)
    line("ES light green, HF dark red, muon digis: crosses (faint: not read)", col="0.4", size=7.6, dy=0.021)
    line(f"tracker digis thinned for drawing (at most {MAXDOTS:,} per colour)", col="0.4", size=7.6)
    fig.savefig(out, dpi=100)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", choices=["signal", "intime", "mixed"])
    ap.add_argument("-o", "--outdir", type=Path, default=HERE / "pages")
    a = ap.parse_args()
    a.outdir.mkdir(exist_ok=True)
    for s in ([a.sample] if a.sample else ["mixed", "signal"]):
        out = a.outdir / f"fed_{s}_13_FED_etaphi.png"
        page(s, out)
        print(out.name)


if __name__ == "__main__":
    main()
