#!/usr/bin/env python3
"""The displays of the digis in the (eta, phi) plane, in the layout of the CMSSW DigiAnalyzer page.

  python3 plot_digis_DIGI.py                    # the two pages the chapter and the film use
  python3 plot_digis_DIGI.py --sample intime

sample: signal (the family digitised alone) | intime | mixed (the family with its sixteen crossings)

What is drawn is what standalone_DIGI.py wrote to ../digis_<sample>.npz, nothing else:
  tracker   one dot per pixel or strip written, at the direction of the hit that gave it its charge. The colour is the
            link, which only a simulation has: black for the family, blue for the collisions of its own bunch
            crossing, olive for the early crossings, light red for the late ones, grey for noise (a strip nobody
            crossed; it has no hit, so it is drawn at a random place of the tracker). At most 12 000 dots per colour.
  ECAL      a green square per frame written, its area growing with log(1 + largest sample above the pedestal);
            light green: the preshower strips.
  HCAL      a red triangle per HB or HE frame kept by the zero suppression, sized by log(1 + code of the slice of
            interest and of the next one, minus the mean of the slices before); dark red, pointing down: the HF,
            which writes every channel (only those with a positive amplitude are drawn).
  jets      magenta circles of radius 0.4: the ak4 generator jets of the family above 30 GeV (chapter 7).

The pages are PNG; ../../compress_png.sh reduces them to 256 colours.
Dependencies: numpy, matplotlib; ../../SIM/Standalone/standalone_SIM.py.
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

import release_DIGI as rel
import standalone_DIGI as dg

HERE = Path(__file__).resolve().parent
sim = dg.sim
COL = {0: "black", 1: "#999900", 2: "#6699ff", 3: "#ff6666", 4: "0.6"}
NAME = {0: "the family", 1: "early crossings (bx < 0)", 2: "in time (bx 0)", 3: "late crossings (bx > 0)", 4: "no link (noise)"}
TITLE = {"signal": "the family digitised alone", "intime": "the family and its own bunch crossing", "mixed": "the family and sixteen bunch crossings"}
MAXDOTS = 12000


def eta_phi(x, y, z):
    r = np.hypot(x, y)
    return np.arcsinh(z / np.maximum(r, 1e-9)), np.arctan2(y, x)


def size_of(a, s0=7.0):
    return s0 * np.log1p(np.maximum(a, 0.0)) ** 2 / 4.0 + 1.0


def page(sample: str, out: Path, jets):
    D = dict(np.load(HERE.parent / f"digis_{sample}.npz"))
    N = json.loads((HERE / f"standalone_DIGI_{sample}.json").read_text())
    rng = np.random.default_rng(5)
    fig = plt.figure(figsize=(13.96, 8.7))
    ax = fig.add_axes([0.065, 0.09, 0.64, 0.80])
    ax.set_xlim(-5.2, 5.2); ax.set_ylim(-math.pi, math.pi)
    # tracker: the crowd underneath, the family on top
    eta, phi, link = [], [], []
    for nm in ("pix", "str"):
        e, p = eta_phi(D[f"{nm}_x"], D[f"{nm}_y"], D[f"{nm}_z"])
        eta.append(e); phi.append(p); link.append(D[f"{nm}_link"])
    nnoise = sum(len(D[f"noise_{k}"]) for k in ("TIB", "TID", "TOB", "TEC"))
    eta.append(rng.uniform(-2.5, 2.5, nnoise)); phi.append(rng.uniform(-math.pi, math.pi, nnoise)); link.append(np.full(nnoise, 4, np.int8))
    eta, phi, link = np.concatenate(eta), np.concatenate(phi), np.concatenate(link)
    for o in (4, 1, 3, 2, 0):
        m = np.flatnonzero(link == o)
        if len(m) > MAXDOTS:
            m = rng.choice(m, MAXDOTS, replace=False)
        ax.scatter(eta[m], phi[m], s=2.2 if o else 3.0, color=COL[o], lw=0, zorder=5 + (10 if o == 0 else 0), rasterized=True)
    # ECAL
    necal = 0
    for nm in ("EB", "EE"):
        w = D[f"{nm}_written"]
        det, x, y, z = sim.cell_position(D[f"{nm}_code"][w])
        e, p = eta_phi(x, y, z)
        amp = (D[f"{nm}_adc"][w].astype(float) - rel.ECAL_PEDESTAL).max(axis=1)
        ax.scatter(e, p, s=size_of(amp), marker="s", color="#009900", lw=0, zorder=20, alpha=0.9)
        necal += int(w.sum())
    k = D["ES_keep"]
    det, x, y, z = sim.cell_position(D["ES_code"][k])
    e, p = eta_phi(x, y, z)
    amp = D["ES_adc"][k][:, 1].astype(float) - rel.ES_PEDESTAL
    ax.scatter(e, p, s=size_of(amp, 2.0), marker="s", color="#66dd66", lw=0, zorder=8, alpha=0.8)
    # HCAL
    for nm in ("HB", "HE"):
        kk = D[f"{nm}_kept"]
        det, x, y, z = sim.cell_position(D[f"{nm}_code"][kk])
        e, p = eta_phi(x, y, z)
        q = D[f"{nm}_qie"][kk].astype(float)
        amp = q[:, rel.HCAL_SOI] + q[:, rel.HCAL_SOI + 1] - 2 * q[:, :rel.HCAL_SOI].mean(axis=1)
        pos = amp > 0
        ax.scatter(e[pos], p[pos], s=size_of(amp[pos], 4.0), marker="^", color="#dd0000", lw=0, zorder=18, alpha=0.85)
    det, x, y, z = sim.cell_position(D["HF_code"])
    e, p = eta_phi(x, y, z)
    q = D["HF_qie"].astype(float)
    amp = q[:, rel.HF_SOI] - q[:, 0]
    pos = amp > 0
    ax.scatter(e[pos], p[pos], s=size_of(amp[pos], 4.0), marker="v", color="#880000", lw=0, zorder=18, alpha=0.9)
    # the muon chambers: every digi that belongs to a hit (the pedestal-only strips of the CSC readout boards are not drawn)
    for nm in ("DT", "CSC", "CSCwire", "RPC", "GEM"):
        if f"mu_{nm}_x" not in D or not len(D[f"mu_{nm}_x"]):
            continue
        m = D[f"mu_{nm}_link"] < 4
        e, p = eta_phi(D[f"mu_{nm}_x"][m], D[f"mu_{nm}_y"][m], D[f"mu_{nm}_z"][m])
        ax.scatter(e, p, s=16, marker="x", color="#008899", lw=0.8, zorder=22, alpha=0.9)
    # the jets
    t = np.linspace(0, 2 * math.pi, 200)
    for j in jets:
        if j["pt"] < 30.0:
            continue
        for sh in (-2 * math.pi, 0.0, 2 * math.pi):
            ax.plot(j["eta"] + dg.R_JET * np.cos(t), j["phi"] + sh + dg.R_JET * np.sin(t), color="#cc00cc", lw=2.0, zorder=40)
    ax.set_xlabel(r"$\eta$", fontsize=18, loc="right"); ax.set_ylabel(r"$\varphi$", fontsize=18, loc="top")
    ax.tick_params(labelsize=14)
    ax.grid(False)
    fig.text(0.065, 0.93, f"digis of {TITLE[sample]},  " + r"$\eta$-$\varphi$ from the collision point", fontsize=17)
    # the panel on the right: the exact counts
    tr = N["tracker"]
    x0, y = 0.725, 0.925
    def line(txt, col="0.15", size=8.6, dy=0.027, bold=False):
        nonlocal y
        fig.text(x0, y, txt, fontsize=size, color=col, fontweight="bold" if bold else "normal")
        y -= dy
    c = N["mix"]
    line("chapter 11_DIGI, standalone (seed 1)", bold=True)
    line(r"$b\bar{b}$, $\hat{p}_T$ > 100 GeV; 2025 conditions, 13.6 TeV")
    line("no pileup" if sample == "signal" else f"{c['collisions']} pileup collisions, bx {c['bx'][0]:+d} .. {c['bx'][1]:+d}")
    line(f"hits offered: {c['trk_hits']:,} tracker, {c['cal_hits']:,} cell deposits", dy=0.034)
    line(f"tracker (pixel + strip): {tr['total']['digis']:,} digis", size=9.6, bold=True)
    for o, key in ((0, "signal"), (2, "intime"), (1, "early"), (3, "late")):
        if tr["total"]["link"][key] or sample != "signal":
            line(f"   {NAME[o]}: {tr['total']['link'][key]:,}", col=COL[o] if o else "black")
    line(f"   {NAME[4]}: {tr['total']['noise']:,}", col="0.45")
    line("   " + ", ".join(f"{k} {tr[k]['digis']:,}" for k in ("PXB", "PXF", "TIB")), col="0.4", size=7.6, dy=0.021)
    line("   " + ", ".join(f"{k} {tr[k]['digis']:,}" for k in ("TID", "TOB", "TEC")), col="0.4", size=7.6, dy=0.034)
    ec = N["ecal"]
    line(f"ECAL (EB, EE, ES): {ec['EB']['frames'] + ec['EE']['frames'] + N['es']['frames']:,} digis", col="#008800", size=9.6, bold=True)
    line(f"   EB {ec['EB']['frames']:,}, EE {ec['EE']['frames']:,}, ES {N['es']['frames']:,}", col="0.4", size=7.6, dy=0.021)
    line(f"   towers read in full: EB {ec['EB']['towers_full']}, EE {ec['EE']['towers_full']}", col="0.4", size=7.6, dy=0.021)
    line(f"   the written frames hold {ec['EB']['e_written'] + ec['EE']['e_written']:,.0f} GeV", col="0.4", size=7.6, dy=0.034)
    hc = N["hcal"]
    line(f"HCAL (HB, HE, HF): {hc['HB']['frames'] + hc['HE']['frames'] + N['hf']['frames']:,} digis", col="#cc0000", size=9.6, bold=True)
    line(f"   HB {hc['HB']['frames']:,} of {hc['HB']['cells']:,}, HE {hc['HE']['frames']:,} of {hc['HE']['cells']:,}, HF {N['hf']['frames']:,}", col="0.4", size=7.6, dy=0.021)
    line(f"   kept with no deposit: HB {hc['HB']['frames_empty']:,}, HE {hc['HE']['frames_empty']:,}", col="0.4", size=7.6, dy=0.034)
    mu = N["muon"]
    line(f"muon chambers: {mu['total']['digis']:,} digis", col="#008899", size=9.6, bold=True)
    line(f"   DT {mu['DT']['digis']:,}, CSC strips {mu['CSC']['strips']:,}, wires {mu['CSCwire']['digis']:,}, RPC {mu['RPC']['digis']:,}, GEM {mu['GEM']['digis']:,}", col="0.4", size=7.6, dy=0.021)
    line(f"   CSC strips with pedestal only: {mu['CSC']['pedestal_only']:,} (not drawn); HO not digitised", col="0.4", size=7.6, dy=0.034)
    line(r"circles: ak4 generator jets of the family, $p_T$ > 30 GeV", col="#cc00cc", size=7.6, dy=0.022)
    line("calorimeter marker size: log(1 + amplitude);", col="0.4", size=7.6, dy=0.021)
    line("ES light green, HF dark red, muon digis: crosses", col="0.4", size=7.6, dy=0.021)
    line(f"tracker digis thinned for drawing (at most {MAXDOTS:,} per colour)", col="0.4", size=7.6)
    fig.savefig(out, dpi=100)
    plt.close(fig)
    return necal


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", choices=["signal", "intime", "mixed"])
    ap.add_argument("-o", "--outdir", type=Path, default=HERE / "pages")
    a = ap.parse_args()
    a.outdir.mkdir(exist_ok=True)
    st = sim.load_stage()
    jets = [dict(pt=j["pt"], eta=j["eta"], phi=j["phi"]) for j in st.genjets["ak4"]]
    (HERE / "jets_DIGI.json").write_text(json.dumps([j for j in jets if j["pt"] > 30.0], indent=1))
    for s in ([a.sample] if a.sample else ["signal", "mixed"]):
        out = a.outdir / f"digis_{s}_11_DIGI_etaphi.png"
        page(s, out, jets)
        print(out.name)


if __name__ == "__main__":
    main()
