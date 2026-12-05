#!/usr/bin/env python3
"""The displays of the digis in the (eta, phi) plane, in the layout of the CMSSW DigiAnalyzer page.

  python3 plot_digis_DIGI.py                    # the two pages the chapter and the film use
  python3 plot_digis_DIGI.py --sample intime

sample: signal (the family digitised alone) | intime | mixed (the family with its sixteen crossings)

The front ends hold every channel at this stop: a count for every pixel above the threshold of its chip, an amplitude
for every strip, a frame for every crystal and tile. A display of all of it would be a black page, so the page draws
what CMSSW's page of the same stop (JitJetSW, DigiAnalyzer) draws, with the same cuts. They are cuts of the display,
not of the detector: what is written is decided after the first checkpoint has said yes (chapter 12).
  tracker   one dot per pixel above the threshold of its chip and per strip five times above its noise, at the
            direction of the hit that gave it its charge. The colour is the link, which only a simulation has: black
            for the family, blue for the collisions of its own bunch crossing, olive for the early crossings, light
            red for the late ones. At most 12 000 dots per colour.
  ECAL      a green square per crystal whose tallest sample stands DISPLAY_ECAL_ADC = 15 counts above the mean of its
            first three, its area growing with log(1 + that height); light green: the preshower strips, same rule.
  HCAL      a red triangle per HB or HE channel whose slice of interest and the next stand DISPLAY_HCAL_ADC = 20 codes
            above twice the mean of the slices before, sized by log(1 + that number); dark red, pointing down: the HF.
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
        m = np.ones(len(D[f"{nm}_x"]), bool)
        if nm == "str":                                    # the strips five times above their noise
            sig = np.zeros(8)
            for d, k in zip(sorted(np.unique(D["str_det"])), ("TIB", "TID", "TOB", "TEC")):
                sig[d] = float(D[f"free_{k}_sigma"])
            m = dg.clear_strips(D["str_amp"], sig[D["str_det"]])
            assert int(m.sum()) == N["tracker"]["strips"]["clear"], (int(m.sum()), N["tracker"]["strips"]["clear"])
        e, p = eta_phi(D[f"{nm}_x"][m], D[f"{nm}_y"][m], D[f"{nm}_z"][m])
        eta.append(e); phi.append(p); link.append(D[f"{nm}_link"][m])
    eta, phi, link = np.concatenate(eta), np.concatenate(phi), np.concatenate(link)
    for o in (1, 3, 2, 0):
        m = np.flatnonzero(link == o)
        if len(m) > MAXDOTS:
            m = rng.choice(m, MAXDOTS, replace=False)
        ax.scatter(eta[m], phi[m], s=2.2 if o else 3.0, color=COL[o], lw=0, zorder=5 + (10 if o == 0 else 0), rasterized=True)
    # ECAL: the frames with a clear pulse
    for nm in ("EB", "EE"):
        w = D[f"{nm}_amp"] >= rel.DISPLAY_ECAL_ADC
        det, x, y, z = sim.cell_position(D[f"{nm}_code"][w])
        e, p = eta_phi(x, y, z)
        ax.scatter(e, p, s=size_of(D[f"{nm}_amp"][w]), marker="s", color="#009900", lw=0, zorder=20, alpha=0.9)
    amp = (D["ES_adc"].max(axis=1) - D["ES_adc"][:, 0]).astype(float)
    k = amp >= rel.DISPLAY_ECAL_ADC
    assert int(k.sum()) == N["es"]["frames_visible"]
    det, x, y, z = sim.cell_position(D["ES_code"][k])
    e, p = eta_phi(x, y, z)
    ax.scatter(e, p, s=size_of(amp[k], 2.0), marker="s", color="#66dd66", lw=0, zorder=8, alpha=0.8)
    # HCAL
    for nm, mk, col in (("HB", "^", "#dd0000"), ("HE", "^", "#dd0000"), ("HF", "v", "#880000")):
        kk = D[f"{nm}_amp"] >= rel.DISPLAY_HCAL_ADC
        det, x, y, z = sim.cell_position(D[f"{nm}_code"][kk])
        e, p = eta_phi(x, y, z)
        ax.scatter(e, p, s=size_of(D[f"{nm}_amp"][kk], 4.0), marker=mk, color=col, lw=0, zorder=18, alpha=0.88)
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
    fig.text(0.065, 0.93, f"what the front ends hold: {TITLE[sample]},  " + r"$\eta$-$\varphi$", fontsize=16)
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
    px, st = tr["pixels"], tr["strips"]
    line(f"tracker: {px['digis'] + st['clear']:,} drawn", size=9.6, bold=True)
    for o, key in ((0, "signal"), (2, "intime"), (1, "early"), (3, "late")):
        n = px["link"][key] + st["clear_by"][key]
        if n or sample != "signal":
            line(f"   {NAME[o]}: {n:,}", col=COL[o] if o else "black")
    line(f"   pixels above the threshold of their chip: {px['digis']:,}", col="0.4", size=7.6, dy=0.021)
    line(f"   strips holding charge: {st['charged']:,}", col="0.4", size=7.6, dy=0.021)
    line(f"   of them five times above their noise: {st['clear']:,}", col="0.4", size=7.6, dy=0.034)
    ec, es = N["ecal"], N["es"]
    line(f"ECAL: a frame per crystal, {ec['EB']['frames'] + ec['EE']['frames']:,}", col="#008800", size=9.6, bold=True)
    line(f"   with a clear pulse: EB {ec['EB']['frames_visible']:,}, EE {ec['EE']['frames_visible']:,}", col="0.4", size=7.6, dy=0.021)
    line(f"   ES: {es['frames']:,} strips with a deposit, {es['frames_visible']:,} clear", col="0.4", size=7.6, dy=0.034)
    hc, hf = N["hcal"], N["hf"]
    line(f"HCAL: a frame per channel, {hc['HB']['frames'] + hc['HE']['frames'] + hf['frames']:,}", col="#cc0000", size=9.6, bold=True)
    line(f"   with a clear pulse: HB {hc['HB']['frames_visible']:,}, HE {hc['HE']['frames_visible']:,}, HF {hf['frames_visible']:,}", col="0.4", size=7.6, dy=0.021)
    line(f"   of them with no deposit: HB {hc['HB']['frames_visible_empty']:,}, HE {hc['HE']['frames_visible_empty']:,}", col="0.4", size=7.6, dy=0.034)
    mu = N["muon"]
    line(f"muon chambers: {mu['total']['digis']:,} digis", col="#008899", size=9.6, bold=True)
    line(f"   DT {mu['DT']['digis']:,}, CSC strips {mu['CSC']['strips']:,}, wires {mu['CSCwire']['digis']:,}, RPC {mu['RPC']['digis']:,}, GEM {mu['GEM']['digis']:,}", col="0.4", size=7.6, dy=0.021)
    line(f"   CSC strips with pedestal only: {mu['CSC']['pedestal_only']:,} (not drawn); HO not digitised", col="0.4", size=7.6, dy=0.034)
    line(r"circles: ak4 generator jets of the family, $p_T$ > 30 GeV", col="#cc00cc", size=7.6, dy=0.022)
    line("a display cut, not a cut of the detector: ECAL 15 counts,", col="0.4", size=7.6, dy=0.021)
    line("HCAL 20 codes above the samples before; size: log(1 + height)", col="0.4", size=7.6, dy=0.021)
    line("ES light green, HF dark red, muon digis: crosses", col="0.4", size=7.6, dy=0.021)
    line(f"tracker dots thinned for drawing (at most {MAXDOTS:,} per colour)", col="0.4", size=7.6)
    fig.savefig(out, dpi=100)
    plt.close(fig)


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
