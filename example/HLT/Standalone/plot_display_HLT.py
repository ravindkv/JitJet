#!/usr/bin/env python3
"""The event as the second checkpoint reconstructs it, in the (eta, phi) plane: towers, tracks, particles, jets.

  python3 plot_display_HLT.py                    # pages/hlt_mixed_14_HLT_etaphi.png and pages/hlt_signal_14_HLT_etaphi.png

Everything drawn is an output of standalone_HLT.py (../hlt_<sample>.npz and standalone_HLT_<sample>.json):
  towers     squares coloured by their transverse energy (calorimeter towers, the HF beyond |eta| = 3)
  tracks     black dots: the full tracks at the kept vertices, sized by pT; grey dots: pixel tracks
  jets       red circles of radius 0.4: Particle-Flow jets above 30 GeV with their corrected pT; orange squares:
             calorimeter jets above 30 GeV; open black squares: the Level-1 jets; magenta dashed circles: the true jets
             of the family above 30 GeV (chapter 7)
The pages are PNG; ../../compress_png.sh reduces them to 256 colours.
Dependencies: numpy, matplotlib.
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

HERE = Path(__file__).resolve().parent
TITLE = {"signal": "the family alone", "mixed": "the family and sixteen bunch crossings"}


def page(sample: str, out: Path):
    Z = np.load(HERE.parent / f"hlt_{sample}.npz")
    N = json.loads((HERE / f"standalone_HLT_{sample}.json").read_text())
    fig = plt.figure(figsize=(13.96, 8.7))
    ax = fig.add_axes([0.065, 0.14, 0.64, 0.75])
    hf = Z["tow_hf"].astype(bool)
    for m, size in ((~hf, 9), (hf, 30)):
        sc = ax.scatter(Z["tow_eta"][m], Z["tow_phi"][m], c=np.maximum(Z["tow_et"][m], 0.2), s=size, marker="s", cmap="YlOrRd", norm=LogNorm(0.2, 40.0, clip=True), linewidths=0, zorder=1)
    cax = fig.add_axes([0.065, 0.065, 0.30, 0.012])
    fig.colorbar(sc, cax=cax, orientation="horizontal").set_label("transverse energy of a tower [GeV]", fontsize=9)
    ax.scatter(Z["pix_eta"], Z["pix_phi"], s=2, color="0.55", zorder=2, label=f"pixel tracks ({len(Z['pix_pt']):,})".replace(",", " "))
    ax.scatter(Z["trk_eta"], Z["trk_phi"], s=4 + 6 * np.sqrt(Z["trk_pt"]), color="k", zorder=3, label=f"full tracks at the kept vertices ({len(Z['trk_pt'])})")
    th = np.linspace(0, 2 * math.pi, 80)

    def circle(eta, phi, r, **kw):
        for sh in (-2 * math.pi, 0, 2 * math.pi):
            ax.plot(eta + r * np.cos(th), phi + sh + r * np.sin(th), **kw)
    for t in N["true_jets"]:
        circle(t["eta"], t["phi"], 0.43, color="m", ls="--", lw=1.2, zorder=4)
        ax.text(t["eta"] + 0.33, t["phi"] - 0.46, f"true {t['pt']:.0f}", color="m", fontsize=8, zorder=6)
    for j in N["seeds"]["l1_jets"]:
        ax.plot(j["eta"], j["phi"], "s", mfc="none", mec="k", ms=13, mew=1.3, zorder=5)
    for j in N["calo"]["list"]:
        if j["pt"] > 30:
            ax.plot(j["eta"], j["phi"], "s", color="#cc6600", ms=7, zorder=5)
    for j in N["pf"]["list"]:
        if j["pt"] > 30:
            circle(j["eta"], j["phi"], 0.4, color="#cc0000", lw=1.8, zorder=5)
            ax.text(j["eta"], j["phi"] + 0.45, f"{j['pt']:.0f}", color="#cc0000", fontsize=11, ha="center", weight="bold", zorder=6)
    for e in (-3.0, -1.479, 1.479, 3.0):
        ax.axvline(e, color="0.6", lw=0.6, ls=":")
    ax.plot([], [], "s", mfc="none", mec="k", ms=10, label="Level-1 jets"); ax.plot([], [], "s", color="#cc6600", ms=7, label="calorimeter jets above 30 GeV (stand-in corrections)")
    ax.plot([], [], color="#cc0000", lw=1.8, label="Particle-Flow jets above 30 GeV, corrected pT"); ax.plot([], [], color="m", ls="--", label="true jets of the family (chapter 7)")
    ax.set_xlim(-5.2, 5.2); ax.set_ylim(-math.pi, math.pi); ax.set_xlabel(r"$\eta$"); ax.set_ylabel(r"$\phi$")
    ax.legend(loc="upper right", fontsize=8, framealpha=0.92)
    fig.text(0.065, 0.945, f"JitJet, chapter 14: the second checkpoint (standalone_HLT.py), {TITLE[sample]}", fontsize=13, weight="bold")
    fig.text(0.065, 0.915, "seed 1, 13.6 TeV; online reconstruction of the raw event of chapter 13", fontsize=10)
    o, D, T = N["our_jet"], N["decision"], N["tracking"]
    lines = ["THE SECOND CHECKPOINT", "",
             f"raw event     {N['raw2digi']['kb']:8.1f} kB", f"rec-hits      {N['calo']['n_rechits']:8d}", f"towers        {N['calo']['towers']['n']:8d}",
             f"  sum ET      {N['calo']['towers']['et']:8.1f} GeV", f"pixel tracks  {T['pixel_tracks']['tracks']:8d}", f"vertices      {T['vertices']['n']:8d}",
             f"  kept        {T['vertices']['kept']:8d}", f"full tracks   {T['full']['tracks']:8d}", f"particles     {N['pf']['cands']['n']:8d}",
             f"rho (PF)      {N['pf']['jets']['rho']:8.1f} GeV", "", "OUR JET [GeV]", f"true          {o['true_pt']:8.1f}", f"Level-1       {o['l1']:8.1f}",
             f"calo  raw     {o['calo']['raw']:8.1f}", f"      corr.   {o['calo']['pt']:8.1f}", f"PF    raw     {o['pf']['raw']:8.1f}", f"  x L1FastJet {o['pf']['l1']:8.3f}",
             f"  x L2Relat.  {o['pf']['l2']:8.3f}", f"      corr.   {o['pf']['pt']:8.1f}", "", "DECISION", f"{D['n_accept']} of {len(D['paths'])} jet paths accept:"] + ["  " + n for n in D["accepted"]]
    fig.text(0.725, 0.89, "\n".join(lines), family="monospace", fontsize=10, va="top")
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=150); plt.close(fig)
    print("written", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", action="append")
    a = ap.parse_args()
    for s in a.sample or ["mixed", "signal"]:
        page(s, HERE / "pages" / f"hlt_{s}_14_HLT_etaphi.png")


if __name__ == "__main__":
    main()
