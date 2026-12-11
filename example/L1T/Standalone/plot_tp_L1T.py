#!/usr/bin/env python3
"""The message to the first checkpoint: the trigger primitives of the calorimeters, next to what the towers received.

  python3 plot_tp_L1T.py                     # tp_L1T.pdf (two pages) and plot_tp_L1T.json

A trigger primitive is the digital avatar of a whole trigger tower: one transverse energy per tower and bunch crossing,
8 bits of 0.5 GeV, computed by the electronics of the calorimeters from the samples of chapter 11 and sent to the
Level-1 trigger. The two pages are for the family with its crowd of sixteen bunch crossings.

  page 1   the (eta, phi) plane, one coloured cell per trigger tower. Left: the hits, the transverse energy the tower
           received from our own bunch crossing (the family and the collisions of its crossing; chapter 10). Right:
           the avatar, the primitive the tower sends. Top: the ECAL (|eta| < 3). Bottom: the HCAL with the HF
           (|eta| < 5.2). Magenta circle: our jet; black frame: the 9 x 9 towers around its axis.
  page 2   those 9 x 9 towers, number by number: what the family left in each [GeV], the primitive of the family
           alone and with its crowd [counts of 0.5 GeV], ECAL above, HCAL below; under them a few of the counts as
           their 8 bits.

Nothing is recomputed: the towers are those of ../l1t_signal.npz and ../l1t_mixed.npz (tp_<subdetector>_*, ecal_raw,
hcal_raw), written by standalone_L1T.py.
Dependencies: numpy, matplotlib; standalone_L1T.py, release_L1T.py and through them the geometry of chapter 11.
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
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.collections import PolyCollection
from matplotlib.colors import LogNorm

import release_L1T as rl
import standalone_L1T as l1
rel, dg = l1.rd, l1.ds
rel.TP_LSB = rl.TOWER_LSB

HERE = Path(__file__).resolve().parent
sim = dg.sim
DPHI = 2 * math.pi / 72
JET_COL = "#cc00cc"


def tower_box(ieta, iphi, wphi):
    """Corners of a trigger tower in (eta, phi): |ieta| = 1..28 on the grid of the trigger, 30..41 the rings of the HF."""
    a = np.abs(ieta)
    lo = np.where(a <= 28, rel.TT_ETA[np.clip(a - 1, 0, 28)], np.where(a == 30, 3.0, sim.HF_EDGES[np.clip(a - 29, 0, 13)]))
    hi = np.where(a <= 28, rel.TT_ETA[np.clip(a, 0, 28)], sim.HF_EDGES[np.clip(a - 28, 0, 13)])
    sgn = np.sign(ieta)
    e0, e1 = np.minimum(sgn * lo, sgn * hi), np.maximum(sgn * lo, sgn * hi)
    p0 = -math.pi + iphi * DPHI
    return e0, e1, p0, p0 + wphi * DPHI


def draw_map(ax, parts, values, cmap, vmin, title, note, axis, window, xlim):
    polys, vals = [], []
    for P, v in zip(parts, values):
        e0, e1, p0, p1 = tower_box(P["ieta"].astype(int), P["iphi"].astype(int), P["wphi"].astype(int))
        on = v >= vmin
        for a, b, c, d in zip(e0[on], e1[on], p0[on], p1[on]):
            polys.append(((a, c), (b, c), (b, d), (a, d)))
        vals.append(v[on])
    ax.set_facecolor("0.95")
    pc = PolyCollection(polys, array=np.concatenate(vals), cmap=cmap, norm=LogNorm(0.25, 64.0), edgecolors="none", rasterized=True)
    ax.add_collection(pc)
    t = np.linspace(0, 2 * math.pi, 100)
    for sh in (-2 * math.pi, 0.0, 2 * math.pi):
        ax.plot(axis[0] + dg.R_JET * np.cos(t), axis[1] + sh + dg.R_JET * np.sin(t), color=JET_COL, lw=1.3, zorder=5)
    (e0, e1, p0, p1) = window
    ax.plot([e0, e1, e1, e0, e0], [p0, p0, p1, p1, p0], color="black", lw=0.8, zorder=6)
    for x in (-3.0, -1.479, 1.479, 3.0):
        if abs(x) < xlim:
            ax.axvline(x, color="0.55", lw=0.4, ls=":", zorder=4)
    ax.set_xlim(-xlim, xlim); ax.set_ylim(-math.pi, math.pi)
    ax.set_title(title, fontsize=8.5, pad=3)
    ax.text(0.015, 0.975, note, transform=ax.transAxes, fontsize=6.6, va="top", bbox=dict(fc="white", ec="none", pad=1.2, alpha=0.85), zorder=9)
    ax.tick_params(labelsize=7, length=2)
    return pc


def page_maps(pdf, D, N, Q):
    axis = tuple(N["axis"])
    i0, p0 = N["our_jet"]["ieta"], N["our_jet"]["iphi"]
    lin = lambda ie: ie - 1 if ie > 0 else ie
    unlin = lambda k: k + 1 if k >= 0 else k
    ia, ib = unlin(lin(i0) - 4), unlin(lin(i0) + 4)
    ea = np.sign(ia) * rel.TT_ETA[abs(ia)] if ia < 0 else rel.TT_ETA[abs(ia) - 1]
    eb = np.sign(ib) * rel.TT_ETA[abs(ib) - 1] if ib < 0 else rel.TT_ETA[abs(ib)]
    window = (ea, eb, -math.pi + (p0 - 4) * DPHI, -math.pi + (p0 + 5) * DPHI)
    T = {k: dict(ieta=D[f"tp_{k}_ieta"], iphi=D[f"tp_{k}_iphi"], wphi=D[f"tp_{k}_wphi"], count=D[f"tp_{k}_count"].astype(float), et_in=D[f"truth_tp_{k}_et_in"]) for k in ("EB", "EE", "HB", "HE", "HF")}
    own = lambda k: T[k]["et_in"][:, dg.O_SIG] + T[k]["et_in"][:, dg.O_IN]
    fig = plt.figure(figsize=(7.6, 6.1))
    rows = (("ECAL", ("EB", "EE"), 3.0), ("HCAL and HF", ("HB", "HE", "HF"), 5.2))
    pcs = []
    for r, (lab, names, xlim) in enumerate(rows):
        y0 = 0.565 - 0.47 * r
        rec = sum(float(own(k).sum()) for k in names)
        n_rec = sum(int((own(k) >= 0.25).sum()) for k in names)
        n_tp = sum(int((T[k]["count"] > 0).sum()) for k in names)
        s_tp = sum(float(T[k]["count"].sum()) * rel.TP_LSB for k in names)
        n_all = sum(len(T[k]["count"]) for k in names)
        Q[lab] = dict(received=rec, towers=n_all, towers_quarter=n_rec, primitives=n_tp, sent=s_tp)
        ax = fig.add_axes([0.075, y0, 0.375, 0.375])
        pcs.append(draw_map(ax, [T[k] for k in names], [own(k) for k in names], "YlOrRd", 0.25, f"{lab}: hits, $E_T$ the towers received from our crossing",
                            f"{rec:,.0f} GeV in {n_all:,} towers; {n_rec:,} with at least 0.25 GeV", axis, window, xlim))
        ax.set_ylabel(r"$\phi$", fontsize=8)
        if r == 1:
            ax.set_xlabel(r"$\eta$", fontsize=8)
        ax = fig.add_axes([0.515, y0, 0.375, 0.375])
        pcs.append(draw_map(ax, [T[k] for k in names], [T[k]["count"] * rel.TP_LSB for k in names], "viridis", 0.5, f"{lab}: the trigger primitives sent",
                            f"{s_tp:,.1f} GeV from {n_tp:,} towers, 8 bits each", axis, window, xlim))
        ax.set_yticklabels([])
        if r == 1:
            ax.set_xlabel(r"$\eta$", fontsize=8)
    for pc, x, lab in ((pcs[0], 0.905, "hits [GeV]"), (pcs[1], 0.955, "sent [GeV]")):
        cax = fig.add_axes([x, 0.095, 0.012, 0.80])
        cb = fig.colorbar(pc, cax=cax)
        cb.set_ticks([0.25, 0.5, 1, 2, 4, 8, 16, 32, 64]); cb.set_ticklabels(["", "0.5", "1", "2", "4", "8", "16", "32", "64"])
        cb.ax.tick_params(labelsize=5.5, length=1.5, pad=1)
        cax.set_title(lab.split()[0] + "\n[GeV]", fontsize=5.8, pad=4)
    pdf.savefig(fig, dpi=300)
    plt.close(fig)


def grid(ax, V, cmap, norm, fmt, title, unit, i0, p0, frame=None):
    """A 9 x 9 window of towers with its numbers; V[deta + 4, dphi + 4]."""
    ax.set_facecolor("0.95")
    cm = plt.get_cmap(cmap)
    for a in range(9):
        for b in range(9):
            v = V[a, b]
            if v <= 0:
                continue
            rgba = cm(norm(v))
            ax.add_patch(plt.Rectangle((a - 0.5, b - 0.5), 1, 1, fc=rgba, ec="none"))
            lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
            ax.text(a, b, fmt(v), ha="center", va="center", fontsize=4.9, color="black" if lum > 0.55 else "white", weight="bold")
    for k in range(10):
        ax.plot([k - 0.5, k - 0.5], [-0.5, 8.5], color="0.82", lw=0.4); ax.plot([-0.5, 8.5], [k - 0.5, k - 0.5], color="0.82", lw=0.4)
    ax.add_patch(plt.Rectangle((-0.5, 8.5), 9, 1, fc="white", ec="none", zorder=1))
    ax.add_patch(plt.Rectangle((3.5, 3.5), 1, 1, fc="none", ec=JET_COL, lw=1.2, zorder=5))
    lin0 = i0 - 1 if i0 > 0 else i0
    labs = [(k + 1 if k >= 0 else k) for k in range(lin0 - 4, lin0 + 5)]
    ax.set_xticks(range(9)); ax.set_xticklabels(labs, fontsize=6)
    ax.set_yticks(range(9)); ax.set_yticklabels([(p0 + d) % 72 for d in range(-4, 5)], fontsize=6)
    ax.set_xlim(-0.5, 8.5); ax.set_ylim(-0.5, 9.45)
    ax.tick_params(length=1.5, pad=1.5)
    if title:
        ax.set_title(title, fontsize=8.5, pad=3)
    ax.text(0.02, 0.975, unit, transform=ax.transAxes, fontsize=6.3, va="top", color="0.2", zorder=9)


def windows(D, i0, p0):
    """The 9 x 9 towers around (i0, p0): primitive counts and transverse energy received from the family, ECAL and HCAL."""
    c0 = int(l1.col_of(i0))
    out = {}
    for grp, names, key in (("ecal", ("EB", "EE"), "ecal_raw"), ("hcal", ("HB", "HE"), "hcal_raw")):
        rec = np.zeros((80, 72))
        for k in names:
            np.add.at(rec, (l1.col_of(D[f"tp_{k}_ieta"].astype(int)), D[f"tp_{k}_iphi"].astype(int)), D[f"truth_tp_{k}_et_in"][:, dg.O_SIG])
        A, R = np.pad(D[key].astype(int), ((4, 4), (0, 0))), np.pad(rec, ((4, 4), (0, 0)))
        out[grp] = dict(count=np.array([[A[c0 + 4 + de, (p0 + dp) % 72] for dp in range(-4, 5)] for de in range(-4, 5)]),
                        rec=np.array([[R[c0 + 4 + de, (p0 + dp) % 72] for dp in range(-4, 5)] for de in range(-4, 5)]))
    return out


def page_jet(pdf, DS, DM, N, Q):
    i0, p0 = N["our_jet"]["ieta"], N["our_jet"]["iphi"]
    S, M = windows(DS, i0, p0), windows(DM, i0, p0)
    fig = plt.figure(figsize=(7.6, 5.55))
    cols = ("hits of the family (chapter 10)", "primitives: the family alone", "primitives: with its crowd")
    norm_in, norm_out = LogNorm(0.02, 16.0, clip=True), LogNorm(0.6, 32.0, clip=True)
    for r, grp in enumerate(("ecal", "hcal")):
        y0 = 0.585 - 0.425 * r
        rec = S[grp]["rec"]
        ca, cb = S[grp]["count"], M[grp]["count"]
        for c, (V, cmap, norm, fmt, unit) in enumerate(((rec, "YlOrRd", norm_in, lambda v: f"{v:.1f}" if v >= 0.05 else "", f"$E_T$ received [GeV]: {rec.sum():.1f}"),
                                                         (ca, "viridis", norm_out, lambda v: f"{int(v)}", f"8-bit count: {int(ca.sum())} = {0.5 * ca.sum():.1f} GeV"),
                                                         (cb, "viridis", norm_out, lambda v: f"{int(v)}", f"8-bit count: {int(cb.sum())} = {0.5 * cb.sum():.1f} GeV"))):
            ax = fig.add_axes([0.085 + 0.31 * c, y0, 0.255, 0.35])
            grid(ax, V, cmap, norm, fmt, cols[c] if r == 0 else "", unit, i0, p0)
            if r == 1:
                ax.set_xlabel(r"tower index along the beam ($i\eta$)", fontsize=7.5, labelpad=2)
            if c == 0:
                ax.set_ylabel(r"tower index around the beam ($i\phi$)", fontsize=7.5, labelpad=2)
        fig.text(0.014, y0 + 0.175, {"ecal": "ECAL towers", "hcal": "HCAL towers"}[grp], rotation=90, fontsize=9, va="center", ha="center", weight="bold")
        Q[f"jet_{grp}"] = dict(received_family=float(rec.sum()), sent_alone=float(0.5 * ca.sum()), sent_crowd=float(0.5 * cb.sum()), towers_alone=int((ca > 0).sum()), towers_crowd=int((cb > 0).sum()),
                               largest_alone=int(ca.max()), largest_crowd=int(cb.max()))
    # a few counts as their 8 bits
    ex = []
    cb = np.array(M["ecal"]["count"]); ch = np.array(M["hcal"]["count"])
    for lab, arr in (("ECAL", cb), ("HCAL", ch)):
        v = np.sort(arr[arr > 0])
        for c in (int(v[0]), int(v[-1])):
            ex.append((lab, c))
    fig.text(0.085, 0.045, "as bits, 8 per tower:", fontsize=8, va="center")
    for k, (lab, c) in enumerate(ex):
        x = 0.335 + 0.168 * k
        fig.text(x, 0.045, f"{lab} {c} =", fontsize=7.6, va="center", ha="right")
        fig.text(x + 0.01, 0.045, rel.bits(c, 8), fontsize=8, family="monospace", va="center", bbox=dict(fc="0.95", ec="0.45", lw=0.4, pad=1.6))
    Q["bits"] = [dict(det=lab, count=c, bits=rel.bits(c, 8), gev=0.5 * c) for lab, c in ex]
    pdf.savefig(fig)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-o", "--output", type=Path, default=HERE / "tp_L1T.pdf")
    a = ap.parse_args()
    N = json.loads((HERE / "standalone_L1T_mixed.json").read_text())
    DS, DM = np.load(HERE.parent / "l1t_signal.npz"), np.load(HERE.parent / "l1t_mixed.npz")
    Q = {}
    with PdfPages(a.output) as pdf:
        page_maps(pdf, DM, N, Q)
        page_jet(pdf, DS, DM, N, Q)
    (HERE / "plot_tp_L1T.json").write_text(json.dumps(l1.to_jsonable(Q), indent=1))
    for k, v in Q.items():
        print(k, v)
    print(a.output, "written")


if __name__ == "__main__":
    main()
