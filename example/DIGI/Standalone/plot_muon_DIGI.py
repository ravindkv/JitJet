#!/usr/bin/env python3
"""The digis of the muon chambers: a time for a distance, a pulse on a few strips, a crossing for a hit.

  python3 plot_muon_DIGI.py                   # muon_DIGI.pdf (one page) and plot_muon_DIGI.json

The family leaves 82 hits in the muon chambers and the crowd 1 320 (chapter 10); the three panels show what each kind
of chamber makes of them, for the family with its crowd (../digis_mixed.npz, standalone_DIGI_mixed.json):

  left     the drift tubes: every digi as a point, the distance of the hit from its wire against the time written
           (TDC count x 25/32 ns). The electrons drift at 55 um per ns, so the points of one bunch crossing lie on a
           line, and the line of crossing bx starts at 500 ns + 25 ns x bx: the time is a distance once the crossing
           is known.
  middle   the cathode strips: the eight samples (50 ns apart) of five neighbouring strips of one layer, crossed by a
           muon of the in-time crowd. The avalanche on the wire induces charge on three strips; the others stay at the
           pedestal of 600 counts.
  right    the chambers that only stamp a crossing: the bunch crossing written by every GEM and RPC digi and the
           25 ns bin of every CSC wire group, by the origin of the hit.

Nothing is recomputed. Dependencies: numpy, matplotlib; standalone_DIGI.py, release_DIGI.py.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import release_DIGI as rel
import standalone_DIGI as dg

HERE = Path(__file__).resolve().parent
COL = {0: "black", 1: "#999900", 2: "#3366cc", 3: "#ff6666", 4: "0.6"}        # family, early, in time, late, noise
NAME = {0: "the family", 1: "early crossings", 2: "our crossing", 3: "late crossings"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-o", "--output", type=Path, default=HERE / "muon_DIGI.pdf")
    a = ap.parse_args()
    D = np.load(HERE.parent / "digis_mixed.npz")
    N = json.loads((HERE / "standalone_DIGI_mixed.json").read_text())
    ex = N["examples"]
    Q = {}
    fig = plt.figure(figsize=(7.6, 3.05))
    # ---- the drift tubes
    ax = fig.add_axes([0.07, 0.165, 0.255, 0.72])
    d_mm, t_ns, link, bx = 10 * D["mu_DT_dist"], D["mu_DT_tdc"] * rel.DT_TDC_NS, D["mu_DT_link"], D["mu_DT_hitbx"]
    x = np.array([0.0, 21.0])
    for b in range(-12, 4):
        ax.plot(x, rel.DT_OFFSET + 25.0 * b + x / (10 * rel.DT_VDRIFT), color="0.85", lw=0.5, zorder=1)
    for b, lab in ((0, "bx 0"), (-12, r"bx $-12$"), (3, "bx +3")):
        ax.plot(x, rel.DT_OFFSET + 25.0 * b + x / (10 * rel.DT_VDRIFT), color="0.45", lw=0.8, zorder=2)
        ax.text(21.3, rel.DT_OFFSET + 25.0 * b + 21.0 / (10 * rel.DT_VDRIFT), lab, fontsize=5.6, va="center", color="0.3")
    for o in (1, 3, 2, 0):
        m = link == o
        if m.any():
            ax.scatter(d_mm[m], t_ns[m], s=7, color=COL[o], lw=0, zorder=5, label=f"{NAME[o]}: {int(m.sum())}")
    on_line = np.abs(t_ns - (rel.DT_OFFSET + 25.0 * bx + d_mm / (10 * rel.DT_VDRIFT))) < 15.0
    Q["DT"] = dict(digis=int(len(d_mm)), on_line=int(on_line.sum()), time_min=float(t_ns.min()), time_max=float(t_ns.max()), by_link={NAME[o]: int((link == o).sum()) for o in range(4)})
    ax.set_xlim(0, 25.5); ax.set_ylim(150, min(1150.0, float(t_ns.max()) + 60))
    ax.set_xlabel("distance of the hit from the wire [mm]", fontsize=7.5); ax.set_ylabel("time written [ns] = count x 25/32", fontsize=7.5)
    ax.set_title("drift tubes: a time for a distance", fontsize=8.5, pad=3)
    ax.legend(fontsize=5.8, loc="upper left", frameon=True, handletextpad=0.2, borderpad=0.3)
    ax.tick_params(labelsize=6.5, length=2)
    # ---- one muon on the cathode strips
    ax = fig.add_axes([0.405, 0.165, 0.255, 0.72])
    c = ex["CSC"]
    strips = sorted(int(k) for k in c["neighbours"])
    A = np.array([c["neighbours"][str(k)] for k in strips])
    norm = matplotlib.colors.LogNorm(4.0, 4095 - rel.CSC_PEDESTAL, clip=True)
    cm = plt.get_cmap("viridis")
    ax.set_facecolor("0.95")
    for i in range(A.shape[0]):
        for k in range(A.shape[1]):
            v = A[i, k] - rel.CSC_PEDESTAL
            rgba = cm(norm(v)) if v >= 8 else (0.95, 0.95, 0.95, 1.0)
            ax.add_patch(plt.Rectangle((k - 0.5, i - 0.5), 1, 1, fc=rgba, ec="0.82", lw=0.4))
            lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
            ax.text(k, i, str(int(A[i, k])), ha="center", va="center", fontsize=5.3, color="black" if lum > 0.55 else "white", weight="bold" if v >= 8 else "normal")
    ax.set_xlim(-0.5, 7.5); ax.set_ylim(-0.5, A.shape[0] - 0.5)
    ax.set_xticks(range(8)); ax.set_xticklabels([str(k + 1) for k in range(8)], fontsize=6.5)
    ax.set_yticks(range(len(strips))); ax.set_yticklabels(strips, fontsize=6.5)
    ax.set_xlabel("sample (50 ns apart)", fontsize=7.5); ax.set_ylabel("strip", fontsize=7.5, labelpad=1)
    ax.set_title("cathode strips: 12-bit counts, pedestal 600", fontsize=8.5, pad=3)
    ax.tick_params(length=2)
    peak = A.max(axis=1) - rel.CSC_PEDESTAL
    Q["CSC"] = dict(strips=strips, samples=A.tolist(), peak_above_pedestal=[int(v) for v in peak], share=[float(v / peak.sum()) for v in peak], de_kev=c["de_kev"], pid=c["pid"], bx=c["bx"],
                    r=c["r"], z=c["z"], bits_peak=rel.bits(int(A.max()), 12))
    # ---- the crossing a digi carries
    ax = fig.add_axes([0.735, 0.165, 0.255, 0.72])
    bins = np.arange(-12.5, 8.5, 1.0)
    w = D["mu_CSCwire_word"]
    wire_bins = np.concatenate([np.flatnonzero([(int(v) >> b) & 1 for b in range(16)]) for v in w]) - rel.CSC_WIRE_BX0 if len(w) else np.zeros(0)
    sets = (("CSC wire groups", wire_bins, "#cc6600"), ("GEM strips", D["mu_GEM_bx"].astype(int), "#008899"), ("RPC strips", D["mu_RPC_bx"].astype(int), "#7a3fb0"))
    bottom = np.zeros(len(bins) - 1)
    for lab, v, col in sets:
        h, _ = np.histogram(v, bins)
        ax.bar(bins[:-1] + 0.5, h, bottom=bottom, width=0.86, color=col, label=f"{lab}: {len(v)}", lw=0)
        bottom += h
        Q[lab] = dict(n=int(len(v)), at_zero=int((np.asarray(v) == 0).sum()), early=int((np.asarray(v) < 0).sum()), late=int((np.asarray(v) > 0).sum()))
    ax.axvline(0.0, color="0.3", lw=0.6, ls=":")
    ax.set_xlim(-12.6, 7.6)
    ax.set_xlabel("bunch crossing written", fontsize=7.5); ax.set_ylabel("digis", fontsize=7.5, labelpad=1)
    ax.set_title("wires, GEM, RPC: a crossing", fontsize=8.5, pad=3)
    ax.legend(fontsize=5.8, loc="upper left", frameon=True, borderpad=0.3)
    ax.tick_params(labelsize=6.5, length=2)
    fig.savefig(a.output)
    (HERE / "plot_muon_DIGI.json").write_text(json.dumps(dg.to_jsonable(Q), indent=1))
    for k, v in Q.items():
        print(k, v)
    print(a.output, "written")


if __name__ == "__main__":
    main()
