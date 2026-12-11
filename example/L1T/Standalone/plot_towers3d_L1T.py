#!/usr/bin/env python3
"""Where a trigger tower is: the strips of five crystals and the HCAL tower behind them, inside the CMS detector.

Left: the detector of chapter 9 (../../G4/Standalone/draw_cms3d.py: solids of revolution, the quadrant that faces the
reader cut away) with the 9 x 9 trigger towers of our Level-1 jet drawn on the front face of the ECAL, coloured by what
Layer-1 holds for them, and the seed tower drawn as a solid from the front of the crystals to the back of the HCAL.
The detector is the same all around the beam, so the picture is turned about the beam line until our jet stands in the
cut (its true azimuth is printed).
Right: the seed tower alone, enlarged: its 25 crystals in five strips of five (a strip runs along phi, the direction
in which the magnet spreads the energy of an electron), and behind them the depths of the HCAL tower. One number
leaves each of the two every 25 ns: the ECAL primitive and the HCAL primitive of the tower.

The cells are those of chapter 10 (standalone_SIM.py: crystals of 0.0174 x 1 degree from r = 129 to 152 cm, HB depths
at the radii HB_R); the numbers are our event (../l1t_mixed.npz, standalone_L1T_mixed.json).

  python3 plot_towers3d_L1T.py                    # -> towers3d_L1T.png (the book)
  python3 plot_towers3d_L1T.py --dark -o x.png    # the same on the dark background of the film

Dependencies: numpy, matplotlib.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.colors import LogNorm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import release_L1T as rl  # noqa: E402
import standalone_DIGI as ds  # noqa: E402  (release_L1T.py put its folder on the path)
sim = ds.sim
sys.path.insert(0, str(HERE.parent.parent / "G4" / "Standalone"))
import draw_cms3d as cms  # noqa: E402

LSB = rl.TOWER_LSB
PHI_DRAW = math.radians(45.0)          # the azimuth at which the jet is drawn: the middle of the cut
R_EB, R_EB_BACK = sim.R_EB / 100.0, sim.R_EB_BACK / 100.0
Z_EE = 3.15                            # the front face of the endcap crystals in the drawing of chapter 9 [m]
HB_R = sim.HB_R / 100.0
GREENS = ["#2f9e44", "#8ce99a"]
ORANGES = ["#ffd8a8", "#ffa94d", "#f76707", "#d9480f"]


def point(r, eta, phi):
    return np.array([r * math.cos(phi), r * math.sin(phi), r * math.sinh(eta)])


def on_ecal(eta, phi):
    """The point of the ECAL front face in the direction (eta, phi): the barrel cylinder or the endcap plane."""
    if abs(eta) < sim.ETA_EB:
        return point(R_EB, eta, phi)
    r = Z_EE / math.sinh(abs(eta))
    return np.array([r * math.cos(phi), r * math.sin(phi), math.copysign(Z_EE, eta)])


def frustum(eta1, eta2, phi1, phi2, r1, r2):
    """The six faces of a projective cell between two radii: list of (4 x 3 points)."""
    c = [[point(r, e, p) for e, p in ((eta1, phi1), (eta2, phi1), (eta2, phi2), (eta1, phi2))] for r in (r1, r2)]
    faces = [c[0], c[1]]
    for i in range(4):
        j = (i + 1) % 4
        faces.append([c[0][i], c[0][j], c[1][j], c[1][i]])
    return [np.array(f) for f in faces]


def shade(col, pts, view, lo=0.62):
    n = np.cross(pts[1] - pts[0], pts[2] - pts[0])
    n = n / max(np.linalg.norm(n), 1e-12)
    lam = lo + (1 - lo) * abs(float(n @ view.light))
    rgb = np.array(matplotlib.colors.to_rgb(col)) * lam
    return tuple(np.clip(rgb, 0, 1))


def paint(ax, items, view, scale=1.0, lw=0.4, edge="#222222", zorder=5):
    """items: list of (points 4 x 3, colour). Painter's algorithm, the farthest first."""
    items = sorted(items, key=lambda it: float(view.depth(it[0].mean(axis=0))))
    ax.add_collection(PolyCollection([view.project(p) * scale for p, _ in items], facecolors=[shade(c, p, view) for p, c in items],
                                     edgecolors=edge, linewidths=lw, zorder=zorder))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-o", "--output", type=Path, default=HERE / "towers3d_L1T.png")
    ap.add_argument("--dark", action="store_true", help="the dark background of the film")
    ap.add_argument("--dpi", type=int, default=280)
    a = ap.parse_args()
    bg, fg, fg2 = ("#0b0e14", "#e8eaf0", "#aab2c0") if a.dark else ("white", "black", "#444444")

    M = json.loads((HERE / "standalone_L1T_mixed.json").read_text())
    L = dict(np.load(HERE.parent / "l1t_mixed.npz"))
    j = M["our_jet"]["jet"]
    tow = L["tow"].astype(float) * LSB
    col0 = int(np.where(L["mp_of_col"] == j["mp"])[0][0])
    p0 = int(j["iphi"])
    ieta0 = int(j["ieta"])
    e_lo, e_hi = sorted((math.copysign(rl.TOWER_ETA[abs(ieta0) - 1], ieta0), math.copysign(rl.TOWER_ETA[abs(ieta0)], ieta0)))
    dphi = 2 * math.pi / 72
    out = dict(seed=dict(ieta=ieta0, iphi=p0, eta=[e_lo, e_hi], phi_true=j["phi"], ecal_count=int(j["seed_ecal"]), hcal_count=int(j["seed_hcal"]),
                         tower_count=int(j["seed"])), phi_drawn_deg=math.degrees(PHI_DRAW))

    fig = plt.figure(figsize=(8.6, 3.8), facecolor=bg)
    # ------------------------------------------------------------------ left: the detector and the window of the jet
    ax = fig.add_axes([0.0, 0.0, 0.60, 1.0], facecolor=bg)
    view = cms.View()
    faces = cms.scene(view, z_range=(-13.0, 13.0))
    cms.draw_matplotlib(ax, faces, view, alpha=0.93 if not a.dark else 1.0)
    bl, br = view.project([0, 0, -14]), view.project([0, 0, 14])
    ax.plot([bl[0], br[0]], [bl[1], br[1]], color=fg2, lw=0.8, zorder=0)
    norm = LogNorm(0.5, 16.0)
    cmap = plt.get_cmap("inferno")
    items = []
    for de in range(-4, 5):
        c = col0 + de
        if not 0 <= c < 80:
            continue
        ieta = int(rl.mp_to_calo(L["mp_of_col"][c]))
        e1, e2 = sorted((math.copysign(rl.TOWER_ETA[abs(ieta) - 1], ieta), math.copysign(rl.TOWER_ETA[abs(ieta)], ieta)))
        for dp in range(-4, 5):
            f1, f2 = PHI_DRAW + (dp - 0.5) * dphi, PHI_DRAW + (dp + 0.5) * dphi
            v = tow[c, (p0 + dp) % 72]
            colr = cmap(norm(max(v, 0.5))) if v > 0 else ("#30343c" if a.dark else "#d8d8d8")
            pts = np.array([on_ecal(e, f) * 0.995 for e, f in ((e1, f1), (e2, f1), (e2, f2), (e1, f2))])
            items.append((pts, colr))
    ax.add_collection(PolyCollection([view.project(p) for p, _ in items], facecolors=[c for _, c in items], edgecolors="#555555", linewidths=0.25, zorder=4))
    f1, f2 = PHI_DRAW - 0.5 * dphi, PHI_DRAW + 0.5 * dphi
    solid = [(f, GREENS[0]) for f in frustum(e_lo, e_hi, f1, f2, R_EB, R_EB_BACK)]
    nd = sim.HB_DEPTHS.get(abs(ieta0), 4)
    for d in range(nd):
        solid += [(f, ORANGES[d]) for f in frustum(e_lo, e_hi, f1, f2, HB_R[d], HB_R[d + 1])]
    paint(ax, solid, view, lw=0.3, zorder=6)
    mid = 0.5 * (e_lo + e_hi)
    o, tip = view.project([0, 0, 0]), view.project(point(HB_R[nd], mid, PHI_DRAW))
    ax.plot([o[0], tip[0]], [o[1], tip[1]], color=fg, lw=0.7, ls=(0, (4, 3)), zorder=7)
    ax.plot([o[0]], [o[1]], "o", color=fg, ms=3, zorder=7)
    box = dict(boxstyle="round,pad=0.3", facecolor=bg, edgecolor=fg2, lw=0.5, alpha=0.9)
    w_at = view.project(on_ecal(mid - 0.30, PHI_DRAW + 4.5 * dphi))
    ax.annotate("our jet at Level-1:\n9 × 9 trigger towers\non the face of the ECAL", xy=w_at, xytext=(-7.6, 4.3), color=fg, fontsize=8.5, ha="left", va="center", bbox=box,
                arrowprops=dict(arrowstyle="-", color=fg, lw=0.7), zorder=9)
    ax.annotate("its seed tower:\ncrystals (green),\nthe HCAL tower behind (orange)", xy=view.project(point(0.5 * (HB_R[0] + HB_R[nd]), mid, PHI_DRAW)), xytext=(-7.6, -3.9),
                bbox=box, color=fg, fontsize=8.5, ha="left", va="center", arrowprops=dict(arrowstyle="-", color=fg, lw=0.7), zorder=9)
    ax.text(0.5, 0.035, f"CMS, one quadrant cut away and turned about the beam: our jet (true azimuth {j['phi']:+.2f} rad) faces the reader",
            transform=ax.transAxes, color=fg, fontsize=7, ha="center", bbox=box)
    ax.set_aspect("equal"); ax.set_xlim(-7.8, 5.8); ax.set_ylim(-4.85, 5.15); ax.axis("off")

    # ------------------------------------------------------------------ right: the seed tower alone
    bx = fig.add_axes([0.60, 0.0, 0.40, 1.0], facecolor=bg)
    v2 = cms.View(azimuth=40.0, elevation=22.0)
    # turn the tower so that it points up the page: work in a frame where the tower axis is e_r at phi = 45 degrees
    items = []
    d_eta = (e_hi - e_lo) / 5.0
    d_phi = dphi / 5.0
    gap = 0.06
    for s in range(5):                      # a strip: one step in eta, five crystals in phi
        for k in range(5):
            ea, eb = e_lo + (s + gap) * d_eta, e_lo + (s + 1 - gap) * d_eta
            fa, fb = f1 + (k + gap) * d_phi, f1 + (k + 1 - gap) * d_phi
            items += [(f, GREENS[s % 2]) for f in frustum(ea, eb, fa, fb, R_EB, R_EB_BACK)]
    for d in range(nd):
        items += [(f, ORANGES[d]) for f in frustum(e_lo, e_hi, f1, f2, HB_R[d] + 0.012, HB_R[d + 1] - 0.012)]
    c0 = point(0.5 * (R_EB + HB_R[nd]), mid, PHI_DRAW)
    items = [(p - c0, c) for p, c in items]
    paint(bx, items, v2, lw=0.35, edge="#1a1a1a" if not a.dark else "#000000")

    def at(r, eta, phi):
        return v2.project(point(r, eta, phi) - c0)

    ec, hc = int(j["seed_ecal"]), int(j["seed_hcal"])
    lab = dict(color=fg, fontsize=8.5, zorder=9)
    arr = dict(arrowstyle="-", color=fg, lw=0.7)
    pe, ph, ps = at(R_EB_BACK, e_hi, PHI_DRAW), at(0.5 * (HB_R[1] + HB_R[2]), e_lo, f2), at(R_EB, e_lo + 0.5 * d_eta, f2)
    bx.annotate("a strip: five crystals\nside by side in azimuth", xy=ps, xytext=(ps[0] - 0.05, ps[1] - 0.42), ha="center", va="center", arrowprops=arr, **lab)
    bx.annotate(f"25 crystals = 5 strips\n→ the ECAL primitive:\n{ec} counts = {ec * LSB:.1f} GeV\n({rl.bits(ec, 8)})", xy=pe, xytext=(pe[0] + 0.02, pe[1] + 0.40), ha="center", va="center",
                arrowprops=arr, **lab)
    bx.annotate(f"{nd} depths of scintillator tiles,\nadded → the HCAL primitive:\n{hc} counts = {hc * LSB:.1f} GeV\n({rl.bits(hc, 8)})", xy=ph, xytext=(ph[0] - 0.05, ph[1] - 0.42),
                ha="center", va="center", arrowprops=arr, **lab)
    lo_, hi_ = sorted((abs(e_lo), abs(e_hi)))
    bx.text(0.5, 0.955, f"the seed tower of our jet, ring {ieta0:+d}", transform=bx.transAxes, color=fg, fontsize=9.5, ha="center", weight="bold")
    bx.text(0.5, 0.905, f"{lo_:.3f} < |η| < {hi_:.3f}, 5° in azimuth; to scale", transform=bx.transAxes, color=fg2, fontsize=7, ha="center")
    bx.text(0.5, 0.035, f"crystals from {R_EB:.2f} m, tiles to {HB_R[nd]:.2f} m from the beam", transform=bx.transAxes, color=fg2, fontsize=7, ha="center")
    bx.set_aspect("equal"); bx.set_xlim(-0.80, 0.80); bx.set_ylim(-0.88, 0.88); bx.axis("off")

    fig.savefig(a.output, dpi=a.dpi, facecolor=bg)
    out["hcal_depths"] = int(nd)
    (HERE / "plot_towers3d_L1T.json").write_text(json.dumps(out, indent=1))
    print(f"wrote {a.output}: seed tower ring {ieta0:+d}, ECAL primitive {ec} counts, HCAL primitive {hc} counts, {nd} depths; drawn at 45 degrees, true azimuth {j['phi']:+.2f} rad")


if __name__ == "__main__":
    main()
