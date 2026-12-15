#!/usr/bin/env python3
"""The theory figures of chapter 14: one page per subsection. Curves are formulas and payloads of release_HLT.py;
every point, histogram and number is our event, read from the files of standalone_HLT.py and validate_HLT.py.

  python3 plot_theory_HLT.py -o theory_HLT.pdf     (a few seconds)

 page 1  the menu as a funnel: the paths of the CMSSW menu and of our eighteen, by where they stop; the time a farm
         may spend per event
 page 2  local reconstruction: the ten samples of a crystal and the pulses fitted to them; fitted energy against
         received energy for the crystals and for the tiles, next to the simple estimate
 page 3  tracks and vertices: where the pixel tracks point on the beam line, the vertices, the true collisions; the
         spectrum of the pixel tracks and of the full tracks
 page 4  jets: the six jets of the family at Level-1, as calorimeter jets and as Particle-Flow jets against the true
         jets; what our jet is made of, true and online
 page 5  the corrections: L1FastJet and L2Relative of the payload AK4PFHLT, with our jet on the curves
 page 6  the efficiency of a path against the true jet: a model, with our event on it

Dependencies: numpy, matplotlib; release_HLT.py.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

import release_HLT as rh

HERE = Path(__file__).resolve().parent
EX = HERE.parent.parent
plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 100})
RED, BLUE, ORANGE, GREEN, GREY = "#cc0000", "#3366cc", "#cc6600", "#2e8b57", "0.45"


def page_menu(pdf, N, V):
    C = V["cmssw"]["menu"]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw=dict(width_ratios=[1, 1, 1.15]))
    a = ax[0]
    vals = [C["hlt"], C["start"], C["accept"]]
    a.barh([2, 1, 0], vals, color=[GREY, BLUE, RED])
    for y, v, t in zip([2, 1, 0], vals, ["paths HLT_ and DST_", "seed fired: reconstruction starts", "accept"]):
        a.text(v + 12, y, f"{v}  {t}", va="center")
    a.set_xlim(0, 1500); a.set_yticks([]); a.set_xlabel("paths"); a.set_title("CMSSW: the menu 2025v10 on its event")
    a = ax[1]
    D = N["decision"]
    vals = [len(D["paths"]), len(D["paths"]) - D["n_seed"], D["n_accept"]]
    a.barh([2, 1, 0], vals, color=[GREY, BLUE, RED])
    for y, v, t in zip([2, 1, 0], vals, ["jet paths followed", "seed fired", "accept"]):
        a.text(v + 0.3, y, f"{v}  {t}", va="center")
    a.set_xlim(0, 36); a.set_yticks([]); a.set_xlabel("paths"); a.set_title("standalone: eighteen jet paths on our event")
    a = ax[2]
    cores = np.linspace(2000, 40000, 200)
    for rate, c in ((75, GREY), (100, BLUE), (110, RED)):
        a.plot(cores / 1000, cores / (rate * 1e3) * 1e3, color=c, label=f"Level-1 rate {rate} kHz")
    a.set_xlabel("cores of the farm [thousands]"); a.set_ylabel("mean time allowed per event [ms]")
    a.set_title(r"the budget: $\langle t\rangle \leq N_{\mathrm{cores}}/R_{\mathrm{L1}}$"); a.legend()
    fig.tight_layout(); pdf.savefig(fig); plt.close(fig)


def page_local(pdf, Z, log):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    a = ax[0]
    m = re.search(r"EB crystal: samples above pedestal ([-\d ]+); amplitudes of crossings -5\.\.\+4: ([-\d ]+); x ([\d.]+) MeV = ([\d.]+) GeV \(the one sample: ([\d.]+); received ([\d.]+)\)", log)
    s = np.array(m.group(1).split(), float); amp = np.array(m.group(2).split(), float)
    a.bar(np.arange(10), s, color="#88bb88", label="the ten samples (counts above pedestal)")
    a2 = a.twinx(); a2.grid(False)
    a2.stem(np.arange(10) + 0.0, amp, linefmt=RED, markerfmt="o", basefmt=" ", label="fitted amplitude of the pulse of each crossing")
    a2.set_ylim(0, max(amp.max(), s.max()) * 1.35); a.set_ylim(min(s.min(), 0) - 3, max(amp.max(), s.max()) * 1.35)
    a2.set_yticks([])
    a.set_xticks(range(10)); a.set_xticklabels([f"{k:+d}" for k in range(-5, 5)])
    a.set_xlabel("sample = bunch crossing of the pulse that peaks in it, shifted"); a.set_ylabel("ADC counts")
    a.set_title(f"a crystal of our jet: {m.group(4)} GeV fitted, {m.group(6)} received", fontsize=11)
    h1, l1 = a.get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels(); a.legend(h1 + h2, l1 + l2, fontsize=8.5, loc="upper left")
    for a, dets, alt, name in ((ax[1], ("EB", "EE"), "e_soi", "crystals"), (ax[2], ("HB", "HE"), "e_two", "tiles")):
        t = np.concatenate([Z[f"{d}_e_true"] for d in dets]); e = np.concatenate([Z[f"{d}_e"] for d in dets]); s = np.concatenate([Z[f"{d}_{alt}"] for d in dets])
        a.loglog(np.maximum(t, 0.02), np.maximum(s, 0.02), ".", ms=2.5, color=GREY, alpha=0.5, label="one sample" if alt == "e_soi" else "two slices")
        a.loglog(np.maximum(t, 0.02), np.maximum(e, 0.02), ".", ms=2.5, color=RED, alpha=0.6, label="fit of pulses")
        a.plot([0.02, 100], [0.02, 100], "k-", lw=0.8)
        a.set_xlim(0.02, 100); a.set_ylim(0.02, 100)
        a.set_xlabel("energy received in our crossing [GeV]"); a.set_ylabel("energy of the rec-hit [GeV]")
        a.set_title(f"{name}: {e.sum():.0f} fitted, {s.sum():.0f} simple, {t.sum():.0f} received [GeV]", fontsize=11); a.legend(markerscale=5, loc="upper left")
    fig.tight_layout(); pdf.savefig(fig); plt.close(fig)


def page_tracks(pdf, Z, V):
    sys.path.insert(0, str(EX / "PU" / "Standalone"))
    import standalone_pileup as pu
    _, coll, _, _, _ = pu.read_pileup_tables(EX / "PU" / "event_PU.lhe")
    zt = np.array([c["z"] for c in coll if c["bx"] == 0])
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    w = np.clip(Z["pix_pt"], 1, 20) ** 2
    for a, lim, nb in ((ax[0], 12.0, 240), (ax[1], 0.8, 80)):
        a.hist(Z["pix_z0"], bins=np.linspace(-lim, lim, nb + 1), weights=w, color=BLUE, alpha=0.75, label=r"pixel tracks, weight $p_T^2$")
        top = a.get_ylim()[1]
        a.plot(zt[np.abs(zt) < lim], np.full((np.abs(zt) < lim).sum(), -0.04 * top), "|", color="k", ms=9, label=f"the {len(zt)} collisions of our crossing")
        kept = Z["vtx_kept"].astype(bool)
        a.plot(Z["vtx_z"][~kept], np.full((~kept).sum(), 1.02 * top), "v", color=GREY, ms=5, label="vertex")
        a.plot(Z["vtx_z"][kept], np.full(kept.sum(), 1.02 * top), "v", color=RED, ms=9, label="vertex kept")
        a.set_ylim(-0.09 * top, 1.12 * top); a.set_xlim(-lim, lim)
        a.set_xlabel("z of the track at the beam line [cm]"); a.set_ylabel(r"$\sum p_T^2$ per bin [GeV$^2$]")
    ax[0].set_title(f"{len(Z['pix_z0']):,} pixel tracks, {len(Z['vtx_z'])} vertices".replace(",", " ")); ax[0].legend(fontsize=8.5)
    ax[1].set_title(f"zoom: found {Z['vtx_z'][0]:+.3f} cm, the family's collision {V['vertices']['z_true']:+.3f} cm")
    a = ax[2]
    b = np.logspace(math.log10(0.7), 2, 40)
    a.hist(Z["pix_pt"], bins=b, histtype="step", color=BLUE, lw=1.6, label=f"pixel tracks ({len(Z['pix_pt'])})")
    a.hist(Z["trk_pt"], bins=b, histtype="stepfilled", color=RED, alpha=0.5, label=f"full tracks at the kept vertices ({len(Z['trk_pt'])})")
    ax_, ay_ = Z["axis"]
    inj = np.hypot(Z["trk_eta"] - ax_, (Z["trk_phi"] - ay_ + math.pi) % (2 * math.pi) - math.pi) < 0.4
    a.hist(Z["trk_pt"][inj], bins=b, histtype="stepfilled", color="k", alpha=0.7, label=f"in the circle of our jet ({inj.sum()})")
    a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel(r"$p_T$ [GeV]"); a.set_ylabel("tracks per bin"); a.legend(fontsize=8.5)
    a.set_title(f"family: {V['tracks']['found']} of {V['tracks']['charged']} found, resolution {100 * V['tracks']['res_rms']:.0f} %")
    fig.tight_layout(); pdf.savefig(fig); plt.close(fig)


def page_jets(pdf, N, S, V):
    fig, ax = plt.subplots(1, 2, figsize=(15, 4.6), gridspec_kw=dict(width_ratios=[1.6, 1]))
    a = ax[0]
    J = V["jets"]["list"]
    x = np.arange(len(J))
    a.bar(x, [j["true"] for j in J], width=0.8, color="0.88", edgecolor="0.5", label="true jet (chapter 7)")
    for dx, key, c, mk, lab in ((-0.3, "l1", "k", "s", "Level-1 jet"), (-0.12, "calo_raw", ORANGE, "o", "calorimeter jet, raw"), (-0.04, "calo", ORANGE, "D", "calorimeter jet, corrected (stand-in)"),
                                (0.14, "pf_raw", RED, "o", "Particle-Flow jet, raw"), (0.22, "pf", RED, "D", "Particle-Flow jet, corrected")):
        a.plot(x + dx, [j[key] if j[key] else np.nan for j in J], mk, color=c, ms=8, mfc="none" if "raw" in key else c, label=lab)
    a.set_xticks(x); a.set_xticklabels([("our jet\n" if k == 0 else "") + rf"$\eta$ = {j['eta']:+.2f}" for k, j in enumerate(J)])
    a.set_ylabel(r"$p_T$ [GeV]"); a.legend(fontsize=9, ncol=2); a.set_ylim(0, 135); a.set_title("the six jets of the family above 30 GeV, three times online")
    a = ax[1]
    kinds = ["charged hadron", "photon", "neutral hadron"]; cols = [RED, GREEN, BLUE]
    truth = [68.3, 22.8, 9.0]
    rows = [("true jet\n99.8 GeV", truth), ("online,\nfamily alone", [S["our_jet"]["pf"]["pt_by"][k] for k in kinds]), ("online,\nwith the crowd", [N["our_jet"]["pf"]["pt_by"][k] for k in kinds])]
    for i, (lab, v) in enumerate(rows):
        left = 0
        for val, c, k in zip(v, cols, kinds):
            a.barh(i, val, left=left, color=c, label=k if i == 0 else None)
            if val > 4:
                a.text(left + val / 2, i, f"{val:.1f}", ha="center", va="center", color="w", fontsize=10)
            left += val
    a.set_yticks(range(3)); a.set_yticklabels([r[0] for r in rows]); a.invert_yaxis(); a.set_xlabel(r"$\sum p_T$ of the particles of the jet [GeV]")
    a.legend(fontsize=9, loc="lower right"); a.set_title("what our jet is made of")
    fig.tight_layout(); pdf.savefig(fig); plt.close(fig)


def page_jec(pdf, N, V):
    o = N["our_jet"]["pf"]; rho = N["pf"]["jets"]["rho"]; area = math.pi * rh.JET_R ** 2
    C = V["cmssw"]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    pts = np.logspace(math.log10(15), math.log10(500), 120)
    a = ax[0]
    for r_, ls, lab in ((rho, "-", f"rho = {rho:.1f} (ours)"), (C["rho"]["pf"], "--", f"rho = {C['rho']['pf']:.1f} (CMSSW)"), (10.0, ":", "rho = 10")):
        a.plot(pts, [rh.jec_level("AK4PFHLT", "L1FastJet", p, o["eta"], o["phi"], r_, area)[0] for p in pts], ls, color=RED, label=lab)
    a.plot(o["raw"], o["l1"], "k*", ms=16, label=f"our jet: {o['raw']:.1f} GeV x {o['l1']:.3f}")
    a.plot(pts, 1 - rho * area / pts, color=GREY, lw=1, label=r"$1-\rho A/p_T$")
    a.set_xscale("log"); a.set_ylim(0.2, 1.05); a.set_xlabel(r"raw $p_T$ [GeV]"); a.set_ylabel("L1FastJet"); a.legend(fontsize=8.5); a.set_title(rf"the offset, at $\eta$ = {o['eta']:+.2f}")
    a = ax[1]
    for eta, c in ((0.1, BLUE), (o["eta"], RED), (-2.3, ORANGE), (-3.4, GREEN)):
        a.plot(pts, [rh.jec_level("AK4PFHLT", "L2Relative", p, eta, 0.0)[0] for p in pts], color=c, label=rf"$\eta$ = {eta:+.1f}")
    a.plot(o["raw"] * o["l1"], o["l2"], "k*", ms=16, label=f"our jet: x {o['l2']:.3f}")
    a.set_xscale("log"); a.set_ylim(0.7, 1.6); a.set_xlabel(r"$p_T$ after L1FastJet [GeV]"); a.set_ylabel("L2Relative"); a.legend(fontsize=8.5); a.set_title("the response, simulated")
    a = ax[2]
    etas = np.linspace(-4.9, 4.9, 400)
    for p, c in ((30.0, BLUE), (90.0, RED), (300.0, GREY)):
        tot = []
        for e in etas:
            r = rh.correct("AK4PFHLT", p, e, 0.0, rho, area); tot.append(r["l1"] * r["l2"])
        a.plot(etas, tot, color=c, label=f"raw {p:.0f} GeV")
    a.plot(o["eta"], o["l1"] * o["l2"], "k*", ms=16, label=f"our jet: x {o['l1'] * o['l2']:.3f}")
    a.set_xlabel(r"$\eta$"); a.set_ylabel("total correction"); a.set_ylim(0, 2.0); a.legend(fontsize=8.5); a.set_title(f"both, at rho = {rho:.1f} GeV")
    fig.tight_layout(); pdf.savefig(fig); plt.close(fig)


def turn_on(x, thr, scale, res):
    """Probability that scale * x * (1 + res * gauss) exceeds thr."""
    return np.array([0.5 * math.erfc((thr / (scale * v) - 1) / (res * math.sqrt(2))) for v in x])


def page_efficiency(pdf, N, V):
    o = N["our_jet"]
    fig, ax = plt.subplots(1, 2, figsize=(15, 4.6))
    x = np.linspace(30, 220, 400)
    RES_PF, RES_L1, SCALE_L1 = 0.12, 0.20, o["l1"] / o["true_pt"]
    a = ax[0]
    e80 = turn_on(x, 80, 1.0, RES_PF); l90 = turn_on(x, 90, SCALE_L1, RES_L1); e110 = turn_on(x, 110, 1.0, RES_PF)
    a.plot(x, e80, color=BLUE, label="HLT_PFJet80 (seed: every crossing)")
    a.plot(x, l90, color=GREY, ls="--", label="its seed L1_SingleJet90 alone")
    a.plot(x, e110, color=ORANGE, ls=":", label="the PF cut at 110 GeV alone")
    a.plot(x, l90 * e110, color=RED, label="HLT_PFJet110 = seed and cut")
    a.axvline(o["true_pt"], color="k", lw=1); a.text(o["true_pt"] + 2, 0.05, f"our jet\n{o['true_pt']:.1f} GeV true", fontsize=9)
    a.axhline(0.99, color="k", lw=0.6, ls=":")
    a.set_xlabel(r"true jet $p_T$ [GeV]"); a.set_ylabel("efficiency"); a.legend(fontsize=9, loc="lower right")
    a.set_title(f"a model: resolution {100 * RES_PF:.0f} % online, {100 * RES_L1:.0f} % and scale {SCALE_L1:.2f} at Level-1")
    a = ax[1]
    names = ["true", "Level-1", "calo", "PF"]; vals = [o["true_pt"], o["l1"], o["calo"]["pt"], o["pf"]["pt"]]
    a.barh(range(4), vals, color=["0.8", "k", ORANGE, RED])
    for thr, lab in ((60, "L1 60"), (90, "L1 90"), (80, "PF 80"), (110, "PF 110")):
        a.axvline(thr, color=GREY if lab.startswith("L1") else RED, ls="--" if lab.startswith("L1") else "-", lw=1)
        a.text(thr + 0.5, -0.62, lab, fontsize=9, rotation=90, va="top")
    for i, v in enumerate(vals):
        a.text(v + 1, i, f"{v:.1f}", va="center")
    a.set_yticks(range(4)); a.set_yticklabels(names); a.invert_yaxis(); a.set_xlim(0, 135); a.set_xlabel(r"$p_T$ of our jet [GeV]")
    a.set_title("our one event against the thresholds")
    fig.tight_layout(); pdf.savefig(fig); plt.close(fig)
    i99 = lambda e: float(x[np.argmax(e >= 0.99)])
    return dict(res_pf=RES_PF, res_l1=RES_L1, scale_l1=SCALE_L1, plateau80=i99(e80), plateau110=i99(l90 * e110), plateau110_cut=i99(e110),
                eff80_at_ours=float(turn_on([o["true_pt"]], 80, 1.0, RES_PF)[0]), eff110_at_ours=float((turn_on([o["true_pt"]], 90, SCALE_L1, RES_L1) * turn_on([o["true_pt"]], 110, 1.0, RES_PF))[0]),
                l90_at_ours=float(turn_on([o["true_pt"]], 90, SCALE_L1, RES_L1)[0]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-o", "--output", type=Path, default=HERE / "theory_HLT.pdf")
    a = ap.parse_args()
    N = json.loads((HERE / "standalone_HLT_mixed.json").read_text()); S = json.loads((HERE / "standalone_HLT_signal.json").read_text())
    V = json.loads((HERE / "validate_HLT.json").read_text())
    Z = np.load(HERE.parent / "hlt_mixed.npz")
    log = (HERE / "standalone_HLT.log").read_text()
    with PdfPages(a.output) as pdf:
        page_menu(pdf, N, V); page_local(pdf, Z, log); page_tracks(pdf, Z, V); page_jets(pdf, N, S, V); page_jec(pdf, N, V)
        E = page_efficiency(pdf, N, V)
    (HERE / "plot_theory_HLT.json").write_text(json.dumps(E, indent=1))
    print(json.dumps(E))


if __name__ == "__main__":
    main()
