#!/usr/bin/env python3
"""The theory figures of chapter 11: one page per equation. The curves are the pulse shapes and formulas of the
release (release_DIGI.py); every point, histogram and number is our event, digitised here once more with the same
seed as the record (standalone_DIGI.run), so that the samples of a channel can be shown apart by origin.

  python3 plot_theory_DIGI.py -o theory_DIGI.pdf     (half a minute; writes plot_theory_DIGI.json with the numbers the chapter quotes)

 page 1  the pixels: the count against the charge, and the counts of our family
 page 2  the strips: the APV25 pulse in peak and in deconvolution mode, and the strip digis by bunch crossing
 page 3  the ECAL pulse and its ten samples; the frame of the hottest crystal of our jet, by origin
 page 4  the resolution of one channel: photostatistics, noise, quantisation, constant term
 page 5  the filter that forgets the past: its response by bunch crossing; what a threshold costs our jet
 page 6  the HCAL pulse in ten slices and the code of the QIE11
 page 7  the dark counts of the SiPMs and the zero suppression; the frame of the hottest tile of our jet
 page 8  one clock: what the circle of our jet received from each bunch crossing, and what the electronics read
"""
from __future__ import annotations

import argparse
import json
import math
import types
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

import release_DIGI as rel
import standalone_DIGI as dg

HERE = Path(__file__).resolve().parent
sim = dg.sim
plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 100})
C = {"signal": "#cc0000", "intime": "#3366cc", "early": "#999900", "late": "#ff6666", "noise": "0.55", "model": "#cc6600", "rel": "black"}
LAB = {"signal": "the family", "intime": "in time (bx 0)", "early": "early (bx < 0)", "late": "late (bx > 0)", "noise": "noise"}
BXS = np.arange(-12, 4)
Q = {}


def args(mix="all", **kw):
    a = types.SimpleNamespace(hits=HERE.parent.parent / "SIM", mix=mix, bx=(-12, 3), seed=1, no_noise=False, no_ageing=False, verbose=0)
    a.__dict__.update(kw)
    return a


def in_circle(P, axis):
    dphi = (P["phi"] - axis[1] + math.pi) % (2 * math.pi) - math.pi
    return (P["eta"] - axis[0]) ** 2 + dphi ** 2 < dg.R_JET ** 2


def page_pixel(pdf, Ns, Rs):
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5.2))
    q = np.linspace(0, 45000, 500)
    a.plot(q / 1e3, rel.pixel_adc(q, "BPix"), color=C["rel"], lw=2, label="layers 2-4 and disks")
    a.plot(q / 1e3, rel.pixel_adc(q, "L1"), color=C["model"], lw=1.6, ls="--", label="layer 1")
    a.axvline(1.6, color=C["signal"], lw=1.2); a.text(1.9, 232, "threshold\n1600 e", color=C["signal"], fontsize=9, va="top")
    qm = Ns["tracker"]["PXB"]["charge_per_um_median"] * 285.0
    for x, t in ((qm, f"{qm / 1e3:.1f} k e:\nright angles,\none pixel"), (qm / 2.5, "shared by\n2.5 pixels")):
        y = float(rel.pixel_adc(x))
        a.plot([x / 1e3, x / 1e3], [0, y], color="0.4", ls=":"); a.plot(x / 1e3, y, "o", color="0.2")
        a.text(x / 1e3 + 0.7, y - 30, t, fontsize=9, color="0.25")
    a.axhline(255, color="0.5", ls="--", lw=0.8); a.text(36.5, 240, "saturation", fontsize=9, color="0.4")
    a.set_xlabel("charge in one pixel [1000 electrons]"); a.set_ylabel("pixel count (8 bits)"); a.set_ylim(0, 270); a.set_xlim(0, 45)
    a.set_title(r"count $= 148 + 203\,\tanh(0.00171\,v - 0.711)$, $v = (q+60)/47$"); a.legend(loc="lower right", fontsize=9)
    D = Rs
    T, PX = D["T"], D["PX"]
    det = T["det"][PX["hit"]]
    bins = np.arange(0, 262, 6)
    for dd, nm, col in ((sim.PXB, "barrel (PXB)", "black"), (sim.PXF, "disks (PXF)", "#3366cc")):
        v = PX["adc"][det == dd]
        b.hist(v, bins=bins, histtype="step", color=col, lw=1.6,
               label=f"{nm}: {len(v):,} pixels, {Ns['tracker'][nm[-4:-1]]['per_hit_signal']:.2f} per hit, median {np.median(v):.0f}")
    b.set_xlabel("pixel count"); b.set_ylabel("pixels of the family"); b.set_yscale("log")
    b.set_title("the family alone: every pixel above threshold"); b.legend(fontsize=9, loc="upper center")
    fig.tight_layout(); pdf.savefig(fig); plt.close(fig)
    Q["pixel"] = dict(q_perp=qm, adc_perp=int(rel.pixel_adc(qm)), adc_shared=int(rel.pixel_adc(qm / 2.5)), ratio_thr=qm / 1600.0, ratio_noise=qm / 175.0)


def page_strip(pdf, N):
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5.2))
    t = np.linspace(-50, 150, 801)
    a.plot(t, rel.apv_peak(t + 50.0), color="0.55", lw=1.6, label=r"peak mode, $(t/\tau)\,e^{1-t/\tau}$, $\tau = 50$ ns")
    a.plot(t, rel.apv_deco(t), color=C["rel"], lw=2.2, label="deconvolution (release file)")
    a.plot(t, rel.apv_deco_formula(t), color=C["model"], lw=1.2, ls="--", label="three weights on the ideal pulse")
    a.axvspan(-50, 50, color="#3366cc", alpha=0.07); a.text(-48, 1.14, r"hits accepted: $\pm 50$ ns", fontsize=9, color="#3366cc")
    for bx, col in ((-1, C["early"]), (1, C["late"]), (-2, C["early"])):
        x = -25.0 * bx
        y = float(rel.apv_deco(x))
        a.plot(x, y, "o", color=col, ms=7)
        dx, dy = {-1: (14, 0.16), 1: (-22, 0.20), -2: (8, -0.14)}[bx]
        a.annotate(f"hit of bx {bx:+d}: {y:+.3f}", (x, y), (x + dx, y + dy), fontsize=9, color=col, ha="left" if dx > 0 else "right", arrowprops=dict(arrowstyle="-", color=col, lw=0.7))
    a.plot(0, 1, "o", color=C["signal"], ms=7); a.text(-4, 1.04, "bx 0: 1", color=C["signal"], fontsize=9, va="bottom", ha="right")
    a.set_xlabel("time at which the pulse is read, after its peak [ns]"); a.set_ylabel("pulse height"); a.set_ylim(-0.3, 1.22)
    a.set_title("the APV25 pulse, 50 ns long, made 25 ns short"); a.legend(fontsize=8.5, loc="center right")
    tr = N["tracker"]
    eb = {int(k): v for k, v in tr["strips_early_by_bx"].items()}
    lb = {}
    for nm in ("TIB", "TID", "TOB", "TEC"):
        for k, v in tr[nm]["late_by_bx"].items():
            lb[int(k)] = lb.get(int(k), 0) + v
    cnt = np.array([eb.get(int(x), 0) if x < 0 else (tr["strips"]["link"]["intime"] if x == 0 else lb.get(int(x), 0)) for x in BXS], float)
    off = np.array([N["mix"]["per_bx"][str(int(x))] if isinstance(next(iter(N["mix"]["per_bx"])), str) else N["mix"]["per_bx"][int(x)] for x in BXS], float)
    col = [C["early"] if x < 0 else (C["intime"] if x == 0 else C["late"]) for x in BXS]
    b.bar(BXS, np.maximum(cnt, 0.5), color=col, width=0.8)
    b.bar([-13.4], [tr["strips"]["link"]["signal"]], color=C["signal"], width=0.8)
    b.bar([4.4], [tr["strips"]["noise"]], color=C["noise"], width=0.8)
    for x, v in list(zip(BXS, cnt)) + [(-13.4, tr["strips"]["link"]["signal"]), (4.4, tr["strips"]["noise"])]:
        if v > 0:
            b.text(x, v * 1.25, f"{v:,.0f}", ha="center", fontsize=7, rotation=90)
    b.set_yscale("log"); b.set_ylim(10, 3e7)
    b.set_xticks([-13.4] + list(BXS[::2]) + [4.4]); b.set_xticklabels(["family"] + [f"{x:+d}" for x in BXS[::2]] + ["noise"], fontsize=9)
    b.set_xlabel("bunch crossing that gave most of the charge of the strip"); b.set_ylabel("strip digis written")
    b.set_title(f"{tr['strips']['digis']:,} strip digis: the window in action")
    fig.tight_layout(); pdf.savefig(fig); plt.close(fig)
    Q["strip"] = dict(w_m1=float(rel.apv_deco(25)), w_p1=float(rel.apv_deco(-25)), w_m2=float(rel.apv_deco(50)), w_p20=float(rel.apv_deco(20)), w_m30=float(rel.apv_deco(-30)),
                      early=int(sum(eb.values())), early_bx1=int(eb.get(-1, 0)), early_bx2=int(eb.get(-2, 0)), late=int(sum(lb.values())), late_bx1=int(lb.get(1, 0)),
                      collisions_bx=dict(zip([int(x) for x in BXS], [int(x) for x in off])))


def hottest(P, axis, col=dg.O_SIG):
    inc = np.flatnonzero(in_circle(P, axis))
    return inc[np.argmax(P["E_in"][inc, col])]


def page_ecal_pulse(pdf, R):
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5.2))
    t = np.linspace(-140, 260, 801)
    a.plot(t, rel.ecal_shape("EB", t), color=C["rel"], lw=2.2, label="barrel pulse of the release")
    a.plot(t, rel.ecal_alpha_beta(t), color=C["model"], lw=1.2, ls="--", label=r"$(1+t/\alpha\beta)^{\alpha}e^{-t/\beta}$, $\alpha=1.14$, $\beta=41$ ns")
    for bx, col, ls in ((-2, C["early"], ":"), (-1, C["early"], "-"), (1, C["late"], "-")):
        a.plot(t, 0.5 * rel.ecal_shape("EB", t - 25.0 * bx), color=col, lw=1.1, ls=ls, label=f"half as high, from bx {bx:+d}")
    s = np.arange(10)
    ts = (s - rel.ECAL_SOI) * 25.0
    a.plot(ts, rel.ecal_shape("EB", ts), "o", color=C["signal"], ms=6, zorder=5)
    for k, x in zip(s, ts):
        a.axvline(x, color="0.85", lw=0.6, zorder=0)
        a.text(x, -0.09, str(k + 1), ha="center", fontsize=8, color="0.3")
    a.text(-138, -0.09, "sample", fontsize=8, color="0.3", ha="left")
    a.set_ylim(-0.13, 1.12); a.set_xlim(-140, 260)
    a.set_xlabel("time after the peak of an in-time pulse [ns]"); a.set_ylabel("pulse height")
    a.set_title("one crystal, ten samples, 25 ns apart"); a.legend(fontsize=8.5, loc="upper right")
    P = R["E"]["EB"]
    j = hottest(P, R["axis"])
    lsb = rel.ECAL_LSB["EB"]
    bot = np.zeros(10)
    for o in ("signal", "intime", "early", "late"):
        v = P["S"][j, dg.ORIGINS.index(o)] / lsb
        b.bar(s + 1, v, bottom=bot, color=C[o], width=0.7, label=f"{LAB[o]}: {P['E_in'][j, dg.ORIGINS.index(o)]:.3f} GeV received")
        bot = bot + v
    b.plot(s + 1, P["adc"][j] - rel.ECAL_PEDESTAL, "ko", ms=6, label="what is written (minus the pedestal, 200)")
    b.set_xlabel("sample"); b.set_ylabel("counts above the pedestal (gain 12)"); b.set_xticks(s + 1)
    b.set_ylim(top=1.45 * float((P["adc"][j] - rel.ECAL_PEDESTAL).max()))
    b.set_title(f"the hottest crystal of our jet: {P['e_read'][j]:.2f} GeV read back")
    b.legend(fontsize=8.5, loc="upper left")
    fig.tight_layout(); pdf.savefig(fig); plt.close(fig)
    Q["ecal_frame"] = dict(eta=float(P["eta"][j]), phi=float(P["phi"][j]), e_in={o: float(P["E_in"][j, i]) for i, o in enumerate(dg.ORIGINS)},
                           samples=[int(x) for x in P["adc"][j]], a_zs=float(P["a_zs"][j]), e_read=float(P["e_read"][j]), light=float(P["light"][j]),
                           peak_counts=float(P["S"][j, 0].max() / lsb), counts_per_gev=float(P["light"][j] / lsb),
                           shape=[float(x) for x in rel.ecal_shape("EB", ts)])


def page_resolution(pdf, N):
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5.2))
    e = np.logspace(-1, 2.5, 200)
    for ax, det, light, ttl in ((a, "EB", rel.ecal_light(0.5) ** 1.52, "one barrel crystal, 2025"),):
        lsb = rel.ECAL_LSB[det]
        nfil = N["ecal"][det]["noise_filter_adc"] * lsb / light
        terms = {"photostatistics, $1/\\sqrt{2250\\,E}$": 1 / np.sqrt(rel.ECAL_PE_GEV[det] * e),
                 f"noise, {1e3 * nfil:.0f} MeV$/E$": nfil / e,
                 "one count, $34\\,\\mathrm{MeV}/\\sqrt{12}/E$ (with the light lost)": lsb / math.sqrt(12) / light / e,
                 "constant term, 0.3 %": np.full_like(e, rel.ECAL_CONSTANT)}
        tot = np.sqrt(sum(v ** 2 for v in terms.values()))
        for (k, v), col in zip(terms.items(), ("#3366cc", "#cc0000", "#999900", "0.5")):
            ax.plot(e, 100 * v, color=col, lw=1.5, label=k)
        ax.plot(e, 100 * tot, "k", lw=2.4, label="sum in quadrature")
        ax.axvline(N["ecal"][det]["zs_gev"] / light, color="0.3", ls=":"); ax.text(N["ecal"][det]["zs_gev"] / light * 1.08, 60, "zero\nsuppression", fontsize=8.5)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(0.05, 200); ax.set_xlabel("energy in the crystal [GeV]"); ax.set_ylabel(r"$\sigma_E/E$ [%]")
        ax.set_title(ttl); ax.legend(fontsize=8.5, loc="lower left")
        Q["res_ecal"] = dict(light=float(light), noise_gev=float(nfil), zs_gev=float(N["ecal"][det]["zs_gev"] / light),
                             photostat_1gev=float(1 / math.sqrt(rel.ECAL_PE_GEV[det])), lsb_gev=float(lsb), at_1gev=float(np.interp(1.0, e, tot)), at_50gev=float(np.interp(50.0, e, tot)))
    e = np.logspace(-0.7, 2.7, 200)
    r = N["hcal"]["HB"]
    nz = r["noise_gev_2ts"]
    lam = rel.HCAL_XTALK["HB"]
    code_step = rel.qie_step(rel.qie_code(e * rel.HCAL_PE_GEV * rel.HCAL_FC_PE * 0.642 + r["pedestal_fc"]))
    terms = {"photostatistics, $1/\\sqrt{40\\,E}$ (and cross-talk)": np.sqrt((1 + lam) / (rel.HCAL_PE_GEV * e * r["contain"])),
             f"dark counts, {1e3 * nz:.0f} MeV$/E$ (two slices)": nz / e,
             "one step of the QIE11": code_step / math.sqrt(12) / (rel.HCAL_PE_GEV * rel.HCAL_FC_PE) / r["contain"] / e}
    tot = np.sqrt(sum(v ** 2 for v in terms.values()))
    for (k, v), col in zip(terms.items(), ("#3366cc", "#cc0000", "#999900")):
        b.plot(e, 100 * v, color=col, lw=1.5, label=k)
    b.plot(e, 100 * tot, "k", lw=2.4, label="sum in quadrature (electronics only)")
    b.plot(e, 100 * np.sqrt(1.0 / e + 0.05 ** 2), color="0.5", ls="--", lw=1.3, label=r"the shower itself, $100\,\%/\sqrt{E}\oplus5\,\%$")
    b.set_xscale("log"); b.set_yscale("log"); b.set_ylim(0.05, 200); b.set_xlabel("shower energy seen by one HB channel [GeV]"); b.set_ylabel(r"$\sigma_E/E$ [%]")
    b.set_title("one barrel HCAL channel, 2025"); b.legend(fontsize=8.5, loc="lower left")
    fig.tight_layout(); pdf.savefig(fig); plt.close(fig)
    Q["res_hcal"] = dict(noise_gev=float(nz), photostat_1gev=float(math.sqrt((1 + lam) / (rel.HCAL_PE_GEV * r["contain"]))), at_10gev=float(np.interp(10.0, e, tot)))


def page_filter(pdf, R, N):
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5.2))
    rt, r0 = rel.filter_response(rel.ECAL_TP_W, rel.ECAL_TP_FIRST, "EB")
    rz, _ = rel.filter_response(rel.ECAL_ZS_W, rel.ECAL_ZS_FIRST, "EB")
    w = 0.38
    a.bar(BXS - w / 2, [rt[int(x)] for x in BXS], width=w, color="#3366cc", label="trigger primitive: weights on samples 3-7")
    a.bar(BXS + w / 2, [rz[int(x)] for x in BXS], width=w, color="#009900", label="readout zero suppression: samples 2-7")
    a.axhline(0, color="k", lw=0.8)
    e_, l_ = sum(v for k, v in rt.items() if k < 0), sum(v for k, v in rt.items() if k > 0)
    a.text(-12.3, 0.72, f"primitive:\nearly crossings {e_:+.2f}\nlate crossings {l_:+.2f}\nall sixteen, equal: {1 + e_ + l_:.2f}", fontsize=9.5,
           bbox=dict(boxstyle="round", fc="white", ec="0.6"))
    a.set_xlabel("bunch crossing of the pulse"); a.set_ylabel("amplitude the filter returns, relative to bx 0")
    a.set_title("weights that sum to zero: the past counts negative"); a.legend(fontsize=8.5, loc="lower right"); a.set_xticks(BXS[::2])
    thr = np.linspace(0, 25, 51)
    for det, col in (("EB", "#009900"), ("EE", "#66bb66")):
        P = R["E"][det]
        inc = in_circle(P, R["axis"])
        et_sig = P["e_org"][inc, dg.O_SIG] / np.cosh(P["eta"][inc])
        az = P["a_zs"][inc]
        frac = np.array([et_sig[az >= x].sum() for x in thr]) / max(et_sig.sum(), 1e-9)
        nwr = np.array([(P["a_zs"] >= x).sum() for x in thr])
        a2 = b
        a2.plot(thr, 100 * frac, color=col, lw=2, label=f"{det}: family's $E_T$ in the circle still written ({et_sig.sum():.1f} GeV at 0)")
        a2.axvline(rel.ECAL_ZS_ADC[det], color=col, ls=":")
        Q[f"zs_{det}"] = dict(et_signal=float(et_sig.sum()), kept_at_thr=float(np.interp(rel.ECAL_ZS_ADC[det], thr, frac)), frames_at_thr=int(np.interp(rel.ECAL_ZS_ADC[det], thr, nwr)),
                              frames_at_3sigma=int(np.interp(3 * N["ecal"][det]["noise_filter_adc"], thr, nwr)), n=int(len(P["codes"])))
    b.set_xlabel("threshold on the filter amplitude [counts]"); b.set_ylabel("share of the family's energy written [%]"); b.set_ylim(0, 105)
    c = b.twinx()
    for det, col in (("EB", "#009900"), ("EE", "#66bb66")):
        P = R["E"][det]
        c.plot(thr, [(P["a_zs"] >= x).sum() for x in thr], color=col, lw=1.2, ls="--")
    c.set_yscale("log"); c.set_ylabel("crystals above the threshold, whole detector (dashed)"); c.grid(False)
    b.set_title("what a threshold costs our jet (dotted: the thresholds of 2025)"); b.legend(fontsize=8.5, loc="lower left")
    fig.tight_layout(); pdf.savefig(fig); plt.close(fig)
    Q["filter"] = dict(tp={int(k): float(v) for k, v in rt.items()}, zs={int(k): float(v) for k, v in rz.items()}, tp_early=float(e_), tp_late=float(l_))


def page_hcal_pulse(pdf):
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5.2))
    t, f = rel.hcal_shape()
    fr = rel.hcal_slice_fractions(0.0)[0]
    a.plot(t - rel.HCAL_PHASE, f / f.max(), color=C["rel"], lw=2.2, label="shape 206 = the two convolved")
    a.plot(t - rel.HCAL_PHASE, rel.y11_time(t) / rel.y11_time(t).max(), color="#3366cc", lw=1.2, ls="--", label="light of the tile and its fibre")
    sp = rel.sipm_pulse(t)
    a.plot(t - rel.HCAL_PHASE, sp / sp.max(), color=C["model"], lw=1.2, ls=":", label="pulse of one SiPM pixel")
    for k in range(5):
        a.axvspan(25 * k, 25 * (k + 1), color="#cc0000", alpha=0.10 if k % 2 == 0 else 0.04)
        a.text(25 * k + 12.5, 1.04, f"{100 * fr[rel.HCAL_SOI + k]:.1f} %", ha="center", fontsize=9.5, color="#990000")
        a.text(25 * k + 12.5, -0.08, f"slice {rel.HCAL_SOI + 1 + k}", ha="center", fontsize=8.5, color="0.3")
    a.set_xlim(-15, 125); a.set_ylim(-0.12, 1.14); a.set_xlabel("time after the slice of interest opens [ns]"); a.set_ylabel("pulse height")
    a.set_title("one tile: light that takes 50 ns, integrated every 25"); a.legend(fontsize=8.5, loc="center right")
    qq = np.logspace(math.log10(5.0), math.log10(2.4e6), 3000)
    cc = rel.qie_code(qq)
    b.plot(qq, cc, color=C["rel"], lw=1.6)
    b.set_xscale("log"); b.set_xlabel("charge in one slice [fC]"); b.set_ylabel("QIE11 code (8 bits)"); b.set_xlim(5, 2.5e6)
    for r in range(4):
        b.axhspan(64 * r, 64 * (r + 1), color="0.5", alpha=0.05 if r % 2 else 0.12)
        b.text(7, 64 * r + 50, f"range {r}: steps of {rel.QIE11_LSB * 8 ** r:,.0f} to {8 * rel.QIE11_LSB * 8 ** r:,.0f} fC", fontsize=8.5)
    c = b.twinx()
    relstep = 100 * rel.qie_step(cc) / math.sqrt(12) / qq
    c.plot(qq[qq > 150], relstep[qq > 150], color=C["model"], lw=1.1)
    c.set_ylim(0, 6); c.set_ylabel(r"step$/\sqrt{12}$ over charge [%]", color=C["model"]); c.grid(False)
    gev = rel.HCAL_FC_PE * rel.HCAL_PE_GEV
    for e in (1, 10, 100, 1000):
        b.axvline(e * gev * fr[rel.HCAL_SOI], color="#3366cc", ls=":", lw=0.9)
        b.text(e * gev * fr[rel.HCAL_SOI] * 1.08, 30, f"{e} GeV", fontsize=8.5, color="#3366cc", rotation=90, va="bottom")
    b.set_title("four ranges of 64 steps: 8 bits for 17 bits of charge")
    fig.tight_layout(); pdf.savefig(fig); plt.close(fig)
    Q["hcal_pulse"] = dict(fractions=[float(x) for x in fr[rel.HCAL_SOI:]], two=float(fr[rel.HCAL_SOI:rel.HCAL_SOI + 2].sum()), full_scale_fc=float(rel.QIE11_EDGES[3, 64]),
                           full_scale_gev=float(rel.QIE11_EDGES[3, 64] / gev / fr[rel.HCAL_SOI]), fc_per_gev=float(gev),
                           rel_step_max=float(relstep[qq > 300].max()), rel_step_min=float(relstep[qq > 300].min()))


def page_hcal_noise(pdf, R, N):
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5.2))
    bins = np.arange(-0.5, 64.5, 1)
    for nm, col in (("HB", "#990000"), ("HE", "#ff6600")):
        P = R["H"][nm]
        empty = P["E_in"].sum(axis=1) <= 0
        v = P["code"][:, :4].ravel()                         # the first slices hold no signal of ours
        a.hist(v, bins=bins, histtype="step", color=col, lw=1.6, density=True,
               label=f"{nm}: {N['hcal'][nm]['dark_pe_per_slice']:.1f} dark counts per slice, level {N['hcal'][nm]['zs_level']}")
        a.axvline(N["hcal"][nm]["zs_level"], color=col, ls=":")
    a.set_xlabel("QIE11 code of a slice before the slice of interest"); a.set_ylabel("share of the channels"); a.set_xlim(-1, 60)
    a.set_title("a channel with nothing in it: pedestal and dark counts"); a.legend(fontsize=9)
    P = R["H"]["HE"] if in_circle(R["H"]["HE"], R["axis"]).any() else R["H"]["HB"]
    nm = "HE" if P is R["H"]["HE"] else "HB"
    j = hottest(P, R["axis"])
    s = np.arange(10)
    bot = np.zeros(10)
    for o in ("signal", "intime", "early", "late"):
        v = P["pe"][j, dg.ORIGINS.index(o)].astype(float)
        b.bar(s + 1, v, bottom=bot, color=C[o], width=0.7, label=f"{LAB[o]}: {P['E_in'][j, dg.ORIGINS.index(o)]:.2f} GeV received")
        bot = bot + v
    fc = rel.qie_charge(P["code"][j])
    b.plot(s + 1, (fc - N["hcal"][nm]["pedestal_fc"]) / rel.HCAL_FC_PE, "ko", ms=6, label="what is written: charge of the code minus the pedestal, in photoelectrons")
    for k in s:
        b.text(k + 1, max(bot[k], (fc[k] - N["hcal"][nm]["pedestal_fc"]) / rel.HCAL_FC_PE) + 6, str(int(P["code"][j, k])), ha="center", fontsize=8.5)
    b.set_xlabel("time slice (numbers: the code written)"); b.set_ylabel("fired SiPM pixels"); b.set_xticks(s + 1)
    b.set_ylim(0, 1.75 * bot.max())
    b.set_title(f"the hottest {nm} channel of our jet: {P['e_read'][j]:.2f} GeV read back"); b.legend(fontsize=8, loc="upper left")
    fig.tight_layout(); pdf.savefig(fig); plt.close(fig)
    Q["hcal_frame"] = dict(det=nm, eta=float(P["eta"][j]), phi=float(P["phi"][j]), e_in={o: float(P["E_in"][j, i]) for i, o in enumerate(dg.ORIGINS)},
                           codes=[int(x) for x in P["code"][j]], pe_signal=[int(x) for x in P["pe"][j, 0]], e_read=float(P["e_read"][j]), kept=bool(P["kept"][j]))


def page_clock(pdf, N):
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5.2))
    j = N["jet"]
    ec = np.array(j["et_bx"]["EB"]) + np.array(j["et_bx"]["EE"])
    hc = np.array(j["et_bx"]["HB"]) + np.array(j["et_bx"]["HE"])
    a.bar(BXS, ec, color="#009900", width=0.8, label=f"crystals: {ec.sum():.0f} GeV")
    a.bar(BXS, hc, bottom=ec, color="#cc3333", width=0.8, label=f"HB, HE: {hc.sum():.0f} GeV")
    fam = j["ecal"]["et_in"][0] + j["hcal"]["et_in"][0]
    a.axhline(fam, color="k", ls="--"); a.text(-12.4, fam + 1.5, f"the family: {fam:.0f} GeV", fontsize=9.5)
    a.set_xlabel("bunch crossing"); a.set_ylabel(r"$E_T$ received in the circle of our jet [GeV]"); a.set_xticks(BXS[::2])
    a.set_title("what the cells received from the crowd (chapter 10)"); a.legend(fontsize=9, loc="upper right"); a.set_ylim(0, fam * 1.2)
    rz, _ = rel.filter_response(rel.ECAL_ZS_W, rel.ECAL_ZS_FIRST, "EB")
    wz = np.array([rz[int(x)] for x in BXS])
    two = np.array([rel.hcal_slice_fractions(25.0 * x)[0][rel.HCAL_SOI:rel.HCAL_SOI + 2].sum() for x in BXS]) / N["hcal"]["HB"]["contain"]
    b.bar(BXS - 0.2, ec * wz, color="#009900", width=0.4, label=f"crystals x filter weight: {np.sum(ec * wz):+.0f} GeV")
    b.bar(BXS + 0.2, hc * two, color="#cc3333", width=0.4, label=f"HB, HE x share in two slices: {np.sum(hc * two):+.0f} GeV")
    b.axhline(0, color="k", lw=0.8)
    er = np.array(j["ecal"]["et_read"]); hr = np.array(j["hcal"]["et_read"])
    top = max((ec * wz).max(), (hc * two).max())
    b.set_ylim(1.5 * min((ec * wz).min(), -1.0), 1.75 * top)
    b.text(-12.4, 1.68 * top,
           "as digitised, hit by hit:\n" + f"crystals: in time {er[2]:+.1f}, early {er[1]:+.1f}, late {er[3]:+.1f} GeV\n" + f"HB, HE:  in time {hr[2]:+.1f}, early {hr[1]:+.1f}, late {hr[3]:+.1f} GeV",
           fontsize=9, va="top", bbox=dict(boxstyle="round", fc="white", ec="0.6"))
    b.set_xlabel("bunch crossing"); b.set_ylabel(r"$E_T$ the electronics read back [GeV]"); b.set_xticks(BXS[::2])
    b.set_title("what the electronics make of it"); b.legend(fontsize=9, loc="upper right")
    fig.tight_layout(); pdf.savefig(fig); plt.close(fig)
    Q["clock"] = dict(ecal_bx=[float(x) for x in ec], hcal_bx=[float(x) for x in hc], w_ecal=[float(x) for x in wz], w_hcal=[float(x) for x in two],
                      per_bx_mean=float((ec + hc).mean()), hcal_w_m1=float(two[11]), hcal_w_p1=float(two[13]), hcal_w_m2=float(two[10]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-o", "--output", type=Path, default=HERE / "theory_DIGI.pdf")
    a = ap.parse_args()
    Ns, Rs = dg.run(args("none"))
    N, R = dg.run(args("all"))
    with PdfPages(a.output) as pdf:
        page_pixel(pdf, Ns, Rs)
        page_strip(pdf, N)
        page_ecal_pulse(pdf, R)
        page_resolution(pdf, N)
        page_filter(pdf, R, N)
        page_hcal_pulse(pdf)
        page_hcal_noise(pdf, R, N)
        page_clock(pdf, N)
    (HERE / "plot_theory_DIGI.json").write_text(json.dumps(dg.to_jsonable(Q), indent=1))
    print(json.dumps(dg.to_jsonable(Q), indent=1))
    print(f"wrote {a.output}")


if __name__ == "__main__":
    main()
