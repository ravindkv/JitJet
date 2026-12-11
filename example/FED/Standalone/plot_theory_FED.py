#!/usr/bin/env python3
"""The theory figures of chapter 13: one page per subsection. The curves are the rules and formulas of the release
(release_FED.py, release_DIGI.py); every point, histogram and number is our event, read from the files of
standalone_FED.py.

  python3 plot_theory_FED.py -o theory_FED.pdf     (ten seconds; writes plot_theory_FED.json and prints the numbers)

 page 1  the filter of the crystals: the ten samples of the hottest crystal of our jet and the six weights; the answer of
         the filter to a pulse of each bunch crossing; the answer of every barrel crystal against the threshold
 page 2  the readout: the strips against the rule of the FED, held and written, the flags of the ECAL towers
 page 3  the tiles and the muon chambers: the code of the slice of interest against the level; the chambers that are read
 page 4  the circle of our jet by origin: held by the frames, said by the readout filters, written
 page 5  the raw event: the bytes of every FED, the share of each subsystem next to CMSSW, the bytes per digi
 page 6  where the bytes go: the strip block taken apart, the width of the clusters, the event with and without its
         crowd and without any zero suppression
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
from matplotlib.colors import ListedColormap

import release_FED as rf
import standalone_FED as fed

rl, rd, l1, ds, sim = rf.rl, rf.rd, fed.l1, fed.ds, fed.sim
HERE = Path(__file__).resolve().parent
LSB = rl.TOWER_LSB
plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 100})
C = {"signal": "#cc0000", "intime": "#3366cc", "early": "#999900", "late": "#ff6666", "noise": "0.55", "model": "#cc6600", "rel": "black"}
LAB = {"signal": "the family", "intime": "in time (bx 0)", "early": "early (bx < 0)", "late": "late (bx > 0)", "noise": "noise"}
SAMPLES = ["signal", "intime", "mixed"]
SLAB = {"signal": "the family alone", "intime": "with its own crossing", "mixed": "with sixteen crossings"}
SCOL = {"signal": "#cc0000", "intime": "#3366cc", "mixed": "black"}
SYSCOL = dict(strips="#3366cc", pixels="#66aadd", HCAL="#cc3333", ES="#88cc88", CSC="#aa66cc", ECAL="#2a9d2a", trigger="black", DT="0.5", RPC="0.5", GEM="0.5")
O = {"signal": 0, "early": 1, "intime": 2, "late": 3}
Q = {}


def load():
    J = {s: json.loads((HERE / f"standalone_FED_{s}.json").read_text()) for s in SAMPLES}
    L = {s: np.load(rf.L1TDIR.parent / f"l1t_{s}.npz") for s in SAMPLES}
    F = {s: np.load(HERE.parent / f"fed_{s}.npz") for s in SAMPLES}
    V = json.loads((HERE / "validate_FED.json").read_text())
    G = {s: json.loads((rl.DIGIDIR / f"standalone_DIGI_{s}.json").read_text()) for s in SAMPLES}
    D = dict(np.load(HERE.parent.parent / "DIGI" / "digis_mixed.npz"))
    return J, L, F, V, G, D


# ---------------------------------------------------------------------------------------------------- page 1
def page_filter(pdf, J, F, V, D):
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(15.5, 5.0))
    x_ = J["mixed"]["words"]["crystal"]
    nm = x_["det"]
    E = l1.ecal_primitives(D)
    P = E[nm]
    axis = J["mixed"]["axis"]
    dphi = (P["phi"] - axis[1] + math.pi) % (2 * math.pi) - math.pi
    inc = (P["eta"] - axis[0]) ** 2 + dphi ** 2 < fed.R_JET ** 2
    e_in = D[f"truth_{nm}_e_in"][:, fed.O_SIG].astype(float)
    i = int(np.argmax(np.where(inc & F["mixed"][f"{nm}_written"], e_in, -1)))
    S = D[f"truth_{nm}_samples"][i].astype(float) / P["light"][i]            # (origin, samples), GeV
    lin = P["lin"][i] * P["lsb"] / P["light"][i]
    x = np.arange(1, 11)
    bot_p, bot_n = np.zeros(10), np.zeros(10)
    for o in ("signal", "intime", "early", "late"):
        v = S[O[o]]
        a.bar(x, np.maximum(v, 0), bottom=bot_p, color=C[o], width=0.8, label=LAB[o], alpha=0.85)
        bot_p = bot_p + np.maximum(v, 0)
    ped = float(np.median(lin - S.sum(axis=0)))
    a.plot(x, lin - ped, "ko", ms=5, label="the samples, noise included")
    z0 = rd.ECAL_ZS_FIRST
    top = max((lin - ped).max(), bot_p.max())
    for k, w in enumerate(rd.ECAL_ZS_W):
        a.text(z0 + 1 + k, top * 1.07, f"{w:+.2f}", ha="center", fontsize=8, color=C["model"], rotation=90, va="bottom")
    a.text(z0 + 3.5, top * 1.30, "the six weights", ha="center", fontsize=9, color=C["model"])
    a.set_ylim(min(0, (lin - ped).min()) - 0.05, top * 1.42)
    a.set_xticks(x); a.set_xlabel("sample (25 ns apart; the sixth is our crossing)"); a.set_ylabel("energy seen by the crystal [GeV]")
    filt = float(F["mixed"][f"{nm}_filter"][i])
    a.set_title(f"the hottest crystal of our jet ({nm}): the weights give {filt:.0f} counts", fontsize=10.5)
    a.legend(fontsize=8, loc="center left")
    rz, _ = rd.filter_response(rd.ECAL_ZS_W, rd.ECAL_ZS_FIRST, "EB")
    rt, _ = rd.filter_response(rd.ECAL_TP_W, rd.ECAL_TP_FIRST, "EB")
    bx = np.array(sorted(rz))
    b.bar(bx - 0.2, [rz[k] for k in bx], width=0.4, color=C["model"], label=f"readout, six weights (sum over all: {V['EB_zs']['steady']:.2f})")
    b.bar(bx + 0.2, [rt[k] for k in bx], width=0.4, color="0.6", label="trigger primitive, five weights (chapter 12)")
    b.axhline(0, color="0.3", lw=0.8)
    b.set_xlabel("bunch crossing of the pulse"); b.set_ylabel("answer of the filter, relative to bx 0")
    b.set_title("ECAL barrel: early crossings count negative", fontsize=10.5); b.legend(fontsize=8, loc="upper left")
    f = F["mixed"]["EB_filter"].astype(float)
    full = F["mixed"]["EB_full"]
    got = D["truth_EB_e_in"].astype(float).sum(axis=1) > 0
    bins = np.linspace(-20, 60, 161)
    c.hist(np.clip(f[~got], -20, 59.9), bins=bins, color="0.75", label=f"nothing received: {int((~got).sum()):,}")
    c.hist(np.clip(f[got], -20, 59.9), bins=bins, histtype="step", color=C["intime"], lw=1.3, label=f"something received: {int(got.sum()):,}")
    c.hist(np.clip(f[full], -20, 59.9), bins=bins, histtype="step", color=C["signal"], lw=1.3, label=f"in a tower read in full: {int(full.sum()):,}")
    thr = J["mixed"]["readout"]["EB"]["zs_adc"]
    c.axvline(thr, color="black", ls="--", lw=1); c.text(thr + 1, 3e3, f"{thr} counts\n= {J['mixed']['readout']['EB']['zs_gev']:.2f} GeV", fontsize=9)
    c.axvline(6.5, color="0.4", ls=":", lw=1); c.text(5.8, 2e4, "2024: 6.5", fontsize=8, ha="right", color="0.3")
    c.set_yscale("log"); c.set_ylim(0.5, 2e5); c.set_xlabel("answer of the six weights [counts]"); c.set_ylabel("barrel crystals")
    n_pass = int((f >= thr).sum())
    c.set_title(f"{n_pass:,} of 61,200 crystals at or above the threshold", fontsize=10.5); c.legend(fontsize=8, loc="upper right")
    fig.tight_layout(); pdf.savefig(fig); plt.close(fig)
    Q["filter"] = dict(det=nm, e_in=float(e_in[i]), filter_counts=filt, samples=[float(v) for v in lin - ped], by_origin={o: [float(v) for v in S[O[o]]] for o in O},
                       zs_response={int(k): rz[k] for k in bx}, zs_early=V["EB_zs"]["early"], zs_late=V["EB_zs"]["late"], zs_steady=V["EB_zs"]["steady"],
                       eb_at_or_above=n_pass, eb_above_2024=int((f >= 6.5).sum()), eb_negative_below_minus=int((f <= -thr).sum()), eb_received=int(got.sum()),
                       eb_received_passing=int((got & (f >= thr)).sum()), eb_empty_passing=int((~got & (f >= thr)).sum()), noise_sigma=J["mixed"]["readout"]["EB"]["noise_filter_adc"])


# ---------------------------------------------------------------------------------------------------- page 2
def page_readout(pdf, J, L, F, D):
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(15.5, 5.2), gridspec_kw=dict(width_ratios=[1.05, 1, 1.1]))
    sig = np.ones(len(D["str_key"]))
    for nm, d in (("TIB", sim.TIB), ("TID", sim.TID), ("TOB", sim.TOB), ("TEC", sim.TEC)):
        sig[D["str_det"] == d] = float(D[f"free_{nm}_sigma"])
    x = D["str_amp"] / sig
    wr = F["mixed"]["str_written"]
    link = D["str_link"]
    bins = np.linspace(-4, 40, 111)
    for o in ("early", "intime", "late", "signal"):
        a.hist(np.clip(x[link == O[o]], -4, 39.9), bins=bins, histtype="step", color=C[o], lw=1.4, label=f"{LAB[o]}: {int((link == O[o]).sum()):,} charged, {int((wr & (link == O[o])).sum()):,} written")
    a.hist(np.clip(x[wr], -4, 39.9), bins=bins, histtype="stepfilled", color="0.8", label=f"written, with charge: {int(wr.sum()):,}", zorder=0)
    for t in (rd.STRIP_LOW, rd.STRIP_HIGH):
        a.axvline(t, color="black", ls="--", lw=0.9)
    a.text(rd.STRIP_LOW - 0.3, 14, r"2$\sigma$", fontsize=9, ha="right"); a.text(rd.STRIP_HIGH + 0.3, 14, r"5$\sigma$", fontsize=9)
    a.set_yscale("log"); a.set_ylim(10, 2e6); a.set_xlabel("pulse height of a strip with charge / its noise"); a.set_ylabel("strips")
    a.set_title("strips: the rule of the FED", fontsize=10.5); a.legend(fontsize=7.6, loc="upper right")
    between = (x >= rd.STRIP_LOW) & (x < rd.STRIP_HIGH)
    Q["readout"] = dict(strips=dict(charged=int(len(x)), written=int(wr.sum()), above_five=int((x >= rd.STRIP_HIGH).sum()), between=int(between.sum()), between_written=int((between & wr).sum()),
                                    below_two=int((x < rd.STRIP_LOW).sum()), by={o: [int((link == O[o]).sum()), int((wr & (link == O[o])).sum())] for o in O}))
    dets = ["pixels", "strips", "EB", "EE", "ES", "HB", "HE", "HF", "muons"]
    yy = np.arange(len(dets))[::-1]
    held, wrt = [], {s: [] for s in SAMPLES}
    for dname in dets:
        for s in SAMPLES:
            ro, inp = J[s]["readout"], J[s]["input"]
            w = {"pixels": ro["pixels"]["digis"], "strips": ro["strips"]["all"]["written"], "muons": ro["muon"]["written_all"]}.get(dname) or ro.get(dname, {}).get("frames")
            wrt[s].append(w)
        ro = J["mixed"]["readout"]
        held.append({"pixels": ro["pixels"]["digis"], "strips": ro["strips"]["all"]["strips"], "ES": ro["ES"]["hit"], "HF": ro["HF"]["frames"], "muons": ro["muon"]["held_all"]}.get(dname) or ro[dname].get("cells"))
    b.barh(yy, held, height=0.8, color="0.88", label="held by the front ends (sixteen crossings)")
    for i, s in enumerate(SAMPLES):
        b.barh(yy + 0.27 - 0.27 * i, wrt[s], height=0.25, color=SCOL[s], label=f"written, {SLAB[s]}")
    for y0, h, w in zip(yy, held, wrt["mixed"]):
        b.text(h * 1.25, y0, f"{w:,} of {h:,}", fontsize=7.6, va="center")
    b.set_xscale("log"); b.set_xlim(30, 6e9); b.set_yticks(yy); b.set_yticklabels(dets); b.set_xlabel("channels"); b.grid(axis="y", alpha=0); b.set_ylim(-3.4, 8.6)
    b.set_title(f"written: {J['mixed']['readout']['total']:,} of {J['mixed']['readout']['held']:,}", fontsize=10.5); b.legend(fontsize=7.4, loc="lower right")
    Q["readout"]["held"] = dict(zip(dets, held)); Q["readout"]["written"] = {s: dict(zip(dets, wrt[s])) for s in SAMPLES}
    M = L["mixed"]
    cnt = M["EB_tt_count"].reshape(34, 72) * LSB
    full = F["mixed"]["EB_tt_full"].reshape(34, 72)
    flag = np.zeros((34, 72), int)
    flag[full] = 1; flag[cnt >= rd.ECAL_TT_MID] = 2; flag[cnt >= rd.ECAL_TT_HIGH] = 3
    c.grid(False)
    c.imshow(flag.T, origin="lower", aspect="auto", cmap=ListedColormap(["0.95", "#f6c56a", "#3366cc", "#cc0000"]), vmin=-0.5, vmax=3.5, extent=(-1.479, 1.479, -math.pi, math.pi), interpolation="nearest")
    ax_ = J["mixed"]["axis"]
    t = np.linspace(0, 2 * math.pi, 100)
    for sh in (-2 * math.pi, 0, 2 * math.pi):
        c.plot(ax_[0] + 0.4 * np.cos(t), ax_[1] + sh + 0.4 * np.sin(t), color="#cc00cc", lw=1.4)
    c.set_xlim(-1.479, 1.479); c.set_ylim(-math.pi, math.pi)
    r = J["mixed"]["readout"]["EB"]
    for lab, col in ((f"high interest, $\\geq$ 4 GeV: {r['towers_high']}", "#cc0000"), (f"medium, $\\geq$ 2 GeV: {r['towers_mid']}", "#3366cc"), (f"neighbour of a high one: {r['towers_neighbour']}", "#f6c56a")):
        c.plot([], [], "s", color=col, label=lab)
    c.legend(fontsize=8, loc="upper right", framealpha=0.95)
    c.set_xlabel(r"$\eta$"); c.set_ylabel(r"$\phi$")
    c.set_title(f"ECAL barrel: {r['units_full']} of 2448 towers read in full", fontsize=10.5)
    Q["readout"]["EB"] = r; Q["readout"]["EE"] = J["mixed"]["readout"]["EE"]
    fig.tight_layout(); pdf.savefig(fig); plt.close(fig)


# ---------------------------------------------------------------------------------------------------- page 3
def page_tiles_muons(pdf, J, F, D):
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(15.5, 5.0))
    Q["tiles"] = {}
    for ax, nm in ((a, "HB"), (b, "HE")):
        code = D[f"{nm}_qie"][:, rd.HCAL_SOI].astype(int)
        lvl = D[f"{nm}_level"].astype(int)
        sig = D[f"truth_{nm}_e_org"][:, fed.O_SIG].astype(float) if f"truth_{nm}_e_org" in D else np.zeros(len(code))
        e_in = D[f"truth_{nm}_e_in"].astype(float)
        got = e_in.sum(axis=1) > 0
        fam = e_in[:, fed.O_SIG] > 0.5
        d = code - lvl
        bins = np.arange(-30.5, 60.5, 1)
        ax.hist(np.clip(d[~got], -30, 59), bins=bins, color="0.75", label=f"nothing received: {int((~got).sum()):,}")
        ax.hist(np.clip(d[got & ~fam], -30, 59), bins=bins, histtype="step", color=C["intime"], lw=1.3, label=f"something received: {int((got & ~fam).sum()):,}")
        ax.hist(np.clip(d[fam], -30, 59), bins=bins, histtype="step", color=C["signal"], lw=1.5, label=f"family above 0.5 GeV: {int(fam.sum())}")
        ax.axvline(-0.5, color="black", ls="--", lw=1)
        ax.set_yscale("log"); ax.set_ylim(0.5, 5e3); ax.set_xlabel("code of the slice of interest minus the level of the channel"); ax.set_ylabel("channels")
        w = F["mixed"][f"{nm}_written"]
        ax.set_title(f"{nm}: {int(w.sum()):,} of {len(w):,} channels written (mean level {lvl.mean():.1f})", fontsize=10.5); ax.legend(fontsize=8, loc="upper right")
        Q["tiles"][nm] = dict(channels=int(len(w)), written=int(w.sum()), level_mean=float(lvl.mean()), empty_written=int((w & ~got).sum()), family=int(fam.sum()), family_written=int((w & fam).sum()),
                              family_not_written_gev=float(e_in[fam & ~w, fed.O_SIG].sum()))
    M = fed.csc_chambers(D)
    ch = M["ch_s"]
    w = F["mixed"]["mu_CSC_written"]
    u = np.unique(ch)
    n_all = np.array([int((ch == k).sum()) for k in u]); n_wr = np.array([int(w[ch == k].any()) for k in u])
    order = np.argsort(-n_all)
    xx = np.arange(len(u))
    c.bar(xx, n_all[order], color=np.where(n_wr[order] > 0, "#aa66cc", "0.8"), width=1.0)
    c.bar([], [], color="#aa66cc", label=f"read: a stub of the trigger in the chamber ({int(n_wr.sum())} chambers, {int(w.sum()):,} digis)")
    c.bar([], [], color="0.8", label=f"not read ({int(len(u) - n_wr.sum())} chambers, {int((~w).sum()):,} digis)")
    c.set_xlabel("CSC chambers with strip digis, ordered by their number"); c.set_ylabel("strip digis held by the chamber")
    mu = J["mixed"]["readout"]["muon"]
    c.set_title(f"muon chambers: {mu['written_all']:,} of {mu['held_all']:,} digis written", fontsize=10.5); c.legend(fontsize=8, loc="upper right")
    fig.tight_layout(); pdf.savefig(fig); plt.close(fig)
    Q["muons"] = dict(held=mu["held"], written=mu["written"], csc=mu["csc"], gem=mu["gem"], rpc=mu["rpc"], largest_chamber=int(n_all.max()), largest_read=bool(n_wr[order][0]))


# ---------------------------------------------------------------------------------------------------- page 4
def page_circle(pdf, J, G):
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.5, 5.3))
    c = J["mixed"]["circle"]; g = G["mixed"]["jet"]
    rw, gr = c["rows"], g["rows"]
    steps = ["the family", "+ in-time\ncrowd", "+ early\ncrossings", "+ late\ncrossings", "+ noise,\nrounding", "written"]
    x = np.arange(6)
    rec = gr["pt_received"] + [None, None]
    held = gr["pt_held"] + [gr["pt_frames"], None]
    read = rw["pt_read"] + [rw["pt_frames"], rw["pt_written"]]
    a.plot(x[:4], rec[:4], "s--", color="0.55", ms=7, label="received by the cells (chapter 10)")
    a.plot(x[:5], held[:5], "o-", color=C["model"], ms=7, label="held by the frames: sample of interest, two slices (chapter 11)")
    a.plot(x, read, "o-", color=C["rel"], ms=7, label="said by the readout filters (six weights; two slices)")
    for xs, vs, dy, col in ((x[:4], rec[:4], 12, "0.4"), (x[:5], held[:5], 9, C["model"]), (x, read, -19, C["rel"])):
        for xx, v in zip(xs, vs):
            near = xx < 2 and dy > 0
            a.text(xx + (0.0 if not near else (-0.22 if dy == 12 else 0.22)), v + (dy if not near else 9), f"{v:.1f}", ha="center", fontsize=8.5, color=col)
    a.axhline(99.83, color="#cc00cc", lw=1); a.text(4.5, 103, "true jet 99.8", color="#cc00cc", fontsize=9, ha="center")
    a.set_xticks(x); a.set_xticklabels(steps, fontsize=9); a.set_ylim(0, 420)
    a.set_ylabel(r"$p_T$ of the circle of our jet, vector sum [GeV]")
    a.set_title(r"the circle $\Delta R < 0.4$ of our jet, origin by origin", fontsize=10.5); a.legend(fontsize=8.2, loc="upper left")
    idx = {"signal": 0, "early": 1, "intime": 2, "late": 3}
    order = ["signal", "intime", "early", "late"]
    w = 0.2
    xx = np.arange(4)
    b.bar(xx - 1.5 * w, [c["ecal"]["et_in"][idx[o]] for o in order], w, color="#2a9d2a", alpha=0.45, label="crystals: received")
    b.bar(xx - 0.5 * w, [c["ecal"]["et_read"][idx[o]] for o in order], w, color="#2a9d2a", label="crystals: said by the six weights")
    b.bar(xx + 0.5 * w, [c["hcal"]["et_in"][idx[o]] for o in order], w, color="#cc3333", alpha=0.45, label="HB, HE: received")
    b.bar(xx + 1.5 * w, [c["hcal"]["et_read"][idx[o]] for o in order], w, color="#cc3333", label="HB, HE: two slices")
    for i, o in enumerate(order):
        for dx, v in ((-1.5, c["ecal"]["et_in"][idx[o]]), (-0.5, c["ecal"]["et_read"][idx[o]]), (0.5, c["hcal"]["et_in"][idx[o]]), (1.5, c["hcal"]["et_read"][idx[o]])):
            b.text(i + dx * w, v + (3 if v >= 0 else -9), f"{v:.1f}", ha="center", fontsize=7.8)
    b.axhline(0, color="0.3", lw=0.8)
    b.set_xticks(xx); b.set_xticklabels([LAB[o] for o in order], fontsize=9.5); b.set_ylim(-32, 135)
    b.set_ylabel(r"$E_T$ in the circle, scalar sum [GeV]")
    b.set_title("the early crossings are received in full and said in the negative", fontsize=10.5); b.legend(fontsize=8.2, loc="upper left")
    fig.tight_layout(); pdf.savefig(fig); plt.close(fig)
    Q["circle"] = dict(pt_received=gr["pt_received"], pt_held=gr["pt_held"], pt_held_noise=gr["pt_frames"], pt_read=rw["pt_read"], pt_read_noise=rw["pt_frames"], pt_written=rw["pt_written"],
                       ecal=dict(et_in={o: c["ecal"]["et_in"][idx[o]] for o in order}, et_read={o: c["ecal"]["et_read"][idx[o]] for o in order}, written=c["ecal"]["written"], cells=c["ecal"]["cells"]),
                       hcal=dict(et_in={o: c["hcal"]["et_in"][idx[o]] for o in order}, et_read={o: c["hcal"]["et_read"][idx[o]] for o in order}, written=c["hcal"]["written"], cells=c["hcal"]["cells"]),
                       lost_signal=c["ecal"]["et_lost_signal"] + c["hcal"]["et_lost_signal"])


# ---------------------------------------------------------------------------------------------------- page 5
def page_raw(pdf, J, V):
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(15.5, 5.0), gridspec_kw=dict(width_ratios=[1.25, 1, 0.9]))
    raw = J["mixed"]["raw"]
    x0 = 0
    ticks, names = [], []
    for k in rf.SYSTEMS:
        fl = sorted(raw["by"][k]["fed_list"])
        n = np.array([v for _, v in fl])
        a.bar(x0 + np.arange(len(n)), n / 1024, width=1.0, color=SYSCOL[k])
        if len(n) > 20:
            ticks.append(x0 + len(n) / 2); names.append(f"{k}\n{len(n)}")
        x0 += len(n) + 4
    a.set_xticks(ticks); a.set_xticklabels(names, fontsize=8.5); a.set_ylabel("size of the block of one FED [kB]"); a.grid(axis="x", alpha=0)
    a.set_title(f"the raw event: {raw['feds']} FEDs, {raw['kb']:,.0f} kB", fontsize=10.5)
    cm = V["cmssw"]["raw"]
    keys = ["strips", "pixels", "HCAL", "ES", "CSC", "ECAL", "trigger"]
    yy = np.arange(len(keys))[::-1]
    ours = [raw["by"][k]["kb"] for k in keys]; theirs = [cm["by"][k][1] for k in keys]
    b.barh(yy + 0.2, ours, height=0.38, color=[SYSCOL[k] for k in keys], label="ours")
    b.barh(yy - 0.2, theirs, height=0.38, color=[SYSCOL[k] for k in keys], alpha=0.45, label="CMSSW (its own event)")
    for y0, o, t in zip(yy, ours, theirs):
        b.text(o + 15, y0 + 0.2, f"{o:,.0f}", va="center", fontsize=8); b.text(t + 15, y0 - 0.2, f"{t:,.0f}", va="center", fontsize=8, color="0.4")
    b.set_yticks(yy); b.set_yticklabels([rf.SYSTEM_NAME[k].replace(" (HB, HE, HF)", "").replace("ECAL preshower", "preshower") for k in keys], fontsize=9)
    b.set_xlabel("kB"); b.set_xlim(0, max(ours) * 1.22); b.grid(axis="y", alpha=0)
    b.set_title(f"ours {raw['kb']:,.0f} kB, CMSSW {cm['kb']:,.0f} kB", fontsize=10.5); b.legend(fontsize=8, loc="lower right")
    keys2 = ["strips", "pixels", "ES", "HCAL", "ECAL"]
    yy = np.arange(len(keys2))[::-1]
    o2 = [raw["by"][k]["bytes_per_digi"] for k in keys2]; t2 = [cm["by"][k][3] for k in keys2]
    c.barh(yy + 0.2, o2, height=0.38, color=[SYSCOL[k] for k in keys2]); c.barh(yy - 0.2, t2, height=0.38, color=[SYSCOL[k] for k in keys2], alpha=0.45)
    for y0, o, t in zip(yy, o2, t2):
        c.text(o + 0.6, y0 + 0.2, f"{o:.1f}", va="center", fontsize=8); c.text(t + 0.6, y0 - 0.2, f"{t:.1f}", va="center", fontsize=8, color="0.4")
    c.set_yticks(yy); c.set_yticklabels(["strip", "pixel", "preshower\nstrip", "HCAL\nframe", "crystal"], fontsize=9); c.set_xlabel("bytes per digi, headers included"); c.set_xlim(0, 48); c.grid(axis="y", alpha=0)
    c.set_title("a strip costs two bytes, a crystal thirty", fontsize=10.5)
    fig.tight_layout(); pdf.savefig(fig); plt.close(fig)
    sizes = np.array([v for k in rf.SYSTEMS for _, v in raw["by"][k]["fed_list"]])
    Q["raw"] = dict(feds=raw["feds"], bytes=raw["bytes"], kb=raw["kb"], by={k: dict(feds=raw["by"][k]["feds"], kb=raw["by"][k]["kb"], share=raw["by"][k]["share"], bytes_per_digi=raw["by"][k]["bytes_per_digi"]) for k in raw["by"]},
                    largest=raw["largest"][:3], median_fed_bytes=float(np.median(sizes)), strip_fed_mean=float(raw["by"]["strips"]["bytes"] / raw["by"]["strips"]["feds"]),
                    strip_fed_min=int(min(v for _, v in raw["by"]["strips"]["fed_list"])), strip_fed_max=int(max(v for _, v in raw["by"]["strips"]["fed_list"])))


# ---------------------------------------------------------------------------------------------------- page 6
def page_bytes(pdf, J, F, V, D):
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(15.5, 5.0))
    st = J["mixed"]["pack"]["strips"]
    parts = [("pulse heights\n(1 byte per strip)", st["bytes_strips"], "#3366cc"), ("cluster headers\n(address, width)", st["bytes_clusters"], "#6f94dd"),
             ("channel headers\n(7 bytes per pair of chips)", st["bytes_channel_headers"], "#a9bfea"), ("FED headers", st["bytes_fed_headers"], "0.75")]
    tot = sum(p[1] for p in parts)
    a.bar(range(4), [p[1] / 1024 for p in parts], color=[p[2] for p in parts])
    for k, p in enumerate(parts):
        a.text(k, p[1] / 1024 + 8, f"{p[1] / 1024:.0f} kB\n{100 * p[1] / tot:.0f} %", ha="center", fontsize=9)
    a.set_xticks(range(4)); a.set_xticklabels([p[0] for p in parts], fontsize=7); a.set_ylabel("kB"); a.set_ylim(0, parts[0][1] / 1024 * 1.25); a.grid(axis="x", alpha=0)
    a.set_title(f"the strip block: {st['clusters']:,} clusters in {st['channels_with_data']:,} channels", fontsize=10.5)
    # the width of the written clusters, by the origin of their first strip
    keep = F["mixed"]["str_written"]
    k = D["str_key"][keep].astype(np.int64); link = D["str_link"][keep]
    start = np.ones(len(k), bool); start[1:] = k[1:] != k[:-1] + 1
    width = np.diff(np.append(np.flatnonzero(start), len(k)))
    lk = link[start]
    bins = np.arange(0.5, 21.5, 1)
    for o in ("intime", "early", "signal", "late"):
        b.hist(np.clip(width[lk == O[o]], 1, 20), bins=bins, histtype="step", color=C[o], lw=1.4, label=f"{LAB[o]}: {int((lk == O[o]).sum()):,} clusters, mean {width[lk == O[o]].mean():.2f}")
    b.set_yscale("log"); b.set_xlabel("strips in a written cluster"); b.set_ylabel("clusters"); b.set_xticks([1, 2, 3, 4, 5, 10, 15, 20]); b.set_xticklabels(["1", "2", "3", "4", "5", "10", "15", "20+"])
    b.set_title(f"a cluster: 2 bytes + {width.mean():.2f} strips on average", fontsize=10.5); b.legend(fontsize=8, loc="upper right")
    labs = ["the family\nalone", "with its own\ncrossing", "with sixteen\ncrossings", "nothing\nsuppressed"]
    vals = [J[s]["raw"]["kb"] / 1024 for s in SAMPLES] + [V["unsuppressed"]["total"] / 1024 ** 2]
    c.bar(range(4), vals, color=[SCOL["signal"], SCOL["intime"], SCOL["mixed"], "0.7"])
    for i_, v in enumerate(vals):
        c.text(i_, v * 1.12, f"{v:.2f} MB", ha="center", fontsize=9)
    c.set_yscale("log"); c.set_ylim(0.2, 60); c.set_xticks(range(4)); c.set_xticklabels(labs, fontsize=9); c.set_ylabel("size of the raw event [MB]"); c.grid(axis="x", alpha=0)
    c.set_title(f"zero suppression: a factor {V['unsuppressed']['ratio']:.1f}", fontsize=10.5)
    fig.tight_layout(); pdf.savefig(fig); plt.close(fig)
    Q["bytes"] = dict(strip_block={p[0].split(chr(10))[0]: p[1] for p in parts}, strip_block_total=tot, clusters=int(len(width)), mean_width=float(width.mean()),
                      width_by={o: float(width[lk == O[o]].mean()) for o in O}, one_strip_clusters=int((width == 1).sum()), widest=int(width.max()),
                      empty_event_bytes=int(st["bytes_channel_headers"] + st["bytes_fed_headers"]),
                      raw_mb={s: J[s]["raw"]["kb"] / 1024 for s in SAMPLES}, unsuppressed_mb=V["unsuppressed"]["total"] / 1024 ** 2, ratio=V["unsuppressed"]["ratio"],
                      per_second_gb=V["unsuppressed"]["per_s_l1_written"] / 1e9, per_second_unsuppressed_tb=V["unsuppressed"]["per_s_l1"] / 1e12)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-o", "--output", type=Path, default=HERE / "theory_FED.pdf")
    a = ap.parse_args()
    J, L, F, V, G, D = load()
    with PdfPages(a.output) as pdf:
        page_filter(pdf, J, F, V, D)
        page_readout(pdf, J, L, F, D)
        page_tiles_muons(pdf, J, F, D)
        page_circle(pdf, J, G)
        page_raw(pdf, J, V)
        page_bytes(pdf, J, F, V, D)
    (HERE / "plot_theory_FED.json").write_text(json.dumps(l1.to_jsonable(Q), indent=1))

    def show(d, ind=0):
        for k, v in d.items():
            if isinstance(v, dict) and any(isinstance(x, (dict, list)) for x in v.values()):
                print(" " * ind + f"{k}:"); show(v, ind + 2)
            elif isinstance(v, dict):
                print(" " * ind + f"{k}: " + ", ".join(f"{a_}={b_:.4g}" if isinstance(b_, float) else f"{a_}={b_}" for a_, b_ in v.items()))
            elif isinstance(v, list):
                print(" " * ind + f"{k}: " + " ".join(f"{x:.3g}" if isinstance(x, float) else str(x) for x in v))
            else:
                print(" " * ind + f"{k}: {v:.5g}" if isinstance(v, float) else " " * ind + f"{k}: {v}")
    show(l1.to_jsonable(Q))
    print(a.output, "written")


if __name__ == "__main__":
    main()
