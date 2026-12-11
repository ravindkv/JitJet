#!/usr/bin/env python3
"""The theory figures of chapter 12: one page per subsection. The curves are the tables and formulas of the release
(release_L1T.py, release_DIGI.py); every point, histogram and number is our event, read from the files of
standalone_L1T.py (the event is run through the script once more, in a second, to have the menu algorithm by algorithm).

  python3 plot_theory_L1T.py -o theory_L1T.pdf     (ten seconds; writes plot_theory_L1T.json and prints the numbers)

 page 1  the filter that forgets the past: the ten samples of the hottest ECAL strip of our jet and the five weights;
         the response of that filter and of the HB/HE primitive to a pulse of each bunch crossing
 page 2  the primitives against what the towers received from our own crossing, the family alone and with its crowd
 page 3  Layer-1: the factor against the energy of the primitive, and the energy per ring before and after
 page 4  the Level-1 jet: its 81 towers, and the sums of the rings from which the pile-up is estimated
 page 5  the calibration table with the ten jets of the event, and the Level-1 jets against the true jets
 page 6  the menu: the algorithms by kind and by answer, and the single-jet ladder with our jet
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
from matplotlib.colors import ListedColormap, LogNorm

import release_L1T as rl
import standalone_L1T as l1

rd, ds, sim = l1.rd, l1.ds, l1.sim
HERE = Path(__file__).resolve().parent
LSB = rl.TOWER_LSB
plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 100})
C = {"signal": "#cc0000", "intime": "#3366cc", "early": "#999900", "late": "#ff6666", "noise": "0.55", "model": "#cc6600", "rel": "black"}
LAB = {"signal": "the family", "intime": "in time (bx 0)", "early": "early (bx < 0)", "late": "late (bx > 0)", "noise": "noise"}
SAMPLES = ["signal", "intime", "mixed"]
SLAB = {"signal": "the family alone", "intime": "with its own crossing", "mixed": "with sixteen crossings"}
SCOL = {"signal": "#cc0000", "intime": "#3366cc", "mixed": "black"}
O = {"signal": 0, "early": 1, "intime": 2, "late": 3}
Q = {}


def load():
    J = {s: json.loads((HERE / f"standalone_L1T_{s}.json").read_text()) for s in SAMPLES}
    L = {s: np.load(HERE.parent / f"l1t_{s}.npz") for s in SAMPLES}
    V = json.loads((HERE / "validate_L1T.json").read_text())
    G = {s: json.loads((rl.DIGIDIR / f"standalone_DIGI_{s}.json").read_text()) for s in SAMPLES}
    D = dict(np.load(HERE.parent.parent / "DIGI" / "digis_mixed.npz"))
    return J, L, V, G, D


# ---------------------------------------------------------------------------------------------------- page 1
def page_filter(pdf, J, V, D):
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(15, 5.0))
    E = l1.ecal_primitives(D)
    axis = J["mixed"]["axis"]
    best = None
    for nm in ("EB", "EE"):
        P = E[nm]
        dphi = (P["phi"] - axis[1] + math.pi) % (2 * math.pi) - math.pi
        inc = (P["eta"] - axis[0]) ** 2 + dphi ** 2 < l1.R_JET ** 2
        strips = np.unique(P["strip"][inc])
        k = strips[np.argmax(P["amp_strip"][strips])]
        if best is None or P["amp_strip"][k] > best[2]:
            best = (nm, k, P["amp_strip"][k])
    nm, k, amp = best
    P = E[nm]
    cr = np.flatnonzero(P["strip"] == k)
    S = D[f"truth_{nm}_samples"][cr].astype(float)                       # (crystals, origin, samples), GeV
    et_o = (S / np.cosh(P["eta"][cr])[:, None, None] / np.maximum(P["light"][cr], rd.ECAL_TP_LIGHT_MIN)[:, None, None]).sum(axis=0)
    et = P["et_strip"][k]
    base = float(len(cr) * 0) + float((rd.ECAL_TP_BASE * P["lsb"] / np.cosh(P["eta"][cr]) / np.maximum(P["light"][cr], rd.ECAL_TP_LIGHT_MIN)).sum())
    x = np.arange(1, 11)
    bot = np.zeros(10)
    for o in ("signal", "intime", "early", "late"):
        v = et_o[O[o]]
        a.bar(x, v, bottom=bot, color=C[o], width=0.8, label=LAB[o], alpha=0.85)
        bot = bot + v
    a.plot(x, et - base, "ko", ms=5, label="the samples, noise included")
    f0 = rd.ECAL_TP_FIRST
    for i, w in enumerate(rd.ECAL_TP_W):
        a.text(f0 + 1 + i, a.get_ylim()[1] * 0 + max((et - base).max(), bot.max()) * 1.07, f"{int(round(w * 64)):+d}", ha="center", fontsize=9, color=C["model"])
    a.text(f0 + 3, max((et - base).max(), bot.max()) * 1.17, "weights / 64", ha="center", fontsize=9, color=C["model"])
    a.set_ylim(min(0, (et - base).min()) - 0.1, max((et - base).max(), bot.max()) * 1.28)
    a.set_xticks(x); a.set_xlabel("sample (25 ns apart; the sixth is our crossing)"); a.set_ylabel(r"$E_T$ of the strip of five crystals [GeV]")
    filt = float(np.dot(rd.ECAL_TP_W, et[f0:f0 + 5]))
    a.set_title(f"hottest strip of our jet ({nm}): the weights give {filt:.2f} GeV", fontsize=10.5)
    a.legend(fontsize=8, loc="center left")
    rt, _ = rd.filter_response(rd.ECAL_TP_W, rd.ECAL_TP_FIRST, "EB")
    bx = np.array(sorted(rt))
    b.bar(bx, [rt[i] for i in bx], width=0.6, color=C["rel"], label=f"primitive, five weights (sum over all: {1 + V['EB_tp']['early'] + V['EB_tp']['late']:.2f})")
    b.axhline(0, color="0.3", lw=0.8)
    b.set_xlabel("bunch crossing of the pulse"); b.set_ylabel("answer of the filter, relative to bx 0")
    b.set_title("ECAL barrel: early crossings count negative", fontsize=10.5); b.legend(fontsize=8, loc="upper left")
    h = V["hcal_tp"]
    hb = np.array(sorted(int(i) for i in h["response"]))
    c.bar(hb - 0.2, [h["plain"][str(i)] for i in hb], width=0.4, color="0.6", label=f"slice of our crossing alone (sum {h['steady_plain']:.2f})")
    c.bar(hb + 0.2, [h["response"][str(i)] for i in hb], width=0.4, color=C["signal"], label=f"minus 120/256 of the slice before (sum {h['steady']:.2f})")
    c.axhline(0, color="0.3", lw=0.8)
    c.set_xlabel("bunch crossing of the pulse"); c.set_ylabel("answer of the primitive, relative to bx 0")
    c.set_title("HB, HE: one slice minus a share of the one before", fontsize=10.5); c.legend(fontsize=8, loc="upper left")
    fig.tight_layout(); pdf.savefig(fig); plt.close(fig)
    Q["filter"] = dict(det=nm, strip=int(k), crystals=int(len(cr)), samples=[float(v) for v in et - base], by_origin={o: [float(v) for v in et_o[O[o]]] for o in O},
                       filter_gev=filt, kept_by_peak_finder=float(amp), tp_response={int(i): rt[i] for i in bx},
                       tp_early=V["EB_tp"]["early"], tp_late=V["EB_tp"]["late"], tp_steady=V["EB_tp"]["steady"],
                       hcal_response=h["response"], hcal_plain=h["plain"], hcal_steady=h["steady"], hcal_steady_plain=h["steady_plain"])


# ---------------------------------------------------------------------------------------------------- page 2
def page_primitives(pdf, J, L):
    fig, axs = plt.subplots(2, 3, figsize=(14, 8.2))
    Q["primitives"] = {}
    for r, s in enumerate(("signal", "mixed")):
        for c, (lab, names, top) in enumerate((("ECAL", ("EB", "EE"), 16.0), ("HB, HE", ("HB", "HE"), 16.0), ("HF", ("HF",), 48.0))):
            ax = axs[r, c]
            rec = np.concatenate([L[s][f"truth_tp_{k}_et_in"][:, [0, 2]].sum(axis=1) for k in names])
            tp = np.concatenate([L[s][f"tp_{k}_count"] for k in names]) * LSB
            on, seen = tp > 0, rec >= 0.25
            ax.plot(np.clip(rec[on & seen], 0, top), np.clip(tp[on & seen], 0, top), ".", color=C["rel"], ms=3.5, alpha=0.6, label=f"{int((on & seen).sum())} towers: {tp[on & seen].sum():.0f} GeV sent")
            ax.plot(np.clip(rec[on & ~seen], 0, top), np.clip(tp[on & ~seen], 0, top), ".", color=C["signal"], ms=3.5, alpha=0.7,
                    label=f"{int((on & ~seen).sum())} sent with < 0.25 GeV received: {tp[on & ~seen].sum():.0f} GeV")
            ax.plot(np.clip(rec[~on & seen], 0, top), np.full(int((~on & seen).sum()), -0.02 * top), "|", color=C["intime"], ms=5, alpha=0.5,
                    label=f"{int((~on & seen).sum())} silent with $\\geq$ 0.25 GeV: {rec[~on & seen].sum():.0f} GeV")
            ax.plot([0, top], [0, top], color=C["model"], lw=1)
            ax.set_xlim(-0.03 * top, top); ax.set_ylim(-0.05 * top, top)
            ax.set_title(f"{lab}, {SLAB[s]}", fontsize=10.5); ax.legend(fontsize=7.6, loc="upper left")
            if r == 1:
                ax.set_xlabel(r"$E_T$ the tower received from our own crossing [GeV]")
            if c == 0:
                ax.set_ylabel(r"primitive sent [GeV]")
            Q["primitives"][f"{s}_{lab}"] = dict(sent=int(on.sum()), sent_gev=float(tp.sum()), matched=int((on & seen).sum()), matched_gev=float(tp[on & seen].sum()),
                                                 received_matched=float(rec[on & seen].sum()), empty=int((on & ~seen).sum()), empty_gev=float(tp[on & ~seen].sum()),
                                                 silent=int((~on & seen).sum()), silent_gev=float(rec[~on & seen].sum()), received=float(rec.sum()))
    fig.tight_layout(); pdf.savefig(fig); plt.close(fig)


# ---------------------------------------------------------------------------------------------------- page 3
def page_layer1(pdf, J, L):
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(15, 5.0))
    cnt = np.arange(1, 121)
    Q["layer1"] = {}
    for ax, det, rings, off in ((a, "ECal", (1, 17, 20, 26, 27, 28), 1), (b, "HCal", (1, 16, 20, 28), 1)):
        lut = rl.layer1_lut(det)
        for i, r in enumerate(rings):
            f = lut[r - off, cnt] / cnt
            ax.step(cnt * LSB, f, where="mid", lw=1.5, label=f"ring {r}", color=plt.get_cmap("viridis")(i / max(len(rings) - 1, 1) * 0.9))
            Q["layer1"][f"{det}_ring{r}"] = dict(first_kept_gev=float(cnt[np.argmax(lut[r - off, cnt] > 0)] * LSB), factor_at_5=float(f[9]), factor_at_20=float(f[39]), factor_at_50=float(f[99]))
        ax.axhline(1, color="0.4", lw=0.7)
        ax.set_xlabel(r"$E_T$ of the primitive [GeV]"); ax.set_ylabel("calibrated / sent"); ax.set_xscale("log"); ax.set_xlim(0.5, 60)
        ax.set_title({"ECal": "ECAL: the factor by ring and energy", "HCal": "HCAL: the factor by ring and energy"}[det], fontsize=10.5)
        ax.legend(fontsize=8.5, ncol=2, loc="lower right" if det == "ECal" else "lower right")
    M = L["mixed"]
    mp = M["mp_of_col"]
    before = (M["ecal_raw"].astype(int) + M["hcal_raw"].astype(int)).sum(axis=1).astype(float)
    hf_ieta = M["tp_HF_ieta"].astype(int)
    np.add.at(before, l1.col_of(rl.calo_to_mp(hf_ieta)), M["tp_HF_count"].astype(int))
    after = M["tow"].astype(int).sum(axis=1)
    x = np.arange(80)
    c.step(x, before * LSB, where="mid", color="0.55", lw=1.5, label=f"primitives: {before.sum() * LSB:,.1f} GeV")
    c.step(x, after * LSB, where="mid", color=C["rel"], lw=1.5, label=f"towers after Layer-1: {after.sum() * LSB:,.1f} GeV")
    for xx in (11.5, 39.5, 67.5):
        c.axvline(xx, color="0.6", ls=":", lw=0.8)
    c.set_xticks([0, 11.5, 23, 39.5, 56, 67.5, 79]); c.set_xticklabels(["-40", "HF | HE", "-17", "0", "17", "HE | HF", "40"], fontsize=9)
    c.set_xlabel("ring of towers along the beam"); c.set_ylabel(r"$E_T$ of the 72 towers of the ring [GeV]")
    c.set_title("our event, ring by ring", fontsize=10.5); c.legend(fontsize=8.5, loc="upper center")
    fig.tight_layout(); pdf.savefig(fig); plt.close(fig)
    Q["layer1"]["event"] = dict(before=float(before.sum() * LSB), after=float(after.sum() * LSB), largest_ring_after=float(after.max() * LSB), largest_ring=int(mp[np.argmax(after)]),
                                stats=J["mixed"]["layer1"])


# ---------------------------------------------------------------------------------------------------- page 4
def page_jet(pdf, J, L):
    N = J["mixed"]
    j = N["our_jet"]["jet"]
    fig = plt.figure(figsize=(14, 5.6))
    a = fig.add_axes([0.05, 0.12, 0.33, 0.78]); b = fig.add_axes([0.46, 0.12, 0.52, 0.78])
    W = np.array(j["window"]) * LSB
    a.grid(False)
    norm = LogNorm(0.4, 16.0, clip=True)
    cm = plt.get_cmap("viridis")
    for i in range(9):
        for k in range(9):
            v = W[i, k]
            if v <= 0:
                a.add_patch(plt.Rectangle((i - 0.5, k - 0.5), 1, 1, fc="0.95", ec="0.82", lw=0.4)); continue
            rgba = cm(norm(v))
            a.add_patch(plt.Rectangle((i - 0.5, k - 0.5), 1, 1, fc=rgba, ec="0.82", lw=0.4))
            lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
            a.text(i, k, f"{v:.1f}", ha="center", va="center", fontsize=8.5, color="black" if lum > 0.55 else "white", weight="bold")
    a.add_patch(plt.Rectangle((3.5, 3.5), 1, 1, fc="none", ec="#cc00cc", lw=2))
    mp0 = j["mp"]
    c0 = int(l1.col_of(mp0))
    a.set_xticks(range(9)); a.set_xticklabels([int(rl.mp_to_calo(l1.MP_OF_COL[c0 + d])) for d in range(-4, 5)], fontsize=9)
    a.set_yticks(range(9)); a.set_yticklabels([(j["iphi"] + d) % 72 for d in range(-4, 5)], fontsize=9)
    a.set_xlim(-0.5, 8.5); a.set_ylim(-0.5, 8.5)
    a.set_xlabel(r"tower ring along the beam ($i\eta$)"); a.set_ylabel(r"tower around the beam ($i\phi$)")
    a.set_title(f"our jet: seed {j['seed'] * LSB:.1f} GeV, 81 towers {j['raw'] * LSB:.1f} GeV", fontsize=10.5)
    ring = L["mixed"]["ring_sum"].astype(float) * LSB
    x = np.arange(80)
    b.bar(x, ring, color="0.75", width=0.9)
    fam = [q for q in N["jet_list"] if q["tag"] == "family" and abs(q["eta"]) > 3][:1]
    Q["jet"] = dict(ours_counts={k: j[k] for k in ("mp", "ieta", "iphi", "seed", "raw", "rings", "pu", "net", "hw")}, rings_gev=[float(v) for v in ring])
    for q, col, name in [(j, "#cc00cc", "our jet")] + [(q, C["intime"], "the forward jet of the family") for q in fam]:
        c = int(l1.col_of(q["mp"]))
        lo, hi = max(c - 4, 0), min(c + 4, 79)
        b.bar(x[lo:hi + 1], ring[lo:hi + 1], color=col, width=0.9, alpha=0.75)
        ytxt = ring[lo:hi + 1].max() + 6
        b.text(0.5 * (lo + hi), ytxt, f"{name}\nnine rings: {q['rings'] * LSB:.1f} GeV\n$\\times\\,9/72$ = {q['pu'] * LSB:.1f} GeV under its {q['raw'] * LSB:.1f}", ha="center", va="bottom", fontsize=9, color=col)
        Q["jet"][name] = dict(rings=q["rings"] * LSB, pu=q["pu"] * LSB, raw=q["raw"] * LSB, net=q["net"] * LSB, mp=q["mp"])
    for xx in (11.5, 39.5, 67.5):
        b.axvline(xx, color="0.6", ls=":", lw=0.8)
    b.set_xticks([0, 11.5, 23, 39.5, 56, 67.5, 79]); b.set_xticklabels(["-40", "HF | HE", "-17", "0", "17", "HE | HF", "40"], fontsize=9)
    b.set_ylim(0, ring.max() * 1.55)
    b.set_xlabel("ring of towers along the beam"); b.set_ylabel(r"$E_T$ of the 72 towers of the ring [GeV]")
    b.set_title("the pile-up estimate: what the same nine rings hold all around the beam", fontsize=10.5)
    pdf.savefig(fig); plt.close(fig)


# ---------------------------------------------------------------------------------------------------- page 5
def page_calibration(pdf, J):
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5.4))
    N = J["mixed"]
    net = np.arange(1, 260)
    rings = sorted({abs(j["mp"]) for j in N["jet_list"]})
    Q["calibration"] = dict(curves={}, jets=[])
    for i, r in enumerate(rings):
        hw = rl.jet_calibration(net, np.full(len(net), r))[0]
        col = plt.get_cmap("viridis")(i / max(len(rings) - 1, 1) * 0.92)
        a.plot(net * LSB, hw * LSB, color=col, lw=1.4, label=f"ring {r}  ($|\\eta|$ = {abs(float(rl.tower_eta(int(rl.mp_to_calo(r))))):.2f})")
        Q["calibration"]["curves"][int(r)] = {str(g): float(hw[int(g / LSB) - 1] * LSB) for g in (10, 20, 34, 50, 100)}
        for j in N["jet_list"]:
            if abs(j["mp"]) == r:
                a.plot(j["net"] * LSB, j["hw"] * LSB, "o", color=col, mec="black", ms=7 if j["tag"] != "ours" else 11, zorder=5)
    oj = N["jet_list"][0]
    a.annotate(f"our jet: {oj['net'] * LSB:.1f} $\\to$ {oj['hw'] * LSB:.1f} GeV", (oj["net"] * LSB, oj["hw"] * LSB), (48, 62), fontsize=9.5, arrowprops=dict(arrowstyle="-", lw=0.7))
    a.plot([0, 130], [0, 130], color="0.5", ls="--", lw=0.8); a.text(104, 96, "no correction", fontsize=8.5, color="0.4", rotation=38)
    a.set_xlim(0, 130); a.set_ylim(0, 200)
    a.set_xlabel(r"$E_T$ left after the pile-up subtraction [GeV]"); a.set_ylabel(r"calibrated $E_T$ of the Level-1 jet [GeV]")
    a.set_title(r"the table: $E_T \times$ multiplier / 512 + addend", fontsize=10.5); a.legend(fontsize=8, loc="upper left", ncol=2)
    for s, mk, fc in (("signal", "o", "none"), ("mixed", "o", None)):
        for j in J[s]["jet_list"]:
            if j["true_pt"]:
                col = "#cc00cc" if j["tag"] == "ours" else "black"
                b.plot(j["true_pt"], j["hw"] * LSB, mk, color=col, mfc=col if fc is None else "none", ms=9)
                Q["calibration"]["jets"].append(dict(sample=s, tag=j["tag"], true=j["true_pt"], l1=j["hw"] * LSB, ratio=j["hw"] * LSB / j["true_pt"], eta=j["eta"]))
                if s == "mixed":
                    left = j["true_pt"] < 45
                    b.text(j["true_pt"] + (-1.8 if left else 1.8), j["hw"] * LSB + (3.5 if left else -5.0), f"$\\eta$ = {j['eta']:+.1f}", fontsize=8, color=col, ha="right" if left else "left")
    b.plot([0, 120], [0, 120], color="0.5", ls="--", lw=0.8)
    for thr in (60, 90):
        b.axhline(thr, color=C["signal"], lw=0.9); b.text(119, thr + 1.5, f"L1_SingleJet{thr}", fontsize=8.5, color=C["signal"], ha="right")
    b.plot([], [], "o", color="black", mfc="none", ms=9, label="the family alone"); b.plot([], [], "o", color="black", ms=9, label="with sixteen crossings")
    b.plot([], [], "o", color="#cc00cc", ms=9, label="our jet")
    b.set_xlim(20, 120); b.set_ylim(0, 120)
    b.set_xlabel(r"true jet of chapter 7, $p_T$ [GeV]"); b.set_ylabel(r"Level-1 jet matched to it, $E_T$ [GeV]")
    b.set_title("six true jets of the family and their Level-1 jets", fontsize=10.5); b.legend(fontsize=8.5, loc="upper left", bbox_to_anchor=(0.0, 0.72))
    fig.tight_layout(); pdf.savefig(fig); plt.close(fig)


# ---------------------------------------------------------------------------------------------------- page 6
def kind_of(a):
    ts = {o["type"] for o in a["objects"].values()}
    return "muon" if any(t.startswith("MU") for t in ts) else "e/gamma" if "EG" in ts else "tau" if "TAU" in ts else "anomaly" if {"CICADA", "AXO"} & ts \
        else "jets and sums" if ts else "no object"


def page_menu(pdf, J):
    a_ = types.SimpleNamespace(digis=HERE.parent.parent / "DIGI" / "digis_mixed.npz", sample="mixed", seed_gev=rl.L2["jetSeedThreshold"], no_pus=False, no_calib=False,
                               no_layer1=False, no_prime=False)
    N, R = l1.run(a_)
    _, ev = l1.global_trigger(R["J"], N["sums"], N["muons"])
    menu = rl.Menu()
    kinds = ["jets and sums", "muon", "e/gamma", "tau", "anomaly", "no object"]
    cnt = {k: [0, 0, 0] for k in kinds}
    for al in menu.algos:
        v, _ = menu.evaluate(al, ev)
        cnt[kind_of(al)][0 if v is True else 1 if v is False else 2] += 1
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5.4), gridspec_kw=dict(width_ratios=[1, 1.25]))
    y = np.arange(len(kinds))[::-1]
    left = np.zeros(len(kinds))
    for i, (lab, col) in enumerate((("fire", "#2a9d2a"), ("do not", "#cc3333"), ("not evaluated (object not built)", "0.7"))):
        v = np.array([cnt[k][i] for k in kinds], float)
        a.barh(y, v, left=left, color=col, label=lab)
        for yy, l0, vv in zip(y, left, v):
            if vv >= 4:
                a.text(l0 + vv / 2, yy, f"{int(vv)}", ha="center", va="center", fontsize=9, color="white" if i < 2 else "black")
        left += v
    a.set_yticks(y); a.set_yticklabels(kinds); a.set_xlabel("algorithms of the menu")
    tot = [sum(cnt[k][i] for k in kinds) for i in range(3)]
    a.set_title(f"465 algorithms: {tot[0]} fire, {tot[1]} do not, {tot[2]} not evaluated", fontsize=10.5); a.legend(fontsize=8.5, loc="lower right"); a.grid(axis="y", alpha=0)
    lad = sorted({r["threshold"] for r in N["ladder"]})
    b.grid(False)
    rows = [("signal", 2.0), ("intime", 1.0), ("mixed", 0.0)]
    Q["menu"] = dict(kinds={k: dict(fire=cnt[k][0], no=cnt[k][1], not_evaluated=cnt[k][2]) for k in kinds}, total=dict(fire=tot[0], no=tot[1], not_evaluated=tot[2]), ladder={})
    for s, yy in rows:
        et = J[s]["our_jet"]["jet"]["hw"] * LSB
        b.plot([0, 215], [yy, yy], color="0.3", lw=0.8)
        for t in lad:
            ok = et >= t
            b.plot([t, t], [yy - 0.13, yy + 0.13], color="#2a9d2a" if ok else "#cc3333", lw=2.4)
            if t in (8, 35, 60, 90, 120, 160, 200) or (t in (140, 180)):
                b.text(t, yy - 0.19, f"{t:g}", ha="center", va="top", fontsize=8, color="#2a9d2a" if ok else "#cc3333")
        b.plot(et, yy + 0.2, "v", color="#cc00cc", ms=10)
        b.text(et, yy + 0.3, f"{et:.1f} GeV", ha="center", va="bottom", fontsize=9.5, color="#cc00cc")
        nxt = min(t for t in lad if t > et); prv = max(t for t in lad if t <= et)
        b.text(218, yy, f"{SLAB[s]}\npasses {prv:g} by {et - prv:.1f}, misses {nxt:g} by {nxt - et:.1f}", fontsize=8.8, va="center")
        Q["menu"]["ladder"][s] = dict(et=et, passes=prv, by=et - prv, misses=nxt, short=nxt - et)
    b.set_xlim(-5, 330); b.set_ylim(-0.6, 2.75); b.set_yticks([]); b.set_xticks([0, 50, 100, 150, 200])
    for sp in ("top", "right", "left"):
        b.spines[sp].set_visible(False)
    b.set_xlabel(r"threshold of the single-jet algorithms [GeV]", loc="left")
    b.set_title("the single-jet ladder and our jet (green: reached)", fontsize=10.5)
    fig.tight_layout(); pdf.savefig(fig); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-o", "--output", type=Path, default=HERE / "theory_L1T.pdf")
    a = ap.parse_args()
    J, L, V, G, D = load()
    with PdfPages(a.output) as pdf:
        page_filter(pdf, J, V, D)
        page_primitives(pdf, J, L)
        page_layer1(pdf, J, L)
        page_jet(pdf, J, L)
        page_calibration(pdf, J)
        page_menu(pdf, J)
    (HERE / "plot_theory_L1T.json").write_text(json.dumps(l1.to_jsonable(Q), indent=1))

    def show(d, ind=0):
        for k, v in d.items():
            if isinstance(v, dict) and any(isinstance(x, (dict, list)) for x in v.values()):
                print(" " * ind + f"{k}:"); show(v, ind + 2)
            elif isinstance(v, list) and v and isinstance(v[0], dict):
                print(" " * ind + f"{k}:")
                for x in v:
                    print(" " * (ind + 2) + ", ".join(f"{a_}={b_:.3g}" if isinstance(b_, float) else f"{a_}={b_}" for a_, b_ in x.items()))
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
