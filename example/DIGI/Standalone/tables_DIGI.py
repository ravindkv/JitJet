#!/usr/bin/env python3
"""The tables of chapter 11 and the record of the stop.

Reads what standalone_DIGI.py wrote for the three samples (the family alone, with its own bunch crossing, with all
sixteen: standalone_DIGI_{signal,intime,mixed}.json and ../digis_mixed.npz), the release-only numbers of
validate_DIGI.py and the hits of chapter 10 (add_hits_SIM.json), and writes

  digi_ledger.tex / .txt     the tables of the chapter as LaTeX macros and as text
  tables_DIGI.json           every number of those tables
  ../event_DIGI.lhe          the record of chapter 10 followed by the tables of this stop: a summary and one row
                             per calorimeter channel in the circle of our jet, with its ten samples

  python3 tables_DIGI.py          # a second
  python3 tables_DIGI.py -v       # prints the text tables

Dependencies: numpy; ../../SIM/Standalone/standalone_SIM.py.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

import release_DIGI as rel
import standalone_DIGI as dg

HERE = Path(__file__).resolve().parent
sim = dg.sim
O = ["signal", "intime", "early", "late"]            # the order of the columns
SAMPLES = ["signal", "intime", "mixed"]


def th(x, nd=0):
    """1234567 -> 1\\,234\\,567"""
    s = f"{x:,.{nd}f}"
    return s.replace(",", "\\,")


def tt(x, nd=0):
    return f"{x:,.{nd}f}"


def load():
    J = {s: json.loads((HERE / f"standalone_DIGI_{s}.json").read_text()) for s in SAMPLES}
    V = json.loads((HERE / "validate_DIGI.json").read_text())
    A = json.loads((dg.SIMDIR / "add_hits_SIM.json").read_text())
    return J, V, A


def numbers(J, V, A):
    M, S = J["mixed"], J["signal"]
    t, ts = M["tracker"], S["tracker"]
    N = {}
    N["tracker"] = {k: dict(offered=t[k]["offered_all"], window=t[k]["in_window_all"], digis=t[k]["digis"], link=t[k]["link"], noise=t[k]["noise"],
                            per_hit=ts[k]["per_hit_signal"], window_by=t[k]["in_window"], offered_by=t[k]["offered"]) for k in ("PXB", "PXF", "TIB", "TID", "TOB", "TEC")}
    for grp in ("pixels", "strips"):
        N["tracker"][grp] = dict(offered=t[grp]["offered"], window=t[grp]["in_window"], digis=t[grp]["digis"], link=t[grp]["link"], noise=t[grp]["noise"],
                                 per_hit=ts[grp]["link"]["signal"] / max(ts[grp]["in_window_by"]["signal"], 1))
    N["tracker"]["total"] = dict(offered=t["total"]["offered"], window=t["total"]["in_window"], digis=t["total"]["digis"], link=t["total"]["link"], noise=t["total"]["noise"],
                                 per_hit=ts["total"]["link"]["signal"] / max(sum(ts[k]["in_window"]["signal"] for k in ("PXB", "PXF", "TIB", "TID", "TOB", "TEC")), 1))
    N["oot_share_offered"] = 1.0 - (sum(t[k]["offered"]["signal"] + t[k]["offered"]["intime"] for k in ("PXB", "PXF", "TIB", "TID", "TOB", "TEC")) / t["total"]["offered"])
    N["signal_share"] = t["total"]["link"]["signal"] / t["total"]["digis"]
    N["strip_early_share"] = t["strips"]["link"]["early"] / t["strips"]["digis"]
    N["pix_per_offered"] = t["pixels"]["digis"] / t["pixels"]["offered"]
    N["strip_per_offered"] = t["strips"]["digis"] / t["strips"]["offered"]
    N["samples"] = {}
    for s in SAMPLES:
        j = J[s]
        N["samples"][s] = dict(collisions=j["mix"]["collisions"], trk_hits=j["mix"]["trk_hits"], cal_hits=j["mix"]["cal_hits"],
                               **{k: j["tracker"][k]["digis"] for k in ("PXB", "PXF", "TIB", "TID", "TOB", "TEC")},
                               tracker=j["tracker"]["total"]["digis"], tracker_family=j["tracker"]["total"]["link"]["signal"], tracker_noise=j["tracker"]["total"]["noise"],
                               EB=j["ecal"]["EB"]["frames"], EE=j["ecal"]["EE"]["frames"], ES=j["es"]["frames"], HB=j["hcal"]["HB"]["frames"], HE=j["hcal"]["HE"]["frames"], HF=j["hf"]["frames"],
                               EB_full=j["ecal"]["EB"]["towers_full"], EE_full=j["ecal"]["EE"]["towers_full"], EB_tp=j["ecal"]["EB"]["tp_n"], EB_tp_sum=j["ecal"]["EB"]["tp_sum"],
                               EE_tp=j["ecal"]["EE"]["tp_n"], EE_tp_sum=j["ecal"]["EE"]["tp_sum"],
                               e_written_ecal=j["ecal"]["EB"]["e_written"] + j["ecal"]["EE"]["e_written"], e_written_hcal=j["hcal"]["HB"]["e_written"] + j["hcal"]["HE"]["e_written"],
                               all=j["totals"]["digis"], jet=j["jet"]["rows"], jet_ecal=j["jet"]["ecal"], jet_hcal=j["jet"]["hcal"])
    N["ecal"], N["hcal"], N["hf"], N["es"] = M["ecal"], M["hcal"], M["hf"], M["es"]
    N["ecal_signal"], N["hcal_signal"] = S["ecal"], S["hcal"]
    N["jet"] = M["jet"]
    N["jet_signal"] = S["jet"]
    N["sim_circle"] = A["circle_ledger"]
    N["sim_jet"] = A["jet"]
    N["validate"] = V
    j = M["jet"]
    crowd_in = sum(j[g]["et_in"][i] for g in ("ecal", "hcal") for i in (1, 2, 3))
    crowd_rd = sum(j[g]["et_read"][i] for g in ("ecal", "hcal") for i in (1, 2, 3))
    fam_in = j["ecal"]["et_in"][0] + j["hcal"]["et_in"][0]
    fam_rd = j["ecal"]["et_read"][0] + j["hcal"]["et_read"][0]
    N["takeaway"] = dict(received=j["rows"]["pt_received"][-1], read=j["rows"]["pt_read"][-1], frames=j["rows"]["pt_frames"], written=j["rows"]["pt_written"],
                         crowd_in=crowd_in, crowd_read=crowd_rd, family_in=fam_in, family_read=fam_rd,
                         family_lost_zs=j["ecal"]["et_lost_signal"] + j["hcal"]["et_lost_signal"])
    return N


# ------------------------------------------------------------------------------------------------ LaTeX
def latex(N) -> str:
    L = ["% written by example/DIGI/Standalone/tables_DIGI.py: do not edit"]
    t = N["tracker"]
    lay = {"PXB": "4 layers", "PXF": r"$2\times3$ disks", "TIB": "4 layers", "TID": r"$2\times3$ disks", "TOB": "6 layers", "TEC": r"$2\times9$ disks"}
    b = []
    for k in ("PXB", "PXF", "TIB", "TID", "TOB", "TEC", "pixels", "strips", "total"):
        r = t[k]
        if k == "pixels":
            b.append("\\midrule")
        name = {"pixels": "pixels", "strips": "strips", "total": "tracker"}.get(k, k)
        b.append(f"{name} & {lay.get(k, '')} & {th(r['offered'])} & {th(r['window'])} & {th(r['link']['signal'])} & {th(r['link']['intime'])} & {th(r['link']['early'])} & "
                 f"{th(r['link']['late'])} & {th(r['noise'])} & {th(r['digis'])} & {r['per_hit']:.2f} \\\\")
    L.append("\\newcommand{\\digiTrackerRows}{%\n" + "\n".join(b) + "}")

    def calo(names, src, e_key="e_in", r_key="e_read", nd=1):
        rows = []
        for k in names:
            r = src[k]
            ein, erd = r[e_key], r[r_key]
            rows.append(f"{k} & {th(r['cells'])} & {th(r['cells_hit_all'])} & " + " & ".join(th(ein[o], nd) for o in O) + " & " + " & ".join(("$" + ("+" if erd[o] >= 0 else "-") + th(abs(erd[o]), nd) + "$") for o in O)
                        + f" & {th(r['frames'])} \\\\")
        return "\n".join(rows)
    L.append("\\newcommand{\\digiEcalRows}{%\n" + calo(("EB", "EE"), N["ecal"]) + "}")
    hf = dict(N["hf"]); hf["e_in"] = {o: v / 0.37 for o, v in N["hf"]["pe_in"].items()}; hf["e_read"] = {o: v / 0.37 for o, v in N["hf"]["pe_read"].items()}
    L.append("\\newcommand{\\digiHcalRows}{%\n" + calo(("HB", "HE"), N["hcal"]) + "\n" + calo(("HF",), {"HF": hf}, nd=0) + "}")
    # the ledger of the digis: three samples
    s = N["samples"]
    b = []
    b.append("pileup collisions & " + " & ".join(th(s[k]["collisions"]) for k in SAMPLES) + " \\\\")
    b.append("tracker hits offered & " + " & ".join(th(s[k]["trk_hits"]) for k in SAMPLES) + " \\\\")
    b.append("deposits in calorimeter cells offered & " + " & ".join(th(s[k]["cal_hits"]) for k in SAMPLES) + " \\\\\\midrule")
    for key, lab in (("PXB", "PXB pixels"), ("PXF", "PXF pixels"), ("TIB", "TIB strips"), ("TID", "TID strips"), ("TOB", "TOB strips"), ("TEC", "TEC strips")):
        b.append(f"{lab} & " + " & ".join(th(s[k][key]) for k in SAMPLES) + " \\\\")
    b.append("\\quad tracker digis & " + " & ".join(th(s[k]["tracker"]) for k in SAMPLES) + " \\\\")
    b.append("\\quad of them linked to the family & " + " & ".join(th(s[k]["tracker_family"]) for k in SAMPLES) + " \\\\")
    b.append("\\quad of them noise & " + " & ".join(th(s[k]["tracker_noise"]) for k in SAMPLES) + " \\\\\\midrule")
    b.append("EB trigger towers above zero / read in full & " + " & ".join(f"{s[k]['EB_tp']} / {s[k]['EB_full']}" for k in SAMPLES) + " \\\\")
    for key, lab in (("EB", "EB frames written, of $61\\,200$"), ("EE", f"EE frames written, of ${th(N['ecal']['EE']['cells'])}$"), ("ES", f"ES strips written, of ${th(N['es']['strips'])}$"),
                     ("HB", "HB frames kept, of $9\\,072$"), ("HE", "HE frames kept, of $6\\,768$"), ("HF", "HF frames (all are written)")):
        b.append(f"{lab} & " + " & ".join(th(s[k][key]) for k in SAMPLES) + " \\\\")
    b.append("\\midrule all digis & " + " & ".join(th(s[k]["all"]) for k in SAMPLES) + " \\\\")
    b.append("energy in the written ECAL frames [GeV] & " + " & ".join(th(s[k]["e_written_ecal"]) for k in SAMPLES) + " \\\\")
    b.append("energy in the kept HB, HE frames [GeV] & " + " & ".join(th(s[k]["e_written_hcal"]) for k in SAMPLES) + " \\\\")
    L.append("\\newcommand{\\digiLedgerRows}{%\n" + "\n".join(b) + "}")
    # the circle of our jet
    j = N["jet"]
    b = []
    lab = {"signal": "the family", "intime": "in-time crowd, \\bx 0", "early": "early crowd, \\bx $-12\\ldots-1$", "late": "late crowd, \\bx $+1\\ldots+3$"}
    idx = {o: dg.ORIGINS.index(o) for o in O}
    for o in O:
        i = idx[o]
        ei, er, hi, hr = j["ecal"]["et_in"][i], j["ecal"]["et_read"][i], j["hcal"]["et_in"][i], j["hcal"]["et_read"][i]
        b.append(f"{lab[o]} & {ei:.1f} & ${er:+.1f}$ & {hi:.1f} & ${hr:+.1f}$ & {ei + hi:.1f} & ${er + hr:+.1f}$ \\\\")
    ei, er, hi, hr = (sum(j[g][k]) for g, k in (("ecal", "et_in"), ("ecal", "et_read"), ("hcal", "et_in"), ("hcal", "et_read")))
    b.append(f"\\midrule sum & {ei:.1f} & ${er:+.1f}$ & {hi:.1f} & ${hr:+.1f}$ & {ei + hi:.1f} & ${er + hr:+.1f}$ \\\\")
    b.append(f"with noise and rounding, every channel & & {j['ecal']['et_all']:.1f} & & {j['hcal']['et_all']:.1f} & & {j['ecal']['et_all'] + j['hcal']['et_all']:.1f} \\\\")
    b.append(f"in the frames that are written & & {j['ecal']['et_written']:.1f} & & {j['hcal']['et_written']:.1f} & & {j['ecal']['et_written'] + j['hcal']['et_written']:.1f} \\\\")
    b.append(f"channels in the circle / written & \\multicolumn{{2}}{{r}}{{{th(j['ecal']['cells'])} / {j['ecal']['written']}}} & \\multicolumn{{2}}{{r}}{{{j['hcal']['cells']} / {j['hcal']['written']}}} & & \\\\")
    L.append("\\newcommand{\\digiCircleRows}{%\n" + "\n".join(b) + "}")
    # the ledger of our jet
    rw = j["rows"]
    sc = {r["origin"]: r for r in N["sim_circle"]}
    b = []
    b.append(f"\\ledgerrow{{the photograph, \\akfour jet [0] (chapter 7)}}{{{N['sim_jet']['pt']:.2f}}}{{{N['sim_jet']['m']:.2f}}}{{{N['sim_jet']['n']}}}{{--}}")
    b.append(f"\\ledgerrow{{what the cells of its circle received from the family (chapter 10)}}{{{sc['signal']['pt']:.2f}}}{{--}}{{{th(sc['signal']['cells'])}}}{{--}}")
    b.append(f"\\ledgerrow{{\\quad from the family and all sixteen crossings (chapter 10)}}{{{sc['late']['pt']:.2f}}}{{--}}{{{th(sc['late']['cells'])}}}{{$+{sc['late']['pt'] - sc['signal']['pt']:.2f}$}}")
    prev = sc["late"]["pt"]
    labs = ["read back by the electronics: the family", "\\quad with the in-time crowd", "\\quad with the early crowd, $\\bx=-12\\ldots-1$", "\\quad with the late crowd, $\\bx=+1\\ldots+3$"]
    for i, (lb, v) in enumerate(zip(labs, rw["pt_read"])):         # the first row starts a new count: no difference
        b.append(f"\\ledgerrow{{{lb}}}{{{v:.2f}}}{{--}}{{--}}{{" + ("--" if i == 0 else f"${v - prev:+.2f}$") + "}")
        prev = v
    nch = j["ecal"]["cells"] + j["hcal"]["cells"]
    b.append(f"\\ledgerrow{{\\quad with noise, pedestals and rounding to counts}}{{{rw['pt_frames']:.2f}}}{{--}}{{{th(nch)}}}{{${rw['pt_frames'] - prev:+.2f}$}}")
    b.append(f"\\ledgerrow{{the frames that are written}}{{{rw['pt_written']:.2f}}}{{--}}{{{j['ecal']['written'] + j['hcal']['written']}}}{{${rw['pt_written'] - rw['pt_frames']:+.2f}$}}")
    L.append("\\newcommand{\\digiJetRows}{%\n" + "\n".join(b) + "}")
    # the agreement table
    V = N["validate"]; C = V["cmssw"]
    S = N["samples"]
    t0 = N["tracker"]
    b = []
    b.append(f"pixels written per hit of the family & ${t0['pixels']['per_hit']:.2f}$ & -- & ${C['pix_per_hit']:.2f}$ \\\\")
    b.append(f"strips written per hit of the family & ${t0['strips']['per_hit']:.2f}$ & -- & ${C['strip_per_hit']:.2f}$ \\\\")
    b.append(f"noise strips written, family alone & ${th(S['signal']['tracker_noise'])}$ & ${th(V['strip_noise']['formula'])}$ & ${th(C['strip_noise'])}$ \\\\")
    b.append(f"weight of a strip hit of $\\bx=-1$ / $+1$ & -- & ${V['apv']['25']:.3f}$ / ${V['apv']['-25']:.3f}$ & the same file \\\\ \\midrule")
    b.append(f"tracker hits offered, family and crowd & ${th(t0['total']['offered'])}$ & -- & ${th(C['trk_hits_mixed'])}$ \\\\")
    b.append(f"\\quad out of time & ${100 * N['oot_share_offered']:.0f}\\,\\%$ & -- & ${100 * C['trk_oot_share']:.0f}\\,\\%$ \\\\")
    b.append(f"pixel digis per pixel hit offered & ${N['pix_per_offered']:.2f}$ & -- & ${C['pix_per_offered']:.2f}$ \\\\")
    b.append(f"strip digis per strip hit offered & ${N['strip_per_offered']:.2f}$ & -- & ${C['strip_per_offered']:.2f}$ \\\\")
    b.append(f"strip digis of early crossings & ${100 * N['strip_early_share']:.0f}\\,\\%$ & -- & ${100 * C['strip_early_share']:.0f}\\,\\%$ \\\\")
    b.append(f"strip digis of late crossings & ${th(t0['strips']['link']['late'])}$ & -- & ${th(C['strip_late'])}$ \\\\")
    b.append(f"family's share of the tracker digis & ${100 * N['signal_share']:.1f}\\,\\%$ & -- & ${100 * C['signal_share']:.1f}\\,\\%$ \\\\ \\midrule")
    b.append(f"ECAL primitive, weight of twelve early crossings & -- & ${V['EB_tp']['early']:+.3f}$ & ${C['tp_early']:+.3f}$ \\\\")
    b.append(f"\\quad of three late crossings & -- & ${V['EB_tp']['late']:+.3f}$ & ${C['tp_late']:+.3f}$ \\\\")
    b.append(f"\\quad a crowd equal in all sixteen & -- & ${V['EB_tp']['steady']:.3f}$ & ${C['tp_steady']:.3f}$ \\\\")
    b.append(f"EB frames written, family alone / with crowd & ${S['signal']['EB']}$ / ${th(S['mixed']['EB'])}$ & -- & ${C['eb_frames'][0]}$ / ${C['eb_frames'][1]}$ \\\\")
    b.append(f"EE frames written & ${S['signal']['EE']}$ / ${S['mixed']['EE']}$ & -- & ${C['ee_frames'][0]}$ / ${C['ee_frames'][1]}$ \\\\")
    b.append(f"EB towers read in full & ${S['signal']['EB_full']}$ / ${S['mixed']['EB_full']}$ & -- & ${C['eb_full_towers'][0]}$ / ${C['eb_full_towers'][1]}$ \\\\")
    b.append(f"empty EB towers that send a primitive & -- & ${100 * V['tp_noise']['fraction']:.0f}\\,\\%$ & ${100 * C['tp_eb_noise']:.0f}\\,\\%$ \\\\ \\midrule")
    fr = V["hcal_slices"]
    b.append(f"HB, HE pulse in the slice of interest / the next & -- & ${fr[rel.HCAL_SOI]:.2f}$ / ${fr[rel.HCAL_SOI + 1]:.2f}$ & ${C['hcal_slices'][0]}$ / ${C['hcal_slices'][1]}$ \\\\")
    b.append(f"HB, HE frames kept, family alone / with crowd & ${th(S['signal']['HB'] + S['signal']['HE'])}$ / ${th(S['mixed']['HB'] + S['mixed']['HE'])}$ & ${th(V['hcal_noise']['total'])}$ (empty) & ${th(C['hbhe_kept'][0])}$ / ${th(C['hbhe_kept'][1])}$ \\\\")
    b.append(f"all digis, family alone / with crowd & ${th(S['signal']['all'])}$ / ${th(S['mixed']['all'])}$ & -- & ${th(C['digis'][0])}$ / ${th(C['digis'][1])}$ \\\\")
    L.append("\\newcommand{\\digiNumbersRows}{%\n" + "\n".join(b) + "}")
    # the chain picture
    L.append(f"\\newcommand{{\\digiChainHits}}{{{th(t0['total']['offered'])} tracker hits\\\\{th(N['samples']['mixed']['cal_hits'])} cell deposits}}")
    L.append(f"\\newcommand{{\\digiChainDigis}}{{{th(S['mixed']['tracker'])} pixels and strips\\\\{th(S['mixed']['EB'] + S['mixed']['EE'])} crystals, {th(S['mixed']['HB'] + S['mixed']['HE'])} tiles}}")
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------------------------------------ text
def text(N) -> str:
    out = []
    t = N["tracker"]
    out.append("== the tracker, family and crowd: hits offered, inside the time window, digis by link ==")
    out.append(f"{'':8s} {'offered':>10s} {'in window':>10s} {'family':>8s} {'in time':>9s} {'early':>8s} {'late':>7s} {'noise':>7s} {'digis':>9s} {'per hit':>8s}")
    for k in ("PXB", "PXF", "TIB", "TID", "TOB", "TEC", "pixels", "strips", "total"):
        r = t[k]
        out.append(f"{k:8s} {tt(r['offered']):>10s} {tt(r['window']):>10s} {tt(r['link']['signal']):>8s} {tt(r['link']['intime']):>9s} {tt(r['link']['early']):>8s} {tt(r['link']['late']):>7s}"
                   f" {tt(r['noise']):>7s} {tt(r['digis']):>9s} {r['per_hit']:8.2f}")
    out.append("")
    out.append("== the calorimeters, family and crowd: energy received and read back by origin [GeV; HF: GeV at 0.37 p.e. per GeV] ==")
    out.append(f"{'':4s} {'cells':>7s} {'hit':>7s} | received: {'family':>8s} {'in time':>9s} {'early':>9s} {'late':>9s} | read back: {'family':>8s} {'in time':>9s} {'early':>9s} {'late':>9s} | {'frames':>7s}")
    for k, r in list(N["ecal"].items()) + list(N["hcal"].items()):
        out.append(f"{k:4s} {tt(r['cells']):>7s} {tt(r['cells_hit_all']):>7s} |           " + " ".join(f"{tt(r['e_in'][o], 1):>9s}" for o in O) + " |            "
                   + " ".join(f"{r['e_read'][o]:>+9.1f}" for o in O) + f" | {tt(r['frames']):>7s}")
    r = N["hf"]
    out.append(f"{'HF':4s} {tt(r['cells']):>7s} {tt(r['cells_hit_all']):>7s} |           " + " ".join(f"{tt(r['pe_in'][o] / 0.37, 0):>9s}" for o in O) + " |            "
               + " ".join(f"{r['pe_read'][o] / 0.37:>+9.0f}" for o in O) + f" | {tt(r['frames']):>7s}")
    out.append("")
    out.append("== the ledger of the digis: the family alone, with its own bunch crossing, with all sixteen ==")
    s = N["samples"]
    for key in ("collisions", "trk_hits", "cal_hits", "PXB", "PXF", "TIB", "TID", "TOB", "TEC", "tracker", "tracker_family", "tracker_noise", "EB_tp", "EB_full", "EB", "EE", "ES", "HB", "HE", "HF", "all"):
        out.append(f"{key:16s} " + " ".join(f"{tt(s[k][key]):>12s}" for k in SAMPLES))
    out.append("")
    j = N["jet"]
    out.append(f"== the circle of our jet, Delta R < 0.4 around ({j['eta']:.2f}, {j['phi']:.2f}): transverse energy received / read back [GeV] ==")
    for o in O:
        i = dg.ORIGINS.index(o)
        out.append(f"{o:8s} crystals {j['ecal']['et_in'][i]:7.1f} / {j['ecal']['et_read'][i]:+7.1f}   HB, HE {j['hcal']['et_in'][i]:7.1f} / {j['hcal']['et_read'][i]:+7.1f}")
    out.append(f"with noise, every channel: crystals {j['ecal']['et_all']:.1f}, HB, HE {j['hcal']['et_all']:.1f}; written frames: {j['ecal']['et_written']:.1f}, {j['hcal']['et_written']:.1f}")
    rw = j["rows"]
    out.append("vector pT, cumulative (family, + in time, + early, + late): received " + " / ".join(f"{v:.2f}" for v in rw["pt_received"]) + "; read back " + " / ".join(f"{v:.2f}" for v in rw["pt_read"]))
    out.append(f"with noise {rw['pt_frames']:.2f}; written frames {rw['pt_written']:.2f}")
    k = N["takeaway"]
    out.append(f"take away: the circle received {k['received']:.0f} GeV and the electronics read back {k['read']:.0f}; of the crowd's {k['crowd_in']:.0f} GeV (scalar) they read {k['crowd_read']:.0f};"
               f" of the family's {k['family_in']:.1f} they read {k['family_read']:.1f}, and {k['family_lost_zs']:.1f} of that sits in frames not written")
    return "\n".join(out) + "\n"


def record_tables(N, D) -> str:
    L = []
    hdr = "Standalone Digi Summary  (standalone_DIGI.py, seed 1: the family, with its own bunch crossing, with all sixteen)"
    L.append(f" --------  {hdr}  ----------")
    L += [" " + x for x in text(N).splitlines()]
    L.append(f" --------  End {hdr}  ----------")
    L.append("")
    hdr = ("Standalone Digi Jet Listing  (every calorimeter channel written in the circle of our jet, family with crowd: detector, eta, phi; GeV received from "
           "family / in time / early / late; the ten samples [ECAL: counts, pedestal 200; HB, HE: QIE11 codes]; GeV read back)")
    L.append(f" --------  {hdr}  ----------")
    eta0, phi0 = N["jet"]["eta"], N["jet"]["phi"]
    n = 0
    for nm, wk, sk in (("EB", "written", "adc"), ("EE", "written", "adc"), ("HB", "kept", "qie"), ("HE", "kept", "qie")):
        det, x, y, z = sim.cell_position(D[f"{nm}_code"])
        r = np.hypot(x, y)
        eta, phi = np.arcsinh(z / np.maximum(r, 1e-9)), np.arctan2(y, x)
        inc = ((eta - eta0) ** 2 + ((phi - phi0 + math.pi) % (2 * math.pi) - math.pi) ** 2 < dg.R_JET ** 2) & D[f"{nm}_{wk}"]
        for i in np.flatnonzero(inc):
            e = D[f"{nm}_e_in"][i]
            n += 1
            L.append(f" {n:5d} {nm} {eta[i]:7.3f} {phi[i]:7.3f}  " + " ".join(f"{e[dg.ORIGINS.index(o)]:8.3f}" for o in O) + "   "
                     + " ".join(f"{int(v):4d}" for v in D[f"{nm}_{sk}"][i]) + f"   {D[f'{nm}_e_read'][i]:8.3f}")
    L.append(f" --------  End {hdr}  ----------")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-i", "--input", type=Path, default=HERE.parent.parent / "SIM" / "event_SIM.lhe")
    ap.add_argument("-o", "--output", type=Path, default=HERE.parent / "event_DIGI.lhe")
    ap.add_argument("--tables", type=Path, default=HERE / "digi_ledger")
    ap.add_argument("-v", "--verbose", action="count", default=0)
    a = ap.parse_args()
    J, V, A = load()
    N = numbers(J, V, A)
    a.tables.with_suffix(".tex").write_text(latex(N))
    txt = text(N)
    a.tables.with_suffix(".txt").write_text(txt)
    (HERE / "tables_DIGI.json").write_text(json.dumps(dg.to_jsonable(N), indent=1))
    D = dict(np.load(HERE.parent / "digis_mixed.npz"))
    rec = a.input.read_text()
    if not rec.endswith("\n"):
        rec += "\n"
    a.output.write_text(rec + "\n" + record_tables(N, D))
    print(txt if a.verbose else f"tables_DIGI: {a.output} written; {N['samples']['mixed']['all']:,} digis in the mixed event")


if __name__ == "__main__":
    main()
