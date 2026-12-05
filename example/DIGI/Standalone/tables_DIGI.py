#!/usr/bin/env python3
"""The tables of chapter 11 and the record of the stop (the event as the front ends hold it; what is written after
the first checkpoint has said yes is tabulated in ../../L1T/Standalone).

Reads what standalone_DIGI.py wrote for the three samples (the family alone, with its own bunch crossing, with all
sixteen: standalone_DIGI_{signal,intime,mixed}.json and ../digis_mixed.npz), the release-only numbers of
validate_DIGI.py and the hits of chapter 10 (add_hits_SIM.json), and writes

  digi_ledger.tex / .txt     the tables of the chapter as LaTeX macros and as text
  tables_DIGI.json           every number of those tables
  ../event_DIGI.lhe          the record of chapter 10 followed by the tables of this stop: a summary and one row
                             per calorimeter channel with a clear pulse in the circle of our jet, with its ten samples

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
    N["tracker"] = {}
    for k in ("PXB", "PXF"):
        N["tracker"][k] = dict(offered=t[k]["offered_all"], window=t[k]["in_window_all"], charged=None, digis=t[k]["digis"], by=t[k]["link"], per_hit=ts[k]["per_hit_signal"])
    for k in ("TIB", "TID", "TOB", "TEC"):
        N["tracker"][k] = dict(offered=t[k]["offered_all"], window=t[k]["in_window_all"], charged=t[k]["charged"], digis=t[k]["clear"], by=t[k]["clear_by"], per_hit=ts[k]["clear_per_hit_signal"],
                               sigma=t[k]["sigma_adc"])
    N["tracker"]["pixels"] = dict(offered=t["pixels"]["offered"], window=t["pixels"]["in_window"], charged=None, digis=t["pixels"]["digis"], by=t["pixels"]["link"],
                                  per_hit=ts["pixels"]["link"]["signal"] / max(ts["pixels"]["in_window_by"]["signal"], 1))
    N["tracker"]["strips"] = dict(offered=t["strips"]["offered"], window=t["strips"]["in_window"], charged=t["strips"]["charged"], digis=t["strips"]["clear"], by=t["strips"]["clear_by"],
                                  per_hit=ts["strips"]["clear_by"]["signal"] / max(ts["strips"]["in_window_by"]["signal"], 1),
                                  charged_per_hit=ts["strips"]["charged_by"]["signal"] / max(ts["strips"]["in_window_by"]["signal"], 1))
    tot_by = {o: t["pixels"]["link"][o] + t["strips"]["clear_by"][o] for o in O}
    N["tracker"]["total"] = dict(offered=t["total"]["offered"], window=t["total"]["in_window"], charged=None, digis=t["pixels"]["digis"] + t["strips"]["clear"], by=tot_by,
                                 per_hit=(ts["pixels"]["link"]["signal"] + ts["strips"]["clear_by"]["signal"]) / max(ts["pixels"]["in_window_by"]["signal"] + ts["strips"]["in_window_by"]["signal"], 1))
    N["oot_share_offered"] = 1.0 - (sum(t[k]["offered"]["signal"] + t[k]["offered"]["intime"] for k in ("PXB", "PXF", "TIB", "TID", "TOB", "TEC")) / t["total"]["offered"])
    N["signal_share"] = tot_by["signal"] / N["tracker"]["total"]["digis"]
    N["strip_early_share"] = t["strips"]["clear_by"]["early"] / t["strips"]["clear"]
    N["pix_per_offered"] = t["pixels"]["digis"] / t["pixels"]["offered"]
    N["strip_per_offered"] = t["strips"]["clear"] / t["strips"]["offered"]
    N["window_share"] = t["total"]["in_window"] / t["total"]["offered"]
    N["samples"] = {}
    for s in SAMPLES:
        j = J[s]
        N["samples"][s] = dict(collisions=j["mix"]["collisions"], trk_hits=j["mix"]["trk_hits"], cal_hits=j["mix"]["cal_hits"], mu_hits=j["mix"]["mu_hits"],
                               PXB=j["tracker"]["PXB"]["digis"], PXF=j["tracker"]["PXF"]["digis"], pixels=j["tracker"]["pixels"]["digis"],
                               pixels_family=j["tracker"]["pixels"]["link"]["signal"],
                               strips_charged=j["tracker"]["strips"]["charged"], strips_clear=j["tracker"]["strips"]["clear"],
                               strips_clear_family=j["tracker"]["strips"]["clear_by"]["signal"],
                               free_two=j["tracker"]["strips"]["free_above_two"], free_five=j["tracker"]["strips"]["free_above_five"],
                               EB=j["ecal"]["EB"]["frames"], EE=j["ecal"]["EE"]["frames"], ES=j["es"]["frames"], HB=j["hcal"]["HB"]["frames"], HE=j["hcal"]["HE"]["frames"], HF=j["hf"]["frames"],
                               EB_vis=j["ecal"]["EB"]["frames_visible"], EE_vis=j["ecal"]["EE"]["frames_visible"], ES_vis=j["es"]["frames_visible"],
                               HB_vis=j["hcal"]["HB"]["frames_visible"], HE_vis=j["hcal"]["HE"]["frames_visible"], HF_vis=j["hf"]["frames_visible"],
                               HB_vis_empty=j["hcal"]["HB"]["frames_visible_empty"], HE_vis_empty=j["hcal"]["HE"]["frames_visible_empty"],
                               calo_frames=j["totals"]["calo_frames"], in_file=j["totals"]["in_file"],
                               visible=j["tracker"]["pixels"]["digis"] + j["tracker"]["strips"]["clear"] + j["muon"]["total"]["digis"]
                               + sum(j[a][b]["frames_visible"] for a, b in (("ecal", "EB"), ("ecal", "EE"), ("hcal", "HB"), ("hcal", "HE"))) + j["es"]["frames_visible"] + j["hf"]["frames_visible"],
                               e_soi_ecal=sum(j["ecal"][d]["e_soi"][o] for d in ("EB",) for o in O), e_read_hcal=j["hcal"]["HB"]["e_read_all"] + j["hcal"]["HE"]["e_read_all"],
                               jet=j["jet"]["rows"], jet_ecal=j["jet"]["ecal"], jet_hcal=j["jet"]["hcal"],
                               muon=j["muon"]["total"]["digis"],
                               DT=j["muon"]["DT"]["digis"], CSC=j["muon"]["CSC"]["strips"], CSCwire=j["muon"]["CSCwire"]["digis"], RPC=j["muon"]["RPC"]["digis"], GEM=j["muon"]["GEM"]["digis"])
    N["ecal"], N["hcal"], N["hf"], N["es"] = M["ecal"], M["hcal"], M["hf"], M["es"]
    N["ecal_signal"], N["hcal_signal"], N["es_signal"] = S["ecal"], S["hcal"], S["es"]
    N["jet"] = M["jet"]
    N["muon"] = {s: J[s]["muon"] for s in SAMPLES}
    N["examples"] = {s: J[s]["examples"] for s in SAMPLES}
    N["jet_signal"] = S["jet"]
    N["sim_circle"] = A["circle_ledger"]
    N["sim_jet"] = A["jet"]
    N["validate"] = V
    j = M["jet"]
    crowd_in = sum(j[g]["et_in"][i] for g in ("ecal", "hcal") for i in (1, 2, 3))
    crowd_held = sum(j[g]["et_held"][i] for g in ("ecal", "hcal") for i in (1, 2, 3))
    fam_in = j["ecal"]["et_in"][0] + j["hcal"]["et_in"][0]
    fam_held = j["ecal"]["et_held"][0] + j["hcal"]["et_held"][0]
    N["takeaway"] = dict(received=j["rows"]["pt_received"][-1], received_family=j["rows"]["pt_received"][0], held=j["rows"]["pt_held"][-1], held_family=j["rows"]["pt_held"][0],
                         frames=j["rows"]["pt_frames"], crowd_in=crowd_in, crowd_held=crowd_held, family_in=fam_in, family_held=fam_held,
                         crowd_held_intime=j["ecal"]["et_held"][2] + j["hcal"]["et_held"][2], channels=j["ecal"]["cells"] + j["hcal"]["cells"],
                         visible=j["ecal"]["visible"] + j["hcal"]["visible"],
                         alone_held=S["jet"]["rows"]["pt_held"][-1], alone_frames=S["jet"]["rows"]["pt_frames"])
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
        b.append(f"{name} & {lay.get(k, '')} & {th(r['offered'])} & {th(r['window'])} & {th(r['charged']) if r['charged'] else '--'} & {th(r['by']['signal'])} & {th(r['by']['intime'])} & {th(r['by']['early'])} & "
                 f"{th(r['by']['late'])} & {th(r['digis'])} & {r['per_hit']:.2f} \\\\")
    L.append("\\newcommand{\\digiTrackerRows}{%\n" + "\n".join(b) + "}")

    def calo(names, src, e_key="e_in", r_key="e_read", nd=1):
        rows = []
        for k in names:
            r = src[k]
            ein, erd = r[e_key], r[r_key]
            rows.append(f"{k} & {th(r['cells'])} & {th(r['cells_hit_all'])} & " + " & ".join(th(ein[o], nd) for o in O) + " & " + " & ".join(th(erd[o], nd) for o in O)
                        + f" & {th(r['frames'])} & {th(r['frames_visible'])} \\\\")
        return "\n".join(rows)
    L.append("\\newcommand{\\digiEcalRows}{%\n" + calo(("EB", "EE"), N["ecal"], r_key="e_soi") + "}")
    hf = dict(N["hf"]); hf["e_in"] = {o: v / 0.37 for o, v in N["hf"]["pe_in"].items()}; hf["e_read"] = {o: v / 0.37 for o, v in N["hf"]["pe_read"].items()}
    L.append("\\newcommand{\\digiHcalRows}{%\n" + calo(("HB", "HE"), N["hcal"]) + "\n" + calo(("HF",), {"HF": hf}, nd=0) + "}")
    # the ledger of the digis: three samples
    s = N["samples"]
    b = []
    b.append("pileup collisions & " + " & ".join(th(s[k]["collisions"]) for k in SAMPLES) + " \\\\")
    b.append("tracker hits offered & " + " & ".join(th(s[k]["trk_hits"]) for k in SAMPLES) + " \\\\")
    b.append("deposits in calorimeter cells offered & " + " & ".join(th(s[k]["cal_hits"]) for k in SAMPLES) + " \\\\")
    b.append("hits in muon chambers offered & " + " & ".join(th(s[k]["mu_hits"]) for k in SAMPLES) + " \\\\\\midrule")
    b.append("pixels above threshold (PXB / PXF) & " + " & ".join(f"{th(s[k]['PXB'])} / {th(s[k]['PXF'])}" for k in SAMPLES) + " \\\\")
    b.append("strips holding charge & " + " & ".join(th(s[k]["strips_charged"]) for k in SAMPLES) + " \\\\")
    b.append("\\quad of them above five times their noise & " + " & ".join(th(s[k]["strips_clear"]) for k in SAMPLES) + " \\\\")
    b.append("\\quad\\quad of them linked to the family & " + " & ".join(th(s[k]["strips_clear_family"]) for k in SAMPLES) + " \\\\")
    b.append("strips nobody crossed, above $2\\sigma$ / $5\\sigma$ & " + " & ".join(f"{th(s[k]['free_two'])} / {s[k]['free_five']}" for k in SAMPLES) + " \\\\\\midrule")
    for key, lab in (("EB", "EB frames, one per crystal / with a clear pulse"), ("EE", "EE frames / with a clear pulse"), ("ES", "ES frames, one per strip with a deposit / clear"),
                     ("HB", "HB frames, one per channel / with a clear pulse"), ("HE", "HE frames / with a clear pulse"), ("HF", "HF frames / with a clear pulse")):
        b.append(f"{lab} & " + " & ".join(f"{th(s[k][key])} / {th(s[k][key + '_vis'])}" for k in SAMPLES) + " \\\\")
    b.append("\\midrule DT wires with a time & " + " & ".join(th(s[k]["DT"]) for k in SAMPLES) + " \\\\")
    b.append("CSC strips read (boards of 16) / wire groups & " + " & ".join(f"{th(s[k]['CSC'])} / {th(s[k]['CSCwire'])}" for k in SAMPLES) + " \\\\")
    b.append("RPC / GEM strips & " + " & ".join(f"{th(s[k]['RPC'])} / {th(s[k]['GEM'])}" for k in SAMPLES) + " \\\\")
    b.append("\\midrule channels in the file (\\file{digis_<sample>.npz}) & " + " & ".join(th(s[k]["in_file"]) for k in SAMPLES) + " \\\\")
    b.append("\\quad that a display would show & " + " & ".join(th(s[k]["visible"]) for k in SAMPLES) + " \\\\")
    b.append("energy the HB, HE frames hold in two slices [GeV] & " + " & ".join(th(s[k]["e_read_hcal"]) for k in SAMPLES) + " \\\\")
    L.append("\\newcommand{\\digiLedgerRows}{%\n" + "\n".join(b) + "}")
    # the circle of our jet
    j = N["jet"]
    b = []
    lab = {"signal": "the family", "intime": "in-time crowd, \\bx 0", "early": "early crowd, \\bx $-12\\ldots-1$", "late": "late crowd, \\bx $+1\\ldots+3$"}
    idx = {o: dg.ORIGINS.index(o) for o in O}
    for o in O:
        i = idx[o]
        ei, er, hi, hr = j["ecal"]["et_in"][i], j["ecal"]["et_held"][i], j["hcal"]["et_in"][i], j["hcal"]["et_held"][i]
        b.append(f"{lab[o]} & {ei:.1f} & {er:.1f} & {hi:.1f} & {hr:.1f} & {ei + hi:.1f} & {er + hr:.1f} \\\\")
    ei, er, hi, hr = (sum(j[g][k]) for g, k in (("ecal", "et_in"), ("ecal", "et_held"), ("hcal", "et_in"), ("hcal", "et_held")))
    b.append(f"\\midrule sum & {ei:.1f} & {er:.1f} & {hi:.1f} & {hr:.1f} & {ei + hi:.1f} & {er + hr:.1f} \\\\")
    b.append(f"with noise and rounding, every channel & & {j['ecal']['et_all']:.1f} & & {j['hcal']['et_all']:.1f} & & {j['ecal']['et_all'] + j['hcal']['et_all']:.1f} \\\\")
    b.append(f"channels in the circle / with a clear pulse & \\multicolumn{{2}}{{r}}{{{th(j['ecal']['cells'])} / {j['ecal']['visible']}}} & \\multicolumn{{2}}{{r}}{{{j['hcal']['cells']} / {j['hcal']['visible']}}} & & \\\\")
    L.append("\\newcommand{\\digiCircleRows}{%\n" + "\n".join(b) + "}")
    # the ledger of our jet
    rw = j["rows"]
    sc = {r["origin"]: r for r in N["sim_circle"]}
    b = []
    b.append(f"\\ledgerrow{{the photograph, \\akfour jet [0] (chapter 7)}}{{{N['sim_jet']['pt']:.2f}}}{{{N['sim_jet']['m']:.2f}}}{{{N['sim_jet']['n']}}}{{--}}")
    b.append(f"\\ledgerrow{{what the cells of its circle received from the family (chapter 10)}}{{{sc['signal']['pt']:.2f}}}{{--}}{{{th(sc['signal']['cells'])}}}{{--}}")
    b.append(f"\\ledgerrow{{\\quad from the family and all sixteen crossings (chapter 10)}}{{{sc['late']['pt']:.2f}}}{{--}}{{{th(sc['late']['cells_cum'])}}}{{$+{sc['late']['pt'] - sc['signal']['pt']:.2f}$}}")
    prev = sc["late"]["pt"]
    labs = ["held by the frames of our crossing: the family", "\\quad with the in-time crowd", "\\quad with the early crowd, $\\bx=-12\\ldots-1$", "\\quad with the late crowd, $\\bx=+1\\ldots+3$"]
    for i, (lb, v) in enumerate(zip(labs, rw["pt_held"])):         # the first row starts a new count: no difference
        b.append(f"\\ledgerrow{{{lb}}}{{{v:.2f}}}{{--}}{{--}}{{" + ("--" if i == 0 else f"${v - prev:+.2f}$") + "}")
        prev = v
    nch = j["ecal"]["cells"] + j["hcal"]["cells"]
    b.append(f"\\ledgerrow{{\\quad with noise, pedestals and rounding to counts}}{{{rw['pt_frames']:.2f}}}{{--}}{{{th(nch)}}}{{${rw['pt_frames'] - prev:+.2f}$}}")
    L.append("\\newcommand{\\digiJetRows}{%\n" + "\n".join(b) + "}")
    # the agreement table
    V = N["validate"]; C = V["cmssw"]
    S = N["samples"]
    t0 = N["tracker"]
    b = []
    b.append(f"pixels above threshold per hit of the family & ${t0['pixels']['per_hit']:.2f}$ & -- & ${C['pix_per_hit']:.2f}$ \\\\")
    b.append(f"count of a pixel that holds $23\\,940$ electrons, a track alone & -- & ${V['pixel']['adc_all']}$ & the same formula \\\\")
    b.append(f"pixel digis, family alone / with crowd & ${th(S['signal']['pixels'])}$ / ${th(S['mixed']['pixels'])}$ & -- & ${th(C['pix_digis'][0])}$ / ${th(C['pix_digis'][1])}$ \\\\")
    b.append(f"pixel digis per pixel hit offered & ${N['pix_per_offered']:.2f}$ & -- & ${C['pix_per_offered']:.2f}$ \\\\")
    b.append(f"tracker hits offered, family and crowd & ${th(t0['total']['offered'])}$ & -- & ${th(C['trk_hits'][1])}$ \\\\")
    b.append(f"\\quad out of time & ${100 * N['oot_share_offered']:.0f}\\,\\%$ & -- & ${100 * C['trk_oot_share']:.0f}\\,\\%$ \\\\ \\midrule")
    b.append(f"weight of a strip hit of $\\bx=-1$ / $+1$ & -- & ${V['apv']['25']:.3f}$ / ${V['apv']['-25']:.3f}$ & the same file \\\\")
    b.append(f"strips nobody crossed above $2\\sigma$ / $5\\sigma$, family alone & ${th(S['signal']['free_two'])}$ / ${S['signal']['free_five']}$ & ${th(V['strip_noise']['two'])}$ / ${V['strip_noise']['five']:.1f}$ & not kept \\\\")
    b.append(f"strips above $5\\sigma$ per hit of the family & ${t0['strips']['per_hit']:.2f}$ & -- & ${C['strip_linked_signal'] / C['strip_hits_signal']:.2f}$ (FED rule) \\\\ \\midrule")
    b.append(f"crystal pulse in the sample of interest, $\\bx=-1$ / $+1$ & -- & ${V['ecal_soi']['EB']['by_bx']['-1']:.3f}$ / ${V['ecal_soi']['EB']['by_bx']['1']:.3f}$ & the same shape \\\\")
    for d in ("EB", "EE"):
        b.append(f"{d} frames with a clear pulse, alone / with crowd & ${S['signal'][d + '_vis']}$ / ${S['mixed'][d + '_vis']}$ & -- & ${C['visible'][d][0]}$ / ${C['visible'][d][2]}$ \\\\")
    b.append(f"ES strips with a clear pulse & ${th(S['signal']['ES_vis'])}$ / ${th(S['mixed']['ES_vis'])}$ & -- & ${th(C['visible']['ES'][0])}$ / ${th(C['visible']['ES'][2])}$ \\\\ \\midrule")
    fr = V["hcal_slices"]
    b.append(f"HB, HE pulse in the slice of interest / the next & -- & ${fr[rel.HCAL_SOI]:.2f}$ / ${fr[rel.HCAL_SOI + 1]:.2f}$ & ${C['hcal_slices'][0]}$ / ${C['hcal_slices'][1]}$ \\\\")
    hn = V["hcal_noise"]
    b.append(f"code of an empty HB / HE channel, family alone & ${N['hcal_signal']['HB']['pedestal_code']:.0f}$ / ${N['hcal_signal']['HE']['pedestal_code']:.0f}$ & ${hn['HB']['code_median']:.0f}$ / ${hn['HE']['code_median']:.0f}$ & database \\\\")
    for d in ("HB", "HE", "HF"):
        b.append(f"{d} frames with a clear pulse, alone / with crowd & ${th(S['signal'][d + '_vis'])}$ / ${th(S['mixed'][d + '_vis'])}$ & -- & ${C['visible'][d][0]}$ / ${C['visible'][d][2]}$ \\\\")
    b.append(f"\\midrule muon digis, family with crowd & ${th(S['mixed']['muon'])}$ & -- & ${th(C['muon_all'])}$ \\\\")
    b.append(f"\\quad CSC strips with a pulse & ${th(sum(N['muon']['mixed']['CSC']['link'][o] for o in ('signal', 'intime', 'early', 'late')))}$ & -- & ${th(sum(C['muon']['CSC'][1:]))}$ \\\\")
    b.append(f"longest drift in a DT cell [TDC counts] & ${int(N['muon']['mixed']['DT']['drift_max'] / rel.DT_TDC_NS)}$ & ${V['muon']['dt_drift_max_counts']}$ & the same constants \\\\")
    L.append("\\newcommand{\\digiNumbersRows}{%\n" + "\n".join(b) + "}")
    # the muon chambers: family with crowd
    mu = N["muon"]["mixed"]
    b = []
    rows = (("DT", "DT, a wire and a drift time", mu["DT"]["hits_all"], mu["DT"]["link"], 0, mu["DT"]["digis"]),
            ("CSC", "CSC, a strip with 8 samples", mu["CSC"]["hits_all"], mu["CSC"]["link"], mu["CSC"]["pedestal_only"], mu["CSC"]["strips"]),
            ("CSCwire", "CSC, a wire group with a time bin", mu["CSCwire"]["hits"], mu["CSCwire"]["link"], 0, mu["CSCwire"]["digis"]),
            ("RPC", "RPC, a strip and a crossing", mu["RPC"]["hits_all"], mu["RPC"]["link"], mu["RPC"]["noise"], mu["RPC"]["digis"]),
            ("GEM", "GEM, a strip and a crossing", mu["GEM"]["hits_all"], mu["GEM"]["link"], 0, mu["GEM"]["digis"]))
    for k, lb, hits, link, other, digis in rows:
        b.append(f"{lb} & {th(hits)} & {th(link['signal'])} & {th(link['intime'])} & {th(link['early'])} & {th(link['late'])} & {th(other) if other else '--'} & {th(digis)} & {th(C['muon'][k][0])} \\\\")
    b.append(f"\\midrule all & {th(mu['total']['hits'])} & & & & & & {th(mu['total']['digis'])} & {th(C['muon_all'])} \\\\")
    L.append("\\newcommand{\\digiMuonRows}{%\n" + "\n".join(b) + "}")
    # the chain picture
    L.append(f"\\newcommand{{\\digiChainHits}}{{{th(t0['total']['offered'])} tracker hits\\\\{th(N['samples']['mixed']['cal_hits'])} cell deposits}}")
    L.append(f"\\newcommand{{\\digiChainDigis}}{{{th(S['mixed']['pixels'])} pixels, {th(S['mixed']['strips_charged'])} strips\\\\{th(S['mixed']['calo_frames'])} calorimeter frames}}")
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------------------------------------ text
def text(N) -> str:
    out = []
    t = N["tracker"]
    out.append("== the tracker, family and crowd: hits offered, inside the time window, strips holding charge; pixels above threshold and strips above 5 sigma by link ==")
    out.append(f"{'':8s} {'offered':>10s} {'in window':>10s} {'charged':>10s} {'family':>8s} {'in time':>9s} {'early':>8s} {'late':>7s} {'all':>9s} {'per hit':>8s}")
    for k in ("PXB", "PXF", "TIB", "TID", "TOB", "TEC", "pixels", "strips", "total"):
        r = t[k]
        out.append(f"{k:8s} {tt(r['offered']):>10s} {tt(r['window']):>10s} {(tt(r['charged']) if r['charged'] else '--'):>10s} {tt(r['by']['signal']):>8s} {tt(r['by']['intime']):>9s} {tt(r['by']['early']):>8s} {tt(r['by']['late']):>7s}"
                   f" {tt(r['digis']):>9s} {r['per_hit']:8.2f}")
    out.append("")
    out.append("== the calorimeters, family and crowd: energy received and held by the frames, by origin [GeV; HF: GeV at 0.37 p.e. per GeV] ==")
    out.append("   (held: ECAL the sample of interest above the pedestal; HB, HE two slices; HF the slice of interest; before noise)")
    out.append(f"{'':4s} {'cells':>7s} {'hit':>7s} | received: {'family':>8s} {'in time':>9s} {'early':>9s} {'late':>9s} | held:      {'family':>8s} {'in time':>9s} {'early':>9s} {'late':>9s} | {'frames':>7s} {'clear':>6s}")
    for k, r in list(N["ecal"].items()) + list(N["hcal"].items()):
        held = r["e_soi"] if "e_soi" in r else r["e_read"]
        out.append(f"{k:4s} {tt(r['cells']):>7s} {tt(r['cells_hit_all']):>7s} |           " + " ".join(f"{tt(r['e_in'][o], 1):>9s}" for o in O) + " |            "
                   + " ".join(f"{held[o]:>+9.1f}" for o in O) + f" | {tt(r['frames']):>7s} {tt(r['frames_visible']):>6s}")
    r = N["hf"]
    out.append(f"{'HF':4s} {tt(r['cells']):>7s} {tt(r['cells_hit_all']):>7s} |           " + " ".join(f"{tt(r['pe_in'][o] / 0.37, 0):>9s}" for o in O) + " |            "
               + " ".join(f"{r['pe_read'][o] / 0.37:>+9.0f}" for o in O) + f" | {tt(r['frames']):>7s} {tt(r['frames_visible']):>6s}")
    out.append("")
    out.append("== the ledger of the digis: the family alone, with its own bunch crossing, with all sixteen ==")
    s = N["samples"]
    for key in ("collisions", "trk_hits", "cal_hits", "mu_hits", "PXB", "PXF", "strips_charged", "strips_clear", "strips_clear_family", "free_two", "free_five", "EB", "EB_vis", "EE", "EE_vis",
                "ES", "ES_vis", "HB", "HB_vis", "HE", "HE_vis", "HF", "HF_vis", "DT", "CSC", "CSCwire", "RPC", "GEM", "muon", "in_file", "visible"):
        out.append(f"{key:20s} " + " ".join(f"{tt(s[k][key]):>12s}" for k in SAMPLES))
    out.append("")
    out.append("== the muon chambers, family and crowd: hits and digis by link ==")
    mu = N["muon"]["mixed"]
    for k, hk, dk in (("DT", "hits_all", "digis"), ("CSC", "hits_all", "strips"), ("CSCwire", "hits", "digis"), ("RPC", "hits_all", "digis"), ("GEM", "hits_all", "digis")):
        r = mu[k]
        out.append(f"{k:8s} hits {r[hk]:>5d}  digis {r[dk]:>6d}  family {r['link']['signal']:>4d}  in time {r['link']['intime']:>4d}  early {r['link']['early']:>5d}  late {r['link']['late']:>4d}")
    out.append("")
    j = N["jet"]
    out.append(f"== the circle of our jet, Delta R < 0.4 around ({j['eta']:.2f}, {j['phi']:.2f}): transverse energy received / held by the frames [GeV] ==")
    for o in O:
        i = dg.ORIGINS.index(o)
        out.append(f"{o:8s} crystals {j['ecal']['et_in'][i]:7.1f} / {j['ecal']['et_held'][i]:+7.1f}   HB, HE {j['hcal']['et_in'][i]:7.1f} / {j['hcal']['et_held'][i]:+7.1f}")
    out.append(f"with noise, every channel: crystals {j['ecal']['et_all']:.1f}, HB, HE {j['hcal']['et_all']:.1f}")
    rw = j["rows"]
    out.append("vector pT, cumulative (family, + in time, + early, + late): received " + " / ".join(f"{v:.2f}" for v in rw["pt_received"]) + "; held " + " / ".join(f"{v:.2f}" for v in rw["pt_held"]))
    out.append(f"with noise {rw['pt_frames']:.2f}")
    k = N["takeaway"]
    out.append(f"take away: the circle received {k['received']:.0f} GeV, {k['received_family']:.0f} from the family; the frames of our crossing hold {k['held']:.0f} ({k['frames']:.0f} with noise);"
               f" of the crowd's {k['crowd_in']:.0f} GeV (scalar) they hold {k['crowd_held']:.0f}, {k['crowd_held_intime']:.0f} of it from our own crossing; of the family's {k['family_in']:.1f} they hold {k['family_held']:.1f};"
               f" family alone: {k['alone_held']:.2f}, with noise {k['alone_frames']:.2f}")
    return "\n".join(out) + "\n"


def record_tables(N, D) -> str:
    L = []
    hdr = "Standalone Digi Summary  (standalone_DIGI.py, seed 1: the family, with its own bunch crossing, with all sixteen)"
    L.append(f" --------  {hdr}  ----------")
    L += [" " + x for x in text(N).splitlines()]
    L.append(f" --------  End {hdr}  ----------")
    L.append("")
    hdr = ("Standalone Digi Jet Listing  (every calorimeter channel with a clear pulse in the circle of our jet, family with crowd: detector, eta, phi; GeV received from "
           "family / in time / early / late; the ten samples [ECAL: counts, pedestal 200; HB, HE: QIE11 codes]; GeV the frame holds [ECAL: sample 6; HB, HE: two slices])")
    L.append(f" --------  {hdr}  ----------")
    eta0, phi0 = N["jet"]["eta"], N["jet"]["phi"]
    n = 0
    for nm, sk, hk, cut in (("EB", "adc", "e_soi", rel.DISPLAY_ECAL_ADC), ("EE", "adc", "e_soi", rel.DISPLAY_ECAL_ADC), ("HB", "qie", "e_read", rel.DISPLAY_HCAL_ADC), ("HE", "qie", "e_read", rel.DISPLAY_HCAL_ADC)):
        det, x, y, z = sim.cell_position(D[f"{nm}_code"])
        r = np.hypot(x, y)
        eta, phi = np.arcsinh(z / np.maximum(r, 1e-9)), np.arctan2(y, x)
        inc = ((eta - eta0) ** 2 + ((phi - phi0 + math.pi) % (2 * math.pi) - math.pi) ** 2 < dg.R_JET ** 2) & (D[f"{nm}_amp"] >= cut)
        for i in np.flatnonzero(inc):
            e = D[f"truth_{nm}_e_in"][i]
            n += 1
            L.append(f" {n:5d} {nm} {eta[i]:7.3f} {phi[i]:7.3f}  " + " ".join(f"{e[dg.ORIGINS.index(o)]:8.3f}" for o in O) + "   "
                     + " ".join(f"{int(v):4d}" for v in D[f"{nm}_{sk}"][i]) + f"   {D[f'{nm}_{hk}'][i]:8.3f}")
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
    print(txt if a.verbose else f"tables_DIGI: {a.output} written; {N['samples']['mixed']['in_file']:,} channels in the file of the mixed event")


if __name__ == "__main__":
    main()
