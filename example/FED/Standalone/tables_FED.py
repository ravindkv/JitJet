#!/usr/bin/env python3
"""The tables of chapter 13 and its record, from the JSON files of standalone_FED.py and validate_FED.py.

  python3 tables_FED.py            # writes fed_ledger.tex (macros \\fed...Rows), fed_ledger.txt and
                                   # ../event_FED.lhe = the record of chapter 12 + the tables of the readout and the raw event

Dependencies: numpy (through release_FED.py).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import release_FED as rf

rl, rd = rf.rl, rf.rd
HERE = Path(__file__).resolve().parent
DIGI = rl.DIGIDIR
SAMPLES = ["signal", "intime", "mixed"]
PHOTO = dict(pt=99.83, m=14.83, n=31)           # the anti-kT jet [0] of chapter 7
CM_PHOTO = dict(pt=117.79, m=16.72, n=24)


def th(x, nd=0):
    return f"{x:,.{nd}f}".replace(",", "\\,")


def sg(x, nd=1):
    return "$" + ("+" if x >= 0 else "-") + th(abs(x), nd) + "$"


def load():
    J = {s: json.loads((HERE / f"standalone_FED_{s}.json").read_text()) for s in SAMPLES}
    V = json.loads((HERE / "validate_FED.json").read_text())
    G = {s: json.loads((DIGI / f"standalone_DIGI_{s}.json").read_text()) for s in SAMPLES}
    return J, V, G


def latex(J, V, G) -> str:
    M, C = J["mixed"], V["cmssw"]
    L = ["% written by example/FED/Standalone/tables_FED.py: do not edit"]
    ro = {s: J[s]["readout"] for s in SAMPLES}
    mu = {s: J[s]["readout"]["muon"] for s in SAMPLES}
    cr, cm = C["readout"], C["muon"]
    win = lambda w: f"$\\bx={w[0]:+d}\\ldots{w[1]:+d}$"
    rows = [("pixels", "threshold in the chip (chapter 11)", lambda s: ro[s]["pixels"]["digis"], lambda s: ro[s]["pixels"]["digis"], cr["pixels"]),
            ("strips", "$5\\sigma$, or $2\\sigma$ with a neighbour", lambda s: ro[s]["strips"]["all"]["strips"], lambda s: ro[s]["strips"]["all"]["written"], cr["strips"]),
            ("EB", "tower flag, else filter $\\ge9.5$ counts", lambda s: ro[s]["EB"]["cells"], lambda s: ro[s]["EB"]["frames"], cr["EB"][0]),
            ("EE", "supercrystal flag, else $\\ge6.0$ counts", lambda s: ro[s]["EE"]["cells"], lambda s: ro[s]["EE"]["frames"], cr["EE"][0]),
            ("ES", "second sample $\\ge6$ counts", lambda s: None, lambda s: ro[s]["ES"]["frames"], cr["ES"][0]),
            ("HB", "slice of interest $\\ge$ level", lambda s: ro[s]["HB"]["cells"], lambda s: ro[s]["HB"]["frames"], cr["HB"]),
            ("HE", "slice of interest $\\ge$ level", lambda s: ro[s]["HE"]["cells"], lambda s: ro[s]["HE"]["frames"], cr["HE"]),
            ("HF", "all", lambda s: ro[s]["HF"]["frames"], lambda s: ro[s]["HF"]["frames"], cr["HF"]),
            ("CSC strips", f"a stub in the chamber, {win(rf.CSC_PRETRIGGER_BX)}", lambda s: mu[s]["held"]["CSC"], lambda s: mu[s]["written"]["CSC"], cm["csc_strips"][0]),
            ("CSC wires", f"a stub in the chamber, {win(rf.CSC_ALCT_BX)}", lambda s: mu[s]["held"]["CSCwire"], lambda s: mu[s]["written"]["CSCwire"], cm["csc_wires"][0]),
            ("GEM", f"{win(rf.GEM_BX)}", lambda s: mu[s]["held"]["GEM"], lambda s: mu[s]["written"]["GEM"], cm["gem"][0]),
            ("RPC", f"{win(rf.RPC_BX)}", lambda s: mu[s]["held"]["RPC"], lambda s: mu[s]["written"]["RPC"], cm["rpc"][0]),
            ("DT", "all", lambda s: mu[s]["held"]["DT"], lambda s: mu[s]["written"]["DT"], cm["dt"])]
    b = []
    for name, rule, held, wr, c in rows:
        h = held("mixed")
        b.append(f"{name} & {rule} & {th(h) if h is not None else '--'} & " + " & ".join(th(wr(s)) for s in SAMPLES) + f" & {th(c)} \\\\")
    b.append("\\midrule")
    b.append(f"all & & {th(ro['mixed']['held'])} & " + " & ".join(th(ro[s]["total"]) for s in SAMPLES) + f" & {th(cr['total'])} \\\\")
    L.append("\\newcommand{\\fedReadoutRows}{%\n" + "\n".join(b) + "}")
    # the towers of the selective readout
    b = []
    for nm, unit in (("EB", "towers"), ("EE", "supercrystals")):
        r = ro["mixed"][nm]
        c = cr[nm]
        b.append(f"{nm} & {r['towers_high']} & {r['towers_mid']} & {r['towers_neighbour']} & {r['units_full']} {unit} & {th(r['frames_full'])} & {th(r['frames_zs'])} & {th(r['frames'])} & "
                 f"{c[2]} & {th(c[3])} & {th(c[4])} & {th(c[0])} \\\\")
    L.append("\\newcommand{\\fedSelectiveRows}{%\n" + "\n".join(b) + "}")
    # the family in the crystals: what is in written frames
    b = []
    for nm in ("EB", "EE"):
        r = {s: ro[s][nm] for s in SAMPLES}
        c = C["signal"][nm]
        b.append(f"{nm} & {r['mixed']['e_signal_in']:.1f} & " + " & ".join(f"{r[s]['e_written_signal_in']:.1f}" for s in SAMPLES)
                 + f" & {r['mixed']['signal_above']['1'][0]} of {r['mixed']['signal_above']['1'][1]} & {c[1]:.1f} & {c[0]:.1f} \\\\")
    tot = {s: sum(ro[s][nm]["e_written_signal_in"] for nm in ("EB", "EE")) for s in SAMPLES}
    b.append("\\midrule")
    b.append(f"ECAL & {sum(ro['mixed'][nm]['e_signal_in'] for nm in ('EB', 'EE')):.1f} & " + " & ".join(f"{tot[s]:.1f}" for s in SAMPLES)
             + f" & {sum(ro['mixed'][nm]['signal_above']['1'][0] for nm in ('EB', 'EE'))} of {sum(ro['mixed'][nm]['signal_above']['1'][1] for nm in ('EB', 'EE'))}"
             + f" & {C['signal']['ecal'][1]:.1f} & {C['signal']['ecal'][0]:.1f} \\\\")
    L.append("\\newcommand{\\fedFamilyRows}{%\n" + "\n".join(b) + "}")
    # the circle of our jet
    c = M["circle"]
    O = ["signal", "intime", "early", "late"]
    idx = {o: i for i, o in enumerate(["signal", "early", "intime", "late"])}
    labs = {"signal": "the family", "intime": "in-time crowd", "early": "early crossings", "late": "late crossings"}
    b = []
    for o in O:
        i = idx[o]
        b.append(f"{labs[o]} & {c['ecal']['et_in'][i]:.1f} & {sg(c['ecal']['et_read'][i])} & {c['hcal']['et_in'][i]:.1f} & {sg(c['hcal']['et_read'][i])} & "
                 f"{c['ecal']['et_in'][i] + c['hcal']['et_in'][i]:.1f} & {sg(c['ecal']['et_read'][i] + c['hcal']['et_read'][i])} \\\\")
    b.append("\\midrule")
    b.append(f"sum & {sum(c['ecal']['et_in']):.1f} & {sg(sum(c['ecal']['et_read']))} & {sum(c['hcal']['et_in']):.1f} & {sg(sum(c['hcal']['et_read']))} & "
             f"{sum(c['ecal']['et_in']) + sum(c['hcal']['et_in']):.1f} & {sg(sum(c['ecal']['et_read']) + sum(c['hcal']['et_read']))} \\\\")
    b.append(f"every frame, with noise & & {c['ecal']['et_all']:.1f} & & {c['hcal']['et_all']:.1f} & & {c['ecal']['et_all'] + c['hcal']['et_all']:.1f} \\\\")
    b.append(f"the frames that are written & \\multicolumn{{2}}{{r}}{{{c['ecal']['written']} of {th(c['ecal']['cells'])}: {c['ecal']['et_written']:.1f}}} & "
             f"\\multicolumn{{2}}{{r}}{{{c['hcal']['written']} of {c['hcal']['cells']}: {c['hcal']['et_written']:.1f}}} & & {c['ecal']['et_written'] + c['hcal']['et_written']:.1f} \\\\")
    L.append("\\newcommand{\\fedCircleRows}{%\n" + "\n".join(b) + "}")
    # the readout of our jet by origin, cumulative
    rw = c["rows"]
    gr = G["mixed"]["jet"]["rows"]
    b = []
    labs2 = ["the family", "\\quad with the in-time crowd", "\\quad with the early crowd, $\\bx=-12\\ldots-1$", "\\quad with the late crowd, $\\bx=+1\\ldots+3$"]
    prev = None
    for lab_, hold, read in zip(labs2, gr["pt_held"], rw["pt_read"]):
        b.append(f"{lab_} & {hold:.2f} & {read:.2f} & {sg(read - prev, 2) if prev is not None else '--'} \\\\")
        prev = read
    b.append(f"\\quad with noise, pedestals and rounding & {gr['pt_frames']:.2f} & {rw['pt_frames']:.2f} & {sg(rw['pt_frames'] - prev, 2)} \\\\")
    b.append(f"the frames that are written & -- & {rw['pt_written']:.2f} & {sg(rw['pt_written'] - rw['pt_frames'], 2)} \\\\")
    L.append("\\newcommand{\\fedOriginRows}{%\n" + "\n".join(b) + "}")
    # the three samples: what the circle loses
    b = []
    for s, lab in (("signal", "the family alone"), ("intime", "with its own crossing"), ("mixed", "with all sixteen crossings")):
        cc = J[s]["circle"]
        r = cc["rows"]
        b.append(f"{lab} & {r['pt_frames']:.2f} & {r['pt_written']:.2f} & {sg(r['pt_written'] - r['pt_frames'], 2)} & {cc['ecal']['written']} of {th(cc['ecal']['cells'])} & "
                 f"{cc['hcal']['written']} of {cc['hcal']['cells']} & {cc['ecal']['et_lost_signal'] + cc['hcal']['et_lost_signal']:.2f} \\\\")
    L.append("\\newcommand{\\fedThreeRows}{%\n" + "\n".join(b) + "}")
    # the raw event
    b = []
    raw = M["raw"]
    small = dict(feds=0, bytes=0)
    for k in rf.SYSTEMS:
        s = raw["by"][k]
        if k in ("DT", "RPC", "GEM"):
            small["feds"] += s["feds"]; small["bytes"] += s["bytes"]
            continue
        cc = C["raw"]["by"][k]
        bpd = f"{s['bytes_per_digi']:.1f}" if s["bytes_per_digi"] else "--"
        b.append(f"{rf.SYSTEM_NAME[k]} & {s['feds']} & {th(s['kb'], 1)} & {100 * s['share']:.1f} & {bpd} & {cc[0]} & {th(cc[1], 1)} & {cc[2]:.1f} & {cc[3] if cc[3] else '--'} \\\\")
    cc = C["raw"]["by"]["other"]
    b.append(f"DT, RPC, GEM & {small['feds']} & {small['bytes'] / 1024:.1f} & {100 * small['bytes'] / raw['bytes']:.1f} & -- & {cc[0]} & {cc[1]:.1f} & {cc[2]:.1f} & -- \\\\")
    b.append("\\midrule")
    b.append(f"the raw event & {raw['feds']} & {th(raw['kb'], 1)} & 100.0 & & {C['raw']['feds']} & {th(C['raw']['kb'], 1)} & 100.0 & \\\\")
    L.append("\\newcommand{\\fedRawRows}{%\n" + "\n".join(b) + "}")
    b = []
    for s, lab in (("signal", "the family alone"), ("intime", "with its own crossing"), ("mixed", "with all sixteen crossings")):
        r = J[s]["raw"]
        b.append(f"{lab} & {th(J[s]['readout']['total'])} & {r['feds']} & {th(r['kb'], 1)} & {th(r['by']['strips']['kb'], 1)} & {th(r['by']['pixels']['kb'], 1)} & "
                 f"{th(r['by']['ECAL']['kb'] + r['by']['ES']['kb'], 1)} & {th(r['by']['HCAL']['kb'], 1)} \\\\")
    L.append("\\newcommand{\\fedRawSampleRows}{%\n" + "\n".join(b) + "}")
    # the round trip
    b = []
    for name, r in M["roundtrip"].items():
        note = "identical" if r["identical"] else "different"
        if r["unpacked"] != r["packed"]:
            note += f"; {th(r['unpacked'] - r['packed'])} more, all zero"
        b.append(f"{name} & {th(r['packed'])} & {th(r['unpacked'])} & {note} \\\\")
    L.append("\\newcommand{\\fedRoundRows}{%\n" + "\n".join(b) + "}")
    # the ledger of our jet
    NC = c["ecal"]["cells"] + c["hcal"]["cells"]
    lost = c["ecal"]["et_lost_signal"] + c["hcal"]["et_lost_signal"]
    b = [f"\\ledgerrow{{the photograph, \\akfour jet [0] (chapter 7)}}{{{PHOTO['pt']:.2f}}}{{{PHOTO['m']:.2f}}}{{{PHOTO['n']}}}{{--}}",
         f"\\ledgerrow{{the Level-1 jet that said yes (chapter 12)}}{{{M['accept']['best_jet']:.1f}}}{{--}}{{81}}{{--}}",
         f"\\ledgerrow{{the frames of its circle, as the readout filters see them}}{{{rw['pt_frames']:.2f}}}{{--}}{{{th(NC)}}}{{--}}",
         f"\\ledgerrow{{\\quad of which the family}}{{{rw['pt_read'][0]:.2f}}}{{--}}{{--}}{{--}}",
         f"\\ledgerrow{{the frames that are written}}{{{rw['pt_written']:.2f}}}{{--}}{{{c['ecal']['written'] + c['hcal']['written']}}}{{{sg(rw['pt_written'] - rw['pt_frames'], 2)}}}",
         f"\\ledgerrow{{\\quad of the family, in frames nobody will read}}{{{lost:.2f}}}{{--}}{{{th(NC - c['ecal']['written'] - c['hcal']['written'])}}}{{{sg(-lost, 2)}}}"]
    L.append("\\newcommand{\\fedJetLedgerRows}{%\n" + "\n".join(b) + "}")
    cs = C["signal"]
    b = [f"\\ledgerrow{{the photograph, \\akfour jet [0] (chapter 7)}}{{{CM_PHOTO['pt']:.2f}}}{{{CM_PHOTO['m']:.2f}}}{{{CM_PHOTO['n']}}}{{--}}",
         f"\\ledgerrow{{the family in all crystals, energy of its own crossing}}{{{cs['ecal'][1]:.1f}}}{{--}}{{--}}{{--}}",
         f"\\ledgerrow{{\\quad in the crystals that are written}}{{{cs['ecal'][0]:.1f}}}{{--}}{{{th(cr['EB'][0] + cr['EE'][0])}}}{{{sg(cs['ecal'][0] - cs['ecal'][1])}}}",
         f"\\ledgerrow{{\\quad with the barrel threshold of 2024}}{{{C['y2024']['ecal_signal_gev']:.1f}}}{{--}}{{--}}{{{sg(C['y2024']['ecal_signal_gev'] - cs['ecal'][1])}}}"]
    L.append("\\newcommand{\\fedJetLedgerCmsswRows}{%\n" + "\n".join(b) + "}")
    return "\n".join(L) + "\n"


def text(J) -> str:
    out = []
    for s in SAMPLES:
        N = J[s]
        ro, mu = N["readout"], N["readout"]["muon"]
        out.append(f"== {s}")
        out.append(f"written: pixels {ro['pixels']['digis']}, strips {ro['strips']['all']['written']}, EB {ro['EB']['frames']}, EE {ro['EE']['frames']}, ES {ro['ES']['frames']},"
                   f" HB {ro['HB']['frames']}, HE {ro['HE']['frames']}, HF {ro['HF']['frames']}, muons {mu['written_all']} of {mu['held_all']}: {ro['total']} of {ro['held']} held")
        out.append("muons: " + ", ".join(f"{k} {mu['written'][k]} of {mu['held'][k]}" for k in ("CSC", "CSCwire", "DT", "RPC", "GEM"))
                   + f"; CSC chambers read {mu['csc']['chambers_read']} of {mu['csc']['chambers']}")
        rw = N["circle"]["rows"]
        out.append("circle, vector pT read back, cumulative (family, + in time, + early, + late): " + " / ".join(f"{v:.2f}" for v in rw["pt_read"])
                   + f"; with noise {rw['pt_frames']:.2f}; written {rw['pt_written']:.2f}")
        r = N["raw"]
        out.append(f"raw event: {r['feds']} FEDs, {r['bytes']} bytes; " + ", ".join(f"{k} {r['by'][k]['bytes']}" for k in rf.SYSTEMS if k in r["by"])
                   + f"; round trip {'identical' if N['roundtrip_ok'] else 'DIFFERENT'}")
    return "\n".join(out) + "\n"


def record_tables(J) -> str:
    N = J["mixed"]
    L = []
    hdr = "Standalone Readout Summary  (standalone_FED.py: the family alone, with its own bunch crossing, with all sixteen)"
    L.append(f" --------  {hdr}  ----------")
    L += [" " + x for x in text(J).splitlines()]
    L.append(f" --------  End {hdr}  ----------")
    L.append("")
    hdr = "Standalone Raw Event Listing  (family with crowd: FED number, subsystem, bytes of its block with header and trailer)"
    L.append(f" --------  {hdr}  ----------")
    for k in rf.SYSTEMS:
        for f, n in sorted(N["raw"]["by"][k]["fed_list"]):
            L.append(f" {f:5d} {k:8s} {n:7d}")
    L.append(f" --------  End {hdr}  ----------")
    L.append("")
    hdr = "Standalone Round Trip  (RAW2DIGI of the raw event: collection, packed, unpacked, identical)"
    L.append(f" --------  {hdr}  ----------")
    for name, r in N["roundtrip"].items():
        L.append(f" {name:30s} {r['packed']:8d} {r['unpacked']:8d} {int(r['identical'])}")
    L.append(f" --------  End {hdr}  ----------")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-i", "--input", type=Path, default=HERE.parent.parent / "L1T" / "event_L1T.lhe")
    ap.add_argument("-o", "--output", type=Path, default=HERE.parent / "event_FED.lhe")
    ap.add_argument("--tables", type=Path, default=HERE / "fed_ledger")
    ap.add_argument("-v", "--verbose", action="count", default=0)
    a = ap.parse_args()
    J, V, G = load()
    a.tables.with_suffix(".tex").write_text(latex(J, V, G))
    txt = text(J)
    a.tables.with_suffix(".txt").write_text(txt)
    rec = a.input.read_text()
    if not rec.endswith("\n"):
        rec += "\n"
    a.output.write_text(rec + "\n" + record_tables(J))
    print(txt if a.verbose else f"tables_FED: {a.output} written")


if __name__ == "__main__":
    main()
