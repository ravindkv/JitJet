#!/usr/bin/env python3
"""The tables of chapter 12 and its record, from the JSON files of standalone_L1T.py and validate_L1T.py.

  python3 tables_L1T.py            # writes l1t_ledger.tex (macros \\lone...Rows), l1t_ledger.txt, tables_L1T.json and
                                   # ../event_L1T.lhe = the record of chapter 11 + the Level-1 tables

Dependencies: numpy (through release_L1T.py).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import release_L1T as rl

HERE = Path(__file__).resolve().parent
DIGI = rl.DIGIDIR
LSB = rl.TOWER_LSB
SAMPLES = ["signal", "intime", "mixed"]
PHOTO = dict(pt=99.83, m=14.83, n=31)           # the anti-kT jet [0] of chapter 7
CM_PHOTO = dict(pt=117.79, m=16.72, n=24)


def th(x, nd=0):
    return f"{x:,.{nd}f}".replace(",", "\\,")


def sg(x, nd=1):
    return "$" + ("+" if x >= 0 else "-") + th(abs(x), nd) + "$"


def load():
    J = {s: json.loads((HERE / f"standalone_L1T_{s}.json").read_text()) for s in SAMPLES}
    V = json.loads((HERE / "validate_L1T.json").read_text())
    G = {s: json.loads((DIGI / f"standalone_DIGI_{s}.json").read_text()) for s in SAMPLES}
    return J, V, G


def latex(J, V, G) -> str:
    M, C = J["mixed"], V["cmssw"]
    L = ["% written by example/L1T/Standalone/tables_L1T.py: do not edit"]
    # the primitives
    b = []
    for k in ("EB", "EE", "HB", "HE", "HF", "all"):
        r = [J[s]["tp"][k] for s in SAMPLES]
        c = C["tp"][k]
        if k == "all":
            b.append("\\midrule")
        b.append(f"{'all' if k == 'all' else k} & {th(r[2]['towers'])} & {th(r[0]['n'])} & {th(r[0]['sum'], 1)} & {th(r[1]['n'])} & {th(r[1]['sum'], 1)} & "
                 f"{th(r[2]['n'])} & {th(r[2]['sum'], 1)} & {r[2]['max']:.1f} & {th(c[1])} & {th(c[2], 1)} & {c[3]:.1f} \\\\")
    L.append("\\newcommand{\\lonePrimRows}{%\n" + "\n".join(b) + "}")
    # Layer-1
    b = []
    cl = C["layer1"]
    for key, lab, ck in (("ECal", "ECAL", "ecal"), ("HCal", "HCAL", "hcal"), ("HF", "HF", "hf")):
        r = M["layer1"][key]
        z = f"{r['zeroed']} ({r['zeroed_gev']:.1f})" if "zeroed" in r else "--"
        b.append(f"{lab} & {th(r['before'], 1)} & {th(r['after'], 1)} & {sg(r['after'] - r['before'])} & {z} & {th(cl[ck][0], 1)} & {th(cl[ck][1], 1)} \\\\")
    t = M["layer1"]["towers"]
    b.append("\\midrule")
    b.append(f"towers & {th(t['before'], 1)} & {th(t['sum'], 1)} & {sg(t['sum'] - t['before'])} & -- & {th(sum(cl[k][0] for k in ('ecal', 'hcal', 'hf')), 1)} & {th(cl['sum'], 1)} \\\\")
    L.append("\\newcommand{\\loneLayerRows}{%\n" + "\n".join(b) + "}")
    # the jets
    b = []
    names = {"ours": "our jet", "family": "family", "crowd": "crowd"}
    for j in M["jet_list"]:
        tr = f"{j['true_pt']:.1f} & {j['hw'] * LSB / j['true_pt']:.2f}" if j["true_pt"] else "-- & --"
        b.append(f"{names[j['tag']]} & {j['hw'] * LSB:.1f} & ${j['eta']:+.2f}$ & ${j['phi']:+.2f}$ & {j['seed'] * LSB:.1f} & {j['raw'] * LSB:.1f} & {j['pu'] * LSB:.1f} & "
                 f"{j['net'] * LSB:.1f} & {j['hw'] / j['net']:.2f} & {tr} \\\\")
    L.append("\\newcommand{\\loneJetRows}{%\n" + "\n".join(b) + "}")
    # our jet in the three samples
    b = []
    for s, lab in (("signal", "the family alone"), ("intime", "with its own crossing"), ("mixed", "with all sixteen crossings")):
        j = J[s]["our_jet"]["jet"]
        b.append(f"{lab} & {j['seed'] * LSB:.1f} & {j['raw'] * LSB:.1f} & {j['rings'] * LSB:.1f} & {j['pu'] * LSB:.1f} & {j['net'] * LSB:.1f} & "
                 f"$\\times{j['mult']}/512{j['add']:+d}$ & {j['hw'] * LSB:.1f} \\\\")
    L.append("\\newcommand{\\loneOurJetRows}{%\n" + "\n".join(b) + "}")
    # sums
    b = []
    lab = {"ETT": "$E_T^{\\mathrm{tot}}$ (ETT), towers to ring 28", "HTT": "$H_T$ (HTT), jets above $30\\GeV$ to ring 26",
           "ETM": "$E_T^{\\mathrm{miss}}$ (ETM), towers to ring 28", "ETMHF": "\\quad with the HF (ETMHF)", "HTM": "$H_T^{\\mathrm{miss}}$ (HTM)", "HTMHF": "\\quad with the HF (HTMHF)"}
    for k in ("ETT", "HTT", "ETM", "ETMHF", "HTM", "HTMHF"):
        b.append(f"{lab[k]} & " + " & ".join(f"{J[s]['sums'][k]['gev']:.1f}" for s in SAMPLES) + f" & {C['sums'][k]:.1f} \\\\")
    L.append("\\newcommand{\\loneSumRows}{%\n" + "\n".join(b) + "}")
    # the ladder
    b = []
    seeds = {"L1_SingleJet90": "\\texttt{HLT\\_PFJet110}, \\texttt{140}", "L1_SingleJet120": "\\texttt{HLT\\_PFJet200}",
             "L1_SingleJet180": "\\texttt{HLT\\_PFJet260} to \\texttt{550}", "L1_SingleJet60": "--", "L1_SingleJet35": "--", "L1_SingleJet200": "\\texttt{HLT\\_PFJet260} to \\texttt{550}"}
    lad = {s: {r["name"]: r for r in J[s]["ladder"]} for s in SAMPLES}
    for name in ("L1_SingleJet35", "L1_SingleJet60", "L1_SingleJet90", "L1_SingleJet120", "L1_SingleJet180", "L1_SingleJet200"):
        cells = []
        for s in SAMPLES:
            r = lad[s][name]
            cells.append(("yes, " if r["fired"] else "no, ") + sg(r["margin"]))
        b.append(f"\\texttt{{{name.replace('_', chr(92) + '_')}}} & {lad['mixed'][name]['threshold']:.0f} & " + " & ".join(cells) + f" & {seeds[name]} \\\\")
    L.append("\\newcommand{\\loneLadderRows}{%\n" + "\n".join(b) + "}")
    # the ledger of our jet
    j, ja = M["our_jet"]["jet"], J["signal"]["our_jet"]["jet"]
    gr = G["mixed"]["jet"]["rows"]
    NC = G["mixed"]["jet"]["ecal"]["cells"] + G["mixed"]["jet"]["hcal"]["cells"]
    b = [f"\\ledgerrow{{the photograph, \\akfour jet [0] (chapter 7)}}{{{PHOTO['pt']:.2f}}}{{{PHOTO['m']:.2f}}}{{{PHOTO['n']}}}{{--}}",
         f"\\ledgerrow{{what the frames of its circle hold (chapter 11)}}{{{gr['pt_frames']:.2f}}}{{--}}{{{th(NC)}}}{{--}}",
         f"\\ledgerrow{{the 81 towers of the Level-1 jet, the family alone}}{{{ja['raw'] * LSB:.1f}}}{{--}}{{81}}{{--}}",
         f"\\ledgerrow{{\\quad with the $960$ collisions of sixteen crossings}}{{{j['raw'] * LSB:.1f}}}{{--}}{{81}}{{{sg((j['raw'] - ja['raw']) * LSB)}}}",
         f"\\ledgerrow{{\\quad minus the pile-up estimate of nine rings}}{{{j['net'] * LSB:.1f}}}{{--}}{{--}}{{{sg(-j['pu'] * LSB)}}}",
         f"\\ledgerrow{{the Level-1 jet, calibrated}}{{{j['hw'] * LSB:.1f}}}{{--}}{{--}}{{{sg((j['hw'] - j['net']) * LSB)}}}",
         f"\\ledgerrow{{\\quad (the family alone: {ja['net'] * LSB:.1f} calibrated to)}}{{{ja['hw'] * LSB:.1f}}}{{--}}{{--}}{{--}}",
         f"\\ledgerrow{{after the yes: nothing was removed, nothing added}}{{{gr['pt_frames']:.2f}}}{{--}}{{{th(NC)}}}{{$+0.00$}}"]
    L.append("\\newcommand{\\loneJetLedgerRows}{%\n" + "\n".join(b) + "}")
    cj = C["jets"][1]
    b = [f"\\ledgerrow{{the photograph, \\akfour jet [0] (chapter 7)}}{{{CM_PHOTO['pt']:.2f}}}{{{CM_PHOTO['m']:.2f}}}{{{CM_PHOTO['n']}}}{{--}}",
         f"\\ledgerrow{{the 81 towers of its Level-1 jet, with $995$ collisions}}{{{cj['raw']:.1f}}}{{--}}{{81}}{{--}}",
         f"\\ledgerrow{{\\quad minus the pile-up estimate of nine rings}}{{{cj['net']:.1f}}}{{--}}{{--}}{{{sg(-cj['pu'])}}}",
         f"\\ledgerrow{{the Level-1 jet, calibrated}}{{{cj['et']:.1f}}}{{--}}{{--}}{{{sg(cj['et'] - cj['net'])}}}"]
    L.append("\\newcommand{\\loneJetLedgerCmsswRows}{%\n" + "\n".join(b) + "}")
    return "\n".join(L) + "\n"


def text(J, V) -> str:
    out = []
    for s in SAMPLES:
        N = J[s]
        out.append(f"== {s}")
        out.append("primitives: " + "; ".join(f"{k} {N['tp'][k]['n']} of {N['tp'][k]['towers']}, {N['tp'][k]['sum']:.1f} GeV" for k in ("EB", "EE", "HB", "HE", "HF", "all")))
        t = N["layer1"]["towers"]
        out.append(f"towers: {t['n']} of {t['of']}, {t['sum']:.1f} GeV (primitives {t['before']:.1f})")
        for j in N["jet_list"]:
            out.append(f"  jet {j['tag']:6s} {j['hw'] * LSB:6.1f} GeV eta {j['eta']:+.2f} phi {j['phi']:+.2f}  seed {j['seed'] * LSB:.1f}  9x9 {j['raw'] * LSB:.1f}  PU {j['pu'] * LSB:.1f}  left {j['net'] * LSB:.1f}"
                       + (f"  true {j['true_pt']:.1f}" if j["true_pt"] else ""))
        out.append("sums: " + ", ".join(f"{k} {N['sums'][k]['gev']:.1f}" for k in ("ETT", "HTT", "ETM", "ETMHF", "HTM", "HTMHF")))
        out.append(f"muons: {N['muons']['digis_all']} digis, {len(N['muons']['stubs'])} stubs, {N['muons']['stubs_now']} in our crossing, {len(N['muons']['candidates'])} candidates")
        G = N["menu"]
        out.append(f"menu: {G['n_fired']} of {G['algorithms']} fire ({G['n_fired_objects']} on objects, {G['n_fired_muon']} with a muon), {G['n_false']} do not, {G['n_unknown']} not evaluated")
        out.append("fired: " + " ".join(f["name"] for f in G["fired"]))
        out.append(f"decision: {'accepted' if G['final_or'] else 'not accepted'}; the event is as chapter 11 left it")
    return "\n".join(out) + "\n"


def record_tables(J) -> str:
    N = J["mixed"]
    L = []
    hdr = "Standalone Level-1 Summary  (standalone_L1T.py: the family alone, with its own bunch crossing, with all sixteen)"
    L.append(f" --------  {hdr}  ----------")
    L += [" " + x for x in text(J, None).splitlines()]
    L.append(f" --------  End {hdr}  ----------")
    L.append("")
    hdr = ("Standalone Level-1 Jet Listing  (family with crowd: tag, ET [GeV], eta, phi, tower ieta, iphi, seed, 81 towers, nine rings, pile-up, left [GeV],"
           " multiplier/512, addend [counts], true jet pT)")
    L.append(f" --------  {hdr}  ----------")
    for n, j in enumerate(N["jet_list"]):
        L.append(f" {n:3d} {j['tag']:6s} {j['hw'] * LSB:7.1f} {j['eta']:7.3f} {j['phi']:7.3f} {j['ieta']:4d} {j['iphi']:3d} {j['seed'] * LSB:6.1f} {j['raw'] * LSB:6.1f} {j['rings'] * LSB:7.1f}"
                 f" {j['pu'] * LSB:6.1f} {j['net'] * LSB:6.1f} {j['mult']:5d} {j['add']:4d} " + (f"{j['true_pt']:7.2f}" if j["true_pt"] else "      -"))
    L.append(f" --------  End {hdr}  ----------")
    L.append("")
    hdr = "Standalone Level-1 Tower Listing  (the 9 x 9 towers of our Level-1 jet, counts of 0.5 GeV; rows: eta, columns: phi; the seed in the middle)"
    L.append(f" --------  {hdr}  ----------")
    for row in N["our_jet"]["jet"]["window"]:
        L.append(" " + " ".join(f"{v:4d}" for v in row))
    L.append(f" --------  End {hdr}  ----------")
    L.append("")
    hdr = "Standalone Level-1 Decision  (algorithms of L1Menu_Collisions2025_v1_0_0 that fire: bit, name)"
    L.append(f" --------  {hdr}  ----------")
    for f in N["menu"]["fired"]:
        L.append(f" {f['index']:4d} {f['name']}")
    L.append(f" --------  End {hdr}  ----------")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-i", "--input", type=Path, default=HERE.parent.parent / "DIGI" / "event_DIGI.lhe")
    ap.add_argument("-o", "--output", type=Path, default=HERE.parent / "event_L1T.lhe")
    ap.add_argument("--tables", type=Path, default=HERE / "l1t_ledger")
    ap.add_argument("-v", "--verbose", action="count", default=0)
    a = ap.parse_args()
    J, V, G = load()
    a.tables.with_suffix(".tex").write_text(latex(J, V, G))
    txt = text(J, V)
    a.tables.with_suffix(".txt").write_text(txt)
    rec = a.input.read_text()
    if not rec.endswith("\n"):
        rec += "\n"
    a.output.write_text(rec + "\n" + record_tables(J))
    print(txt if a.verbose else f"tables_L1T: {a.output} written")


if __name__ == "__main__":
    main()
