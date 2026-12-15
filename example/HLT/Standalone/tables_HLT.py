#!/usr/bin/env python3
"""The tables of chapter 14 and its record, from the JSON files of standalone_HLT.py and validate_HLT.py.

  python3 tables_HLT.py            # writes hlt_ledger.tex (macros \\hlt...Rows), hlt_ledger.txt and
                                   # ../event_HLT.lhe = the record of chapter 13 + the tables of the second checkpoint

Dependencies: none beyond the standard library.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PHOTO = dict(pt=99.83, m=14.83, n=31)           # the anti-kT jet [0] of chapter 7
PHOTO_BY = {"charged hadron": (17, 68.3), "photon": (13, 22.8), "neutral hadron": (1, 9.0)}
CM_PHOTO = dict(pt=117.79, m=16.72, n=24)
VARIANTS = [("signal", "the family alone"), ("mixed", "with its crowd"), ("mixednol1_nol1", "\\quad no offset correction"),
            ("mixedallvtx_allvtx", "\\quad tracks of all $31$ vertices")]


def th(x, nd=0):
    return f"{x:,.{nd}f}".replace(",", "\\,")


def sg(x, nd=1):
    return "$" + ("+" if x >= 0 else "-") + th(abs(x), nd) + "$"


def tt(name):
    return "\\texttt{" + name.replace("_", "\\_") + "}"


def load():
    J = {s: json.loads((HERE / f"standalone_HLT_{s}.json").read_text()) for s, _ in VARIANTS}
    V = json.loads((HERE / "validate_HLT.json").read_text())
    return J, V


def latex(J, V) -> str:
    M, C = J["mixed"], V["cmssw"]
    L = ["% written by example/HLT/Standalone/tables_HLT.py: do not edit"]
    b = []
    for name, r in M["raw2digi"]["collections"].items():
        note = "identical" + (f"; ${th(r['unpacked'] - r['packed'])}$ more, empty" if r["unpacked"] != r["packed"] else "")
        b.append(f"{name} & {th(r['packed'])} & {th(r['unpacked'])} & {note} \\\\")
    L.append("\\newcommand{\\hltRoundRows}{%\n" + "\n".join(b) + "}")
    # rec-hits
    b = []
    for k in ("EB", "EE", "HB", "HE"):
        r = M["calo"]["rechits"][k]; v = V["rechits"][k]
        b.append(f"{k} & {th(r['rechits'])} & {th(r['simple'], 1)} & {th(r['fit'], 1)} & {th(r['true'], 1)} & {th(r['oot'], 1)} & {v['simple_median']:.2f} & {v['fit_median']:.2f} \\\\")
    L.append("\\newcommand{\\hltRechitRows}{%\n" + "\n".join(b) + "}")
    # jets against the true ones
    b = []
    f = lambda v: "--" if v is None else f"{v:.1f}"
    for n, j in enumerate(V["jets"]["list"]):
        lab = "our jet" if n == 0 else "family"
        b.append(f"{lab} & {j['true']:.1f} & ${j['eta']:+.2f}$ & {f(j['l1'])} & {f(j['calo_raw'])} & {f(j['calo'])} & {f(j['pf_raw'])} & {f(j['pf'])} & {j['pf'] / j['true']:.2f} \\\\")
    L.append("\\newcommand{\\hltJetRows}{%\n" + "\n".join(b) + "}")
    # vertices
    b = []
    for n, v in enumerate(M["tracking"]["vertices"]["list"][:6]):
        b.append(f"{n} & ${v['z']:+.3f}$ & {v['n']} & {th(v['sumpt2'], 1)} & {v['sumpt2'] / M['tracking']['vertices']['list'][0]['sumpt2']:.2f} & {'kept' if v['kept'] else '--'} \\\\")
    L.append("\\newcommand{\\hltVertexRows}{%\n" + "\n".join(b) + "}")
    # particles
    b = []
    oj = M["our_jet"]["pf"]
    for k in ("charged hadron", "photon", "neutral hadron", "HF hadronic", "HF electromagnetic"):
        r = M["pf"]["cands"]["by"][k]
        t = PHOTO_BY.get(k)
        b.append(f"{k} & {th(r['n'])} & {th(r['pt'], 1)} & {oj['n_by'][k]} & {oj['pt_by'][k]:.1f} & " + (f"{t[0]} & {t[1]:.1f}" if t else "-- & --") + " \\\\")
    b.append("\\midrule")
    b.append(f"all & {th(M['pf']['cands']['n'])} & {th(M['pf']['cands']['pt'], 1)} & {oj['n']} & {sum(oj['pt_by'].values()):.1f} & {PHOTO['n']} & {sum(v[1] for v in PHOTO_BY.values()):.1f} \\\\")
    L.append("\\newcommand{\\hltParticleRows}{%\n" + "\n".join(b) + "}")
    # the paths
    b = []
    for p in M["decision"]["paths"]:
        if p["stage"] == "seed":
            b.append(f"{tt(p['name'])} & {tt(p['seed'])} & -- & -- & -- & seed did not fire \\\\")
        else:
            verdict = "\\textbf{accepted}" if p["accept"] else "stopped by its " + p["stage"]
            cv = f"{p['calo_value']:.1f} $>$ {p['calo_cut']}" if p.get("calo_cut") else "--"
            b.append(f"{tt(p['name'])} & {tt(p['seed'])} & {cv} & {p['value']:.1f} & {sg(p['margin'])} & {verdict} \\\\")
    L.append("\\newcommand{\\hltPathRows}{%\n" + "\n".join(b) + "}")
    # our jet in the variants
    b = []
    for s, lab in VARIANTS:
        N = J[s]; o = N["our_jet"]
        best = f"\\texttt{{PFJet{N['decision']['best_single']}}}"
        b.append(f"{lab} & {N['pf']['jets']['rho']:.1f} & {o['tracks']['n']} / {o['tracks']['pt']:.1f} & {o['calo']['raw']:.1f} & {o['calo']['pt']:.1f} & {o['pf']['raw']:.1f} & "
                 f"{o['pf']['l1']:.3f} & {o['pf']['l2']:.3f} & {o['pf']['pt']:.1f} & {N['decision']['leading']['ht']:.0f} & {N['decision']['n_accept']} \\\\")
    L.append("\\newcommand{\\hltOurJetRows}{%\n" + "\n".join(b) + "}")
    # three ways
    o = M["our_jet"]; j0, j1 = V["jec"]
    b = [f"correction of the \\CMSSW jet of ${j1['raw']:.1f}\\GeV$: L1FastJet, total & {j1['l1']:.4f}, {j1['total']:.4f} & {j1['l1_cmssw']:.4f}, {j1['total_cmssw']:.4f} \\\\",
         f"correction of the \\CMSSW jet of ${j0['raw']:.1f}\\GeV$: L1FastJet, total & {j0['l1']:.4f}, {j0['total']:.4f} & {j0['l1_cmssw']:.4f}, {j0['total_cmssw']:.4f} \\\\",
         f"\\antikt jets of $300$ particles; largest difference [GeV] & {V['clustering']['jets']}; 0.0 & {V['clustering']['jets']} (brute force) \\\\",
         f"signal vertex: found $-$ true [$\\mu$m] & ${V['vertices']['dz_um']:+.0f}$ & ${C['tracking']['dz_um']:+d}$ \\\\",
         "\\midrule",
         f"raw event [kB] & {th(M['raw2digi']['kb'], 1)} & {th(C['raw']['kb'], 1)} \\\\",
         f"calorimeter towers, $\\sum E_T$ [GeV] & {th(M['calo']['towers']['n'])}, {th(M['calo']['towers']['et'], 1)} & {th(C['towers']['n'])}, {th(C['towers']['et'], 1)} \\\\",
         f"\\rhoPU, calorimeter / Particle Flow [GeV] & {M['calo']['jets']['rho']:.1f} / {M['pf']['jets']['rho']:.1f} & {C['rho']['calo']:.1f} / {C['rho']['pf']:.1f} \\\\",
         f"pixel tracks, vertices, vertices kept & {th(M['tracking']['pixel_tracks']['tracks'])}, {M['tracking']['vertices']['n']}, {M['tracking']['vertices']['kept']} & {th(C['tracking']['pixel_tracks'])}, {C['tracking']['pixel_vertices']}, {C['tracking']['kept']} \\\\",
         f"full tracks; particles & {M['tracking']['full']['tracks']}; {th(M['pf']['cands']['n'])} & {C['tracking']['full']}; {th(C['pf']['n'])} \\\\",
         f"our jet: true $\\to$ Level-1 [GeV] & {o['true_pt']:.1f} $\\to$ {o['l1']:.1f} & {C['b']['gen']:.1f} $\\to$ {C['b']['l1']:.1f} \\\\",
         f"\\quad calorimeter jet, raw $\\to$ corrected & {o['calo']['raw']:.1f} $\\to$ {o['calo']['pt']:.1f}$^\\ast$ & {C['b']['calo_raw']:.1f} $\\to$ {C['b']['calo']:.1f} \\\\",
         f"\\quad Particle-Flow jet, raw $\\to$ corrected & {o['pf']['raw']:.1f} $\\to$ {o['pf']['pt']:.1f} & {C['b']['pf_raw']:.1f} $\\to$ {C['b']['pf']:.1f} \\\\",
         f"highest single-jet path accepted & \\texttt{{HLT\\_PFJet{M['decision']['best_single']}}} & {tt(C['decision']['best'])} \\\\"]
    L.append("\\newcommand{\\hltNumbersRows}{%\n" + "\n".join(b) + "}")
    # the ledger
    A = J["signal"]["our_jet"]
    pf, ca = o["pf"], o["calo"]
    after_l1 = pf["raw"] * pf["l1"]
    b = [f"\\ledgerrow{{the photograph, \\akfour jet [0] (chapter 7)}}{{{PHOTO['pt']:.2f}}}{{{PHOTO['m']:.2f}}}{{{PHOTO['n']}}}{{--}}",
         f"\\ledgerrow{{the Level-1 jet (chapter 12)}}{{{o['l1']:.1f}}}{{--}}{{81}}{{--}}",
         f"\\ledgerrow{{the towers in its circle}}{{{o['towers']['et']:.1f}}}{{--}}{{{o['towers']['n']}}}{{--}}",
         f"\\ledgerrow{{the calorimeter jet, raw}}{{{ca['raw']:.1f}}}{{{ca['mass']:.2f}}}{{{ca['n']}}}{{--}}",
         f"\\ledgerrow{{\\quad corrected online (stand-in table)}}{{{ca['pt']:.1f}}}{{--}}{{--}}{{{sg(ca['pt'] - ca['raw'])}}}",
         f"\\ledgerrow{{the tracks in its circle}}{{{o['tracks']['pt']:.1f}}}{{--}}{{{o['tracks']['n']}}}{{--}}",
         f"\\ledgerrow{{the Particle-Flow jet, raw}}{{{pf['raw']:.1f}}}{{{pf['mass']:.2f}}}{{{pf['n']}}}{{--}}",
         f"\\ledgerrow{{\\quad minus the crowd (L1FastJet, $\\times{pf['l1']:.3f}$)}}{{{after_l1:.1f}}}{{--}}{{--}}{{{sg(after_l1 - pf['raw'])}}}",
         f"\\ledgerrow{{\\quad the HLT jet (L2Relative, $\\times{pf['l2']:.3f}$)}}{{{pf['pt']:.1f}}}{{--}}{{--}}{{{sg(pf['pt'] - after_l1)}}}",
         f"\\ledgerrow{{\\quad (the family alone: {A['pf']['raw']:.1f} corrected to)}}{{{A['pf']['pt']:.1f}}}{{--}}{{{A['pf']['n']}}}{{--}}"]
    L.append("\\newcommand{\\hltJetLedgerRows}{%\n" + "\n".join(b) + "}")
    cb = C["b"]
    a1 = cb["pf_raw"] * cb["pf_l1"]
    b = [f"\\ledgerrow{{the photograph, \\akfour jet [0] (chapter 7)}}{{{CM_PHOTO['pt']:.2f}}}{{{CM_PHOTO['m']:.2f}}}{{{CM_PHOTO['n']}}}{{--}}",
         f"\\ledgerrow{{the Level-1 jet (chapter 12)}}{{{cb['l1']:.1f}}}{{--}}{{81}}{{--}}",
         f"\\ledgerrow{{the calorimeter jet, raw}}{{{cb['calo_raw']:.1f}}}{{--}}{{--}}{{--}}",
         f"\\ledgerrow{{\\quad corrected online ($\\times{cb['calo_l1']:.3f}\\times{cb['calo_l2']:.3f}$)}}{{{cb['calo']:.1f}}}{{--}}{{--}}{{{sg(cb['calo'] - cb['calo_raw'])}}}",
         f"\\ledgerrow{{the Particle-Flow jet, raw}}{{{cb['pf_raw']:.1f}}}{{--}}{{22}}{{--}}",
         f"\\ledgerrow{{\\quad minus the crowd (L1FastJet, $\\times{cb['pf_l1']:.3f}$)}}{{{a1:.1f}}}{{--}}{{--}}{{{sg(a1 - cb['pf_raw'])}}}",
         f"\\ledgerrow{{\\quad the HLT jet (L2Relative, $\\times{cb['pf_l2']:.3f}$)}}{{{cb['pf']:.1f}}}{{--}}{{--}}{{{sg(cb['pf'] - a1)}}}"]
    L.append("\\newcommand{\\hltJetLedgerCmsswRows}{%\n" + "\n".join(b) + "}")
    return "\n".join(L) + "\n"


def text(J, V) -> str:
    out = []
    for s, lab in VARIANTS:
        N = J[s]; o = N["our_jet"]; T = N["tracking"]
        out.append(f"== {s} ({lab.replace(chr(92) + 'quad ', '').replace('$', '')})")
        out.append(f"raw event: {N['raw2digi']['feds']} blocks, {N['raw2digi']['kb']:.1f} kB, unpacked identical: {N['raw2digi']['identical']}")
        out.append(f"calorimeters: {N['calo']['n_rechits']} rec-hits, {N['calo']['towers']['n']} towers with {N['calo']['towers']['et']:.1f} GeV, rho {N['calo']['jets']['rho']:.2f}, {N['calo']['jets']['n']} jets")
        out.append(f"tracker: {T['pixel_clusters']} pixel and {T['strip_clusters']} strip clusters, {T['pixel_tracks']['tracks']} pixel tracks, {T['vertices']['n']} vertices ({T['vertices']['kept']} kept), {T['full']['tracks']} full tracks")
        out.append(f"particle flow: {N['pf']['cands']['n']} particles with {N['pf']['cands']['pt']:.1f} GeV, rho {N['pf']['jets']['rho']:.2f}, {N['pf']['jets']['n']} jets")
        out.append(f"our jet: true {o['true_pt']:.2f}, L1 {o['l1']:.1f}, calo {o['calo']['raw']:.1f} -> {o['calo']['pt']:.1f}, PF {o['pf']['raw']:.1f} x {o['pf']['l1']:.3f} x {o['pf']['l2']:.3f} -> {o['pf']['pt']:.1f} GeV")
        out.append(f"decision: {N['decision']['n_accept']} of {len(N['decision']['paths'])} jet paths accept: " + " ".join(N["decision"]["accepted"]))
    return "\n".join(out) + "\n"


def record_tables(J) -> str:
    N = J["mixed"]
    L = []

    def block(hdr, rows):
        L.append(f" --------  {hdr}  ----------")
        L.extend(" " + r for r in rows)
        L.append(f" --------  End {hdr}  ----------")
        L.append("")
    block("Standalone HLT Summary  (standalone_HLT.py: the family alone, with all sixteen crossings, and two variants)", text(J, None).splitlines())
    block("Standalone HLT Calo Jet Listing  (family with crowd: corrected pT, raw pT [GeV], eta, phi, mass, towers, EM fraction, L1FastJet, L2Relative (stand-in), true jet pT)",
          [f"{n:3d} {j['pt']:7.2f} {j['raw']:7.2f} {j['eta']:7.3f} {j['phi']:7.3f} {j['mass']:6.2f} {j['n']:3d} {j['emf']:5.2f} {j['l1']:6.4f} {j['l2']:6.4f} " + (f"{j['true_pt']:7.2f}" if j.get("true_pt") else "      -")
           for n, j in enumerate(N["calo"]["list"])])
    block("Standalone HLT PF Jet Listing  (corrected pT, raw pT [GeV], eta, phi, mass, particles, fractions charged / photon / neutral / HF, L1FastJet, L2Relative, true jet pT)",
          [f"{n:3d} {j['pt']:7.2f} {j['raw']:7.2f} {j['eta']:7.3f} {j['phi']:7.3f} {j['mass']:6.2f} {j['n']:3d} {j['frac']['charged hadron']:5.2f} {j['frac']['photon']:5.2f} {j['frac']['neutral hadron']:5.2f} "
           f"{j['frac']['HF hadronic'] + j['frac']['HF electromagnetic']:5.2f} {j['l1']:6.4f} {j['l2']:6.4f} " + (f"{j['true_pt']:7.2f}" if j.get("true_pt") else "      -") for n, j in enumerate(N["pf"]["list"])])
    block("Standalone HLT Vertex Listing  (z [cm], pixel tracks, sum pT^2 [GeV^2], kept)",
          [f"{n:3d} {v['z']:8.4f} {v['n']:4d} {v['sumpt2']:9.2f} {int(v['kept'])}" for n, v in enumerate(N["tracking"]["vertices"]["list"])])
    block("Standalone HLT Decision  (path, seed, seed fired, stage reached, value, margin [GeV])",
          [f"{p['name']:18s} {p['seed']:24s} {int(p['seed_fired'])} {p['stage']:8s} " + (f"{p['value']:7.2f} {p['margin']:+7.2f}" if p["stage"] != "seed" else "      -       -") for p in N["decision"]["paths"]])
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-i", "--input", type=Path, default=HERE.parent.parent / "FED" / "event_FED.lhe")
    ap.add_argument("-o", "--output", type=Path, default=HERE.parent / "event_HLT.lhe")
    ap.add_argument("--tables", type=Path, default=HERE / "hlt_ledger")
    ap.add_argument("-v", "--verbose", action="count", default=0)
    a = ap.parse_args()
    J, V = load()
    a.tables.with_suffix(".tex").write_text(latex(J, V))
    txt = text(J, V)
    a.tables.with_suffix(".txt").write_text(txt)
    rec = a.input.read_text()
    if not rec.endswith("\n"):
        rec += "\n"
    a.output.write_text(rec + "\n" + record_tables(J))
    print(txt if a.verbose else f"tables_HLT: {a.output} written")


if __name__ == "__main__":
    main()
