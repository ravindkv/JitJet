#!/usr/bin/env python3
"""Chapter 14 of JitJet: port the jet energy corrections of the High-Level Trigger into release_tables_HLT.json.

The HLT corrects its jets with payloads of the global tag (JetCorrectionsRecord, labels AK4PFHLT, AK8PFHLT, AK4CaloHLT:
JetCorrectorParametersCollection_Run3Winter24Digi_*). The particle-flow ones are public as text files,

  https://github.com/cms-jet/JECDatabase/tree/master/textFiles/Winter24HLT_V1_MC
      Winter24HLT_V1_MC_L1FastJet_AK4PFHLT.txt    Winter24HLT_V1_MC_L2Relative_AK4PFHLT.txt   (and AK8PFHLT)

118 records each, binned in eta and phi, the formulas and the split bins that the log of JitJetSW chapter 14 prints for
the payload. This script reads the four files from a flat directory and writes the one JSON that release_HLT.py loads.

  python3 port_release_HLT.py --flat DIR                 # DIR holds the four text files
  python3 port_release_HLT.py --flat DIR --calo DIR2     # ... and a text dump of AK4CaloHLT (L1FastJet, L2Relative), when there is one

The calorimeter payload (AK4CaloHLT) is not in the public folder. Until a text dump of it is given with --calo, the JSON
carries no "AK4CaloHLT" entry and release_HLT.py corrects calorimeter jets with a stand-in (see CALO_STANDIN there).
L3Absolute and L2L3Residual are the formula "1" in simulation and are not ported.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = "cms-jet/JECDatabase, textFiles/Winter24HLT_V1_MC"


def read_level(path: Path) -> dict:
    """One text file of JetCorrectorParameters: a header in braces, then one record per line."""
    lines = [ln for ln in path.read_text().splitlines() if ln.strip()]
    head = lines[0].strip().strip("{}").split()
    nbin = int(head[0]); binvar = head[1:1 + nbin]
    npar = int(head[1 + nbin]); parvar = head[2 + nbin:2 + nbin + npar]
    formula, level = head[2 + nbin + npar], head[-1]
    rec = []
    for ln in lines[1:]:
        v = [float(x) for x in ln.split()]
        b, rest = v[:2 * nbin], v[2 * nbin:]
        n = int(rest[0]); rest = rest[1:1 + n]
        rec.append(dict(bins=b, ranges=rest[:2 * npar], par=rest[2 * npar:]))
    return dict(level=level, formula=formula, binvar=binvar, parvar=parvar, records=rec, file=path.name)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--flat", type=Path, required=True, help="directory with the four Winter24HLT_V1_MC text files")
    ap.add_argument("--calo", type=Path, help="directory with a text dump of AK4CaloHLT (files *L1FastJet_AK4CaloHLT.txt, *L2Relative_AK4CaloHLT.txt)")
    ap.add_argument("-o", "--out", type=Path, default=HERE / "release_tables_HLT.json")
    a = ap.parse_args()
    T = dict(source=SOURCE, payload="JetCorrectorParametersCollection_Run3Winter24Digi_<label>", jec={})
    for label in ("AK4PFHLT", "AK8PFHLT"):
        T["jec"][label] = {lv: read_level(a.flat / f"Winter24HLT_V1_MC_{lv}_{label}.txt") for lv in ("L1FastJet", "L2Relative")}
    if a.calo:
        T["jec"]["AK4CaloHLT"] = {lv: read_level(next(a.calo.glob(f"*{lv}_AK4CaloHLT.txt"))) for lv in ("L1FastJet", "L2Relative")}
    a.out.write_text(json.dumps(T, separators=(",", ":")))
    for label, L in T["jec"].items():
        print(f"{label}: " + "; ".join(f"{lv} {len(P['records'])} records, bins {'x'.join(P['binvar'])}" for lv, P in L.items()))
    print(f"wrote {a.out.name} ({a.out.stat().st_size / 1024:.0f} kB)" + ("" if a.calo else "; no AK4CaloHLT: the stand-in of release_HLT.py is used"))


if __name__ == "__main__":
    main()
