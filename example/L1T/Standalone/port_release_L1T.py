#!/usr/bin/env python3
"""Port the tables of the Level-1 trigger of the CMSSW release to one small file, release_tables_L1T.json.

The emulator of the Level-1 trigger is configured by tables, not by formulas. This script reads the public ones and
keeps what standalone_L1T.py needs:

  cms-sw/cmssw, tag CMSSW_15_0_5
    L1Trigger/L1TCalorimeter/python/caloParams_2024_v0_1_cfi.py     the Layer-1 scale factors (ECAL, HCAL, HF) and the
                                                                    parameters of Layer-2 (the payload of the 2025
                                                                    global tag, L1TCaloParams_static_2024_v0_1_mc)
  cms-data/L1Trigger-L1TCalorimeter (the files the python names)
    lut_pt_compress_2017v1.txt, lut_eta_compress_2017v1.txt         the address of the jet calibration
    lut_calib_2023v0_ECALZS_PhiRing.txt                             the jet calibration: a multiplier and an addend
    metPumLUT_2023v0_puppiMet_fit.txt                               the tower threshold of the missing energy
    egCompressLUT_v4.txt                                            its address: the number of towers, compressed
  cms-l1-dpg/L1MenuRun3
    development/L1Menu_Collisions2025_v1_0_0/L1Menu_Collisions2025_v1_0_0.xml     the menu of 2025: 465 algorithms

  python3 port_release_L1T.py --flat /path/to/the/seven/files      # side by side, the menu as menu.xml or by its name

Dependencies: none (standard library).
"""
import argparse
import ast
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
MENU = "L1Menu_Collisions2025_v1_0_0"


def lut(path: Path):
    out = {}
    for line in path.read_text().splitlines():
        line = line.split("#")[0].split()
        if len(line) >= 2:
            out[int(line[0])] = int(line[1])
    return [out.get(i, 0) for i in range(max(out) + 1)]


def py_list(text: str, name: str):
    m = re.search(name + r"\s*=\s*(?:cms\.\w+\()?\s*(\[.*?\])", text, re.S)
    return list(ast.literal_eval(re.sub(r"#.*", "", m.group(1))))


def py_value(text: str, name: str):
    m = re.search(name + r"\s*=\s*([^,#\n]+)", text)
    return ast.literal_eval(m.group(1).strip())


def menu(path: Path):
    root = ET.parse(path).getroot()
    algos = []
    for a in root.findall("algorithm"):
        cuts = {c.find("name").text: dict(object=c.find("object").text or "", type=c.find("type").text,
                                         min=float(c.find("minimum").text), max=float(c.find("maximum").text),
                                         data=c.find("data").text or "") for c in a.findall("cut")}
        objs = {o.find("name").text: dict(type=o.find("type").text, op=o.find("comparison_operator").text,
                                          threshold=float(o.find("threshold").text), bx=int(o.find("bx_offset").text))
                for o in a.findall("object_requirement")}
        ext = {e.find("name").text: int(e.find("bx_offset").text) for e in a.findall("external_requirement")}
        algos.append(dict(name=a.find("name").text, index=int(a.find("index").text), expression=" ".join(a.find("expression").text.split()),
                          cuts=cuts, objects=objs, externals=ext))
    return dict(name=root.find("name").text, algorithms=sorted(algos, key=lambda x: x["index"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--flat", type=Path, required=True, help="directory with the seven files")
    ap.add_argument("-o", "--output", type=Path, default=HERE / "release_tables_L1T.json")
    a = ap.parse_args()
    cfi = (a.flat / "caloParams_2024_v0_1_cfi.py").read_text()
    T = dict(source="CMSSW_15_0_5: caloParams_2024_v0_1_cfi.py; cms-data/L1Trigger-L1TCalorimeter; cms-l1-dpg/L1MenuRun3 " + MENU)
    L1 = {}
    for det, n in (("ECal", 28), ("HCal", 28), ("HF", 12)):
        bins = py_list(cfi, f"layer1{det}ScaleETBins")
        sf = py_list(cfi, f"layer1{det}ScaleFactors")
        assert len(sf) == len(bins) * n, (det, len(sf), len(bins), n)
        L1[det] = dict(et_bins=bins, factors=[sf[i * n:(i + 1) * n] for i in range(len(bins))])
    T["layer1"] = L1
    T["layer2"] = dict(jetSeedThreshold=py_value(cfi, "jetSeedThreshold"), jetPUSUsePhiRing=py_value(cfi, "jetPUSUsePhiRing"),
                       jetCalibrationLUTFile=py_value(cfi, "jetCalibrationLUTFile"), etSumMetPUSLUTFile=py_value(cfi, "etSumMetPUSLUTFile"),
                       etSumEtaMin=py_list(cfi, "etSumEtaMin"), etSumEtaMax=py_list(cfi, "etSumEtaMax"), etSumEtThreshold=py_list(cfi, "etSumEtThreshold"),
                       egPUSParams=[1, 4, 32],
                       jetCompressPt=lut(a.flat / "lut_pt_compress_2017v1.txt"), jetCompressEta=lut(a.flat / "lut_eta_compress_2017v1.txt"),
                       jetCalibration=lut(a.flat / "lut_calib_2023v0_ECALZS_PhiRing.txt"),
                       metPum=lut(a.flat / "metPumLUT_2023v0_puppiMet_fit.txt"),
                       compressNTT4=lut(a.flat / "egCompressLUT_v4.txt")[416:416 + 256])
    mp = a.flat / f"{MENU}.xml"
    T["menu"] = menu(mp if mp.exists() else a.flat / "menu.xml")
    a.output.write_text(json.dumps(T, separators=(",", ":")))
    n = len(T["menu"]["algorithms"])
    print(f"Layer-1 scale factors: ECAL {len(L1['ECal']['et_bins'])} x 28, HCAL {len(L1['HCal']['et_bins'])} x 28, HF {len(L1['HF']['et_bins'])} x 12")
    print(f"jet calibration: {len(T['layer2']['jetCalibration'])} addresses; missing-energy thresholds: {len(T['layer2']['metPum'])} addresses")
    print(f"menu {T['menu']['name']}: {n} algorithms")
    print(f"wrote {a.output} ({a.output.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
