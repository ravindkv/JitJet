#!/usr/bin/env python3
"""Port the pulse shapes of the CMSSW release to one small file, release_shapes_DIGI.npz.

The digitisers of CMSSW read three pulse shapes as tables: the pulse of an ECAL barrel crystal and of an endcap
crystal (SimCalorimetry/EcalSimAlgos/src/EBShape.cc and EEShape.cc, 500 values 1 ns apart; the 2025 global tag
replaces them by the payload EcalSimPulseShapePhaseI, which is the same curve to the second digit) and the pulse of
the APV25 chip of the strip tracker in deconvolution mode (SimTracker/SiStripDigitizer/data/APVShapeDeco_320.txt,
2001 values 0.1 ns apart, peak at 50 ns). The HCAL shapes are formulas and are ported in release_DIGI.py.

The files are public: https://github.com/cms-sw/cmssw, tag CMSSW_15_0_5. Give the directory that holds them:

  python3 port_release_DIGI.py --src /path/to/cmssw            # a checkout, or $CMSSW_RELEASE_BASE/src
  python3 port_release_DIGI.py --flat /path/to/three/files     # the three files side by side

Dependencies: numpy.
"""
import argparse
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FILES = {"eb": "SimCalorimetry/EcalSimAlgos/src/EBShape.cc", "ee": "SimCalorimetry/EcalSimAlgos/src/EEShape.cc",
         "apv": "SimTracker/SiStripDigitizer/data/APVShapeDeco_320.txt"}


def ecal_shape(text: str) -> np.ndarray:
    """The hard-coded array of EBShape.cc / EEShape.cc and its exponential tail, 500 values 1 ns apart."""
    body = text[text.index("aVec = {") + 8:]
    body = body[:body.index("};")]
    v = [float(x) for x in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", body)]
    m = re.search(r"for \(unsigned int i\((\d+)\); i != 500; \+\+i\)\s*aVec\.push_back\(exp\(([-\d.eE+]+) - ([\d.eE+-]+) \* \((.*?)\)\)\);", text, re.S)
    i0, a, b, arg = int(m.group(1)), float(m.group(2)), float(m.group(3)), m.group(4)
    assert len(v) == i0, (len(v), i0)
    for i in range(i0, 500):
        x = (i + 1.0) if "+ 1.0" in arg else (i - 151.0)
        v.append(float(np.exp(a - b * x)))
    return np.array(v)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, help="root of the CMSSW sources")
    ap.add_argument("--flat", type=Path, help="directory with EBShape.cc, EEShape.cc and APVShapeDeco_320.txt")
    ap.add_argument("-o", "--output", type=Path, default=HERE / "release_shapes_DIGI.npz")
    a = ap.parse_args()
    path = (lambda k: a.flat / Path(FILES[k]).name) if a.flat else (lambda k: a.src / FILES[k])
    eb = ecal_shape(path("eb").read_text())
    ee = ecal_shape(path("ee").read_text())
    apv = np.array([float(x) for line in path("apv").read_text().splitlines()
                    if line.strip() and not line.startswith("#") and not line.startswith("resolution") for x in line.split()])
    np.savez_compressed(a.output, eb=eb, ee=ee, apv=apv, apv_dt=0.1, ecal_dt=1.0)
    print(f"EB shape: {len(eb)} values, peak {eb.max():.4f} at {eb.argmax()} ns")
    print(f"EE shape: {len(ee)} values, peak {ee.max():.4f} at {ee.argmax()} ns")
    print(f"APV deconvolution shape: {len(apv)} values, peak {apv.max():.4f} at {apv.argmax() * 0.1:.1f} ns")
    print(f"wrote {a.output}")


if __name__ == "__main__":
    main()
