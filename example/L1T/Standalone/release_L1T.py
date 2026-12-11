#!/usr/bin/env python3
"""The numbers of the first checkpoint: every parameter standalone_L1T.py is configured with, and where it is from.

  [release]  a file of CMSSW_15_0_5 or of the menu, read by port_release_L1T.py into release_tables_L1T.json
             (Layer-1 scale factors, jet calibration, tower thresholds of the missing energy, the 465 algorithms)
  [python]   a number written in the C++ or python of the release (the jet mask, the seed, the tower grid)
  [payload]  a database value, taken from the CMSSW companion of this stop (JitJetSW, chapter 12)
  [ours]     our own choice, listed in OURS

The parameters of the trigger primitives and of the readout (weights, thresholds, flags) were collected for chapter 11
and stay in ../../DIGI/Standalone/release_DIGI.py; this file imports them.

  python3 release_L1T.py          # prints a summary of the tables

Dependencies: numpy.
"""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DIGIDIR = HERE.parent.parent / "DIGI" / "Standalone"
sys.path.insert(0, str(DIGIDIR))
import release_DIGI as rd            # noqa: E402

TABLES = json.loads((HERE / "release_tables_L1T.json").read_text())

# ---------------------------------------------------------------------------------------------------- the clock
BX_NS = 25.0
# The clock of the machine. The ring has 3564 places for a bunch, 25 ns apart, and a proton goes round 11,245 times a
# second: 3564 x 11,245.5 = 40.08 million places pass CMS every second. This is the "40 MHz" of the LHC, and it is the
# rate of the clock, not of the collisions: a place is a collision only if both beams have a bunch in it. The design of
# the LHC fills 2808 places (trains of 72 bunches with gaps for the injection and the dump kickers, and one gap of
# 3 microseconds to dump the beam); the fills of 2024 and 2025 had about 2350 to 2460 colliding pairs in CMS.
ORBIT_BUNCHES = 3564                # places for a bunch in the ring
ORBIT_HZ = 11245.5                  # turns per second (26.659 km at the speed of light)
LHC_BUNCH_HZ = ORBIT_BUNCHES * ORBIT_HZ             # 40.08 MHz: the bunch clock, 25 ns
FILLED_BUNCHES = 2400               # bunch pairs that collide in CMS in a fill of 2025 (round number)  [ours: order of magnitude]
DESIGN_BUNCHES = 2808               # the design filling of the LHC
ABORT_GAP_BX = 119                  # the 3 microseconds without beam in which the dump kicker rises
L1_LATENCY_BX = 160                 # [python] the accept comes about 4 microseconds after the crossing: 160 crossings
APV_PIPELINE = 192                  # cells of the analogue memory of a strip chip (chapter 11): the latency may be 160
APV_BUFFER = APV_PIPELINE - L1_LATENCY_BX           # ... and 32 cells are kept for crossings that got a yes and wait to be read
L1_RATE_HZ = 110.0e3                # the rate the readout of CMS can follow in Run 3
DT_DRIFT_BX = 15                    # a drift tube needs up to 382 ns to collect its electrons (chapter 11): 15 crossings
FIBRE_NS_PER_M = 5.0                # light in a fibre: two thirds of c
HLT_RATE_HZ = 2.0e3                 # what goes to storage (prompt stream, order of magnitude)

# ---------------------------------------------------------------------------------------------------- the tower grid
# [python] L1Trigger/L1TCalorimeter/src/CaloTools.cc, towerEtas: edges in |eta| of the towers |ieta| = 1..41. The towers
# of the firmware are numbered without the unused ring 29: its "MP" index runs 1..40, and 29..40 are the HF.
TOWER_ETA = np.array([0, 0.087, 0.174, 0.261, 0.348, 0.435, 0.522, 0.609, 0.696, 0.783, 0.870,
                      0.957, 1.044, 1.131, 1.218, 1.305, 1.392, 1.479, 1.566, 1.653, 1.740, 1.830,
                      1.930, 2.043, 2.172, 2.322, 2.5, 2.650, 2.853, 3.139, 3.314, 3.489, 3.664,
                      3.839, 4.013, 4.191, 4.363, 4.538, 4.716, 4.889, 5.191, 5.191])
N_MP, N_PHI = 40, 72
TOWER_LSB = 0.5                     # GeV of transverse energy per count, primitives, towers and jets alike
TOWER_MAX = 511                     # 9 bits
TP_MAX = 255                        # 8 bits


def mp_to_calo(mp):
    """MP index 1..40 (signed) -> tower ieta 1..28, 30..41 (signed)."""
    mp = np.asarray(mp)
    return np.where(np.abs(mp) > 28, mp + np.sign(mp), mp)


def calo_to_mp(ieta):
    ieta = np.asarray(ieta)
    return np.where(np.abs(ieta) > 29, ieta - np.sign(ieta), ieta)


def tower_eta(ieta):
    """Centre of a tower in pseudorapidity (CaloTools::towerEta)."""
    a = np.abs(np.asarray(ieta))
    return np.sign(ieta) * 0.5 * (TOWER_ETA[a - 1] + TOWER_ETA[a])


def tower_phi(iphi):
    """Centre of a tower in azimuth. Our towers start at -pi: iphi = 0..71 covers -pi + iphi x 5 degrees (CMS counts
    iphi = 1..72 from phi = 0; only the name of a tower differs)."""
    return -math.pi + (np.asarray(iphi) + 0.5) * (2 * math.pi / N_PHI)


# ---------------------------------------------------------------------------------------------------- Layer-1
# [release] caloParams_2024_v0_1_cfi.py, the payload L1TCaloParams_static_2024_v0_1_mc of the 2025 global tag. For each
# calorimeter a list of bin edges in the transverse energy of the primitive and, per bin, one factor per tower ring.
L1_SF = {k: dict(et_bins=np.array(v["et_bins"], float), factors=np.array(v["factors"], float)) for k, v in TABLES["layer1"].items()}


def layer1_lut(det: str) -> np.ndarray:
    """The table Layer-1 looks a primitive up in: [ring, 8-bit count] -> calibrated count
    (L1Trigger/L1TCaloLayer1/src/L1TCaloLayer1FetchLUTs.cc). The product is cut, not rounded. In the HF a primitive is
    10 degrees wide (20 beyond |ieta| = 39) and is sent to two (four) towers of 5 degrees: half (a quarter) to each."""
    sf = L1_SF[det]
    c = np.arange(256)
    lin = c * TOWER_LSB
    b = np.minimum(np.searchsorted(sf["et_bins"], lin, side="right"), len(sf["et_bins"]) - 1)      # first edge with lin < edge
    cal = lin[None, :] * sf["factors"][b, :].T / TOWER_LSB                                            # (ring, count)
    if det == "HF":
        share = np.where(np.arange(30, 42) >= 40, 0.25, 0.5)[:, None]
        v = np.floor(cal * share + 1e-9).astype(np.int64)
        return np.where((v >= 0xFF) | (c[None, :] == 0xFF), 0x1FD, v)
    v = np.floor(cal + 1e-9).astype(np.int64)
    return np.where((v > 0xFF) | (c[None, :] == 0xFF), 0xFF, v)


# ---------------------------------------------------------------------------------------------------- Layer-2
L2 = TABLES["layer2"]
JET_SEED = int(math.floor(L2["jetSeedThreshold"] / TOWER_LSB))     # [release] 4 GeV = 8 counts
# [python] Stage2Layer2JetAlgorithmFirmwareImp1.cc, mask_: how a seed is compared with each of its 80 neighbours.
# 1: the seed loses if it is smaller; 2: it loses if it is smaller or equal. Two equal towers cannot both be a seed.
# Rows run down in dphi (+4 .. -4), columns up in deta (-4 .. +4).
JET_MASK = np.array([[1, 2, 2, 2, 2, 2, 2, 2, 2],
                     [1, 1, 2, 2, 2, 2, 2, 2, 2],
                     [1, 1, 1, 2, 2, 2, 2, 2, 2],
                     [1, 1, 1, 1, 2, 2, 2, 2, 2],
                     [1, 1, 1, 1, 0, 2, 2, 2, 2],
                     [1, 1, 1, 1, 1, 2, 2, 2, 2],
                     [1, 1, 1, 1, 1, 1, 2, 2, 2],
                     [1, 1, 1, 1, 1, 1, 1, 2, 2],
                     [1, 1, 1, 1, 1, 1, 1, 1, 2]])
JET_PT_COMPRESS = np.array(L2["jetCompressPt"])           # [release] 8 bits of (jet count >> 1) -> 4 bits
JET_ETA_COMPRESS = np.array(L2["jetCompressEta"])         # [release] |MP eta| -> 4 bits
JET_CALIB = np.array(L2["jetCalibration"])                # [release] (eta bin << 4 | pt bin) -> addend << 10 | multiplier
JETS_PER_SIDE = 6                                         # [python] twelve jets go to the global trigger, six per side
HTT_JET_MIN = int(math.floor(L2["etSumEtThreshold"][1] / TOWER_LSB))      # [release] jets above 30 GeV count for HT
HTT_ETA_MAX = L2["etSumEtaMax"][1]                        # [release] up to tower ring 26 (|eta| < 2.5)
ETT_ETA_MAX, MET_ETA_MAX = L2["etSumEtaMax"][0], L2["etSumEtaMax"][2]     # [release] ring 28: barrel and endcap
MET_PUM = np.array(L2["metPum"])                          # [release] (compressed tower count << 6 | ring) -> tower threshold
NTT4_COMPRESS = np.array(L2["compressNTT4"])              # [release] number of towers in |ieta| <= 4 -> 5 bits
NTT4_ETA = int(L2["egPUSParams"][1])                      # [release] the rings that are counted: |ieta| <= 4


def jet_calibration(hw_pt, mp_eta):
    """Stage2Layer2JetAlgorithmFirmwareImp1::calibrate, type LUT: count x multiplier / 512 + addend."""
    hw_pt = np.asarray(hw_pt, dtype=np.int64)
    capped = np.minimum(hw_pt, 0x1FF)
    pt_bin = JET_PT_COMPRESS[capped >> 1]
    eta_bin = JET_ETA_COMPRESS[np.abs(np.asarray(mp_eta))]
    word = JET_CALIB[(eta_bin << 4) | pt_bin]
    mult = word & 0x3FF
    add = ((word >> 10) & 0xFF).astype(np.int8).astype(np.int64)
    return ((hw_pt * mult) >> 9) + add, mult, add


# ---------------------------------------------------------------------------------------------------- the menu
MENU = TABLES["menu"]
# [python] L1Trigger/L1TGlobal/python/simGtStage2Digis_cfi.py: the simulation runs every algorithm with prescale 1 and
# no mask. [payload] the beam pick-up signals that are true for a filled crossing (the companion's list of what fires):
EXTERNALS_TRUE = {"EXT_ZeroBias_BPTX_AND_VME", "EXT_BPTX_OR_VME", "EXT_BPTX_B1_VME", "EXT_BPTX_B2_VME"}
# the objects the standalone trigger builds; the others (e/gamma, tau, the anomaly scores) are not ported
BUILT = {"JET", "HTT", "ETT", "ETM", "ETMHF", "HTM", "HTMHF", "MU", "MUS0", "MUS1", "MUS2", "MUSOOT0", "MUSOOT1", "MBT0HFP", "MBT0HFM",
         "ETTEM", "TOWERCOUNT", "MBT1HFP", "MBT1HFM"}
# [python] HLTrigger/Configuration/python/HLT_2025v10_cff.py, L1SeedsLogicalExpression of the single-jet paths
HLT_SEEDS = [("L1_ZeroBias", "HLT_PFJet40, 60, 80; HLT_PFJetFwd40, 60"),
             ("L1_SingleJet90", "HLT_PFJet110, HLT_PFJet140"),
             ("L1_SingleJet120", "HLT_PFJet200"),
             ("L1_SingleJet160er2p5 OR L1_SingleJet180 OR L1_SingleJet200", "HLT_PFJet260 to 550; HLT_PFJetFwd260 to 500"),
             ("L1_SingleJet60_FWD2p5", "HLT_PFJetFwd80"),
             ("L1_SingleJet90_FWD2p5", "HLT_PFJetFwd140"),
             ("L1_SingleJet120_FWD2p5", "HLT_PFJetFwd200")]

# ---------------------------------------------------------------------------------------------------- the muon trigger
# [ours] a pocket version of the track finders on the ideal chambers of chapter 11: a stub is a chamber with hits in at
# least MU_STUB_LAYERS layers within one crossing; a candidate needs stubs in MU_MIN_STATIONS stations within a road.
MU_STUB_LAYERS = 4                  # [python] a CSC pattern asks for 4 of 6 layers (the release's default)
MU_MIN_STATIONS = 2                 # [python] a track finder links at least two stations
MU_ROAD_DPHI, MU_ROAD_DETA = 0.3, 0.3
MU_BX_WINDOW = 0                    # the crossing the global trigger looks at
MU_PT_K = 0.2                       # GeV x rad: transverse momentum = MU_PT_K / (turn in azimuth between the first two stations)
MU_PT_LSB, MU_PT_MAX = 0.5, 255.0   # [python] the muon scale of the global trigger: steps of 0.5 GeV, 9 bits
MU_QUALITY = {4: 12, 3: 12, 2: 8}   # stations linked -> quality; the menu asks for 12 or more ("single"), 8 ("double"), 4 ("open")

# ---------------------------------------------------------------------------------------------------- the readout
# after the accept. The thresholds are those chapter 11 collected in release_DIGI.py:
#   strips    rd.STRIP_HIGH, rd.STRIP_LOW        FED algorithm 4: 5 and 2 times the noise of the strip      [payload]
#   ECAL      rd.ECAL_TT_MID, rd.ECAL_TT_HIGH    flags of a trigger tower at 2 and 4 GeV                     [payload]
#             rd.ECAL_ZS_W, rd.ECAL_ZS_ADC       six weights of the DCC; 9.5 (EB) and 6.0 (EE) counts        [payload]
#   ES        rd.ES_THR_ADC                      6 counts on the second sample                               [payload]
#   HB, HE    the level of each channel          travels with the frames (25.4 and 9.0 codes on average)     [payload]
FED_HEADER_BYTES, FED_TRAILER_BYTES = 8, 8          # [python] the common data format: one 64-bit word in front, one behind
EVENT_SIZE_BYTES = 2.0e6            # an event as CMS writes it after the zero suppression: two megabytes (chapter 13: 2,027 kB for ours)

OURS = ["the tower grid starts at phi = -pi (CMS: iphi = 1 at phi = 0): the towers are the same, their names are not",
        "missing energy: cos and sin of the tower centre times 1023 and a division by 1024, where the firmware has a table of 72 integers and a CORDIC",
        "no sorting network: the six largest jets of each side are taken; the limit of 18 jets per ring is not applied",
        "e/gamma and tau candidates and the anomaly scores (CICADA, AXO) are not built: an algorithm that needs one is 'not evaluated'",
        "minimum-bias bits: an HF tower above zero on a side, where the firmware reads a feature bit of the HF primitive",
        "muon trigger: stubs and candidates from the ideal chambers of chapter 11 (MU_*), not the pattern logic of the three track finders; the momentum from the turn between two stations with one constant (MU_PT_K)",
        "the endcap ECAL towers and their strips of five crystals are cut in (eta, phi), not by the cabling map (as in chapter 11)"]


# ---------------------------------------------------------------------------------------------------- the menu, evaluated
class Menu:
    """The algorithms of the menu as logical expressions over the objects of one event, in three-valued logic:
    True, False, or None when the expression needs an object the standalone trigger does not build."""

    TOKEN = re.compile(r"\s*(\(|\)|\{|\}|\[|\]|,|[A-Za-z0-9_.+\-]+)")

    def __init__(self, menu=MENU):
        self.algos = menu["algorithms"]
        self.name = menu["name"]

    # -- the logic
    @staticmethod
    def _and(a, b):
        if a is False or b is False:
            return False
        return None if (a is None or b is None) else True

    @staticmethod
    def _or(a, b):
        if a is True or b is True:
            return True
        return None if (a is None or b is None) else False

    @staticmethod
    def _not(a):
        return None if a is None else (not a)

    # -- the parser
    def evaluate(self, algo, ev):
        """ev: dict with 'jets' (list of dicts et, eta, phi), 'muons' (list), and the sums by name in GeV."""
        self.toks = self.TOKEN.findall(algo["expression"])
        self.i = 0
        self.algo, self.ev, self.why = algo, ev, []
        v = self._expr()
        return v, self.why

    def _peek(self):
        return self.toks[self.i] if self.i < len(self.toks) else None

    def _next(self):
        t = self.toks[self.i]; self.i += 1
        return t

    def _expr(self):
        v = self._term()
        while self._peek() == "OR":
            self._next(); v = self._or(v, self._term())
        return v

    def _term(self):
        v = self._factor()
        while self._peek() == "AND":
            self._next(); v = self._and(v, self._factor())
        return v

    def _cuts(self):
        names = []
        if self._peek() == "[":
            self._next()
            while self._peek() != "]":
                t = self._next()
                if t != ",":
                    names.append(t)
            self._next()
        return [self.algo["cuts"][n] | {"name": n} for n in names]

    def _factor(self):
        t = self._next()
        if t == "NOT":
            return self._not(self._factor())
        if t == "(":
            v = self._expr(); self._next()
            return v
        if self._peek() == "{":                                   # a function of several objects
            self._next()
            args = []
            while self._peek() != "}":
                name = self._next()
                if name == ",":
                    continue
                args.append((name, self._cuts()))
            self._next()
            return self._function(t, args, self._cuts())
        return self._single(t, self._cuts())

    # -- the objects
    def _candidates(self, name, cuts):
        """The objects of the event that satisfy one requirement: a list, or None if the kind is not built."""
        base, bx = name, 0
        m = re.match(r"(.+?)([+-]\d)$", name)
        if m:
            base, bx = m.group(1), int(m.group(2))
        req = self.algo["objects"].get(base)
        if req is None:
            return None
        if req["type"] not in BUILT:
            return None
        if bx != 0:
            return []                                             # the standalone trigger holds one crossing
        if req["type"] == "JET":
            out = [o for o in self.ev["jets"] if o["et"] >= req["threshold"]]
            eta_cuts = [c for c in cuts if c["type"] == "ETA"]
            if eta_cuts:
                out = [o for o in out if any(c["min"] <= o["eta"] <= c["max"] for c in eta_cuts)]
            for c in cuts:
                if c["type"] == "DISP":                           # a jet flagged as delayed or displaced: none here
                    out = []
                elif c["type"] != "ETA":
                    return None
            return out
        if req["type"] == "MU":
            out = [o for o in self.ev["muons"] if o["et"] >= req["threshold"]]
            for kind in ("ETA", "PHI", "INDEX"):                  # several windows of one kind: any of them
                cs = [c for c in cuts if c["type"] == kind]
                if cs:
                    key = {"ETA": "eta", "PHI": "phi", "INDEX": "index"}[kind]
                    out = [o for o in out if any(c["min"] <= o[key] <= c["max"] for c in cs)]
            for c in cuts:
                if c["type"] == "QLTY":
                    ok = {int(v) for v in c["data"].split(",")}
                    out = [o for o in out if o["quality"] in ok]
                elif c["type"] == "UPT":                          # momentum without the beam-spot constraint: the same here
                    out = [o for o in out if c["min"] <= o["et"] <= c["max"]]
                elif c["type"] == "IP":                           # displaced muons: none here
                    out = []
                elif c["type"] not in ("ETA", "PHI", "INDEX"):
                    return None
            return out
        if req["type"].startswith("MUS"):                         # showers in the muon chambers: not built, none
            return []
        val = self.ev["sums"].get(req["type"])
        if val is None:
            return None
        return [dict(et=val, eta=0.0, phi=self.ev["sums_phi"].get(req["type"], 0.0), sum=req["type"])] if val >= req["threshold"] else []

    def _single(self, name, cuts):
        if name.startswith("EXT_"):
            base = re.sub(r"[+-]\d$", "", name)
            return base in EXTERNALS_TRUE
        c = self._candidates(name, cuts)
        if c is None:
            return None
        if c:
            self.why.append((name, c[:2]))
        return bool(c)

    def _function(self, fn, args, cuts):
        lists = [self._candidates(n, c) for n, c in args]
        if any(x == [] for x in lists):
            return False
        if any(x is None for x in lists) or fn in ("comb_orm", "mass_inv_orm", "mass_trv", "mass_inv_3"):
            return None
        best = None

        def rec(k, chosen):
            nonlocal best
            if best is not None:
                return
            if k == len(lists):
                if self._pair_cuts(chosen, cuts):
                    best = list(chosen)
                return
            for o in lists[k]:
                if any(o is c for c in chosen):
                    continue
                rec(k + 1, chosen + [o])
        rec(0, [])
        if best is not None:
            self.why.append((fn, best))
        return best is not None

    @staticmethod
    def _pair_cuts(objs, cuts):
        if not cuts:
            return True
        a, b = objs[0], objs[1]
        deta = abs(a["eta"] - b["eta"])
        dphi = abs((a["phi"] - b["phi"] + math.pi) % (2 * math.pi) - math.pi)
        for c in cuts:
            if c["type"] == "DETA":
                v = deta
            elif c["type"] == "DPHI":
                v = dphi
            elif c["type"] == "DR":
                v = math.hypot(deta, dphi)
            elif c["type"] == "MASS":
                v = math.sqrt(max(2.0 * a["et"] * b["et"] * (math.cosh(deta) - math.cos(dphi)), 0.0))
            elif c["type"] == "CHGCOR":
                if "charge" not in a or "charge" not in b:
                    return False
                if (a["charge"] != b["charge"]) != (c["data"] == "os"):
                    return False
                continue
            else:
                return False
            if not (c["min"] <= v <= c["max"]):
                return False
        return True


def bits(value, n: int) -> str:
    return rd.bits(value, n)


def tower_word(et: int, e: int, h: int) -> dict:
    """The 16 bits of a tower as Layer-1 sends it (L1Trigger/L1TCaloLayer1/src/UCTTower.cc): 9 bits of transverse energy,
    3 bits of the ratio of the two energies in powers of two, 'one of the two is zero', 'the ECAL is the larger'."""
    et = min(int(et), TOWER_MAX)
    zero = int(e == 0 or h == 0)
    eoh = int(e >= h)
    ratio = 0
    if not zero:
        ratio = min(abs(int(math.log2(e)) - int(math.log2(h))), 7)
    word = et | (ratio << 9) | (zero << 12) | (eoh << 13)
    return dict(word=word, bits=rd.bits(word, 16), et=et, ratio=ratio, zero=zero, ecal_larger=eoh)


def main():
    print(f"menu {MENU['name']}: {len(MENU['algorithms'])} algorithms")
    kinds = {}
    for a in MENU["algorithms"]:
        ts = {o["type"] for o in a["objects"].values()}
        k = "muon" if {"MU", "MUS0", "MUS1", "MUS2"} & ts else "e/gamma" if "EG" in ts else "tau" if "TAU" in ts else "anomaly" if {"CICADA", "AXO"} & ts \
            else "jets and sums" if ts else "no object"
        kinds[k] = kinds.get(k, 0) + 1
    print("  by the first kind of object they ask for:", ", ".join(f"{k} {v}" for k, v in kinds.items()))
    for det in ("ECal", "HCal", "HF"):
        sf = L1_SF[det]
        print(f"Layer-1 {det}: bins {sf['et_bins'].astype(int).tolist()}")
        print("   first bin:", " ".join(f"{v:.2f}" for v in sf["factors"][0]))
        print("   last bin: ", " ".join(f"{v:.2f}" for v in sf["factors"][-1]))
    print(f"jet seed {JET_SEED} counts; HT from jets above {HTT_JET_MIN} counts up to ring {HTT_ETA_MAX}")
    for mp, et in ((18, 86), (33, 233), (8, 32), (5, 21)):
        c, m, a = jet_calibration(et, mp)
        print(f"   calibration, MP eta {mp}, {et * TOWER_LSB:.1f} GeV: x {m}/512 + {a} -> {c * TOWER_LSB:.1f} GeV (factor {c / et:.2f})")
    print("ours:")
    for o in OURS:
        print("  -", o)


if __name__ == "__main__":
    main()
