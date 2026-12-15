#!/usr/bin/env python3
"""Chapter 14 of JitJet: what the release fixes for the High-Level Trigger of the 2025 simulation.

The menu is HLT:@relval2025 = 2025v10, the frozen menu /frozen/2025/2e34/v1.0/HLT/V2 of CMSSW_15_0_5
(HLTrigger/Configuration/python/HLT_2025v10_cff.py); every number below is a parameter of one of its modules, read from
menu_14_HLT.txt and the log of chapter 14 of JitJetSW (linked from ../CMSSW/README.md), or a payload of the global tag
ported by port_release_HLT.py. What is ours is marked [ours] and listed in OURS.

  python3 release_HLT.py        # prints the constants, the menu of the jet paths and a self-test of the corrections
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FEDDIR = HERE.parent.parent / "FED" / "Standalone"
sys.path.insert(0, str(FEDDIR))

# ---------------------------------------------------------------------------------------------------- step 2: calorimeters
# hltEcalUncalibRecHit (multifit): ten samples, pulses of the crossings -5 .. +4, non-negative amplitudes
ECAL_FIT_BX = tuple(range(-5, 5))
# hltHbheReco (MAHI): eight of the ten slices, pulses of the crossings -1, 0, +1
HCAL_FIT_SLICES = (1, 9)
HCAL_FIT_BX = (-1, 0, 1)
# hltTowerMakerForAll (CaloTowersCreator), GeV
TOWER = dict(EB=0.07, EBSum=0.2, EE=0.3, EESum=0.45, HB1=0.4, HB=0.3, HE1=0.1, HE=0.2, HF1=0.5, HF2=0.85)
# hltAK4CaloJets / hltAK4PFJets (FastjetJetProducer)
JET_R = 0.4
CALO_INPUT_ET = 0.3            # inputEtMin of the towers
JET_PT_MIN = 1.0               # jetPtMin (calo); PF jets: 0, we keep 1 GeV for both
# hltFixedGridRhoFastjetAllCalo / All (FixedGridRhoProducerFastjet)
RHO_MAX_Y, RHO_SPACING = 5.0, 0.55
# hltAK4CaloJetsIDPassed
CALO_ID_N90 = 2

# ---------------------------------------------------------------------------------------------------- step 3: tracking
PIXTRK_PT_MIN = 0.9            # hltPixelTracksSoA: ptmin [GeV]
PIXTRK_MIN_HITS = 3            # triplets and quadruplets
PIXVTX_PT_MIN = 0.5            # hltPixelVerticesSoA: PtMin
PIXVTX_EPS = 0.07              # cm: tracks closer than this along the beam are neighbours
PIXVTX_MIN_TRACKS = 2
TRIM_FRACTION = 0.3            # hltTrimmedPixelVertices: fractionSumPt2
TRIM_MAX = 100                 # maxVtx
PVC_PT = (1.0, 20.0)           # HLTPSetPvClusterComparerForIT: track_pt_min, track_pt_max (a harder track counts as 20)
ITER0_DZ, ITER0_DR = 0.3, 0.1  # hltIter0PFLowPixelSeedsFromPixelTracks: originHalfLength, originRadius [cm]
B_TESLA = 3.8
# hltOnlineBeamSpot: the beam line of the 2025 simulation (x, y, z of its centre and its length, cm; chapter 8)
BEAM = (0.0285, -0.0166, 0.416, 3.6)
KAPPA = 0.0029979 * B_TESLA    # pT [GeV] = KAPPA x R [cm]

# ---------------------------------------------------------------------------------------------------- step 5: the jet paths
# (family, threshold, seeds (OR), calo cut, forward) as the JitJetSW chapter prints them for the 2025 menu. The calo cut
# of a PF path is below its PF cut: 80 for 110, 110 for 140, 170 for 200.
SJ180 = ("L1_SingleJet180",)
PATHS = [
    ("PFJet", 40, ("L1_ZeroBias",), 10), ("PFJet", 60, ("L1_ZeroBias",), 40), ("PFJet", 80, ("L1_ZeroBias",), 50),
    ("PFJet", 110, ("L1_SingleJet90",), 80), ("PFJet", 140, ("L1_SingleJet90",), 110), ("PFJet", 200, ("L1_SingleJet120",), 170),
    ("PFJet", 260, SJ180, 210), ("PFJet", 320, SJ180, 270), ("PFJet", 400, SJ180, 350), ("PFJet", 450, SJ180, 400),
    ("PFJet", 500, SJ180, 450), ("PFJet", 550, SJ180, 500),
    ("PFJetFwd", 80, ("L1_SingleJet60_FWD2p5",), 50), ("PFJetFwd", 140, ("L1_SingleJet90_FWD2p5",), 110),
    ("AK8PFJet", 80, ("L1_ZeroBias",), 50), ("AK8PFJet", 140, ("L1_SingleJet90",), 110),
    ("DiPFJetAve", 80, ("L1_ZeroBias",), None),
    ("PFHT", 180, ("L1_HTT120er",), None),
]
FWD_ETA = 2.7                  # hltSinglePFFwdJet*: MinEta
MATCH_DR = 0.5                 # hltPFJetsCorrectedMatchedToCaloJets*: maxDeltaR
HT_JET = (30.0, 2.5)           # hltPFHT*Jet30: minPtJetHt, maxEtaJetHt
DATASETS = ("JetMET0", "JetMET1")
STREAM = "PhysicsJetMET0"
N_PATHS = dict(menu=898, physics=754, seeds=224, prescalers=893, datasets=99, streams=68, modules_path=174)

# ---------------------------------------------------------------------------------------------------- the corrections
_T = None
# [ours] PLACEHOLDER for the payload AK4CaloHLT, which is not public. Both levels are read off the thirteen calorimeter
# jets of the JitJetSW log (hlt_14_HLT.log, lines CaloJet): the offset as a multiple k(|eta|) of rho x area, and the
# relative factor against the pT after L1FastJet, in two regions.
CALO_STANDIN = {
    "offset": ((0.0, 0.50), (1.30, 0.51), (1.57, 0.72), (2.14, 0.90), (2.44, 1.10), (3.53, 1.62), (3.72, 2.35)),
    "tracker": ((5.48, 2.766), (6.05, 2.486), (6.84, 2.415), (7.07, 2.210), (8.43, 2.412), (18.57, 1.880), (23.65, 1.770), (55.1, 1.642)),
    "hf": ((17.0, 1.215), (121.1, 0.987)),
}

OURS = [
    "rec-hits: least squares with non-negative amplitudes on the samples, all samples with the same weight (the release weights them with the noise covariance)",
    "HCAL thresholds of the towers: the values of the python (0.4/0.3 and 0.1/0.2 GeV); the release reads them from the payload HcalPFCuts_2025_mc",
    "jet area: pi R^2 for every jet (the release: active area with ghosts)",
    "calorimeter-jet corrections: a stand-in (CALO_STANDIN), because the payload AK4CaloHLT is not public",
    "pixel tracks: doublets and their extension with windows of our own (the release: a cellular automaton on a graphics card)",
    "full tracks: nearest strip cluster in a road around the pixel track and a circle fit (the release: mkFit and a Kalman fit)",
    "strip clusters: runs of neighbouring written strips of our layer numbering; the noise-only strips are not used",
    "particle flow: on calorimeter towers within Delta R < 0.15 of a track, an expected response of 0.65 of the momenta and one resolution formula, both measured on our event (the release: clusters, blocks and the calibration PFCalibration_Run3_2024_online_v1)",
    "vertices: pixel tracks sorted along z with a gap of 0.07 cm (the release: a density-based clustering on a graphics card); the ranking and the 0.3 cut are those of the menu",
    "the menu: 18 jet paths of 898, without prescales",
]


def tables() -> dict:
    global _T
    if _T is None:
        _T = json.loads((HERE / "release_tables_HLT.json").read_text())
    return _T


def has_calo_payload() -> bool:
    return "AK4CaloHLT" in tables()["jec"]


def _record(P, eta, phi):
    for r in P["records"]:
        b = r["bins"]
        if b[0] <= eta < b[1] and (len(b) < 4 or b[2] <= phi < b[3]):
            return r
    return None


def jec_level(label: str, level: str, pt, eta, phi, rho=0.0, area=0.0):
    """One level of the factorised correction (JetCorrectorParameters + the formula of the payload).
    Returns (factor, record). Variables are clamped to the ranges of the record, as SimpleJetCorrector does."""
    P = tables()["jec"][label][level]
    r = _record(P, eta, phi)
    if r is None:
        return 1.0, None
    rg, p = r["ranges"], r["par"]
    if level == "L1FastJet":
        x = min(max(rho, rg[0]), rg[1]); y = min(max(pt, rg[2]), rg[3]); z = min(max(area, rg[4]), rg[5])
        return max(0.0001, 1.0 - (z / y) * (p[0] + (p[1] * x) * (1.0 + p[2] * math.log(y)))), r
    x = math.log10(min(max(pt, rg[0]), rg[1]))
    f = p[0] + p[1] / (x * x + p[2]) + p[3] * math.exp(-p[4] * (x - p[5]) ** 2)
    if len(p) >= 9:
        f += p[6] * math.exp(-p[7] * (x - p[8]) ** 2)
    return max(0.0001, f), r


def correct(label: str, pt, eta, phi, rho, area) -> dict:
    """L1FastJet, then L2Relative on the result; L3Absolute and L2L3Residual are 1 in simulation."""
    if label == "AK4CaloHLT" and not has_calo_payload():
        ko = CALO_STANDIN["offset"]
        k = float(np.interp(abs(eta), [q[0] for q in ko], [q[1] for q in ko]))
        l1 = max(0.0001, 1.0 - k * rho * area / pt)
        pts = CALO_STANDIN["hf" if abs(eta) > 3.0 else "tracker"]
        lx = np.log([q[0] for q in pts])
        l2 = float(np.interp(math.log(max(pt * l1, 1e-3)), lx, [q[1] for q in pts]))
        return dict(l1=l1, l2=l2, factor=l1 * l2, pt=pt * l1 * l2, bin=None, standin=True)
    l1, r = jec_level(label, "L1FastJet", pt, eta, phi, rho, area)
    l2, _ = jec_level(label, "L2Relative", pt * l1, eta, phi)
    return dict(l1=l1, l2=l2, factor=l1 * l2, pt=pt * l1 * l2, bin=None if r is None else r["bins"], standin=False)


# ---------------------------------------------------------------------------------------------------- jets
def p4_of(pt, eta, phi, m=0.0):
    pt, eta, phi = (np.asarray(v, dtype=float) for v in (pt, eta, phi))
    px, py, pz = pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta)
    return np.stack([np.sqrt(px * px + py * py + pz * pz + m * m), px, py, pz], axis=-1)


def kin(p4):
    p4 = np.asarray(p4, dtype=float)
    pt = np.hypot(p4[..., 1], p4[..., 2])
    eta = np.arcsinh(p4[..., 3] / np.maximum(pt, 1e-12))
    y = 0.5 * np.log(np.maximum(p4[..., 0] + p4[..., 3], 1e-12) / np.maximum(p4[..., 0] - p4[..., 3], 1e-12))
    return pt, eta, np.arctan2(p4[..., 2], p4[..., 1]), y


def anti_kt(p4, R=JET_R, pt_min=JET_PT_MIN):
    """The anti-kT algorithm of chapter 7 on an array of four-vectors (E scheme), with the nearest-neighbour bookkeeping
    of FastJet's N^2 strategy. Returns the jets, hardest first, as (p4, list of input indices)."""
    p4 = np.array(p4, dtype=float)
    n = len(p4)
    if n == 0:
        return []
    cap = 2 * n
    P = np.zeros((cap, 4)); P[:n] = p4
    pt, _, phi, y = kin(P[:n])
    Y = np.zeros(cap); F = np.zeros(cap); K = np.full(cap, np.inf)
    Y[:n], F[:n], K[:n] = y, phi, 1.0 / np.maximum(pt * pt, 1e-24)
    alive = np.zeros(cap, bool); alive[:n] = True
    members = [[i] for i in range(n)] + [None] * n
    R2 = R * R

    def dist(i):
        d = np.abs(F[:top] - F[i]); d = np.where(d > math.pi, 2 * math.pi - d, d)
        d2 = (Y[:top] - Y[i]) ** 2 + d * d
        d2[~alive[:top]] = np.inf; d2[i] = np.inf
        return d2

    top = n
    nn = np.full(cap, -1); nd = np.full(cap, np.inf)
    # nearest neighbours in blocks, to keep the memory small
    for s in range(0, n, 512):
        e = min(n, s + 512)
        d = np.abs(F[s:e, None] - F[None, :n]); d = np.where(d > math.pi, 2 * math.pi - d, d)
        d2 = (Y[s:e, None] - Y[None, :n]) ** 2 + d * d
        d2[np.arange(e - s), np.arange(s, e)] = np.inf
        nn[s:e] = d2.argmin(axis=1); nd[s:e] = d2.min(axis=1)
    jets = []
    left = n
    while left:
        dij = np.where(alive[:top], K[:top] * np.minimum(nd[:top] / R2, 1.0), np.inf)
        i = int(dij.argmin())
        if nd[i] >= R2:                                   # the beam distance wins: i is a jet
            alive[i] = False; left -= 1
            jets.append((P[i].copy(), members[i]))
            redo = np.flatnonzero(alive[:top] & (nn[:top] == i))
        else:
            j = int(nn[i])
            alive[i] = alive[j] = False
            P[top] = P[i] + P[j]
            members[top] = members[i] + members[j]
            pt_, _, f_, y_ = kin(P[top])
            Y[top], F[top], K[top] = y_, f_, 1.0 / max(pt_ * pt_, 1e-24)
            alive[top] = True
            top += 1; left -= 1
            k = top - 1
            d2 = dist(k)
            nn[k] = int(d2.argmin()) if top > 1 else -1; nd[k] = d2.min() if top > 1 else np.inf
            closer = np.flatnonzero(d2[:k] < nd[:k])
            nn[closer] = k; nd[closer] = d2[closer]
            redo = np.flatnonzero(alive[:top] & ((nn[:top] == i) | (nn[:top] == j)))
        for k in redo:
            d2 = dist(int(k))
            nn[k] = int(d2.argmin()); nd[k] = d2.min()
    out = [(p, m) for p, m in jets if math.hypot(p[1], p[2]) >= pt_min]
    out.sort(key=lambda t: -math.hypot(t[0][1], t[0][2]))
    return out


def fixed_grid_rho(pt, y, phi, ymax=RHO_MAX_Y, spacing=RHO_SPACING):
    """fastjet::GridMedianBackgroundEstimator: the median, over the cells of a grid in rapidity and phi, of the
    transverse momentum of a cell over its area. Empty cells count."""
    ny = int(2 * ymax / spacing + 0.5); nphi = int(2 * math.pi / spacing + 0.5)
    dy, dphi = 2 * ymax / ny, 2 * math.pi / nphi
    m = np.abs(y) < ymax
    iy = np.floor((y[m] + ymax) / dy).astype(int)
    ip = np.floor((np.mod(phi[m], 2 * math.pi)) / dphi).astype(int) % nphi
    grid = np.bincount(iy * nphi + ip, weights=pt[m], minlength=ny * nphi)
    return float(np.median(grid) / (dy * dphi)), dict(ny=ny, nphi=nphi, cell_area=dy * dphi, cells=ny * nphi, empty=int((grid == 0).sum()))


def main():
    print("HLT:@relval2025 = 2025v10, /frozen/2025/2e34/v1.0/HLT/V2;", N_PATHS)
    print("towers [GeV]:", TOWER)
    print(f"jets: anti-kT R = {JET_R}; rho on a grid of {RHO_SPACING} within |y| < {RHO_MAX_Y}")
    print(f"pixel tracks: pT > {PIXTRK_PT_MIN} GeV; vertices: eps {PIXVTX_EPS} cm; kept: sum pT^2 >= {TRIM_FRACTION} x the first")
    for label, L in tables()["jec"].items():
        print(f"{label}: " + "; ".join(f"{lv} {len(P['records'])} records" for lv, P in L.items()))
    print("AK4CaloHLT:", "payload" if has_calo_payload() else "STAND-IN (the payload is not public)")
    # the two signal jets of JitJetSW chapter 14 (hlt_14_HLT.log, lines PFJet 0 and PFJet 1)
    for raw, eta, phi, want in ((146.5, -3.76, 1.00, (0.8390, 0.8254)), (79.5, -1.57, -2.08, (0.8820, 1.0533))):
        c = correct("AK4PFHLT", raw, eta, phi, 31.711, 0.503)
        print(f"  PF jet raw {raw} at eta {eta}: L1FastJet {c['l1']:.4f} (CMSSW {want[0]}), x L2Relative = {c['factor']:.4f} (CMSSW {want[1]}) -> {c['pt']:.1f} GeV")
    print("the jet paths:")
    for fam, thr, seeds, calo in PATHS:
        print(f"  HLT_{fam}{thr:<5d} seed {' OR '.join(seeds):28s} calo cut {calo}")
    print("ours:")
    for o in OURS:
        print("  -", o)


if __name__ == "__main__":
    main()
