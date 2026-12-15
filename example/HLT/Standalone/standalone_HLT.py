#!/usr/bin/env python3
"""Chapter 14 of JitJet: the second checkpoint. The High-Level Trigger reconstructs the event, quickly, and decides.

Input: the raw event of chapter 13 (../../FED/raw_<sample>.dat) with the flags of what was written
(../../FED/fed_<sample>.npz), the digi file of chapter 11 behind it and the decision of chapter 12
(../../L1T/Standalone/standalone_L1T_<sample>.json). This script is a pocket version of what one computer of the farm
does with one accepted crossing: the "online" reconstruction, a light version of the "offline" one of the chapters to
come, in NumPy, with the parameters of the menu of the release (release_HLT.py):

  0  RAW2DIGI             the raw event is read from the file and unpacked: every digi must come back as it was packed.
  1  the seeds            every path asks first whether its Level-1 algorithm fired; if not it stops there.
  2  calorimeter jets     a pulse fit per channel (rec-hits), towers, anti-kT jets of R = 0.4, the energy density rho,
                          the corrections; a first cheap cut.
  3  tracks and vertices  pixel clusters, pixel tracks of three or four hits, vertices along the beam; the hardest
                          vertices are kept and full tracks are built through the strips only around them.
  4  particle flow        a track is a charged hadron; calorimeter energy that the tracks do not explain is a photon
                          or a neutral hadron; jets of these particles, corrected with the payload AK4PFHLT.
  5  the decision         the last filter of every jet path; the dataset and the stream.

  python3 standalone_HLT.py                     # the event with its crowd (ten seconds)
  python3 standalone_HLT.py --sample signal     # the family alone
  python3 standalone_HLT.py --all-vertices      # full tracks around every pixel vertex, not only the kept ones
  python3 standalone_HLT.py --no-l1fastjet      # no pile-up subtraction in the corrections
  python3 standalone_HLT.py -v                  # learning mode: narrates every step with the numbers of the event
  python3 standalone_HLT.py -vv                 # ... and lists towers, tracks and particles of our jet

Output: ../hlt_<sample>.npz (towers, tracks, vertices, particles, jets), standalone_HLT_<sample>.json (every number);
the log with --log. A run with an option that changes the physics adds a suffix.
Dependencies: numpy, scipy (non-negative least squares, connected components); ../../FED, ../../L1T, ../../DIGI.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.optimize import nnls
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import release_HLT as rh              # noqa: E402
import standalone_FED as fed          # noqa: E402  the packers and unpackers of chapter 13
rf, rd, l1, ds, sim = fed.rf, fed.rd, fed.l1, fed.ds, fed.sim

ORIGINS = ds.ORIGINS
O_SIG, O_EARLY, O_IN, O_LATE = ds.O_SIG, ds.O_EARLY, ds.O_IN, ds.O_LATE
R_JET = rh.JET_R
TWO_PI = 2 * math.pi
M_PI = 0.13957


def dphi(a, b):
    return (np.asarray(a) - np.asarray(b) + math.pi) % TWO_PI - math.pi


# ---------------------------------------------------------------------------------------------------- step 0: RAW2DIGI
def raw2digi(a, D, L, NL):
    """The readout of chapter 13 once more (to know what each packer was given), then the file: read, checked, unpacked
    and compared channel by channel."""
    E = l1.ecal_primitives(D)
    for nm in ("EB", "EE"):
        E[nm]["S"] = D[f"truth_{nm}_samples"].astype(float)
    H = l1.hcal_cells(D)
    ro = {}
    ro["strips"], keep_str, noise_keep = fed.readout_strips(D)
    ro.update(fed.readout_ecal(E, {"EB": rd.ECAL_ZS_ADC["EB"], "EE": rd.ECAL_ZS_ADC["EE"]}))
    rest, es_keep = fed.readout_rest(D, H)
    ro.update(rest)
    ro["muon"], M = fed.readout_muons(D, NL["muons"]["stubs"])
    R = dict(D=D, E=E, H=H, keep_str=keep_str, noise_keep=noise_keep, es_keep=es_keep, mu=M)
    blocks, cab, given, _ = fed.digi2raw(D, L, NL, E, H, R)
    R.update(placed=given["strips"], pix_given=given["pix"], blocks=blocks)
    back = fed.read_raw(a.raw)
    same_file = back == dict(sorted(blocks.items()))
    rt = fed.raw2digi(back, cab, D, L, E, H, R, given)
    size = sum(len(b) for b in back.values())
    out = dict(file=a.raw.name, feds=len(back), bytes=int(size), kb=size / 1024.0, file_is_chapter13=bool(same_file),
               collections=rt, identical=bool(all(r["identical"] for r in rt.values())))
    return out, R


# ---------------------------------------------------------------------------------------------------- step 1: the seeds
def seeds(NL):
    G = NL["menu"]
    fired = {f["name"] for f in G["fired"]}
    fired.add("L1_ZeroBias") if G["final_or"] else None
    paths = []
    for fam, thr, sd, calo in rh.PATHS:
        paths.append(dict(name=f"HLT_{fam}{thr}", family=fam, threshold=thr, seed=" OR ".join(sd), calo_cut=calo, seed_fired=bool(any(s in fired for s in sd))))
    ladder = {r["name"]: r for r in NL["ladder"]}
    jets = sorted((dict(et=j["hw"] * rl_lsb(), eta=j["eta"], phi=j["phi"], tag=j.get("tag", ""), true_pt=j.get("true_pt")) for j in NL["jet_list"] if j.get("sent", True)),
                  key=lambda j: -j["et"])
    sj = {n: dict(fired=bool(ladder[n]["fired"]), margin=float(ladder[n]["margin"])) for n in ("L1_SingleJet60", "L1_SingleJet90", "L1_SingleJet120", "L1_SingleJet180") if n in ladder}
    return dict(l1_fired=int(G["n_fired"]), l1_algorithms=int(G["algorithms"]), l1_jets=jets, single_jet=sj, htt=float(NL["sums"]["HTT"]["gev"]),
                paths=paths, started=int(sum(p["seed_fired"] for p in paths)), stopped=int(sum(not p["seed_fired"] for p in paths))), fired


def rl_lsb():
    return fed.LSB


# ---------------------------------------------------------------------------------------------------- step 2: rec-hits
def ecal_rechits(E, W):
    """The multifit: the ten samples of a crystal are a sum of pulses of known shape, one per bunch crossing, with
    amplitudes that cannot be negative. The amplitude of our crossing is the energy."""
    out = {}
    k = np.arange(10)
    for name in ("EB", "EE"):
        P = E[name]
        M = np.stack([rd.ecal_shape(name, (k - rd.ECAL_SOI - b) * rd.BX_NS) for b in rh.ECAL_FIT_BX], axis=1)      # (10 samples, 10 crossings)
        w = np.flatnonzero(W[f"{name}_written"])
        lin = P["lin"][w]
        amp = np.zeros((len(w), M.shape[1]))
        for j in range(len(w)):
            amp[j] = nnls(M, lin[j])[0]
        cal = P["lsb"] / P["light"][w]
        i0 = rh.ECAL_FIT_BX.index(0)
        e = amp[:, i0] * cal
        e_oot = (amp.sum(axis=1) - amp[:, i0]) * cal
        e_soi = lin[:, rd.ECAL_SOI] * cal
        e_true = (P["E_in"][w][:, O_SIG] + P["E_in"][w][:, O_IN])
        out[name] = dict(idx=w, e=e, e_oot=e_oot, e_soi=e_soi, e_true=e_true, eta=P["eta"][w], phi=P["phi"][w], amp=amp, lin=lin, cal=cal, M=M)
    return out


def hcal_rechits(D, H, W):
    """MAHI: eight slices of a channel, three pulses (the crossing before, ours, the one after), non-negative."""
    out = {}
    lo, hi = rh.HCAL_FIT_SLICES
    f0 = rd.hcal_slice_fractions(0.0)[0]
    gev_fc = 1.0 / (rd.HCAL_FC_PE * rd.HCAL_PE_GEV)
    M = np.zeros((10, len(rh.HCAL_FIT_BX)))
    for c, b in enumerate(rh.HCAL_FIT_BX):
        M[max(b, 0):10 + min(b, 0), c] = f0[max(-b, 0):10 - max(b, 0)]
    M8 = M[lo:hi]
    i0 = rh.HCAL_FIT_BX.index(0)
    for name in ("HB", "HE"):
        P = H[name]
        w = np.flatnonzero(W[f"{name}_written"])
        q = rd.qie_charge(P["code"][w], rd.QIE11_EDGES) - float(D[f"{name}_ped_fc"])
        amp = np.zeros((len(w), M8.shape[1]))
        for j in range(len(w)):
            amp[j] = nnls(M8, q[j, lo:hi])[0]
        i = P["codes"][w] % sim.CODE
        e = amp[:, i0] * gev_fc
        out[name] = dict(idx=w, e=e, e_oot=(amp.sum(axis=1) - amp[:, i0]) * gev_fc, e_two=P["e_read"][w], e_true=P["E_in"][w][:, O_SIG] + P["E_in"][w][:, O_IN],
                         eta=P["eta"][w], phi=P["phi"][w], depth=(i // 72) % 8, ieta=P["ieta"][w], side=P["side"][w], ip=P["ip"][w], amp=amp, q=q, M=M8, gev_fc=gev_fc)
    return out


def hf_rechits(D):
    """The HF pulse is shorter than 25 ns: the charge of the one slice of our crossing."""
    codes = D["HF_code"]
    eta, phi, _ = ds.cell_angles(codes)
    i = codes % sim.CODE
    e = np.maximum(D["HF_pe_read"].astype(float), 0.0) / 0.37
    return dict(e=e, eta=eta, phi=phi, depth=(i // 36) % 2, it=(i // 72) % 16, side=i // (72 * 16), ip=i % 36)


# ---------------------------------------------------------------------------------------------------- step 2: towers
N_HBHE = 29
EDGES = np.concatenate([sim.ETA_EDGES[:N_HBHE + 1]])
N_RING = N_HBHE + len(sim.HF_EDGES) - 1
RING_LO = np.concatenate([sim.ETA_EDGES[:N_HBHE], sim.HF_EDGES[:-1]])
RING_HI = np.concatenate([sim.ETA_EDGES[1:N_HBHE + 1], sim.HF_EDGES[1:]])
RING_NPHI = np.concatenate([np.where(np.arange(1, N_HBHE + 1) <= 20, 72, 36), np.where(np.arange(len(sim.HF_EDGES) - 1) >= 11, 18, 36)])


def tower_id(side, ring, iphi):
    return (np.asarray(side) * N_RING + np.asarray(ring)) * 72 + np.asarray(iphi)


def tower_of_angles(eta, phi):
    """The tower (below the HF) that a direction points to."""
    ring = np.clip(np.searchsorted(sim.ETA_EDGES[:N_HBHE + 1], np.abs(eta), side="right") - 1, 0, N_HBHE - 1)
    nphi = RING_NPHI[ring]
    ip = np.floor((np.asarray(phi) + math.pi) / (TWO_PI / nphi)).astype(np.int64) % nphi
    return tower_id((np.asarray(eta) > 0).astype(np.int64), ring, ip)


def towers(EC, HC, HF):
    """CaloTowersCreator: the rec-hits above threshold of one eta-phi cell are one tower."""
    n = 2 * N_RING * 72
    em = np.zeros(n); had = np.zeros(n); nh = np.zeros(n, np.int64)
    cnt = {}
    for name, thr, sthr in (("EB", rh.TOWER["EB"], rh.TOWER["EBSum"]), ("EE", rh.TOWER["EE"], rh.TOWER["EESum"])):
        P = EC[name]
        ok = P["e"] > thr
        t = tower_of_angles(P["eta"], P["phi"])
        s = np.bincount(t[ok], weights=P["e"][ok], minlength=n)
        keep = s > sthr
        em += np.where(keep, s, 0.0)
        nh += np.where(keep, np.bincount(t[ok], minlength=n), 0)
        P["tower"] = t; P["in_tower"] = ok & keep[t]
        cnt[name] = dict(rechits=int(len(ok)), above=int(ok.sum()), used=int(P["in_tower"].sum()), e=float(P["e"].sum()), et=float((P["e"] / np.cosh(P["eta"])).sum()),
                         et_max=float((P["e"] / np.cosh(P["eta"])).max()) if len(ok) else 0.0)
    for name, t1, t in (("HB", rh.TOWER["HB1"], rh.TOWER["HB"]), ("HE", rh.TOWER["HE1"], rh.TOWER["HE"])):
        P = HC[name]
        ok = P["e"] > np.where(P["depth"] == 1, t1, t)
        tw = tower_id(P["side"], P["ieta"] - 1, P["ip"])
        had += np.bincount(tw[ok], weights=P["e"][ok], minlength=n)
        nh += np.bincount(tw[ok], minlength=n)
        P["tower"] = tw; P["in_tower"] = ok
        cnt[name] = dict(rechits=int(len(ok)), above=int(ok.sum()), used=int(ok.sum()), e=float(P["e"].sum()), et=float((P["e"] / np.cosh(P["eta"])).sum()),
                         et_max=float((P["e"] / np.cosh(P["eta"])).max()) if len(ok) else 0.0)
    ok = HF["e"] > np.where(HF["depth"] == 0, rh.TOWER["HF1"], rh.TOWER["HF2"])
    tw = tower_id(HF["side"], N_HBHE + HF["it"], HF["ip"])
    lng = np.bincount(tw[ok & (HF["depth"] == 0)], weights=HF["e"][ok & (HF["depth"] == 0)], minlength=n)
    sht = np.bincount(tw[ok & (HF["depth"] == 1)], weights=HF["e"][ok & (HF["depth"] == 1)], minlength=n)
    em += lng - sht; had += 2.0 * sht
    nh += np.bincount(tw[ok], minlength=n)
    HF["tower"] = tw; HF["in_tower"] = ok
    cnt["HF"] = dict(rechits=int(len(ok)), above=int(ok.sum()), used=int(ok.sum()), e=float(HF["e"].sum()), et=float((HF["e"] / np.cosh(HF["eta"])).sum()),
                     et_max=float((HF["e"] / np.cosh(HF["eta"])).max()))
    ids = np.flatnonzero((nh > 0) & (em + had > 0))
    side, ring, ip = ids // (N_RING * 72), (ids // 72) % N_RING, ids % 72
    eta = np.where(side == 1, 1.0, -1.0) * 0.5 * (RING_LO[ring] + RING_HI[ring])
    phi = (ip + 0.5) * TWO_PI / RING_NPHI[ring] - math.pi
    e = em[ids] + had[ids]
    T = dict(id=ids, side=side, ring=ring, ip=ip, eta=eta, phi=phi, em=em[ids], had=had[ids], e=e, et=e / np.cosh(eta), hf=ring >= N_HBHE, nhits=nh[ids])
    reg = np.where(T["hf"], 2, np.where(np.abs(eta) < 1.392, 0, 1))
    summ = dict(n=int(len(ids)), et=float(T["et"].sum()), em_et=float((T["em"] / np.cosh(eta)).sum()), had_et=float((T["had"] / np.cosh(eta)).sum()), et_max=float(T["et"].max()),
                by={nm: dict(n=int((reg == r).sum()), et=float(T["et"][reg == r].sum())) for r, nm in enumerate(("barrel", "endcap", "HF"))})
    return T, cnt, summ


def cluster_jets(pt, eta, phi, mass, label, rho, area_r=R_JET, extra=None):
    """anti-kT on the inputs, then the corrections of the payload `label`."""
    p4 = rh.p4_of(pt, eta, phi, mass)
    jets = []
    area = math.pi * area_r * area_r
    lab = label
    for p, mem in rh.anti_kt(p4, R=area_r):
        jpt, jeta, jphi, _ = rh.kin(p)
        c = rh.correct(lab, float(jpt), float(jeta), float(jphi), rho, area)
        m2 = p[0] ** 2 - p[1] ** 2 - p[2] ** 2 - p[3] ** 2
        j = dict(raw=float(jpt), eta=float(jeta), phi=float(jphi), mass=float(math.sqrt(max(m2, 0.0))), n=len(mem), members=[int(i) for i in mem], area=area,
                 l1=c["l1"], l2=c["l2"], factor=c["factor"], pt=c["pt"], standin=c["standin"], jec_bin=c["bin"])
        if extra:
            j.update(extra(np.array(mem)))
        jets.append(j)
    jets.sort(key=lambda j: -j["pt"])
    return jets


def match_true(jets, true_jets, dr=0.4):
    for j in jets:
        j["true"] = None
        for k, t in enumerate(true_jets):
            if math.hypot(j["eta"] - t["eta"], float(dphi(j["phi"], t["phi"]))) < dr:
                j["true"] = k; j["true_pt"] = t["pt"]
                break


def calo_jets(T, a):
    sel = np.flatnonzero(T["et"] > rh.CALO_INPUT_ET)
    y = T["eta"]
    rho, grid = rh.fixed_grid_rho(T["et"], y, T["phi"])
    rho_used = 0.0 if a.no_l1fastjet else rho

    def extra(mem):
        m = sel[mem]
        et = np.sort(T["et"][m])[::-1]
        n90 = int(np.searchsorted(np.cumsum(et), 0.9 * et.sum()) + 1)
        return dict(emf=float(T["em"][m].sum() / max(T["e"][m].sum(), 1e-9)), n90=n90, towers=[int(i) for i in m])
    jets = cluster_jets(T["et"][sel], T["eta"][sel], T["phi"][sel], 0.0, "AK4CaloHLT", rho_used, extra=extra)
    for j in jets:
        j["id"] = bool(j["n90"] >= rh.CALO_ID_N90)
    return jets, dict(rho=rho, grid=grid, inputs=int(len(sel)), n=len(jets), above30_raw=int(sum(j["raw"] > 30 for j in jets)), above30=int(sum(j["pt"] > 30 and j["id"] for j in jets)),
                      id_failed=int(sum(not j["id"] for j in jets)), standin=not rh.has_calo_payload())


# ---------------------------------------------------------------------------------------------------- step 3: clusters
def pixel_clusters(D):
    """Neighbouring pixels above threshold (side or corner) are one cluster; its position is the charge-weighted mean."""
    key = D["pix_key"].astype(np.int64)
    order = np.argsort(key)
    ks = key[order]
    n = len(ks)
    rows, cols = [], []
    for off in (1, 1 << 17, (1 << 17) + 1, (1 << 17) - 1):
        j = np.searchsorted(ks, ks + off)
        ok = (j < n)
        ok[ok] &= ks[j[ok]] == ks[ok] + off
        rows.append(np.flatnonzero(ok)); cols.append(j[ok])
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    nc, lab = connected_components(coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n)), directed=False)
    w = D["pix_adc"][order].astype(float)
    sw = np.bincount(lab, weights=w, minlength=nc)
    pos = [np.bincount(lab, weights=w * D[f"pix_{c}"][order].astype(float), minlength=nc) / sw for c in "xyz"]
    pos[0] -= rh.BEAM[0]; pos[1] -= rh.BEAM[1]                                                  # from here on x and y are measured from the beam line
    first = np.zeros(nc, np.int64); first[lab[::-1]] = order[::-1]
    det, lay = D["pix_det"][first].astype(int), D["pix_lay"][first].astype(int)
    layer = np.where(det == 1, lay, np.where(pos[2] > 0, 4 + lay, 7 + lay))                    # 1-4 barrel, 5-7 disks +z, 8-10 disks -z
    # the origin of a cluster: the family if any of its pixels is the family's
    link = np.full(nc, 9, np.int64); np.minimum.at(link, lab, D["pix_link"][order].astype(np.int64))
    return dict(x=pos[0], y=pos[1], z=pos[2], r=np.hypot(pos[0], pos[1]), phi=np.arctan2(pos[1], pos[0]), layer=layer, size=np.bincount(lab, minlength=nc), adc=sw, link=link)


def strip_clusters(D, W):
    """Runs of neighbouring written strips of a layer."""
    w = np.flatnonzero(W["str_written"])
    det, lay, key = D["str_det"][w].astype(np.int64), D["str_lay"][w].astype(np.int64), D["str_key"][w].astype(np.int64)
    order = np.lexsort((key, lay, det))
    det, lay, key, w = det[order], lay[order], key[order], w[order]
    new = np.ones(len(w), bool)
    new[1:] = (key[1:] != key[:-1] + 1) | (lay[1:] != lay[:-1]) | (det[1:] != det[:-1])
    lab = np.cumsum(new) - 1
    nc = int(lab[-1]) + 1 if len(lab) else 0
    amp = D["str_amp"][w].astype(float)
    sw = np.bincount(lab, weights=amp, minlength=nc)
    pos = [np.bincount(lab, weights=amp * D[f"str_{c}"][w].astype(float), minlength=nc) / sw for c in "xyz"]
    pos[0] -= rh.BEAM[0]; pos[1] -= rh.BEAM[1]
    first = np.flatnonzero(new)
    return dict(x=pos[0], y=pos[1], z=pos[2], r=np.hypot(pos[0], pos[1]), phi=np.arctan2(pos[1], pos[0]), det=det[first], lay=lay[first],
                size=np.bincount(lab, minlength=nc), strips=int(len(w)))


# ---------------------------------------------------------------------------------------------------- step 3: pixel tracks
class Layer:
    """The hits of one pixel layer, sorted in phi, with a copy on either side so that a window never wraps."""

    def __init__(self, C, sel):
        o = sel[np.argsort(C["phi"][sel])]
        self.n = len(o)
        self.idx = np.concatenate([o, o, o])
        self.phi = np.concatenate([C["phi"][o] - TWO_PI, C["phi"][o], C["phi"][o] + TWO_PI])
        self.r, self.z = C["r"][self.idx], C["z"][self.idx]

    def window(self, phi, half, kmax):
        """For every phi the indices (into the padded arrays) of up to kmax hits within +-half; -1 where there is none."""
        lo = np.searchsorted(self.phi, phi - half)
        hi = np.searchsorted(self.phi, phi + half)
        j = lo[:, None] + np.arange(kmax)[None, :]
        ok = j < hi[:, None]
        return np.where(ok, j, 0), ok


SEED_PAIRS = [(1, 2, 5.0), (2, 3, 5.0), (1, 5, 13.5), (1, 8, 13.5), (2, 5, 9.5), (2, 8, 9.5), (5, 6, 6.0), (8, 9, 6.0)]      # inner layer, outer layer, largest step in r [cm]
NEXT = {1: (2, 3, 4, 5, 6, 7, 8, 9, 10), 2: (3, 4, 5, 6, 7, 8, 9, 10), 3: (4, 5, 6, 7, 8, 9, 10), 4: (),
        5: (6, 7), 6: (7,), 7: (), 8: (9, 10), 9: (10,), 10: ()}
Z0_MAX = 16.0                # cm: a doublet must point to the luminous region
TOL_RPHI, TOL_PERP = 0.012, 0.02            # cm [ours]: road around the line of a doublet
D0_MAX = {4: 0.15, 3: 0.10}                 # cm [ours]: distance of a pixel track from the beam line
CHI2_MAX = 12.0


def circle_fit(x, y, w):
    """Algebraic fit of a circle to the hits of many tracks at once (rows: tracks; w = 0 for a missing hit)."""
    r2 = x * x + y * y
    A = np.stack([np.stack([(w * x * x).sum(1), (w * x * y).sum(1), (w * x).sum(1)], -1),
                  np.stack([(w * x * y).sum(1), (w * y * y).sum(1), (w * y).sum(1)], -1),
                  np.stack([(w * x).sum(1), (w * y).sum(1), w.sum(1)], -1)], -2)
    b = -np.stack([(w * x * r2).sum(1), (w * y * r2).sum(1), (w * r2).sum(1)], -1)
    A = A + 1e-12 * np.eye(3)[None]
    s = np.linalg.solve(A, b[..., None])[..., 0]
    xc, yc = -0.5 * s[:, 0], -0.5 * s[:, 1]
    R = np.sqrt(np.maximum(xc * xc + yc * yc - s[:, 2], 1e-12))
    return xc, yc, R


def helix_parameters(x, y, z, w, beam=(0.0, 0.0)):
    """From the hits of each track: pT, the charge, the direction and the distance at the point nearest to the beam
    line, z there and the slope dz/ds, and the chi2 of the hits around the helix (in units of (100 um)^2)."""
    xc, yc, R = circle_fit(x, y, w)
    dc = np.hypot(xc - beam[0], yc - beam[1])
    d0 = dc - R
    ux, uy = (beam[0] - xc) / dc, (beam[1] - yc) / dc                 # from the centre towards the beam line
    px0, py0 = xc + R * ux, yc + R * uy                               # the point of closest approach
    ang = np.arctan2(y - yc[:, None], x - xc[:, None]) - np.arctan2(uy, ux)[:, None]
    ang = (ang + math.pi) % TWO_PI - math.pi
    first = np.argmax(w > 0, axis=1)
    turn = np.sign(np.take_along_axis(ang, first[:, None], 1)[:, 0] + 1e-30)              # +1: counter-clockwise seen from +z
    s = R[:, None] * ang * turn[:, None]                              # arc length from the closest approach
    sw = w.sum(1)
    sm, zm = (w * s).sum(1) / sw, (w * z).sum(1) / sw
    cot = (w * (s - sm[:, None]) * (z - zm[:, None])).sum(1) / np.maximum((w * (s - sm[:, None]) ** 2).sum(1), 1e-12)
    z0 = zm - cot * sm
    res_t = np.hypot(x - xc[:, None], y - yc[:, None]) - R[:, None]
    res_z = (z - z0[:, None] - cot[:, None] * s) / np.sqrt(1.0 + cot[:, None] ** 2)
    chi2 = (w * (res_t ** 2 + res_z ** 2)).sum(1) / 0.01 ** 2 / np.maximum(sw, 1)
    phi0 = np.arctan2(turn * ux, -turn * uy)                          # direction of flight at the closest approach
    return dict(pt=rh.KAPPA * R, R=R, q=-turn, turn=turn, d0=d0, phi=phi0, z0=z0, cot=cot, eta=np.arcsinh(cot), chi2=chi2, xc=xc, yc=yc, x0=px0, y0=py0)


def circle3(x1, y1, x2, y2, x3, y3):
    """The circle through three points: centre and radius."""
    d = 2.0 * (x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2))
    d = np.where(np.abs(d) < 1e-12, 1e-12, d)
    s1, s2, s3 = x1 * x1 + y1 * y1, x2 * x2 + y2 * y2, x3 * x3 + y3 * y3
    xc = (s1 * (y2 - y3) + s2 * (y3 - y1) + s3 * (y1 - y2)) / d
    yc = (s1 * (x3 - x2) + s2 * (x1 - x3) + s3 * (x2 - x1)) / d
    return xc, yc, np.hypot(x1 - xc, y1 - yc)


def pixel_tracks(C):
    """Doublets: pairs of hits in neighbouring layers that point to the luminous region and bend less than a track of
    0.9 GeV. Triplets: a third hit on the straight line of the doublet in (r, z); three hits fix a circle, which must
    pass near the beam line. Quadruplets: a fourth hit on that circle. One hit belongs to one track."""
    L = {k: Layer(C, np.flatnonzero(C["layer"] == k)) for k in range(1, 11)}
    X, Y = C["x"], C["y"]
    r_min = rh.PIXTRK_PT_MIN / rh.KAPPA
    cands = []
    n_doublets = n_triplets = 0
    for a, b, dr_max in SEED_PAIRS:
        A, B = L[a], L[b]
        if A.n == 0 or B.n == 0:
            continue
        ia = np.arange(A.n, 2 * A.n)
        j, ok = B.window(A.phi[ia], dr_max / (2 * r_min) + 0.006, 200)
        rr = B.r[j] - A.r[ia, None]
        ok &= rr > 0.5
        slope = np.where(ok, (B.phi[j] - A.phi[ia, None]) / np.where(ok, rr, 1.0), 0.0)
        ok &= np.abs(slope) < 1.0 / (2 * r_min) + 0.05 / np.maximum(rr, 0.5) / np.maximum(A.r[ia, None], 1.0)
        cot = np.where(ok, (B.z[j] - A.z[ia, None]) / np.where(ok, rr, 1.0), 0.0)
        z0 = A.z[ia, None] - cot * A.r[ia, None]
        ok &= np.abs(z0 - rh.BEAM[2]) < Z0_MAX
        ii, kk = np.nonzero(ok)
        if len(ii) == 0:
            continue
        n_doublets += len(ii)
        D1, D2 = A.idx[ia[ii]], B.idx[j[ii, kk]]
        Dr1, Df1, Dz1 = A.r[ia[ii]], A.phi[ia[ii]], A.z[ia[ii]]
        Dr2, Df2 = B.r[j[ii, kk]], B.phi[j[ii, kk]]
        Dsl, Dct = slope[ii, kk], cot[ii, kk]
        for c in NEXT[b]:
            if L[c].n == 0:
                continue
            T = L[c]
            zmid = np.median(T.z[T.n:2 * T.n])
            for s0 in range(0, len(D1), 40000):
                sl_ = slice(s0, s0 + 40000)
                h1, h2, r1, f1, z1, r2, f2, sl, ct = D1[sl_], D2[sl_], Dr1[sl_], Df1[sl_], Dz1[sl_], Dr2[sl_], Df2[sl_], Dsl[sl_], Dct[sl_]
                rmid = np.median(T.r[T.n:2 * T.n]) if c <= 4 else np.clip(r1 + (zmid - z1) / np.where(np.abs(ct) > 1e-3, ct, 1e-3), 2.0, 17.0)
                fpred = (f1 + sl * (rmid - r1) + math.pi) % TWO_PI - math.pi
                jj, okc = T.window(fpred, 0.025, 90)
                drr = T.r[jj] - r1[:, None]
                res_z = (T.z[jj] - (z1[:, None] + ct[:, None] * drr)) / np.sqrt(1.0 + ct[:, None] ** 2)
                okc &= (np.abs(res_z) < TOL_PERP) & (T.r[jj] - r2[:, None] > 0.3)
                ti, tk = np.nonzero(okc)
                if len(ti) == 0:
                    continue
                h3 = T.idx[jj[ti, tk]]
                xc, yc, R = circle3(X[h1[ti]], Y[h1[ti]], X[h2[ti]], Y[h2[ti]], X[h3], Y[h3])
                good = (R * rh.KAPPA > 0.8 * rh.PIXTRK_PT_MIN) & (np.abs(np.hypot(xc, yc) - R) < D0_MAX[4])
                ti, h3, xc, yc, R = ti[good], h3[good], xc[good], yc[good], R[good]
                if len(ti) == 0:
                    continue
                n_triplets += len(ti)
                hits = [h1[ti], h2[ti], h3]
                r3, f3 = C["r"][h3], C["phi"][h3]
                sl3 = dphi(f3, f2[ti]) / np.maximum(r3 - r2[ti], 0.3)
                best4 = np.full(len(ti), -1, np.int64)
                for c2 in NEXT[c]:
                    if L[c2].n == 0:
                        continue
                    T2 = L[c2]
                    z2m = np.median(T2.z[T2.n:2 * T2.n])
                    rm2 = np.median(T2.r[T2.n:2 * T2.n]) if c2 <= 4 else np.clip(r1[ti] + (z2m - z1[ti]) / np.where(np.abs(ct[ti]) > 1e-3, ct[ti], 1e-3), 2.0, 17.0)
                    fp2 = (f3 + sl3 * (rm2 - r3) + math.pi) % TWO_PI - math.pi
                    j2, ok2 = T2.window(fp2, 0.02, 40)
                    hx = T2.idx[j2]
                    res_c = np.hypot(X[hx] - xc[:, None], Y[hx] - yc[:, None]) - R[:, None]
                    d2 = T2.r[j2] - r1[ti][:, None]
                    rz = (T2.z[j2] - (z1[ti][:, None] + ct[ti][:, None] * d2)) / np.sqrt(1.0 + ct[ti][:, None] ** 2)
                    ok2 &= (np.abs(res_c) < TOL_RPHI) & (np.abs(rz) < TOL_PERP) & (T2.r[j2] - r3[:, None] > 0.3)
                    q = np.where(ok2, (res_c / TOL_RPHI) ** 2 + (rz / TOL_PERP) ** 2, np.inf)
                    bb = q.argmin(axis=1)
                    got = np.isfinite(q[np.arange(len(bb)), bb]) & (best4 < 0)
                    best4 = np.where(got, hx[np.arange(len(bb)), bb], best4)
                hits.append(best4)
                cands.append(np.stack(hits, axis=1))
    if not cands:
        return None, dict(doublets=0, candidates=0, tracks=0)
    Hm = np.unique(np.concatenate(cands), axis=0)
    w = (Hm >= 0).astype(float)
    g = np.maximum(Hm, 0)
    P = helix_parameters(C["x"][g], C["y"][g], C["z"][g], w)
    nh = (Hm >= 0).sum(1)
    good = (P["pt"] >= rh.PIXTRK_PT_MIN) & (P["chi2"] < CHI2_MAX) & (np.abs(P["z0"] - rh.BEAM[2]) < Z0_MAX) & (np.abs(P["d0"]) < np.where(nh >= 4, D0_MAX[4], D0_MAX[3]))
    # one hit, one track: quadruplets first, then the best chi2
    order = np.flatnonzero(good)
    order = order[np.lexsort((P["chi2"][order], -nh[order]))]
    used = np.zeros(len(C["x"]), bool)
    keep = []
    for t in order:
        h = Hm[t][Hm[t] >= 0]
        if used[h].sum() <= (1 if len(h) >= 4 else 0):
            used[h] = True
            keep.append(t)
    keep = np.array(keep, np.int64)
    trk = {k: v[keep] for k, v in P.items()}
    trk["hits"] = Hm[keep]; trk["nhits"] = nh[keep]
    return trk, dict(doublets=int(n_doublets), triplet_roads=int(n_triplets), candidates=int(len(Hm)), passing=int(good.sum()), tracks=int(len(keep)), quadruplets=int((nh[keep] >= 4).sum()),
                     triplets=int((nh[keep] == 3).sum()), above10=int((trk["pt"] > 10).sum()))


# ---------------------------------------------------------------------------------------------------- step 3: vertices
def pixel_vertices(trk):
    """Tracks close along the beam are neighbours; a track joins its nearest neighbour of higher density; a group of two
    or more is a vertex. The vertices are ordered by the sum of pT^2 of their tracks, a track counted between 1 and 20 GeV."""
    sel = np.flatnonzero(trk["pt"] >= rh.PIXVTX_PT_MIN)
    z = trk["z0"][sel]
    o = np.argsort(z)
    z, sel = z[o], sel[o]
    n = len(z)
    lo, hi = np.searchsorted(z, z - rh.PIXVTX_EPS), np.searchsorted(z, z + rh.PIXVTX_EPS)
    dens = (hi - lo).astype(float)
    # density with a triangular weight, so that ties are rare
    for i in range(n):
        dens[i] = (1.0 - np.abs(z[lo[i]:hi[i]] - z[i]) / rh.PIXVTX_EPS).sum()
    parent = np.arange(n)
    for i in range(n):
        j = np.arange(lo[i], hi[i])
        j = j[(dens[j] > dens[i]) | ((dens[j] == dens[i]) & (j < i))]
        if len(j):
            parent[i] = j[np.argmin(np.abs(z[j] - z[i]))]
    root = parent.copy()
    for _ in range(64):
        nxt = root[root]
        if np.array_equal(nxt, root):
            break
        root = nxt
    V = []
    for r in np.unique(root):
        m = np.flatnonzero(root == r)
        if len(m) < rh.PIXVTX_MIN_TRACKS:
            continue
        pt = trk["pt"][sel[m]]
        w = np.clip(pt, None, rh.PVC_PT[1]) ** 2 * (pt >= rh.PVC_PT[0])
        V.append(dict(z=float(np.average(z[m], weights=np.maximum(pt, 0.5) ** 2)), n=int(len(m)), sumpt2=float(w.sum()), sumpt=float(pt.sum()), tracks=[int(t) for t in sel[m]]))
    V.sort(key=lambda v: -v["sumpt2"])
    if V:
        cut = rh.TRIM_FRACTION * V[0]["sumpt2"]
        for k, v in enumerate(V):
            v["kept"] = bool(v["sumpt2"] >= cut and k < rh.TRIM_MAX)
    return V


# ---------------------------------------------------------------------------------------------------- step 3: full tracks
STRIP_HALF = {3: 6.5, 4: 5.5, 5: 9.7, 6: 8.0}          # cm: half the length of a strip (TIB, TID, TOB, TEC), with a margin
ROAD_FIRST, ROAD = 0.45, 0.12                           # cm [ours]: the road before and after two strip hits are on the track
MIN_STRIP_HITS = 3                                      # [ours] a full track has at least three strip hits ("high purity")


def helix_at_radius(t, r):
    """Where a helix from the beam line crosses the cylinder of radius r: (phi, z, s); nan if it never gets there."""
    R = t["R"]
    x = r / (2 * R)
    if x >= 1:
        return math.nan, math.nan, math.nan
    s = 2 * R * math.asin(x)
    return t["phi"] + t["turn"] * s / (2 * R), t["z0"] + t["cot"] * s, s


def helix_at_z(t, z):
    """... the plane z: (phi, r, s)."""
    if abs(t["cot"]) < 1e-6:
        return math.nan, math.nan, math.nan
    s = (z - t["z0"]) / t["cot"]
    R = t["R"]
    if s <= 0 or s >= math.pi * R:
        return math.nan, math.nan, math.nan
    return t["phi"] + t["turn"] * s / (2 * R), 2 * R * math.sin(s / (2 * R)), s


def full_tracks(pix, C, S, V, all_vertices=False):
    """Iteration 0: the pixel tracks that point to a kept vertex are followed through the strip layers; in each layer
    the cluster nearest to the helix inside a road is added and the helix is fitted again."""
    kept = [v for v in V if all_vertices or v["kept"]]
    zv = np.array([v["z"] for v in kept])
    if len(zv) == 0:
        return None, dict(seeds=0, tracks=0)
    dz = np.abs(pix["z0"][:, None] - zv[None, :])
    seeds_ = np.flatnonzero((dz.min(1) < rh.ITER0_DZ) & (np.abs(pix["d0"]) < rh.ITER0_DR))
    # the strip layers, each sorted in phi
    layers = []
    for det in (3, 5):
        for lay in np.unique(S["lay"][S["det"] == det]):
            m = np.flatnonzero((S["det"] == det) & (S["lay"] == lay))
            o = m[np.argsort(S["phi"][m])]
            layers.append(("barrel", det, float(np.median(S["r"][o])), o, S["phi"][o]))
    for det in (4, 6):
        for lay in np.unique(S["lay"][S["det"] == det]):
            for sgn in (1, -1):
                m = np.flatnonzero((S["det"] == det) & (S["lay"] == lay) & (np.sign(S["z"]) == sgn))
                if len(m):
                    o = m[np.argsort(S["phi"][m])]
                    layers.append(("disk", det, float(np.median(S["z"][o])), o, S["phi"][o]))
    layers.sort(key=lambda l: abs(l[2]) if l[0] == "barrel" else abs(l[2]) / 2.6)
    out = []
    used = np.zeros(len(S["x"]), bool)
    for t in seeds_:
        h = pix["hits"][t]; h = h[h >= 0]
        X, Y, Z = list(C["x"][h]), list(C["y"][h]), list(C["z"][h])
        cur = {k: float(pix[k][t]) for k in ("R", "phi", "turn", "z0", "cot", "pt", "d0")}
        got = []
        for kind, det, pos, o, phis in layers:
            if kind == "barrel":
                f, zz, s = helix_at_radius(cur, pos)
                if math.isnan(f) or abs(zz) > 120:
                    continue
            else:
                f, rr, s = helix_at_z(cur, pos)
                if math.isnan(f) or rr < 20 or rr > 112:
                    continue
            f = (f + math.pi) % TWO_PI - math.pi
            rad = pos if kind == "barrel" else rr
            road = ROAD_FIRST if len(got) < 2 else ROAD
            half = road / rad + 0.002
            lo, hi = np.searchsorted(phis, f - half), np.searchsorted(phis, f + half)
            j = o[lo:hi]
            if f - half < -math.pi:
                j = np.concatenate([j, o[np.searchsorted(phis, f - half + TWO_PI):]])
            if f + half > math.pi:
                j = np.concatenate([j, o[:np.searchsorted(phis, f + half - TWO_PI)]])
            if len(j) == 0:
                continue
            if kind == "barrel":
                # the strip runs along z: its own radius, and the helix there
                fj = np.array([helix_at_radius(cur, r_)[0] for r_ in S["r"][j]])
                ok = (np.abs(S["z"][j] - zz) < STRIP_HALF[det]) & ~used[j]
                res = dphi(S["phi"][j], fj) * S["r"][j]
            else:
                ok = (np.abs(S["r"][j] - rr) < STRIP_HALF[det]) & ~used[j]
                res = dphi(S["phi"][j], f) * rr
            res = np.where(ok & (np.abs(res) < road), np.abs(res), np.inf)
            b = int(res.argmin())
            if not np.isfinite(res[b]):
                continue
            jb = int(j[b])
            if kind == "barrel":
                rb = float(S["r"][jb]); fb = float(S["phi"][jb])
                X.append(rb * math.cos(fb)); Y.append(rb * math.sin(fb)); Z.append(float(helix_at_radius(cur, rb)[1]))
            else:
                fb = float(S["phi"][jb])
                X.append(rr * math.cos(fb)); Y.append(rr * math.sin(fb)); Z.append(pos)
            got.append(jb)
            n = len(X)
            P = helix_parameters(np.array(X)[None], np.array(Y)[None], np.array(Z)[None], np.ones((1, n)))
            for k in ("R", "phi", "turn", "pt", "d0"):
                cur[k] = float(P[k][0])
            cur["chi2"] = float(P["chi2"][0])
            # z0 and the slope: the pixel hits on the new circle
            xc, yc = float(P["xc"][0]), float(P["yc"][0])
            a0 = math.atan2(float(P["y0"][0]) - yc, float(P["x0"][0]) - xc)
            sp = cur["R"] * cur["turn"] * ((np.arctan2(np.array(Y[:len(h)]) - yc, np.array(X[:len(h)]) - xc) - a0 + math.pi) % TWO_PI - math.pi)
            zp = np.array(Z[:len(h)])
            cur["cot"] = float(((sp - sp.mean()) * (zp - zp.mean())).sum() / max(((sp - sp.mean()) ** 2).sum(), 1e-12))
            cur["z0"] = float(zp.mean() - cur["cot"] * sp.mean())
        if len(got) < MIN_STRIP_HITS:
            continue
        used[got] = True
        k = int(np.argmin(np.abs(zv - cur["z0"])))
        out.append(dict(pt=cur["pt"], eta=float(math.asinh(cur["cot"])), phi=(cur["phi"] + math.pi) % TWO_PI - math.pi, z0=cur["z0"], d0=cur["d0"], q=-cur["turn"], R=cur["R"],
                        turn=cur["turn"], cot=cur["cot"], npix=int(len(h)), nstrip=len(got), pix_track=int(t), pix_pt=float(pix["pt"][t]), vertex=k, chi2=cur.get("chi2", 0.0)))
    T = {k: np.array([t[k] for t in out]) for k in out[0]} if out else None
    return T, dict(seeds=int(len(seeds_)), tracks=len(out), vertices=len(kept))


TRIPLET_D0, TRIPLET_DZ = 0.02, 0.05           # cm [ours]: a triplet takes part in the vertices if it comes this close to the beam line and to a vertex of the quadruplets


def pixel_tracks_and_vertices(C):
    """Quadruplets are trusted; they make the first vertices. Three hits fit almost any helix, so a triplet is kept
    only if it points to one of those vertices (within the distance iteration 0 will ask for), and it takes part in the
    vertices only if it also comes from the beam line. The vertices are then made again."""
    trk, st = pixel_tracks(C)
    quad = trk["nhits"] >= 4
    V4 = pixel_vertices({k: v[quad] for k, v in trk.items()})
    zv = np.array([v["z"] for v in V4]) if V4 else np.zeros(0)
    dz = np.abs(trk["z0"][:, None] - zv[None, :]).min(axis=1) if len(zv) else np.full(len(quad), np.inf)
    keep = quad | (dz < rh.ITER0_DZ)
    tight = quad | ((dz < TRIPLET_DZ) & (np.abs(trk["d0"]) < TRIPLET_D0))
    st.update(triplets_found=int((~quad).sum()), triplets=int((keep & ~quad).sum()), triplets_vertex=int((tight & ~quad).sum()), tracks=int(keep.sum()), vertices_quadruplets=len(V4))
    V = pixel_vertices({k: v[tight] for k, v in trk.items()})
    # the indices of the vertex tracks in the kept collection
    new_index = np.cumsum(keep) - 1
    tix = np.flatnonzero(tight)
    for v in V:
        v["tracks"] = [int(new_index[tix[t]]) for t in v["tracks"]]
    trk = {k: v[keep] for k, v in trk.items()}
    trk["for_vertex"] = tight[keep]
    st["above10"] = int((trk["pt"] > 10).sum())
    return trk, V, st


# ---------------------------------------------------------------------------------------------------- step 4: particle flow
R_ECAL, Z_ECAL = sim.R_EB, sim.Z_EE
LINK_DR = 0.15               # [ours] a track is linked to the towers this close to where it enters the calorimeter (3 x 3 towers)
PF_SIGMA = 1.2               # [ours] resolution of the calorimeters for a hadron, sigma = 1.2 sqrt(E)
PF_RESPONSE = 0.65           # [ours] the part of its momentum a charged hadron leaves in the towers (measured on the lone tracks of our family)
PF_MIN = dict(photon=0.25, h0=0.8, hf=0.8)      # [ours] the smallest neutral particle [GeV]
KINDS = ["charged hadron", "photon", "neutral hadron", "HF hadronic", "HF electromagnetic"]
K_CH, K_PHOT, K_H0, K_HFH, K_HFE = range(5)


def track_at_calorimeter(T):
    """Where each track enters the ECAL: (eta, phi) of the point, nan for a track that curls up before."""
    n = len(T["pt"])
    eta, phi = np.full(n, np.nan), np.full(n, np.nan)
    for i in range(n):
        t = {k: float(T[k][i]) for k in ("R", "phi", "turn", "z0", "cot")}
        f, z, s = helix_at_radius(t, R_ECAL)
        if math.isnan(f) or abs(z) > Z_ECAL:
            f, r, s = helix_at_z(t, math.copysign(Z_ECAL, t["cot"]))
            if math.isnan(f):
                continue
            z = math.copysign(Z_ECAL, t["cot"])
        else:
            r = R_ECAL
        eta[i], phi[i] = math.asinh(z / r), (f + math.pi) % TWO_PI - math.pi
    return eta, phi


def particle_flow(T, TW):
    """A pocket particle flow on towers. Every track is a charged hadron with the momentum of the track. The towers
    around the tracks are grouped; where the calorimeter holds more than the tracks are expected to leave there
    (PF_RESPONSE of their momenta), by more than its resolution,
    the excess is a photon (as far as the ECAL part reaches) and a neutral hadron. A tower without a track is a photon
    (its ECAL part) and a neutral hadron (its HCAL part); in the HF a tower is an HF hadron and an HF photon."""
    nt = len(TW["e"])
    cand = []
    linked = np.zeros(nt, bool)
    if T is not None and len(T["pt"]):
        ce, cf = track_at_calorimeter(T)
        p = T["pt"] * np.cosh(T["eta"])
        for i in range(len(p)):
            cand.append((K_CH, T["pt"][i], T["eta"][i], T["phi"][i], M_PI, i))
        ok = np.flatnonzero(~np.isnan(ce))
        cen = ~TW["hf"]
        tw = np.flatnonzero(cen)
        d2 = (TW["eta"][tw][None, :] - ce[ok][:, None]) ** 2 + dphi(TW["phi"][tw][None, :], cf[ok][:, None]) ** 2
        a, b = np.nonzero(d2 < LINK_DR ** 2)
        ntr = len(ok)
        ncomp, lab = connected_components(coo_matrix((np.ones(len(a)), (a, ntr + b)), shape=(ntr + len(tw), ntr + len(tw))), directed=False)
        blocks = {}
        for g in np.unique(lab[:ntr]):
            ti = ok[np.flatnonzero(lab[:ntr] == g)]
            wi = tw[np.flatnonzero(lab[ntr:] == g)]
            linked[wi] = True
            psum = float(p[ti].sum())
            em, had = float(TW["em"][wi].sum()), float(TW["had"][wi].sum())
            expect = PF_RESPONSE * psum
            excess = em + had - expect
            blocks[int(g)] = dict(tracks=len(ti), towers=len(wi), p=psum, expect=expect, em=em, had=had)
            if len(wi) and excess > PF_SIGMA * math.sqrt(expect):
                eg = min(excess, em)
                for kind, e, wts in ((K_PHOT, eg, TW["em"][wi]), (K_H0, (excess - eg) / PF_RESPONSE, TW["had"][wi])):
                    if e > PF_MIN["photon" if kind == K_PHOT else "h0"] and wts.sum() > 0:
                        eta = float(np.average(TW["eta"][wi], weights=wts))
                        phi = float(math.atan2(np.average(np.sin(TW["phi"][wi]), weights=wts), np.average(np.cos(TW["phi"][wi]), weights=wts)))
                        cand.append((kind, e / math.cosh(eta), eta, phi, 0.0, -1))
    else:
        blocks = {}
    for i in np.flatnonzero(~linked):
        ch = math.cosh(TW["eta"][i])
        if TW["hf"][i]:
            if TW["had"][i] > PF_MIN["hf"]:
                cand.append((K_HFH, TW["had"][i] / ch, TW["eta"][i], TW["phi"][i], 0.0, -1))
            if TW["em"][i] > PF_MIN["hf"]:
                cand.append((K_HFE, TW["em"][i] / ch, TW["eta"][i], TW["phi"][i], 0.0, -1))
        else:
            if TW["em"][i] > PF_MIN["photon"]:
                cand.append((K_PHOT, TW["em"][i] / ch, TW["eta"][i], TW["phi"][i], 0.0, -1))
            if TW["had"][i] > PF_MIN["h0"]:
                cand.append((K_H0, TW["had"][i] / ch, TW["eta"][i], TW["phi"][i], 0.0, -1))
    A = np.array(cand, dtype=float).reshape(-1, 6)
    PF = dict(kind=A[:, 0].astype(int), pt=A[:, 1], eta=A[:, 2], phi=A[:, 3], mass=A[:, 4], track=A[:, 5].astype(int))
    nb = len(blocks)
    summ = dict(n=int(len(A)), pt=float(PF["pt"].sum()), by={KINDS[k]: dict(n=int((PF["kind"] == k).sum()), pt=float(PF["pt"][PF["kind"] == k].sum())) for k in range(5)},
                region={nm: dict(n=int(m.sum()), charged=int((m & (PF["kind"] == K_CH)).sum())) for nm, m in
                        (("tracker", np.abs(PF["eta"]) < 2.5), ("between", (np.abs(PF["eta"]) >= 2.5) & (np.abs(PF["eta"]) < 3.0)), ("HF", np.abs(PF["eta"]) >= 3.0))},
                blocks=nb, blocks_with_excess=int(sum(1 for b in blocks.values() if b["em"] + b["had"] - b["expect"] > PF_SIGMA * math.sqrt(b["expect"]))),
                towers_linked=int(linked.sum()), towers_free=int((~linked).sum()),
                calo_in_blocks=float(sum(b["em"] + b["had"] for b in blocks.values())), p_in_blocks=float(sum(b["p"] for b in blocks.values())))
    return PF, summ


def pf_jets(PF, a, R=R_JET, label="AK4PFHLT"):
    _, _, _, y = rh.kin(rh.p4_of(PF["pt"], PF["eta"], PF["phi"], PF["mass"]))
    rho, grid = rh.fixed_grid_rho(PF["pt"], y, PF["phi"])

    def extra(mem):
        pt = PF["pt"][mem]; k = PF["kind"][mem]
        tot = max(pt.sum(), 1e-9)
        return dict(frac={KINDS[i]: float(pt[k == i].sum() / tot) for i in range(5)}, n_charged=int((k == K_CH).sum()), pt_charged=float(pt[k == K_CH].sum()),
                    n_by={KINDS[i]: int((k == i).sum()) for i in range(5)}, pt_by={KINDS[i]: float(pt[k == i].sum()) for i in range(5)})
    jets = cluster_jets(PF["pt"], PF["eta"], PF["phi"], PF["mass"], label, 0.0 if a.no_l1fastjet else rho, area_r=R, extra=extra)
    return jets, dict(rho=rho, n=len(jets), above30_raw=int(sum(j["raw"] > 30 for j in jets)), above30=int(sum(j["pt"] > 30 for j in jets)))


# ---------------------------------------------------------------------------------------------------- step 5: the decision
def decide(S1, CJ, PJ, PJ8):
    """Every path: the seed, the calorimeter cut, the matching of PF jets to the calorimeter jets that passed, the PF cut."""
    calo = [j for j in CJ if j["id"]]
    out = []
    lead = dict(pf=PJ[0]["pt"] if PJ else 0.0, pf2=PJ[1]["pt"] if len(PJ) > 1 else 0.0, calo=calo[0]["pt"] if calo else 0.0,
                pf_fwd=max((j["pt"] for j in PJ if abs(j["eta"]) > rh.FWD_ETA), default=0.0), ak8=PJ8[0]["pt"] if PJ8 else 0.0,
                ave=0.5 * (PJ[0]["pt"] + PJ[1]["pt"]) if len(PJ) > 1 else 0.0,
                ht=float(sum(j["pt"] for j in PJ if j["pt"] > rh.HT_JET[0] and abs(j["eta"]) < rh.HT_JET[1])),
                calo_ht=float(sum(j["pt"] for j in calo if j["pt"] > rh.HT_JET[0] and abs(j["eta"]) < rh.HT_JET[1])))
    for p in S1["paths"]:
        fam, thr, cc = p["family"], p["threshold"], p["calo_cut"]
        r = dict(p)
        if not p["seed_fired"]:
            r.update(stage="seed", accept=False, value=None, margin=None, objects=[])
            out.append(r); continue
        fwd = fam == "PFJetFwd"
        if fam in ("PFJet", "PFJetFwd", "AK8PFJet"):
            cj = [j for j in calo if j["pt"] >= cc and (not fwd or abs(j["eta"]) > rh.FWD_ETA)]
            jets = PJ8 if fam == "AK8PFJet" else PJ
            pj = [j for j in jets if any(math.hypot(j["eta"] - c["eta"], float(dphi(j["phi"], c["phi"]))) < (rh.MATCH_DR if fam != "AK8PFJet" else 2 * rh.MATCH_DR) for c in cj)
                  and (not fwd or abs(j["eta"]) > rh.FWD_ETA)]
            value = max((j["pt"] for j in pj), default=0.0)
            r["calo_value"] = max((j["pt"] for j in calo if not fwd or abs(j["eta"]) > rh.FWD_ETA), default=0.0)
            if not cj:
                r.update(stage="calo cut", accept=False, value=r["calo_value"], margin=r["calo_value"] - cc, objects=[])
            else:
                ok = [j for j in pj if j["pt"] >= thr]
                r.update(stage="accept" if ok else "PF cut", accept=bool(ok), value=value, margin=value - thr, objects=[(j["pt"], j["eta"], j["phi"]) for j in ok],
                         calo_objects=[(j["pt"], j["eta"], j["phi"]) for j in cj])
        elif fam == "DiPFJetAve":
            r.update(stage="accept" if lead["ave"] >= thr else "PF cut", accept=bool(lead["ave"] >= thr), value=lead["ave"], margin=lead["ave"] - thr,
                     objects=[(j["pt"], j["eta"], j["phi"]) for j in PJ[:2]] if lead["ave"] >= thr else [])
        else:
            r.update(stage="accept" if lead["ht"] >= thr else "PF cut", accept=bool(lead["ht"] >= thr), value=lead["ht"], margin=lead["ht"] - thr, objects=[])
        out.append(r)
    acc = [r for r in out if r["accept"]]
    single = [r for r in out if r["family"] == "PFJet"]
    best = max((r["threshold"] for r in single if r["accept"]), default=None)
    nxt = min((r for r in single if not r["accept"]), key=lambda r: r["threshold"], default=None)
    return dict(paths=out, leading=lead, accepted=[r["name"] for r in acc], n_accept=len(acc), n_seed=int(sum(r["stage"] == "seed" for r in out)),
                n_filter=int(sum(r["stage"] in ("calo cut", "PF cut") for r in out)), best_single=best, next_single=None if nxt is None else dict(name=nxt["name"], stage=nxt["stage"], seed=nxt["seed"]),
                datasets=list(rh.DATASETS) if acc else [], stream=rh.STREAM if acc else None)


# ---------------------------------------------------------------------------------------------------- our jet
def our_jet(axis, true_jets, S1, TW, CJ, T, PF, PJ, pv_z):
    """The family jet of chapter 7 at every stage of this stop."""
    eta0, phi0 = axis
    inc = lambda e, f: (np.asarray(e) - eta0) ** 2 + dphi(f, phi0) ** 2 < R_JET ** 2
    near = lambda jets: next((j for j in jets if math.hypot(j["eta"] - eta0, float(dphi(j["phi"], phi0))) < R_JET), None)
    o = dict(eta=eta0, phi=phi0, true_pt=true_jets[0]["pt"] if true_jets else None)
    l1j = next((j for j in S1["l1_jets"] if math.hypot(j["eta"] - eta0, float(dphi(j["phi"], phi0))) < R_JET), None)
    o["l1"] = None if l1j is None else l1j["et"]
    m = inc(TW["eta"], TW["phi"])
    o["towers"] = dict(n=int(m.sum()), et=float(TW["et"][m].sum()), em=float((TW["em"][m] / np.cosh(TW["eta"][m])).sum()), had=float((TW["had"][m] / np.cosh(TW["eta"][m])).sum()))
    cj = near(CJ)
    o["calo"] = None if cj is None else {k: cj[k] for k in ("raw", "pt", "eta", "phi", "l1", "l2", "factor", "n", "emf", "mass", "standin")}
    if T is not None:
        m = inc(T["eta"], T["phi"])
        pv = m & (np.abs(T["z0"] - pv_z) < 0.1)
        o["tracks"] = dict(n=int(m.sum()), pt=float(T["pt"][m].sum()), n_pv=int(pv.sum()), pt_pv=float(T["pt"][pv].sum()), pt_max=float(T["pt"][m].max()) if m.any() else 0.0)
    m = inc(PF["eta"], PF["phi"])
    o["pf_circle"] = {KINDS[k]: dict(n=int((m & (PF["kind"] == k)).sum()), pt=float(PF["pt"][m & (PF["kind"] == k)].sum())) for k in range(3)}
    pj = near(PJ)
    o["pf"] = None if pj is None else {k: pj[k] for k in ("raw", "pt", "eta", "phi", "l1", "l2", "factor", "n", "mass", "frac", "n_by", "pt_by", "jec_bin")}
    return o


# ---------------------------------------------------------------------------------------------------- the narration
def narrate(N, say, vv):
    S0, S1, C2, T3, P4, D5, O = N["raw2digi"], N["seeds"], N["calo"], N["tracking"], N["pf"], N["decision"], N["our_jet"]
    say(f"[0] RAW2DIGI: {S0['file']}, {S0['feds']} blocks, {S0['bytes']:,} bytes = {S0['kb']:.1f} kB; the file is the one chapter 13 wrote: {S0['file_is_chapter13']}")
    for nm, r in S0["collections"].items():
        say(f"       {nm:22s} packed {r['packed']:>9,}  unpacked {r['unpacked']:>9,}  {'identical' if r['identical'] else 'DIFFERENT'}  {r.get('note', '')}")
    say(f"[1] THE SEEDS: {S1['l1_fired']} of {S1['l1_algorithms']} Level-1 algorithms fired; L1 jets [GeV]: " + ", ".join(f"{j['et']:.1f} at ({j['eta']:.2f}, {j['phi']:.2f})" for j in S1["l1_jets"][:4]))
    for n, r in S1["single_jet"].items():
        say(f"       {n}: {'fired' if r['fired'] else 'did not fire'}, margin {r['margin']:+.1f} GeV")
    say(f"       of the {len(S1['paths'])} jet paths followed, {S1['started']} start their reconstruction and {S1['stopped']} stop at their seed: "
        + ", ".join(p["name"] for p in S1["paths"] if not p["seed_fired"]))
    say("[2] CALORIMETER JETS: rec-hits by a fit of pulses with non-negative amplitudes; towers; anti-kT R = 0.4; rho; corrections")
    for nm, r in C2["rechits"].items():
        say(f"       {nm}: {r['rechits']:,} rec-hits, sum E {r['e']:.1f} GeV, sum ET {r['et']:.1f}, max ET {r['et_max']:.2f}; above the tower threshold {r['above']:,}"
            + (f"; fit {r['fit']:.1f} GeV against {r['simple']:.1f} of the simple estimate and {r['true']:.1f} received in our crossing; other crossings {r['oot']:.1f}" if "fit" in r else ""))
    t = C2["towers"]
    say(f"       towers: {t['n']:,} with {t['et']:.1f} GeV of ET (barrel {t['by']['barrel']['et']:.1f}, endcap {t['by']['endcap']['et']:.1f}, HF {t['by']['HF']['et']:.1f}); EM / HAD {t['em_et']:.1f} / {t['had_et']:.1f}")
    j = C2["jets"]
    say(f"       rho = {j['rho']:.2f} GeV per unit area (median of {j['grid']['cells']} cells of {j['grid']['cell_area']:.3f}); a jet of area {math.pi * R_JET ** 2:.3f} holds {j['rho'] * math.pi * R_JET ** 2:.1f} GeV of it")
    say(f"       {j['n']} jets from {j['inputs']:,} towers above {rh.CALO_INPUT_ET} GeV; above 30 GeV: {j['above30_raw']} raw, {j['above30']} corrected; {j['id_failed']} fail the identification"
        + ("; CORRECTIONS: STAND-IN, the payload AK4CaloHLT is not public" if j["standin"] else ""))
    for c in C2["list"][:8]:
        say(f"       calo jet {c['pt']:6.1f} GeV (raw {c['raw']:6.1f} x {c['l1']:.3f} x {c['l2']:.3f}) at ({c['eta']:+.2f}, {c['phi']:+.2f}), {c['n']} towers, EM fraction {c['emf']:.2f}"
            + (f"  <- true jet {c['true_pt']:.1f}" if c.get("true") is not None else ""))
    say("[3] TRACKS AND VERTICES: pixel clusters -> doublets -> three or four hits on a helix -> vertices -> full tracks around the kept ones")
    say(f"       {T3['pixel_clusters']:,} pixel clusters from {T3['pixel_digis']:,} pixels; {T3['strip_clusters']:,} strip clusters from {T3['strips']:,} written strips")
    p = T3["pixel_tracks"]
    say(f"       {p['doublets']:,} doublets, {p['triplet_roads']:,} triplets on a circle from the beam line, {p['candidates']:,} distinct sets of three or four hits, {p['passing']:,} pass pT > {rh.PIXTRK_PT_MIN} GeV and the fit;"
        f" {p['quadruplets']} quadruplets, {p['triplets']} triplets kept of {p['triplets_found']} (they point to a vertex; {p['triplets_vertex']} of them take part in the vertices): {p['tracks']:,} pixel tracks, {p['above10']} above 10 GeV")
    v = T3["vertices"]
    say(f"       {v['n']} pixel vertices; kept (sum pT^2 >= {rh.TRIM_FRACTION} x the first): {v['kept']}")
    for k, x in enumerate(v["list"][:8]):
        say(f"       vertex {k}: z = {x['z']:+.4f} cm, {x['n']} tracks, sum pT^2 = {x['sumpt2']:.1f} GeV^2{'  kept' if x['kept'] else ''}")
    f = T3["full"]
    say(f"       iteration 0: {f['seeds']} pixel tracks within {rh.ITER0_DZ} cm of a kept vertex; {f['tracks']} full tracks ({f['above1']} above 1 GeV), sum pT {f['sum_pt']:.1f} GeV;"
        f" {f['npix']:.1f} pixel and {f['nstrip']:.1f} strip hits on average; at the first vertex (1 mm): {f['n_pv']} tracks, {f['pt_pv']:.1f} GeV")
    say("[4] PARTICLE FLOW: a track is a charged hadron; calorimeter energy the tracks do not explain is neutral")
    for k, r in P4["cands"]["by"].items():
        say(f"       {k:20s} {r['n']:5d}  sum pT {r['pt']:8.1f} GeV")
    c = P4["cands"]
    say(f"       all {c['n']:,} particles, sum pT {c['pt']:.1f} GeV; {c['blocks']} groups of tracks and towers ({c['p_in_blocks']:.0f} GeV of tracks on {c['calo_in_blocks']:.0f} GeV of towers), {c['blocks_with_excess']} with an excess")
    j = P4["jets"]
    say(f"       rho = {j['rho']:.2f} GeV per unit area; {j['n']} jets; above 30 GeV: {j['above30_raw']} raw, {j['above30']} corrected (payload AK4PFHLT)")
    for c in P4["list"][:8]:
        fr = c["frac"]
        say(f"       PF jet {c['pt']:6.1f} GeV (raw {c['raw']:6.1f} x {c['l1']:.3f} x {c['l2']:.3f}) at ({c['eta']:+.2f}, {c['phi']:+.2f}), {c['n']} particles: charged {fr[KINDS[0]]:.2f}, photons {fr[KINDS[1]]:.2f},"
            f" neutral {fr[KINDS[2]]:.2f}, HF {fr[KINDS[3]] + fr[KINDS[4]]:.2f}" + (f"  <- true jet {c['true_pt']:.1f}" if c.get("true") is not None else ""))
    say("[5] THE DECISION")
    ld = D5["leading"]
    say(f"       leading: PF jet {ld['pf']:.1f}, second {ld['pf2']:.1f}, forward {ld['pf_fwd']:.1f}, AK8 {ld['ak8']:.1f}, calo jet {ld['calo']:.1f}, average {ld['ave']:.1f}, HT {ld['ht']:.1f} GeV")
    for r in D5["paths"]:
        say(f"       {r['name']:20s} seed {r['seed']:24s} {r['stage']:9s}" + ("" if r["value"] is None else f" value {r['value']:6.1f}, margin {r['margin']:+6.1f} GeV"))
    say(f"       {D5['n_accept']} of {len(D5['paths'])} paths accept; {D5['n_seed']} stopped by their seed, {D5['n_filter']} by a filter; datasets {', '.join(D5['datasets']) or 'none'}; stream {D5['stream']}")
    say("[6] OUR JET, Delta R < 0.4 around the axis of chapter 7")
    say(f"       true jet {O['true_pt']:.2f} GeV; Level-1 jet {O['l1'] if O['l1'] is None else round(O['l1'], 1)} GeV; towers in the circle: {O['towers']['n']} with {O['towers']['et']:.1f} GeV (EM {O['towers']['em']:.1f}, HAD {O['towers']['had']:.1f})")
    if O["calo"]:
        c = O["calo"]
        say(f"       calo jet: raw {c['raw']:.1f} x {c['l1']:.3f} x {c['l2']:.3f} = {c['pt']:.1f} GeV")
    if "tracks" in O:
        t = O["tracks"]
        say(f"       tracks in the circle: {t['n']} with {t['pt']:.1f} GeV; from the first vertex {t['n_pv']} with {t['pt_pv']:.1f} GeV; the hardest {t['pt_max']:.1f} GeV")
    if O["pf"]:
        c = O["pf"]
        say(f"       PF jet: {c['n']} particles (" + ", ".join(f"{c['n_by'][k]} {k} {c['pt_by'][k]:.1f}" for k in KINDS[:3]) + f"), raw {c['raw']:.1f} x {c['l1']:.3f} x {c['l2']:.3f} = {c['pt']:.1f} GeV")
    if vv:
        say("")
        for ln in N.get("vv", []):
            say(ln)


def to_jsonable(x):
    return l1.to_jsonable(x)


def run(a):
    D = dict(np.load(a.digis, allow_pickle=False))
    W = dict(np.load(a.fed, allow_pickle=False))
    L = dict(np.load(a.l1t, allow_pickle=False))
    NL = json.loads(a.l1json.read_text())
    axis = tuple(float(v) for v in D["axis"])
    N = dict(axis=list(axis), sample=a.sample, options=dict(all_vertices=a.all_vertices, l1fastjet=not a.no_l1fastjet), true_jets=NL["true_jets"],
             calo_payload=rh.has_calo_payload())
    N["raw2digi"], R = raw2digi(a, D, L, NL)
    E, H = R["E"], R["H"]
    N["seeds"], _ = seeds(NL)
    # step 2
    EC = ecal_rechits(E, W); HC = hcal_rechits(D, H, W); HF = hf_rechits(D)
    TW, cnt, tsum = towers(EC, HC, HF)
    for nm, P in list(EC.items()) + list(HC.items()):
        cnt[nm].update(fit=float(P["e"].sum()), simple=float(P["e_soi" if nm in EC else "e_two"].sum()), true=float(P["e_true"].sum()), oot=float(P["e_oot"].sum()))
    CJ, cjs = calo_jets(TW, a)
    match_true(CJ, NL["true_jets"])
    N["calo"] = dict(rechits=cnt, n_rechits=int(sum(c["rechits"] for c in cnt.values())), et_rechits=float(sum(c["et"] for c in cnt.values())), towers=tsum, jets=cjs,
                     list=[{k: v for k, v in j.items() if k not in ("members",)} for j in CJ[:40]])
    # step 3
    C = pixel_clusters(D); S = strip_clusters(D, W)
    pix, V, pst = pixel_tracks_and_vertices(C)
    T, fst = full_tracks(pix, C, S, V, all_vertices=a.all_vertices)
    kept = [v for v in V if v["kept"]]
    pv_z = V[0]["z"] if V else 0.0
    if T is not None:
        pvm = np.abs(T["z0"] - pv_z) < 0.1
        fst.update(above1=int((T["pt"] > 1).sum()), sum_pt=float(T["pt"].sum()), npix=float(T["npix"].mean()), nstrip=float(T["nstrip"].mean()), n_pv=int(pvm.sum()), pt_pv=float(T["pt"][pvm].sum()),
                   by_vertex=[int((T["vertex"] == k).sum()) for k in range(len(kept) if not a.all_vertices else len(V))])
    N["tracking"] = dict(pixel_digis=int(len(D["pix_key"])), pixel_clusters=int(len(C["x"])), strips=int(S["strips"]), strip_clusters=int(len(S["x"])), pixel_tracks=pst,
                         vertices=dict(n=len(V), kept=len(kept), list=[{k: v for k, v in x.items() if k != "tracks"} for x in V]), full=fst)
    # step 4
    PF, psum = particle_flow(T, TW)
    PJ, pjs = pf_jets(PF, a)
    PJ8, _ = pf_jets(PF, a, R=0.8, label="AK8PFHLT")
    match_true(PJ, NL["true_jets"]); match_true(PJ8, NL["true_jets"], dr=0.8)
    N["pf"] = dict(cands=psum, jets=pjs, list=[{k: v for k, v in j.items() if k != "members"} for j in PJ[:40]],
                   ak8=[{k: v for k, v in j.items() if k != "members"} for j in PJ8[:6]])
    # step 5
    N["decision"] = decide(N["seeds"], CJ, PJ, PJ8)
    N["our_jet"] = our_jet(axis, NL["true_jets"], N["seeds"], TW, CJ, T, PF, PJ, pv_z)
    if a.verbose > 1:
        N["vv"] = details(axis, TW, T, PF, EC, HC, pv_z)
    return N, dict(D=D, W=W, E=E, H=H, EC=EC, HC=HC, HF=HF, TW=TW, CJ=CJ, C=C, S=S, pix=pix, V=V, T=T, PF=PF, PJ=PJ, PJ8=PJ8)


def details(axis, TW, T, PF, EC, HC, pv_z):
    """-vv: the towers, tracks and particles in the circle of our jet, and one rec-hit fit of each kind."""
    eta0, phi0 = axis
    inc = lambda e, f: (np.asarray(e) - eta0) ** 2 + dphi(f, phi0) ** 2 < R_JET ** 2
    out = ["-vv: the circle of our jet"]
    m = np.flatnonzero(inc(TW["eta"], TW["phi"]))
    for i in m[np.argsort(-TW["et"][m])][:10]:
        out.append(f"   tower ({TW['eta'][i]:+.3f}, {TW['phi'][i]:+.3f}): ET {TW['et'][i]:6.2f} GeV = EM {TW['em'][i] / math.cosh(TW['eta'][i]):5.2f} + HAD {TW['had'][i] / math.cosh(TW['eta'][i]):5.2f}, {TW['nhits'][i]} rec-hits")
    if T is not None:
        m = np.flatnonzero(inc(T["eta"], T["phi"]))
        for i in m[np.argsort(-T["pt"][m])][:12]:
            out.append(f"   track pT {T['pt'][i]:6.2f} GeV (pixels alone {T['pix_pt'][i]:6.2f}), eta {T['eta'][i]:+.3f}, phi {T['phi'][i]:+.3f}, z0 {T['z0'][i]:+.3f} cm ({(T['z0'][i] - pv_z) * 1e4:+.0f} um from the vertex),"
                       f" {T['npix'][i]} + {T['nstrip'][i]} hits, charge {int(T['q'][i]):+d}")
    m = np.flatnonzero(inc(PF["eta"], PF["phi"]))
    for i in m[np.argsort(-PF["pt"][m])][:14]:
        out.append(f"   particle {KINDS[PF['kind'][i]]:15s} pT {PF['pt'][i]:6.2f} GeV at ({PF['eta'][i]:+.3f}, {PF['phi'][i]:+.3f})")
    for nm, P in (("EB", EC["EB"]), ("HB", HC["HB"]), ("HE", HC["HE"])):
        mm = np.flatnonzero(inc(P["eta"], P["phi"]))
        if len(mm) == 0:
            continue
        j = mm[np.argmax(P["e"][mm])]
        if nm == "EB":
            out.append(f"   {nm} crystal: samples above pedestal " + " ".join(f"{v:.0f}" for v in P["lin"][j]) + "; amplitudes of crossings -5..+4: " + " ".join(f"{v:.0f}" for v in P["amp"][j])
                       + f"; x {P['cal'][j] * 1e3:.1f} MeV = {P['e'][j]:.2f} GeV (the one sample: {P['e_soi'][j]:.2f}; received {P['e_true'][j]:.2f})")
        else:
            out.append(f"   {nm} channel (depth {P['depth'][j]}): charge of slices 1..8 [fC] " + " ".join(f"{v:.0f}" for v in P["q"][j, 1:9]) + "; pulses of crossings -1, 0, +1 [fC]: "
                       + " ".join(f"{v:.0f}" for v in P["amp"][j]) + f"; = {P['e'][j]:.2f} GeV (two slices: {P['e_two'][j]:.2f}; received {P['e_true'][j]:.2f})")
    return out


def save(path: Path, N, R):
    TW, PF, T, pix, C = R["TW"], R["PF"], R["T"], R["pix"], R["C"]
    d = dict(axis=np.array(N["axis"]))
    for k in ("eta", "phi", "et", "em", "had", "hf", "e"):
        d[f"tow_{k}"] = TW[k]
    for k in ("kind", "pt", "eta", "phi", "track"):
        d[f"pf_{k}"] = PF[k]
    for k in ("pt", "eta", "phi", "z0", "d0", "q", "nhits", "chi2"):
        d[f"pix_{k}"] = pix[k]
    if T is not None:
        for k in ("pt", "eta", "phi", "z0", "d0", "q", "npix", "nstrip", "vertex", "pix_pt", "pix_track"):
            d[f"trk_{k}"] = T[k]
    d["vtx_z"] = np.array([v["z"] for v in R["V"]]); d["vtx_n"] = np.array([v["n"] for v in R["V"]]); d["vtx_sumpt2"] = np.array([v["sumpt2"] for v in R["V"]])
    d["vtx_kept"] = np.array([v["kept"] for v in R["V"]])
    for nm, J in (("calo", R["CJ"]), ("pf", R["PJ"]), ("ak8", R["PJ8"])):
        for k in ("pt", "raw", "eta", "phi", "l1", "l2"):
            d[f"{nm}jet_{k}"] = np.array([j[k] for j in J])
    for nm in ("EB", "EE"):
        P = R["EC"][nm]
        d[f"{nm}_idx"] = P["idx"]; d[f"{nm}_e"] = P["e"].astype(np.float32); d[f"{nm}_e_soi"] = P["e_soi"].astype(np.float32); d[f"{nm}_e_true"] = P["e_true"].astype(np.float32)
    for nm in ("HB", "HE"):
        P = R["HC"][nm]
        d[f"{nm}_idx"] = P["idx"]; d[f"{nm}_e"] = P["e"].astype(np.float32); d[f"{nm}_e_two"] = P["e_two"].astype(np.float32); d[f"{nm}_e_true"] = P["e_true"].astype(np.float32)
    np.savez_compressed(path, **d)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", default="mixed", help="signal, intime or mixed (default mixed)")
    ap.add_argument("--all-vertices", action="store_true", help="full tracks around every pixel vertex")
    ap.add_argument("--no-l1fastjet", action="store_true", help="no pile-up subtraction in the corrections (rho = 0)")
    ap.add_argument("--tag", default="", help="suffix of the output files")
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("-v", "--verbose", action="count", default=0)
    ap.add_argument("--log", type=Path, help="write the narration to this file")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    base = HERE.parent.parent
    a.digis = base / "DIGI" / f"digis_{a.sample}.npz"
    a.fed = base / "FED" / f"fed_{a.sample}.npz"
    a.raw = base / "FED" / f"raw_{a.sample}.dat"
    a.l1t = base / "L1T" / f"l1t_{a.sample}.npz"
    a.l1json = rf.L1TDIR / f"standalone_L1T_{a.sample}.json"
    tag = a.tag + ("_allvtx" if a.all_vertices else "") + ("_nol1" if a.no_l1fastjet else "")
    name = f"{a.sample}{tag}"
    t0 = time.time()
    N, R = run(a)
    lines = []
    if a.verbose:
        narrate(N, lines.append, a.verbose > 1)
    N.pop("vv", None)
    (HERE / f"standalone_HLT_{name}.json").write_text(json.dumps(to_jsonable(N), indent=1))
    if not a.no_save:
        save(HERE.parent / f"hlt_{name}.npz", N, R)
    O, Dn = N["our_jet"], N["decision"]
    lines.append("")
    lines.append(f"{name}: our jet {O['true_pt']:.2f} GeV true -> L1 {O['l1']} -> calo {O['calo']['pt'] if O['calo'] else 0:.1f} -> PF {O['pf']['pt'] if O['pf'] else 0:.1f} GeV;"
                 f" {Dn['n_accept']} of {len(Dn['paths'])} jet paths accept, highest single-jet path HLT_PFJet{Dn['best_single']}  [{time.time() - t0:.1f} s]")
    text = "\n".join(lines)
    if a.log:
        a.log.write_text(text + "\n")
    if not a.quiet:
        print(text)


if __name__ == "__main__":
    main()
