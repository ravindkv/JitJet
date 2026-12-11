#!/usr/bin/env python3
"""Chapter 12 of JitJet: the first checkpoint. The Level-1 trigger decides. It changes nothing in the event.

Input: the digi file of chapter 11 (../../DIGI/digis_<sample>.npz): what the front ends hold for one bunch crossing,
every channel in a memory. This script is the path of the summary of that crossing through the Level-1 trigger of CMS,
in NumPy, with the tables of the release (release_L1T.py):

  1  trigger primitives   ECAL: strips of five crystals, five weights, a peak finder, towers of 0.5 GeV on 8 bits.
                          HCAL: the depths of a tower added, the slice before taken off; HF: long plus short fibres.
  2  Layer-1              every primitive multiplied by the factor of its ring and its energy; ECAL + HCAL = a tower.
  3  Layer-2, jets        a seed of 4 GeV that is the largest of its 9 x 9 towers; the sum of the 81 towers; minus the
                          energy the same nine rings hold on average all around the beam; times a calibration.
     Layer-2, sums        the scalar sums (ETT, HTT) and the missing transverse energy (ETM, HTM), with and without HF.
  4  muons                stubs in the chambers of chapter 11 and candidates that link two stations (pocket version).
  5  global trigger       the 465 algorithms of the menu L1Menu_Collisions2025_v1_0_0 on these objects; their OR.

The frames of chapter 11 stay where they are, in the memories of the front ends: the trigger reads a summary and
answers yes or no. What is written after a yes, and what is lost there, is chapter 13 (../../FED/Standalone/
standalone_FED.py), which starts from the files of this script.

  python3 standalone_L1T.py                     # the event with its crowd (a second)
  python3 standalone_L1T.py --sample signal     # the family alone
  python3 standalone_L1T.py --seed-gev 8        # another jet seed
  python3 standalone_L1T.py --no-pus            # jets without the pile-up subtraction
  python3 standalone_L1T.py --no-calib          # jets without the calibration
  python3 standalone_L1T.py --no-layer1         # towers without the Layer-1 factors
  python3 standalone_L1T.py --no-prime          # HCAL primitives without the subtraction of the slice before
  python3 standalone_L1T.py -v                  # learning mode: narrates every step with the numbers of the event
  python3 standalone_L1T.py -vv                 # ... and prints the towers of our jet and the bits

Output: ../l1t_<sample>.npz (primitives, towers, jets) and standalone_L1T_<sample>.json (every number, the decision);
the log with --log. A run with an option that changes the physics adds a suffix, so that it never overwrites the record.
Dependencies: numpy; ../../DIGI/Standalone (cell geometry and the parameters of the front ends).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import release_L1T as rl              # noqa: E402
sys.path.insert(0, str(rl.DIGIDIR))
import release_DIGI as rd             # noqa: E402
import standalone_DIGI as ds          # noqa: E402  cell angles, origins
sim = ds.sim

ORIGINS = ds.ORIGINS
O_SIG, O_EARLY, O_IN, O_LATE = ds.O_SIG, ds.O_EARLY, ds.O_IN, ds.O_LATE
R_JET = 0.4
LSB = rl.TOWER_LSB


# ---------------------------------------------------------------------------------------------------- step 1: primitives
def tp_stats(count, et_in):
    """Of a list of towers: how many send a primitive, what they send, and how that compares with what they received."""
    tp = count * LSB
    rec = et_in[:, O_SIG] + et_in[:, O_IN]                                     # what our own bunch crossing left in the tower
    seen = rec >= 0.25
    return dict(towers=int(len(count)), n=int((count > 0).sum()), sum=float(tp.sum()), max=float(tp.max()) if len(tp) else 0.0,
                et_in={o: float(et_in[:, i].sum()) for i, o in enumerate(ORIGINS)}, et_in_all=float(et_in.sum()), et_in_own=float(rec.sum()),
                n_received=int((rec > 0).sum()), n_quarter=int(seen.sum()),
                n_matched=int((seen & (count > 0)).sum()), et_in_matched=float(rec[seen & (count > 0)].sum()), tp_matched=float(tp[seen & (count > 0)].sum()),
                n_missed=int((seen & (count == 0)).sum()), et_in_missed=float(rec[seen & (count == 0)].sum()),
                n_empty=int((~seen & (count > 0)).sum()), tp_empty=float(tp[~seen & (count > 0)].sum()),
                et_in_below=float(rec[~seen].sum()), n_below=int((~seen & (rec > 0)).sum()))


def ecal_primitives(D):
    """The FENIX chips of the ECAL front end. Every sample of a crystal is turned into transverse energy by the table of
    the crystal (a baseline taken off, negative set to zero, the light the crystal lost given back); five crystals make a
    strip; five weights act on the strip and a negative result is set to zero; a strip keeps its result only where it
    is larger than in both neighbouring crossings; five strips make the tower; 8 bits of 0.5 GeV."""
    out = {}
    gains = np.array([0.0, 12.0, 6.0, 1.0])
    for name in ("EB", "EE"):
        codes = D[f"{name}_code"]
        eta, phi, _ = ds.cell_angles(codes)
        light = D[f"{name}_light"].astype(float)
        adc, gid = D[f"{name}_adc"].astype(float), D[f"{name}_gid"]
        lin = (adc - rd.ECAL_PEDESTAL) * 12.0 / gains[gid]
        lsb = rd.ECAL_LSB[name]
        E_in = D[f"truth_{name}_e_in"].astype(float)
        i = codes % sim.CODE
        sc = None
        if name == "EB":
            ie, ip = i // 360, i % 360
            tt = (ie // 5) * 72 + ip // 5
            ntt = 34 * 72
            strip = ie * 72 + ip // 5
            strip_tt = (np.arange(170 * 72) // 72 // 5) * 72 + np.arange(170 * 72) % 72
            tt_ieta = np.repeat(np.where(np.arange(34) < 17, np.arange(34) - 17, np.arange(34) - 16), 72)
            tt_iphi = np.tile(np.arange(72), 34)
            shape = (34, 72)
        else:
            side, ix, iy = i // (sim.NX_EE * sim.NX_EE), (i // sim.NX_EE) % sim.NX_EE, i % sim.NX_EE
            ring = np.clip(rd.tt_index(np.abs(eta)), 18, 28) - 18
            tp = np.floor((phi + math.pi) / (2 * math.pi / 72)).astype(np.int64) % 72
            tt = (side * 11 + ring) * 72 + tp
            ntt = 2 * 11 * 72
            order = np.lexsort((phi, tt))
            first = np.searchsorted(tt[order], tt[order], side="left")
            strip = np.empty(len(codes), np.int64)
            strip[order] = tt[order] * 32 + (np.arange(len(codes)) - first) // rd.ECAL_STRIP
            strip_tt = np.arange(ntt * 32) // 32
            sc = (side * 24 + ix // 5) * 24 + iy // 5                              # the supercrystal: the unit of the readout
            tt_ieta = np.repeat(np.concatenate([-(18 + np.arange(11)), 18 + np.arange(11)]), 72)
            tt_iphi = np.tile(np.arange(72), 22)
            shape = (2, 11, 72)
        et_c = np.maximum(lin + rd.ECAL_TP_BASE, 0.0) * lsb / np.cosh(eta)[:, None] / np.maximum(light, rd.ECAL_TP_LIGHT_MIN)[:, None]
        et_strip = np.zeros((len(strip_tt), 10))
        for k in range(10):
            et_strip[:, k] = np.bincount(strip, weights=et_c[:, k], minlength=len(strip_tt))
        f0 = rd.ECAL_TP_FIRST
        filt = lambda sh: np.maximum(et_strip[:, f0 + sh:f0 + sh + 5] @ rd.ECAL_TP_W, 0.0)
        fm, fc, fp = filt(-1), filt(0), filt(1)
        amp_strip = np.where((fc > fm) & (fc > fp), fc, 0.0)
        tp_raw = np.bincount(strip_tt, weights=amp_strip, minlength=ntt)
        count = np.clip(np.floor(tp_raw / LSB), 0, rl.TP_MAX).astype(np.int64)
        exists = np.bincount(tt, minlength=ntt) > 0
        et_in = np.stack([np.bincount(tt, weights=E_in[:, o] / np.cosh(eta), minlength=ntt) for o in range(4)], axis=1)
        out[name] = dict(codes=codes, eta=eta, phi=phi, light=light, lin=lin, lsb=lsb, E_in=E_in, tt=tt, sc=sc, ntt=ntt, shape=shape,
                         strip=strip, strip_tt=strip_tt, et_strip=et_strip, strip_fm=fm, strip_fc=fc, strip_fp=fp, amp_strip=amp_strip,
                         count=count, exists=exists, tt_ieta=tt_ieta, tt_iphi=tt_iphi, tt_et_in=et_in,
                         peak_lost=float(fc[(fc > 0) & ~((fc > fm) & (fc > fp))].sum()), n_strips=int((amp_strip > 0).sum()))
    return out


def hcal_cells(D):
    """The channels of HB and HE as the trigger sees them: every slice as transverse energy in steps of 1/16 GeV on 10
    bits, the known pedestal taken off and negative set to zero; one slice holds 64 % of a pulse and the table corrects
    for it."""
    out = {}
    contain1 = float(rd.hcal_slice_fractions(0.0)[0][rd.HCAL_SOI])
    contain = float(rd.hcal_slice_fractions(0.0)[0][rd.HCAL_SOI:rd.HCAL_SOI + 2].sum())
    gev_fc = 1.0 / (rd.HCAL_FC_PE * rd.HCAL_PE_GEV)
    for name in ("HB", "HE"):
        codes = D[f"{name}_code"]
        eta, phi, _ = ds.cell_angles(codes)
        i = codes % sim.CODE
        code = D[f"{name}_qie"]
        et_lin = (rd.qie_charge(code, rd.QIE11_EDGES) - float(D[f"{name}_ped_fc"])) * gev_fc / contain1 / np.cosh(eta)[:, None]
        tp_lin = np.clip(np.floor(et_lin / rd.HCAL_TP_LIN_LSB), 0, rd.HCAL_TP_LIN_MAX).astype(np.int64)
        out[name] = dict(codes=codes, eta=eta, phi=phi, code=code, tp_lin=tp_lin, ieta=(i // (72 * 8)) % 32, side=i // (72 * 8 * 32), ip=i % 72,
                         E_in=D[f"truth_{name}_e_in"].astype(float), e_org=D[f"truth_{name}_e_org"].astype(float), e_read=D[f"{name}_e_read"].astype(float),
                         level=D[f"{name}_level"], contain1=contain1, contain=contain)
    return out


def hf_cells(D):
    codes = D["HF_code"]
    eta, phi, _ = ds.cell_angles(codes)
    q = D["HF_pe_read"].astype(float)
    tp_lin = np.clip(np.floor(q / 0.37 / np.cosh(eta) / rd.HCAL_TP_LIN_LSB), 0, rd.HCAL_TP_LIN_MAX).astype(np.int64)
    return dict(codes=codes, eta=eta, phi=phi, tp_lin=tp_lin, E_in=D["truth_HF_pe_in"].astype(float))


def trigger_primitives(E, H, HF, axis, prime=True):
    """The message of the calorimeters to the first checkpoint: per subdetector a list of trigger towers with their signed
    ieta, their iphi (0..71, the tower starts at -pi + iphi x 5 degrees), their width in iphi, the 8-bit count of 0.5 GeV
    and the transverse energy the tower received, by origin."""
    out = {}
    for name in ("EB", "EE"):
        P = E[name]
        ok = P["exists"]
        out[name] = dict(ieta=P["tt_ieta"][ok], iphi=P["tt_iphi"][ok], wphi=np.ones(int(ok.sum()), np.int64), count=P["count"][ok], et_in=P["tt_et_in"][ok])
    # HB, HE: the depths of a tower added slice by slice; a cell 10 degrees wide (|ieta| > 20) feeds two towers, half each
    S = np.zeros((2, 28, 72, 10), np.int64)
    Ein = np.zeros((2, 28, 72, 4))
    for name in ("HB", "HE"):
        P = H[name]
        it = np.minimum(P["ieta"], 28) - 1
        wide = P["ieta"] > rd.HCAL_TP_IETA_SPLIT
        et4 = P["E_in"] / np.cosh(P["eta"])[:, None]
        ip0 = np.where(wide, 2 * P["ip"], P["ip"])
        np.add.at(S, (P["side"], it, ip0), P["tp_lin"])
        np.add.at(Ein, (P["side"], it, ip0), et4 * np.where(wide, 0.5, 1.0)[:, None])
        np.add.at(S, (P["side"][wide], it[wide], 2 * P["ip"][wide] + 1), P["tp_lin"][wide])
        np.add.at(Ein, (P["side"][wide], it[wide], 2 * P["ip"][wide] + 1), et4[wide] * 0.5)
    ia = np.arange(1, 29)
    w = np.where(ia <= rd.HCAL_TP_IETA_SPLIT, rd.HCAL_TP_WEIGHT[0], rd.HCAL_TP_WEIGHT[1])[None, :, None]
    soi = rd.HCAL_SOI
    half = (ia > rd.HCAL_TP_IETA_SPLIT)[None, :, None]
    alg = np.maximum((S[..., soi] * 256 - S[..., soi - 1] * w) // 256, 0)                           # "PFA1 prime"
    alg = np.where(half, alg // 2, alg)
    plain = np.minimum(np.where(half, S[..., soi] // 2, S[..., soi]) // 8, rl.TP_MAX)
    cnt = np.minimum(alg // 8, rl.TP_MAX) if prime else plain                                        # 1/16 GeV -> 0.5 GeV, 8 bits
    side_g, it_g, ip_g = np.meshgrid(np.arange(2), np.arange(28), np.arange(72), indexing="ij")
    sign = np.where(side_g == 0, -1, 1)
    for name, sel in (("HB", it_g < 16), ("HE", it_g >= 16)):
        out[name] = dict(ieta=(sign * (it_g + 1))[sel], iphi=ip_g[sel], wphi=np.ones(int(sel.sum()), np.int64), count=cnt[sel], et_in=Ein[sel], plain=plain[sel],
                         soi=S[..., soi][sel], before=S[..., soi - 1][sel])
    # HF: long and short fibres of a tower in the slice of interest; the ring |ieta| = 29 goes with the tower 30
    P = HF
    i = P["codes"] % sim.CODE
    side, ring, ip = i // (16 * 2 * 36), (i // 72) % 16, i % 36
    tow = np.maximum(ring, 1) - 1
    Sf = np.zeros((2, 12, 36), np.int64); Ef = np.zeros((2, 12, 36, 4))
    np.add.at(Sf, (side, tow, ip), P["tp_lin"])
    np.add.at(Ef, (side, tow, ip), P["E_in"] / 0.37 / np.cosh(P["eta"])[:, None])
    side_g, it_g, ip_g = np.meshgrid(np.arange(2), np.arange(12), np.arange(36), indexing="ij")
    nphi = np.where(it_g >= 10, 18, 36)
    sel = ip_g < nphi
    out["HF"] = dict(ieta=(np.where(side_g == 0, -1, 1) * (it_g + 30))[sel], iphi=(ip_g * (72 // nphi))[sel], wphi=(72 // nphi)[sel],
                     count=np.minimum(Sf // 8, rl.TP_MAX)[sel], et_in=Ef[sel])
    res = {name: tp_stats(T["count"], T["et_in"]) for name, T in out.items()}
    names = list(out)
    res["all"] = dict(towers=sum(res[n]["towers"] for n in names), n=sum(res[n]["n"] for n in names), sum=sum(res[n]["sum"] for n in names),
                      max=max(res[n]["max"] for n in names))
    res["ECAL"] = tp_stats(np.concatenate([out["EB"]["count"], out["EE"]["count"]]), np.concatenate([out["EB"]["et_in"], out["EE"]["et_in"]]))
    res["HBHE"] = tp_stats(np.concatenate([out["HB"]["count"], out["HE"]["count"]]), np.concatenate([out["HB"]["et_in"], out["HE"]["et_in"]]))
    res["HBHE"]["sum_no_subtraction"] = float(LSB * (out["HB"]["plain"].sum() + out["HE"]["plain"].sum()))
    res["ECAL"]["peak_lost"] = E["EB"]["peak_lost"] + E["EE"]["peak_lost"]
    res["ECAL"]["strips"] = E["EB"]["n_strips"] + E["EE"]["n_strips"]
    return out, res


# ---------------------------------------------------------------------------------------------------- step 2: Layer-1
def col_of(mp):
    """Column of a signed MP index in an array of 80 rings: -40..-1 -> 0..39, 1..40 -> 40..79."""
    mp = np.asarray(mp)
    return np.where(mp < 0, mp + 40, mp + 39)


MP_OF_COL = np.concatenate([np.arange(-40, 0), np.arange(1, 41)])


def layer1(TP, on=True):
    """ECAL and HCAL primitives calibrated ring by ring and added to towers of 9 bits; the HF primitives calibrated and
    split to the 5-degree grid. Arrays (80 rings, 72 in phi) of counts of 0.5 GeV."""
    ec = np.zeros((80, 72), np.int64); hc = np.zeros((80, 72), np.int64)
    ec_raw = np.zeros((80, 72), np.int64); hc_raw = np.zeros((80, 72), np.int64); et_in = np.zeros((80, 72, 4))
    lut = {d: rl.layer1_lut(d) for d in ("ECal", "HCal", "HF")}
    if not on:
        c = np.arange(256)
        lut["ECal"] = np.tile(c, (28, 1)); lut["HCal"] = np.tile(c, (28, 1))
        share = np.where(np.arange(30, 42) >= 40, 0.25, 0.5)[:, None]
        lut["HF"] = np.floor(c[None, :] * share).astype(np.int64)
    stats = {}
    for names, arr, raw, key in ((("EB", "EE"), ec, ec_raw, "ECal"), (("HB", "HE"), hc, hc_raw, "HCal")):
        for nm in names:
            T = TP[nm]
            col = col_of(T["ieta"])
            raw[col, T["iphi"]] += T["count"]
            arr[col, T["iphi"]] += lut[key][np.abs(T["ieta"]) - 1, T["count"]]
            np.add.at(et_in, (col, T["iphi"]), T["et_in"])
        stats[key] = dict(before=float(raw.sum() * LSB), after=float(arr.sum() * LSB), zeroed=int(((raw > 0) & (arr == 0)).sum()),
                          zeroed_gev=float(raw[(raw > 0) & (arr == 0)].sum() * LSB), n_before=int((raw > 0).sum()), n_after=int((arr > 0).sum()))
    tow = np.minimum(ec + hc, rl.TOWER_MAX)
    T = TP["HF"]
    hf_before = float(T["count"].sum() * LSB)
    val = lut["HF"][np.abs(T["ieta"]) - 30, T["count"]]
    col = col_of(rl.calo_to_mp(T["ieta"]))
    for k in range(4):
        m = k < T["wphi"]
        tow[col[m], (T["iphi"][m] + k) % 72] += val[m]
        np.add.at(et_in, (col[m], (T["iphi"][m] + k) % 72), T["et_in"][m] / T["wphi"][m][:, None])
    hf = np.abs(MP_OF_COL) > 28
    stats["HF"] = dict(before=hf_before, after=float(tow[hf].sum() * LSB), n_before=int((T["count"] > 0).sum()), n_after=int((tow[hf] > 0).sum()))
    stats["towers"] = dict(n=int((tow > 0).sum()), of=int(tow.size), sum=float(tow.sum() * LSB), max=float(tow.max() * LSB),
                           before=stats["ECal"]["before"] + stats["HCal"]["before"] + hf_before,
                           central=float(tow[~hf].sum() * LSB), n_central=int((tow[~hf] > 0).sum()))
    return dict(tow=tow, ecal=ec, hcal=hc, ecal_raw=ec_raw, hcal_raw=hc_raw, et_in=et_in), stats


# ---------------------------------------------------------------------------------------------------- step 3: Layer-2
def window_stack(A, size=4):
    """For every tower the towers around it: dict (deta, dphi) -> array shifted so that [c, p] holds A[c + deta, p + dphi]."""
    P = np.pad(A, ((size, size), (0, 0)))
    out = {}
    for de in range(-size, size + 1):
        for dp in range(-size, size + 1):
            out[(de, dp)] = np.roll(P[size + de:size + de + A.shape[0]], -dp, axis=1)
    return out


def find_jets(tow, seed=rl.JET_SEED, pus=True, calib=True):
    """Stage2Layer2JetAlgorithmFirmwareImp1: seeds, 9 x 9 sums, the phi-ring pile-up estimate, the calibration table."""
    W = window_stack(tow)
    veto = np.zeros(tow.shape, bool)
    raw = np.zeros(tow.shape, np.int64)
    for (de, dp), T in W.items():
        raw += T
        m = rl.JET_MASK[8 - (dp + 4), de + 4]
        if m == 1:
            veto |= tow < T
        elif m == 2:
            veto |= tow <= T
    is_seed = (tow >= seed) & ~veto
    ring = tow.sum(axis=1)                                             # the sum of each ring, all 72 towers
    rp = np.pad(ring, (4, 4))
    rings9 = sum(rp[4 + de:4 + de + 80] for de in range(-4, 5))
    pu = (rings9 * 9) // 72 if pus else np.zeros(80, np.int64)
    jets = []
    n_seed_cand = int((tow >= seed).sum())
    for c, p in zip(*np.nonzero(is_seed)):
        mp = int(MP_OF_COL[c])
        r, u = int(raw[c, p]), int(pu[c])
        net = r - u
        if net <= 0:
            jets.append(dict(col=int(c), iphi=int(p), mp=mp, seed=int(tow[c, p]), raw=r, rings=int(rings9[c]), pu=u, net=net, hw=0, dropped=True))
            continue
        if calib:
            hw, mult, add = rl.jet_calibration(net, mp)
            hw, mult, add = int(hw), int(mult), int(add)
        else:
            hw, mult, add = net, 512, 0
        ieta = int(rl.mp_to_calo(mp))
        jets.append(dict(col=int(c), iphi=int(p), mp=mp, ieta=ieta, eta=float(rl.tower_eta(ieta)), phi=float(rl.tower_phi(p)), seed=int(tow[c, p]),
                         raw=r, rings=int(rings9[c]), pu=u, net=net, mult=mult, add=add, hw=max(hw, 0), dropped=hw <= 0))
    kept = [j for j in jets if not j["dropped"]]
    kept.sort(key=lambda j: -j["hw"])
    sent = sorted([j for j in kept if j["mp"] < 0][:rl.JETS_PER_SIDE] + [j for j in kept if j["mp"] > 0][:rl.JETS_PER_SIDE], key=lambda j: -j["hw"])
    stats = dict(seed_candidates=n_seed_cand, seeds=int(is_seed.sum()), dropped=len(jets) - len(kept), jets=len(kept), sent=len(sent))
    return dict(all=kept, sent=sent, dropped=[j for j in jets if j["dropped"]], ring=ring, pu=pu, raw=raw, is_seed=is_seed), stats


def energy_sums(tow, jets):
    """Stage2Layer2EtSumAlgorithmFirmwareImp1 and Stage2Layer2JetSumAlgorithmFirmwareImp1."""
    amp = np.abs(MP_OF_COL)
    calo = np.abs(rl.mp_to_calo(MP_OF_COL))
    ntt4 = min(int(((tow >= 1) & (calo <= rl.NTT4_ETA)[:, None]).sum()), 255)
    comp = int(rl.NTT4_COMPRESS[ntt4])
    addr = np.where(amp < 13, amp, (comp << 6) | amp)
    thr = rl.MET_PUM[addr]
    phi = rl.tower_phi(np.arange(72))
    cosc, sinc = np.round(1023 * np.cos(phi)).astype(np.int64), np.round(1023 * np.sin(phi)).astype(np.int64)
    S = {}
    above = tow > thr[:, None]
    for nm, emax in (("ETM", rl.MET_ETA_MAX), ("ETMHF", 41)):
        sel = above & (calo <= emax)[:, None]
        ex = int(np.trunc(np.where(sel, tow * cosc[None, :], 0)).sum()); ey = int(np.where(sel, tow * sinc[None, :], 0).sum())
        S[nm] = dict(hw=int(math.hypot(ex, ey)) >> 10, phi=float(math.atan2(-ey, -ex)), ex=ex, ey=ey, towers=int(sel.sum()), towers_of=int(((tow > 0) & (calo <= emax)[:, None]).sum()))
    S["ETT"] = dict(hw=int(tow[calo <= rl.ETT_ETA_MAX].sum()))
    S["ETTHF"] = dict(hw=int(tow.sum()))
    hj = [j for j in jets["all"] if j["hw"] > rl.HTT_JET_MIN]
    for nm, emax in (("HTT", rl.HTT_ETA_MAX), ("HTTHF", 41)):
        S[nm] = dict(hw=int(sum(j["hw"] for j in hj if abs(j["ieta"]) <= emax)), jets=int(sum(1 for j in hj if abs(j["ieta"]) <= emax)))
    for nm, emax in (("HTM", rl.HTT_ETA_MAX), ("HTMHF", 41)):
        hx = sum((j["hw"] * int(cosc[j["iphi"]])) >> 4 for j in hj if abs(j["ieta"]) <= emax)
        hy = sum((j["hw"] * int(sinc[j["iphi"]])) >> 4 for j in hj if abs(j["ieta"]) <= emax)
        S[nm] = dict(hw=int(math.hypot(hx, hy)) >> 6, phi=float(math.atan2(-hy, -hx)) if (hx or hy) else 0.0)
    hf = np.abs(MP_OF_COL) > 28
    S["MBT0HFM"] = dict(hw=int((tow[hf & (MP_OF_COL < 0)] > 0).sum()))
    S["MBT0HFP"] = dict(hw=int((tow[hf & (MP_OF_COL > 0)] > 0).sum()))
    for v in S.values():
        v["gev"] = v["hw"] * LSB
    S["pileup"] = dict(ntt4=ntt4, compressed=comp, thr_min=float(thr[amp >= 13].min() * LSB), thr_max=float(thr.max() * LSB),
                       thr_by_ring={int(a): float(thr[col_of(a)] * LSB) for a in range(1, 41)})
    return S


# ---------------------------------------------------------------------------------------------------- step 4: muons
def _tf_index(eta):
    """The number of the track-finder region a candidate comes from, as the menu cuts on it: 0-16 and 90-107 the endcap
    finders (positive, negative), 17-35 and 72-89 the overlap finders, 36-71 the barrel finder."""
    a = abs(eta)
    if a <= 0.83:
        return 54
    if a <= 1.24:
        return 26 if eta > 0 else 80
    return 8 if eta > 0 else 98


def muon_trigger(D):
    """A pocket version of the muon track finders on the ideal chambers of chapter 11: a stub is a chamber with digis
    in at least four layers in one crossing; a candidate links stubs of two stations."""
    stubs = []
    # CSC: the wire groups carry the time; a word of 16 bins, bin 8 is our crossing
    x, y, z = (D[f"mu_CSCwire_{k}"].astype(float) for k in "xyz")
    n_wire = len(x)
    if n_wire:
        key, word = D["mu_CSCwire_key"], D["mu_CSCwire_word"]
        r, phi = np.hypot(x, y), np.arctan2(y, x) % (2 * math.pi)
        az = np.abs(z)
        st = np.where(az < 760, 1, np.where(az < 880, 2, np.where(az < 990, 3, 4)))
        ring = np.where(st == 1, np.where(r < 275.0, 1, np.where(r < 480.0, 2, 3)), np.where(r < 350.0, 1, 2))
        width = np.where((st > 1) & (ring == 1), math.radians(20.0), math.radians(10.0))
        chamber = (((z > 0) * 5 + st) * 4 + ring) * 40 + np.floor(phi / width).astype(np.int64)
        layer, wg = key // 256, key % 256
        for ch in np.unique(chamber):
            m = chamber == ch
            for b in range(rd.CSC_WIRE_BINS):
                hit = m & ((word >> b) & 1).astype(bool)
                if hit.sum() < rl.MU_STUB_LAYERS:
                    continue
                best = 0
                for w0 in np.unique(wg[hit]):
                    best = max(best, len(np.unique(layer[hit & (np.abs(wg - w0) <= 1)])))
                if best >= rl.MU_STUB_LAYERS:
                    stubs.append(dict(det="CSC", chamber=int(ch), station=int(st[m][0]), bx=int(b - rd.CSC_WIRE_BX0), layers=int(best),
                                      eta=float(np.arcsinh(z[hit].mean() / r[hit].mean())), phi=float(np.arctan2(y[hit].mean(), x[hit].mean())),
                                      link=int(np.bincount(D["mu_CSCwire_link"][hit].astype(int), minlength=4).argmax())))
    # DT: the layers of a chamber, a hit of our crossing on at least four of them
    x, y, z = (D[f"mu_DT_{k}"].astype(float) for k in "xyz")
    if len(x):
        phi = np.arctan2(y, x) % (2 * math.pi)
        sec = np.round(phi / (math.pi / 6)).astype(np.int64) % 12
        ps = sec * math.pi / 6
        rlay = x * np.cos(ps) + y * np.sin(ps)
        wheel = np.clip(np.round(z / rd.DT_WHEEL_CM), -2, 2).astype(np.int64)
        st = np.where(rlay < 460, 1, np.where(rlay < 540, 2, np.where(rlay < 650, 3, 4)))
        chamber = (sec * 8 + wheel + 2) * 8 + st
        layer = np.floor(rlay / rd.DT_LAYER_CM).astype(np.int64)
        hb = D["mu_DT_hitbx"].astype(int)
        for ch in np.unique(chamber):
            for b in np.unique(hb[chamber == ch]):
                hit = (chamber == ch) & (hb == b)
                nl = len(np.unique(layer[hit]))
                if nl >= rl.MU_STUB_LAYERS:
                    rr = np.hypot(x[hit], y[hit]).mean()
                    stubs.append(dict(det="DT", chamber=int(ch), station=int(st[hit][0]), bx=int(b), layers=int(nl), eta=float(np.arcsinh(z[hit].mean() / rr)),
                                      phi=float(np.arctan2(y[hit].mean(), x[hit].mean())), link=int(np.bincount(D["mu_DT_link"][hit].astype(int), minlength=4).argmax())))
    now = [s for s in stubs if abs(s["bx"]) <= rl.MU_BX_WINDOW]
    # the track finder: stubs of our crossing on one side of the detector, close in eta and phi, in different stations
    cands, used = [], set()
    for i, a in enumerate(now):
        if i in used:
            continue
        grp = [i]
        for k, b in enumerate(now):
            if k in used or k == i or (a["eta"] > 0) != (b["eta"] > 0):
                continue
            dphi = abs((a["phi"] - b["phi"] + math.pi) % (2 * math.pi) - math.pi)
            if dphi < rl.MU_ROAD_DPHI and abs(a["eta"] - b["eta"]) < rl.MU_ROAD_DETA:
                grp.append(k)
        st = sorted({now[k]["station"] for k in grp})
        if len(st) < rl.MU_MIN_STATIONS:
            continue
        used.update(grp)
        first = {}
        for k in grp:                                             # one stub per station; in the first station the outer one (nearest to the second)
            s_ = now[k]
            first[s_["station"]] = s_
        s1, s2 = first[st[0]], first[st[1]]
        turn = (s2["phi"] - s1["phi"] + math.pi) % (2 * math.pi) - math.pi
        pt = min(rl.MU_PT_K / max(abs(turn), 1e-4), rl.MU_PT_MAX)
        pt = math.floor(pt / rl.MU_PT_LSB) * rl.MU_PT_LSB
        eta = s2["eta"]
        index = int(abs(eta) > 0.83) + int(abs(eta) > 1.24)
        cands.append(dict(et=pt, eta=eta, phi=s1["phi"], stations=st, quality=rl.MU_QUALITY[min(len(st), 4)], charge=-int(np.sign(turn)) or 1,
                          turn=float(turn), index=_tf_index(eta), finder=("BMTF", "OMTF", "EMTF")[index], link=s1["link"], stubs=len(grp)))
    by_bx = {}
    for s in stubs:
        by_bx[s["bx"]] = by_bx.get(s["bx"], 0) + 1
    digis = {k: int(len(D[f"mu_{k}_x"])) for k in ("DT", "CSC", "CSCwire", "RPC", "GEM")}
    digis["RPC"] += int(len(D["mu_RPC_noise_bx"])) if "mu_RPC_noise_bx" in D else 0
    return dict(digis=digis, digis_all=int(sum(digis.values())), stubs=stubs, stubs_by_bx={int(k): v for k, v in sorted(by_bx.items())},
                stubs_now=len(now), candidates=cands)


# ---------------------------------------------------------------------------------------------------- step 5: the menu
def global_trigger(jets, S, mu):
    ev = dict(jets=[dict(et=j["hw"] * LSB, eta=j["eta"], phi=j["phi"]) for j in jets["sent"]],
              muons=mu["candidates"],
              sums={k: (v["hw"] if k.startswith("MBT") else v["gev"]) for k, v in S.items() if k != "pileup"},
              sums_phi={k: v.get("phi", 0.0) for k, v in S.items() if k != "pileup"})
    menu = rl.Menu()
    fired, false, unknown = [], [], []
    for a in menu.algos:
        v, why = menu.evaluate(a, ev)
        types = sorted({o["type"] for o in a["objects"].values()})
        rec = dict(name=a["name"], index=a["index"], types=types)
        if v is True:
            jet_objs = [o for _, objs in why for o in objs if "sum" not in o and "quality" not in o]
            rec["muon"] = any("quality" in o for _, objs in why for o in objs)
            rec["with_objects"] = bool(types)
            rec["jets"] = [[o["et"], o["eta"], o["phi"]] for o in jet_objs[:3]]
            fired.append(rec)
        elif v is False:
            false.append(rec)
        else:
            unknown.append(rec)
    return dict(menu=menu.name, algorithms=len(menu.algos), fired=fired, n_fired=len(fired), n_false=len(false), n_unknown=len(unknown),
                n_fired_objects=sum(1 for f in fired if f["with_objects"]), n_fired_muon=sum(1 for f in fired if f.get("muon")),
                n_fired_jets=sum(1 for f in fired if f["with_objects"] and not f.get("muon")), unknown_types=sorted({t for u in unknown for t in u["types"] if t not in rl.BUILT}),
                final_or=bool(fired)), ev


def single_jet_ladder(jets, G):
    """The single-jet algorithms of the menu and the margin of the event to each."""
    best = max((j["hw"] * LSB for j in jets["sent"]), default=0.0)
    best_c = max((j["hw"] * LSB for j in jets["sent"] if abs(j["eta"]) < 2.52), default=0.0)
    names = {f["name"] for f in G["fired"]}
    out = []
    for a in rl.MENU["algorithms"]:
        if not a["name"].startswith("L1_SingleJet") or len(a["objects"]) != 1:
            continue
        o = next(iter(a["objects"].values()))
        if o["type"] != "JET" or any(c["type"] not in ("ETA",) for c in a["cuts"].values()):
            continue
        ref = best_c if "er2p5" in a["name"] else best
        out.append(dict(name=a["name"], threshold=o["threshold"], fired=a["name"] in names, margin=ref - o["threshold"]))
    return sorted(out, key=lambda r: (r["threshold"], r["name"]))


# ---------------------------------------------------------------------------------------------------- our jet at Level-1
def our_jet(axis, L1, J, TP):
    """The towers around the axis of our jet and the Level-1 jet nearest to it."""
    eta0, phi0 = axis
    i0 = int(np.sign(eta0)) * int(rd.tt_index(abs(eta0)))
    p0 = int(math.floor((phi0 + math.pi) / (2 * math.pi / 72))) % 72
    c0 = int(col_of(i0))
    W = {}
    for key in ("tow", "ecal", "hcal", "ecal_raw", "hcal_raw"):
        A = np.pad(L1[key], ((4, 4), (0, 0)))
        W[key] = np.array([[A[c0 + 4 + de, (p0 + dp) % 72] for dp in range(-4, 5)] for de in range(-4, 5)])
    Ain = np.pad(L1["et_in"], ((4, 4), (0, 0), (0, 0)))
    et_in = np.array([[Ain[c0 + 4 + de, (p0 + dp) % 72] for dp in range(-4, 5)] for de in range(-4, 5)])
    best, dr_best = None, 9.0
    for j in J["all"]:
        dr = math.hypot(j["eta"] - eta0, (j["phi"] - phi0 + math.pi) % (2 * math.pi) - math.pi)
        if dr < dr_best:
            best, dr_best = j, dr
    out = dict(ieta=i0, iphi=p0, window={k: v.tolist() for k, v in W.items()}, window_sum={k: float(v.sum() * LSB) for k, v in W.items()},
               et_in=[float(v) for v in et_in.sum(axis=(0, 1))], et_in_tower=et_in.tolist())
    if best is not None and dr_best < 0.6:
        c, p = best["col"], best["iphi"]
        A = np.pad(L1["tow"], ((4, 4), (0, 0)))
        w = np.array([[A[c + 4 + de, (p + dp) % 72] for dp in range(-4, 5)] for de in range(-4, 5)])
        Ain2 = np.array([[Ain[c + 4 + de, (p + dp) % 72] for dp in range(-4, 5)] for de in range(-4, 5)])
        out["jet"] = dict(**{k: best[k] for k in ("mp", "ieta", "iphi", "eta", "phi", "seed", "raw", "rings", "pu", "net", "mult", "add", "hw")}, dr=dr_best,
                          window=w.tolist(), et_in=[float(v) for v in Ain2.sum(axis=(0, 1))], ring_sums=[int(v) for v in np.pad(J["ring"], (4, 4))[c:c + 9]],
                          seed_word=rl.tower_word(best["seed"], int(L1["ecal"][c, p]), int(L1["hcal"][c, p])),
                          seed_ecal=int(L1["ecal"][c, p]), seed_hcal=int(L1["hcal"][c, p]))
    return out


# ---------------------------------------------------------------------------------------------------- narration
def gev(c):
    return f"{c * LSB:.1f}"


def narrate(N, say, vv, R):
    tp, l1, js, S, mu, G = N["tp"], N["layer1"], N["jets"], N["sums"], N["muons"], N["menu"]
    say(f"[0] the crossing as the front ends hold it: {N['input']['pixels']:,} pixel digis; charge on {N['input']['strips_charged']:,} strips;"
        f" {N['input']['calo_frames']:,} calorimeter frames; {N['input']['muon']:,} muon digis. Nothing of it has left the detector.")
    say(f"    the clock: a crossing every {rl.BX_NS:.0f} ns; the answer of the checkpoint is due {rl.L1_LATENCY_BX} crossings later"
        f" ({rl.L1_LATENCY_BX * rl.BX_NS / 1000:.0f} microseconds); the strip chips remember {rl.APV_PIPELINE} crossings")
    say("")
    say("[1] the trigger primitives: what the calorimeters tell the checkpoint about this crossing")
    e = tp["ECAL"]
    say(f"    ECAL  weights {(rd.ECAL_TP_W * 64).astype(int).tolist()}/64 on the samples {rd.ECAL_TP_FIRST + 1}..{rd.ECAL_TP_FIRST + 5} of a strip of five crystals;"
        f" response to a pulse of each crossing:")
    resp = rd.filter_response(rd.ECAL_TP_W, rd.ECAL_TP_FIRST, "EB")[0] if hasattr(rd, "filter_response") else {}
    if isinstance(resp, dict):
        say("          " + "  ".join(f"bx {b:+d}: {v:+.2f}" for b, v in sorted(resp.items()) if -6 <= b <= 3))
    for nm in ("EB", "EE", "HB", "HE", "HF"):
        t = tp[nm]
        say(f"    {nm}  {t['towers']:5d} towers, {t['n']:4d} send a primitive, {t['sum']:7.1f} GeV, largest {t['max']:5.1f} GeV;"
            f" received from our crossing {t['et_in_own']:7.1f} GeV, from the others {t['et_in_all'] - t['et_in_own']:7.1f} GeV")
    say(f"    all {tp['all']['towers']} towers: {tp['all']['n']} primitives above zero, {tp['all']['sum']:.1f} GeV, largest {tp['all']['max']:.1f} GeV")
    say(f"    ECAL: {e['n_matched']} of the {e['n_quarter']} towers that received 0.25 GeV or more from our crossing send a primitive"
        f" ({e['tp_matched']:.1f} GeV for {e['et_in_matched']:.1f} received); {e['n_empty']} primitives ({e['tp_empty']:.1f} GeV) come from towers below that")
    h = tp["HBHE"]
    say(f"    HB+HE: with the slice before taken off {h['sum']:.1f} GeV; without, {h['sum_no_subtraction']:.1f} GeV"
        f" (weight {rd.HCAL_TP_WEIGHT[0]}/256, {rd.HCAL_TP_WEIGHT[1]}/256 beyond |ieta| {rd.HCAL_TP_IETA_SPLIT})")
    say("")
    say("[2] Layer-1: a factor for every primitive, by ring and by energy; ECAL + HCAL = one tower of 9 bits")
    for k, lab in (("ECal", "ECAL"), ("HCal", "HCAL"), ("HF", "HF  ")):
        s = l1[k]
        extra = f"; {s['zeroed']} primitives ({s['zeroed_gev']:.1f} GeV) set to zero" if "zeroed" in s else ""
        say(f"    {lab}  {s['before']:7.1f} -> {s['after']:7.1f} GeV{extra}")
    t = l1["towers"]
    say(f"    {t['n']} towers of {t['of']} above zero, {t['sum']:.1f} GeV (the primitives held {t['before']:.1f}); largest {t['max']:.1f} GeV")
    say("")
    say(f"[3] Layer-2, jets: a seed of at least {rl.JET_SEED * LSB:.0f} GeV, the largest of its 9 x 9 towers")
    say(f"    {js['seed_candidates']} towers reach the seed threshold, {js['seeds']} are the largest of their window; {js['dropped']} are left with nothing"
        f" after the pile-up subtraction: {js['jets']} jets, {js['sent']} sent to the global trigger")
    say("       jet     ET    eta    phi   seed   9x9  rings9    PU   left  x mult/512 + add")
    for j in N["jet_list"][:12]:
        say(f"    {j['tag']:>6s} {gev(j['hw']):>6s} {j['eta']:+6.2f} {j['phi']:+6.2f} {gev(j['seed']):>6s} {gev(j['raw']):>5s} {gev(j['rings']):>7s} {gev(j['pu']):>5s}"
            f" {gev(j['net']):>6s}   x {j['mult']:4d}/512 {j['add']:+3d}   (factor {j['hw'] / j['net']:.2f})"
            + (f"   true jet {j['true_pt']:.1f} GeV" if j["true_pt"] else ""))
    oj = N["our_jet"]
    if "jet" in oj:
        j = oj["jet"]
        say(f"    our jet (axis eta {N['axis'][0]:+.2f}, phi {N['axis'][1]:+.2f}): the Level-1 jet at DeltaR {j['dr']:.2f}; its 81 towers received"
            f" {oj['jet']['et_in'][O_SIG]:.1f} GeV from the family, {oj['jet']['et_in'][O_IN]:.1f} from the in-time crowd,"
            f" {oj['jet']['et_in'][O_EARLY] + oj['jet']['et_in'][O_LATE]:.1f} from the other crossings")
        say(f"       81 towers {gev(j['raw'])} GeV - {gev(j['rings'])} x 9/72 = {gev(j['pu'])} -> {gev(j['net'])} GeV; x {j['mult']}/512 {j['add']:+d} counts -> {gev(j['hw'])} GeV")
        if vv:
            say("       the 9 x 9 towers of the jet in GeV (rows: eta, columns: phi), seed in the middle")
            for row in j["window"]:
                say("         " + " ".join(f"{v * LSB:5.1f}" for v in row))
            w = j["seed_word"]
            say(f"       the seed tower as 16 bits: {w['bits']}  (ET {w['et']} counts, ratio {w['ratio']}, one-is-zero {w['zero']}, ECAL larger {w['ecal_larger']})")
    say("")
    p = S["pileup"]
    say(f"[4] Layer-2, sums: {p['ntt4']} towers above zero in |ieta| <= {rl.NTT4_ETA} -> pile-up bin {p['compressed']} of 32;"
        f" a tower counts for the missing energy above {p['thr_min']:.1f} to {p['thr_max']:.1f} GeV, by ring (none below ring 13)")
    say(f"    ETT {S['ETT']['gev']:.1f} GeV (|ieta| <= {rl.ETT_ETA_MAX});  HTT {S['HTT']['gev']:.1f} GeV from {S['HTT']['jets']} jets above {rl.HTT_JET_MIN * LSB:.0f} GeV"
        f" (with HF: {S['HTTHF']['gev']:.1f} from {S['HTTHF']['jets']})")
    say(f"    ETM {S['ETM']['gev']:.1f} GeV from {S['ETM']['towers']} of {S['ETM']['towers_of']} towers;  with HF, ETMHF {S['ETMHF']['gev']:.1f} GeV from {S['ETMHF']['towers']} of {S['ETMHF']['towers_of']};"
        f"  HTM {S['HTM']['gev']:.1f}, HTMHF {S['HTMHF']['gev']:.1f} GeV")
    say("")
    say(f"[5] the muon trigger: {mu['digis_all']:,} digis in the chambers; {len(mu['stubs'])} stubs (four layers of one chamber in one crossing):"
        f" by crossing {mu['stubs_by_bx']}; {mu['stubs_now']} in ours")
    dg = mu["digis"]
    by_det = {d: sum(1 for s_ in mu["stubs"] if s_["det"] == d) for d in ("DT", "CSC")}
    now_det = {d: sum(1 for s_ in mu["stubs"] if s_["det"] == d and s_["bx"] == 0) for d in ("DT", "CSC")}
    say(f"    digis: drift tubes {dg['DT']:,}, cathode strips {dg['CSC']:,}, wire groups {dg['CSCwire']:,}, RPC {dg['RPC']:,}, GEM {dg['GEM']:,};"
        f" stubs: {by_det['DT']} in the drift tubes ({now_det['DT']} in our crossing), {by_det['CSC']} in the cathode strip chambers ({now_det['CSC']})")
    say(f"    the track finder links stubs of different stations: {len(mu['candidates'])} candidates")
    for c in mu["candidates"]:
        say(f"      {c['finder']}  stations {c['stations']}  eta {c['eta']:+.2f}  phi {c['phi']:+.2f}  turn {c['turn']:+.3f} rad -> pT {c['et']:.1f} GeV, charge {c['charge']:+d},"
            f" quality {c['quality']}; from the {ORIGINS[c['link']]} collisions")
    say("")
    say(f"[6] the global trigger: {G['algorithms']} algorithms of {G['menu']}")
    say(f"    {G['n_fired']} fire ({G['n_fired_objects']} of them on objects of this event, {G['n_fired_muon']} with a muon), {G['n_false']} do not,"
        f" {G['n_unknown']} need objects this script does not build ({', '.join(G['unknown_types'])})")
    for r in N["ladder"]:
        say(f"      {r['name']:28s} {r['threshold']:5.0f} GeV  {'fires, by ' + format(r['margin'], '.1f') + ' GeV' if r['fired'] else ('no, short by ' + format(-r['margin'], '.1f') + ' GeV' if r['margin'] < 0 else 'no (its other condition fails)')}")
    say(f"    the OR of all algorithms: {'yes. The event is accepted.' if G['final_or'] else 'no. The crossing is overwritten.'}")
    if vv:
        say("    fired: " + ", ".join(f["name"] for f in G["fired"]))
    say("")
    say("[7] the event is as it was: the trigger read a summary and wrote nothing. The frames still wait in the memories of"
        " the front ends; what the boards behind the wall write of them after this yes is chapter 13 (standalone_FED.py).")


def to_jsonable(x):
    if isinstance(x, dict):
        return {str(k): to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


def run(a):
    D = dict(np.load(a.digis, allow_pickle=False))
    axis = tuple(float(v) for v in D["axis"])
    N = dict(axis=list(axis), sample=a.sample, options=dict(seed_gev=a.seed_gev, pus=not a.no_pus, calib=not a.no_calib, layer1=not a.no_layer1, prime=not a.no_prime))
    calo_frames = sum(len(D[f"{k}_code"]) for k in ("EB", "EE", "ES", "HB", "HE", "HF"))
    n_mu = sum(len(D[f"mu_{k}_x"]) for k in ("DT", "CSC", "CSCwire", "RPC", "GEM")) + (len(D["mu_RPC_noise_bx"]) if "mu_RPC_noise_bx" in D else 0)
    N["input"] = dict(pixels=int(len(D["pix_adc"])), strips_charged=int(len(D["str_key"])), calo_frames=int(calo_frames), muon=int(n_mu),
                      frames={k: int(len(D[f"{k}_code"])) for k in ("EB", "EE", "ES", "HB", "HE", "HF")})
    E = ecal_primitives(D)
    H = hcal_cells(D)
    HF = hf_cells(D)
    TP, N["tp"] = trigger_primitives(E, H, HF, axis, prime=not a.no_prime)
    L1, N["layer1"] = layer1(TP, on=not a.no_layer1)
    J, N["jets"] = find_jets(L1["tow"], seed=int(math.floor(a.seed_gev / LSB)), pus=not a.no_pus, calib=not a.no_calib)
    S = energy_sums(L1["tow"], J)
    N["sums"] = S
    MU = muon_trigger(D)
    N["muons"] = MU
    G, ev = global_trigger(J, S, MU)
    N["menu"] = G
    N["ladder"] = single_jet_ladder(J, G)
    N["our_jet"] = our_jet(axis, L1, J, TP)
    # name the jets: each true jet of the family above 30 GeV (chapter 7) is given to the Level-1 jet nearest to its axis
    Ain = np.pad(L1["et_in"], ((4, 4), (0, 0), (0, 0)))
    tj = HERE.parent.parent / "DIGI" / "Standalone" / "jets_DIGI.json"
    true = json.loads(tj.read_text()) if tj.exists() else []
    match = {}
    for k, t in enumerate(true):
        best, drb = None, 0.5
        for i, j in enumerate(J["all"]):
            dr = math.hypot(j["eta"] - t["eta"], (j["phi"] - t["phi"] + math.pi) % (2 * math.pi) - math.pi)
            if dr < drb and i not in match:
                best, drb = i, dr
        if best is not None:
            match[best] = (k, drb)
    jl = []
    for i, j in enumerate(J["all"]):
        w = np.array([[Ain[j["col"] + 4 + de, (j["iphi"] + dp) % 72] for dp in range(-4, 5)] for de in range(-4, 5)]).sum(axis=(0, 1))
        k, drm = match.get(i, (None, None))
        tag = "crowd" if k is None else ("ours" if k == 0 else "family")
        jl.append(dict(**{k_: j[k_] for k_ in ("mp", "ieta", "iphi", "eta", "phi", "seed", "raw", "rings", "pu", "net", "mult", "add", "hw")}, tag=tag,
                       true_pt=true[k]["pt"] if k is not None else None, true_eta=true[k]["eta"] if k is not None else None,
                       true_phi=true[k]["phi"] if k is not None else None, true_dr=drm,
                       et_in=[float(v) for v in w], sent=any(j is s for s in J["sent"])))
    N["true_jets"] = true
    N["jet_list"] = jl
    R = dict(D=D, E=E, H=H, HF=HF, TP=TP, L1=L1, J=J)
    return N, R


def save(path: Path, N, R):
    L1, J, E, H = R["L1"], R["J"], R["E"], R["H"]
    d = dict(axis=np.array(N["axis"]), tow=L1["tow"].astype(np.int16), ecal=L1["ecal"].astype(np.int16), hcal=L1["hcal"].astype(np.int16),
             ecal_raw=L1["ecal_raw"].astype(np.int16), hcal_raw=L1["hcal_raw"].astype(np.int16), truth_et_in=L1["et_in"].astype(np.float32),
             mp_of_col=MP_OF_COL, ring_sum=J["ring"], ring_pu=J["pu"], raw9x9=J["raw"].astype(np.int32), is_seed=J["is_seed"],
             accept=np.array(bool(N["menu"]["final_or"])))
    for nm in ("EB", "EE"):                                            # the towers of the crystals: chapter 13 reads their primitives again
        d[f"{nm}_tt"] = E[nm]["tt"].astype(np.int32); d[f"{nm}_tt_count"] = E[nm]["count"].astype(np.int16)
        d[f"{nm}_tt_ieta"] = E[nm]["tt_ieta"].astype(np.int8); d[f"{nm}_tt_iphi"] = E[nm]["tt_iphi"].astype(np.int8); d[f"{nm}_tt_exists"] = E[nm]["exists"]
    for nm, T in R["TP"].items():
        d[f"tp_{nm}_ieta"] = T["ieta"].astype(np.int8); d[f"tp_{nm}_iphi"] = T["iphi"].astype(np.int8); d[f"tp_{nm}_wphi"] = T["wphi"].astype(np.int8)
        d[f"tp_{nm}_count"] = T["count"].astype(np.int16); d[f"truth_tp_{nm}_et_in"] = T["et_in"].astype(np.float32)
    np.savez_compressed(path, **d)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", default="mixed", help="signal, intime or mixed: which digi file of chapter 11 (default mixed)")
    ap.add_argument("--digis", type=Path, help="the digi file, if not ../../DIGI/digis_<sample>.npz")
    ap.add_argument("--seed-gev", type=float, default=rl.L2["jetSeedThreshold"], help="jet seed threshold (default 4)")
    ap.add_argument("--no-pus", action="store_true", help="jets without the pile-up subtraction")
    ap.add_argument("--no-calib", action="store_true", help="jets without the calibration table")
    ap.add_argument("--no-layer1", action="store_true", help="towers without the Layer-1 factors")
    ap.add_argument("--no-prime", action="store_true", help="HCAL primitives without the subtraction of the slice before")
    ap.add_argument("--tag", default="", help="suffix of the output files")
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("-v", "--verbose", action="count", default=0)
    ap.add_argument("--log", type=Path, help="write the narration to this file")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    if a.digis is None:
        a.digis = HERE.parent.parent / "DIGI" / f"digis_{a.sample}.npz"
    t0 = time.time()
    N, R = run(a)
    lines = []
    if a.verbose:
        narrate(N, lines.append, a.verbose > 1, R)
    tag = a.tag
    if a.seed_gev != rl.L2["jetSeedThreshold"]:
        tag += f"_seed{a.seed_gev:g}"
    for flag, s in ((a.no_pus, "_nopus"), (a.no_calib, "_nocalib"), (a.no_layer1, "_nolayer1"), (a.no_prime, "_noprime")):
        if flag:
            tag += s
    name = f"{a.sample}{tag}"
    (HERE / f"standalone_L1T_{name}.json").write_text(json.dumps(to_jsonable(N), indent=1))
    if not a.no_save:
        save(HERE.parent / f"l1t_{name}.npz", N, R)
    G = N["menu"]
    best = N["jet_list"][0] if N["jet_list"] else None
    lines.append("")
    lines.append(f"{name}: {N['tp']['all']['n']} primitives, {N['layer1']['towers']['n']} towers, {N['jets']['jets']} jets"
                 + (f" (largest {best['hw'] * LSB:.1f} GeV at eta {best['eta']:+.2f})" if best else "")
                 + f"; {G['n_fired']} of {G['algorithms']} algorithms fire: {'accepted' if G['final_or'] else 'rejected'}  [{time.time() - t0:.1f} s]")
    text = "\n".join(lines)
    if a.log:
        a.log.write_text(text + "\n")
    if not a.quiet:
        print(text)


if __name__ == "__main__":
    main()
