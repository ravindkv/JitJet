#!/usr/bin/env python3
"""Chapter 13 of JitJet: the avatar at the cavern. After the yes, the front-end drivers write the crossing, and not all of it.

Input: the digi file of chapter 11 (../../DIGI/digis_<sample>.npz), every channel of one bunch crossing as the front ends
hold it, not zero suppressed; and the files of chapter 12 (../../L1T/l1t_<sample>.npz, standalone_L1T_<sample>.json): the
trigger primitives, the muon stubs and the decision. Chapter 12 changed nothing in the event. This script is what the
boards behind the wall, in the service cavern, do with it once the answer is yes, in NumPy, with the parameters of the
release (release_FED.py, release_DIGI.py):

  0  the accept           no yes, no readout: the cells of the memories are overwritten.
  1  the tracker          pixels: cut in their chip already (chapter 11). Strips: the FED writes a strip above 5 sigma,
                          or above 2 sigma with a neighbour above 2 sigma.
  2  the crystals         the selective readout: the trigger primitive of a tower decides whether its 25 crystals are
                          written; elsewhere a crystal passes a filter of six weights and a threshold.
  3  preshower, tiles     a threshold on the second sample; the code of the slice of interest against a level.
  4  the muon chambers    a CSC chamber is read if the trigger saw a stub in it; GEM and RPC keep a window of crossings.
  5  the cost             the circle of our jet, Delta R < 0.4, before and after: the one stop where energy is lost.
  6  DIGI2RAW             every FED packs what it kept into words, between a header and a trailer of 64 bits with a
                          checksum; the blocks of all FEDs are the raw event (../raw_<sample>.dat).
  7  RAW2DIGI             the raw event is read back from the file and unpacked, as the second checkpoint will do;
                          every digi must come back with the same channel and the same content.

  python3 standalone_FED.py                     # the event with its crowd (four seconds)
  python3 standalone_FED.py --sample signal     # the family alone
  python3 standalone_FED.py --eb-zs 6.5         # the barrel threshold of 2024, in counts of the filter (2025: 9.5)
  python3 standalone_FED.py --no-sr             # no selective readout: every crystal is written
  python3 standalone_FED.py --mu-all            # every muon digi is written, whatever the trigger saw
  python3 standalone_FED.py -v                  # learning mode: narrates every step with the numbers of the event
  python3 standalone_FED.py -vv                 # ... and prints words of our jet bit by bit and the largest blocks

Output: ../fed_<sample>.npz (for every channel of chapter 11 the flag "written"), ../raw_<sample>.dat (the raw event),
standalone_FED_<sample>.json (every number); the log with --log. A run with an option that changes the physics adds a
suffix, so that it never overwrites the record.
Dependencies: numpy; ../../L1T/Standalone and ../../DIGI/Standalone.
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
import release_FED as rf              # noqa: E402
rl, rd = rf.rl, rf.rd
import standalone_L1T as l1           # noqa: E402  the trigger primitives of the crystals, the cells of the tiles
ds, sim = l1.ds, l1.sim

ORIGINS = ds.ORIGINS
O_SIG, O_EARLY, O_IN, O_LATE = ds.O_SIG, ds.O_EARLY, ds.O_IN, ds.O_LATE
R_JET = 0.4
LSB = rl.TOWER_LSB
STRIP_DETS = (("TIB", sim.TIB), ("TID", sim.TID), ("TOB", sim.TOB), ("TEC", sim.TEC))


# ---------------------------------------------------------------------------------------------------- step 1: the strips
def fed_zero_suppression(keys, a, sigma):
    """FED algorithm 4: a strip is written if it is above 5 sigma, or above 2 sigma with a neighbour above 2 sigma."""
    left = np.zeros(len(a)); right = np.zeros(len(a))
    if len(a) > 1:
        adj = keys[1:] == keys[:-1] + 1
        left[1:][adj] = a[:-1][adj]
        right[:-1][adj] = a[1:][adj]
    lo, hi = rd.STRIP_LOW * sigma, rd.STRIP_HIGH * sigma
    return (a >= hi) | ((a >= lo) & ((left >= lo) | (right >= lo)))


def readout_strips(D):
    res = {}
    keep_all = np.zeros(len(D["str_key"]), bool)
    noise_keep = {}
    for name, d in STRIP_DETS:
        m = np.flatnonzero(D["str_det"] == d)
        sigma = float(D[f"free_{name}_sigma"])
        a = D["str_amp"][m].astype(float)
        link = D["str_link"][m]
        keep = fed_zero_suppression(D["str_key"][m], a, sigma)
        keep_all[m] = keep
        five = a >= rd.STRIP_HIGH * sigma
        # strips nobody crossed: only those above twice the noise are in the file, with their APV block and their place in it
        blk, pos, fa = D[f"free_{name}_blk"].astype(np.int64), D[f"free_{name}_pos"].astype(np.int64), D[f"free_{name}_amp"].astype(float)
        k = blk * 128 + pos
        has = np.zeros(len(k), bool)
        if len(k) > 1:
            adj = (k[1:] == k[:-1] + 1) & (pos[1:] != 0)
            has[1:] |= adj; has[:-1] |= adj
        fk = (fa >= rd.STRIP_HIGH * sigma) | has
        noise_keep[name] = fk
        ebx, lbx = D["truth_str_early_bx"][m], D["truth_str_late_bx"][m]
        res[name] = dict(charged=int(len(m)), sigma_adc=sigma, written=int(keep.sum()), by={o: int((keep & (link == i)).sum()) for i, o in enumerate(ORIGINS)},
                         noise=int(fk.sum()), noise_offered=int(len(k)), five=int((keep & five).sum()), pair=int((keep & ~five).sum()),
                         dropped=int((~keep).sum()), dropped_by={o: int((~keep & (link == i)).sum()) for i, o in enumerate(ORIGINS)},
                         early_by_bx={int(b): int((keep & (link == O_EARLY) & (ebx == b)).sum()) for b in range(-12, 0)},
                         late_by_bx={int(b): int((keep & (link == O_LATE) & (lbx == b)).sum()) for b in range(1, 4)},
                         adc_median_signal=float(np.median(rd.strip_adc(a[keep & (link == O_SIG)]))) if (keep & (link == O_SIG)).any() else 0.0,
                         saturated_signal=int((rd.strip_adc(a[keep & (link == O_SIG)]) >= 254).sum()))
        ks = D["str_key"][m][keep & (link == O_SIG)]
        res[name]["clusters_signal"] = int(1 + (np.diff(ks) != 1).sum()) if len(ks) else 0
    tot = dict(charged=sum(r["charged"] for r in res.values()), written=sum(r["written"] + r["noise"] for r in res.values()),
               noise=sum(r["noise"] for r in res.values()), five=sum(r["five"] for r in res.values()), pair=sum(r["pair"] for r in res.values()),
               by={o: sum(r["by"][o] for r in res.values()) for o in ORIGINS},
               early_by_bx={b: sum(r["early_by_bx"][b] for r in res.values()) for b in range(-12, 0)},
               late_by_bx={b: sum(r["late_by_bx"][b] for r in res.values()) for b in range(1, 4)},
               clusters_signal=sum(r["clusters_signal"] for r in res.values()), strips=int(sum(rd.STRIP_N.values())))
    res["all"] = tot
    return res, keep_all, noise_keep


# ---------------------------------------------------------------------------------------------------- step 2: the crystals
def readout_ecal(E, zs_adc, selective=True):
    """The selective readout: the flag of a tower from its primitive; a tower of high interest takes its eight neighbours
    along; the crystals of the other towers pass a filter of six weights and a threshold."""
    res = {}
    for name in ("EB", "EE"):
        P = E[name]
        tp_et = P["count"] * LSB
        exists = P["exists"]
        high = (tp_et >= rd.ECAL_TT_HIGH) & exists
        mid = (tp_et >= rd.ECAL_TT_MID) & ~high & exists
        hi2 = high.reshape(P["shape"])
        nb = np.zeros_like(hi2)
        for de_ in (-1, 0, 1):
            for dp in (-1, 0, 1):
                sh = np.roll(hi2, dp, axis=-1)
                if de_ == -1:
                    sh = np.concatenate([sh[..., 1:, :], np.zeros_like(sh[..., :1, :])], axis=-2)
                elif de_ == 1:
                    sh = np.concatenate([np.zeros_like(sh[..., :1, :]), sh[..., :-1, :]], axis=-2)
                nb |= sh
        full = (mid | high | nb.ravel()) & exists
        if not selective:
            full = exists.copy()
        if name == "EB":
            full_cr = full[P["tt"]]
            n_full = int(full.sum())
            unit_full = full
        else:                                                                      # a supercrystal is read in full if one of its crystals is in such a tower
            unit_full = np.bincount(P["sc"], weights=full[P["tt"]].astype(float), minlength=2 * 24 * 24) > 0
            full_cr = unit_full[P["sc"]]
            n_full = int(unit_full.sum())
        z0 = rd.ECAL_ZS_FIRST
        a_zs = P["lin"][:, z0:z0 + 6] @ rd.ECAL_ZS_W
        written = full_cr | (a_zs >= zs_adc[name])
        r0 = rd.filter_response(rd.ECAL_ZS_W, z0, name)[1]
        cal = P["lsb"] / P["light"] / r0
        P.update(written=written, full_cr=full_cr, full_tt=full, unit_full=unit_full, tt_high=high, tt_mid=mid, a_zs=a_zs, e_read=a_zs * cal,
                 e_org=np.stack([(P["S"][:, o, z0:z0 + 6] @ rd.ECAL_ZS_W) / P["light"] / r0 for o in range(4)], axis=1))
        e_tot_in = P["E_in"].sum(axis=1); sig_in = P["E_in"][:, O_SIG]
        big = sig_in > 1.0
        res[name] = dict(cells=int(len(written)), towers=int(exists.sum()), towers_mid=int(mid.sum()), towers_high=int(high.sum()),
                         towers_neighbour=int((full & ~mid & ~high).sum()), units_full=n_full,
                         frames=int(written.sum()), frames_full=int(full_cr.sum()), frames_zs=int((written & ~full_cr).sum()),
                         frames_empty=int((written & (e_tot_in <= 0)).sum()), frames_no_signal=int((written & (sig_in <= 0)).sum()), e_written=float(P["e_read"][written].sum()),
                         e_written_signal_in=float(sig_in[written].sum()), e_signal_in=float(sig_in.sum()), n_signal_in=int((sig_in > 0).sum()),
                         n_signal_written=int((written & (sig_in > 0)).sum()),
                         e_signal_big=float(sig_in[big].sum()), e_signal_big_written=float(sig_in[big & written].sum()),
                         signal_above={f"{thr:g}": [int((written & (sig_in > thr)).sum()), int((sig_in > thr).sum())] for thr in (0.1, 0.3325, 0.5, 1.0)},
                         lost_by_size={"below 0.1": float(sig_in[~written & (sig_in <= 0.1)].sum()), "0.1 to 1": float(sig_in[~written & (sig_in > 0.1) & (sig_in <= 1.0)].sum()),
                                       "above 1": float(sig_in[~written & big].sum())},
                         zs_adc=float(zs_adc[name]), zs_gev=float(zs_adc[name] * P["lsb"]),
                         noise_filter_adc=float(np.sqrt(rd.ECAL_ZS_W @ rd.ecal_noise_cholesky(name)[1][z0:z0 + 6, z0:z0 + 6] @ rd.ECAL_ZS_W) * rd.ECAL_NOISE[name]))
    return res


# ---------------------------------------------------------------------------------------------------- step 3: preshower, tiles
def readout_rest(D, H):
    res = {}
    amp = D["ES_adc"][:, 1].astype(float) - rd.ES_PEDESTAL
    keep = amp >= rd.ES_THR_ADC
    sig = D["truth_ES_e_in"][:, O_SIG].astype(float)
    res["ES"] = dict(hit=int(len(amp)), frames_hit=int(keep.sum()), noise=int(D["ES_free_above_threshold"]), frames=int(keep.sum()) + int(D["ES_free_above_threshold"]),
                     adc_sum=float(amp[keep].sum()), e_signal_in_mev=float(1e3 * sig.sum()), e_signal_written_mev=float(1e3 * sig[keep].sum()),
                     n_signal=int((sig > 0).sum()), n_signal_written=int((keep & (sig > 0)).sum()))
    for name in ("HB", "HE"):
        P = H[name]
        kept = P["code"][:, rd.HCAL_SOI] >= P["level"]
        P["written"] = kept
        tot = P["E_in"].sum(axis=1)
        sig = P["E_in"][:, O_SIG]
        res[name] = dict(cells=int(len(kept)), frames=int(kept.sum()), frames_empty=int((kept & (tot <= 0)).sum()), e_written=float(P["e_read"][kept].sum()),
                         level_mean=float(P["level"].mean()), signal_cells=[int((kept & (sig > 0.5)).sum()), int((sig > 0.5).sum())],
                         e_signal_in=float(sig.sum()), e_signal_written=float(sig[kept].sum()))
    res["HF"] = dict(frames=int(len(D["HF_code"])))
    res["pixels"] = dict(digis=int(len(D["pix_adc"])))
    return res, keep


# ---------------------------------------------------------------------------------------------------- step 4: the muon chambers
def csc_chambers(D):
    """The chamber of every strip and wire digi, and the place of its layer in that chamber (0..)."""
    lay_s, ch_s = D["mu_CSC_key"] // 128, D["mu_CSC_chamber"].astype(np.int64)
    n = int(max(lay_s.max() if len(lay_s) else -1, (D["mu_CSCwire_key"] // 256).max() if len(D["mu_CSCwire_key"]) else -1)) + 1
    lay2ch = np.full(n, -1, np.int64)
    lay2ch[lay_s] = ch_s
    local = np.zeros(n, np.int64)
    for c in np.unique(ch_s):
        ids = np.unique(lay_s[ch_s == c])
        local[ids] = np.arange(len(ids))
    lay_w = D["mu_CSCwire_key"] // 256
    return dict(ch_s=ch_s, lay_s=lay_s, ch_w=lay2ch[lay_w], lay_w=lay_w, local=local, lay2ch=lay2ch)


def readout_muons(D, stubs, everything=False):
    """What the packers of the muon chambers write: a CSC chamber only if its trigger board saw something (here: a stub of
    the pocket trigger of chapter 12) within a few crossings of ours; GEM and RPC a window of crossings; the DT all."""
    C = csc_chambers(D)

    def trig(win):
        return np.array(sorted({s["chamber"] for s in stubs if s["det"] == "CSC" and win[0] <= s["bx"] <= win[1]}), np.int64)
    cs, cw = trig(rf.CSC_PRETRIGGER_BX), trig(rf.CSC_ALCT_BX)
    keep_s = np.isin(C["ch_s"], cs) | everything
    keep_w = np.isin(C["ch_w"], cw) | everything
    gbx = D["mu_GEM_bx"].astype(int)
    keep_g = ((gbx >= rf.GEM_BX[0]) & (gbx <= rf.GEM_BX[1])) | everything
    n_gem = int(len(np.unique(D["mu_GEM_key"][keep_g])))                      # written at the accepted crossing: two crossings of one strip are one digi
    rbx, nbx = D["mu_RPC_bx"].astype(int), D["mu_RPC_noise_bx"].astype(int)
    keep_r = ((rbx >= rf.RPC_BX[0]) & (rbx <= rf.RPC_BX[1])) | everything
    keep_n = ((nbx >= rf.RPC_BX[0]) & (nbx <= rf.RPC_BX[1])) | everything
    link_s = D["mu_CSC_link"]
    held = dict(CSC=int(len(keep_s)), CSCwire=int(len(keep_w)), DT=int(len(D["mu_DT_key"])), RPC=int(len(rbx) + len(nbx)), GEM=int(len(gbx)))
    written = dict(CSC=int(keep_s.sum()), CSCwire=int(keep_w.sum()), DT=held["DT"], RPC=int(keep_r.sum() + keep_n.sum()), GEM=n_gem)
    res = dict(held=held, written=written, held_all=int(sum(held.values())), written_all=int(sum(written.values())),
               csc=dict(chambers=int(len(np.unique(C["ch_s"]))), chambers_read=int(len(np.unique(C["ch_s"][keep_s]))), stubs_in_window=int(len(cs)),
                        wire_chambers=int(len(np.unique(C["ch_w"]))), wire_chambers_read=int(len(np.unique(C["ch_w"][keep_w]))),
                        held_by={o: int((link_s == i).sum()) for i, o in enumerate(list(ORIGINS) + ["noise"])},
                        dropped_by={o: int((~keep_s & (link_s == i)).sum()) for i, o in enumerate(list(ORIGINS) + ["noise"])}),
               gem=dict(in_window=int(keep_g.sum()), early=int((gbx < rf.GEM_BX[0]).sum()), late=int((gbx > rf.GEM_BX[1]).sum())),
               rpc=dict(hits=int(len(rbx)), hits_written=int(keep_r.sum()), noise=int(len(nbx)), noise_written=int(keep_n.sum())), everything=bool(everything))
    return res, dict(C=C, keep_s=keep_s, keep_w=keep_w, keep_g=keep_g, keep_r=keep_r, keep_n=keep_n)


# ---------------------------------------------------------------------------------------------------- step 5: the cost
def jet_circle(E, H, axis):
    """The circle of our jet, Delta R < 0.4: what the cells received, what all frames say and what is written, by origin."""
    eta0, phi0 = axis
    px = np.zeros((4, 2)); py = np.zeros((4, 2))
    T = {}
    acc = dict(read_px=0.0, read_py=0.0, wr_px=0.0, wr_py=0.0)
    for grp, parts in (("ecal", [E["EB"], E["EE"]]), ("hcal", [H["HB"], H["HE"]])):
        t = dict(cells=0, hit=0, written=0, et_in=np.zeros(4), et_read=np.zeros(4), et_all=0.0, et_written=0.0, et_lost_signal=0.0, e_in_signal=0.0)
        for P in parts:
            dphi = (P["phi"] - phi0 + math.pi) % (2 * math.pi) - math.pi
            inc = (P["eta"] - eta0) ** 2 + dphi ** 2 < R_JET ** 2
            ch = np.cosh(P["eta"][inc])
            w = P["written"][inc]
            t["cells"] += int(inc.sum()); t["hit"] += int((P["E_in"][inc].sum(axis=1) > 0).sum()); t["written"] += int(w.sum())
            t["et_in"] += (P["E_in"][inc] / ch[:, None]).sum(axis=0)
            t["et_read"] += (P["e_org"][inc] / ch[:, None]).sum(axis=0)
            t["et_all"] += float((P["e_read"][inc] / ch).sum())
            t["et_written"] += float((P["e_read"][inc] / ch)[w].sum())
            t["et_lost_signal"] += float((P["e_org"][inc][:, O_SIG] / ch)[~w].sum())
            t["e_in_signal"] += float(P["E_in"][inc][:, O_SIG].sum())
            c, s = np.cos(P["phi"][inc]), np.sin(P["phi"][inc])
            for o in range(4):
                px[o, 0] += (P["E_in"][inc][:, o] / ch * c).sum(); py[o, 0] += (P["E_in"][inc][:, o] / ch * s).sum()
                px[o, 1] += (P["e_org"][inc][:, o] / ch * c).sum(); py[o, 1] += (P["e_org"][inc][:, o] / ch * s).sum()
            acc["read_px"] += float((P["e_read"][inc] / ch * c).sum()); acc["read_py"] += float((P["e_read"][inc] / ch * s).sum())
            acc["wr_px"] += float((P["e_read"][inc] / ch * c)[w].sum()); acc["wr_py"] += float((P["e_read"][inc] / ch * s)[w].sum())
            if grp == "ecal":
                sig = P["E_in"][inc][:, O_SIG]
                t.setdefault("signal_above", {})
                for thr in (0.1, 0.33, 1.0):
                    a_, b_ = t["signal_above"].get(f"{thr:g}", [0, 0])
                    t["signal_above"][f"{thr:g}"] = [a_ + int((w & (sig > thr)).sum()), b_ + int((sig > thr).sum())]
        T[grp] = {k: ([float(x) for x in v] if isinstance(v, np.ndarray) else v) for k, v in t.items()}
    order = [O_SIG, O_IN, O_EARLY, O_LATE]
    cum_in, cum_rd = [], []
    for j in range(1, 5):
        sel = order[:j]
        cum_in.append(float(math.hypot(px[sel, 0].sum(), py[sel, 0].sum())))
        cum_rd.append(float(math.hypot(px[sel, 1].sum(), py[sel, 1].sum())))
    rows = dict(order=[ORIGINS[o] for o in order], pt_received=cum_in, pt_read=cum_rd,
                pt_frames=float(math.hypot(acc["read_px"], acc["read_py"])), pt_written=float(math.hypot(acc["wr_px"], acc["wr_py"])))
    return dict(eta=eta0, phi=phi0, **T, rows=rows)


# ---------------------------------------------------------------------------------------------------- step 6: DIGI2RAW
def _crc_table():
    t = []
    for i in range(256):
        c = i << 8
        for _ in range(8):
            c = ((c << 1) ^ rf.CRC_POLY) & 0xFFFF if c & 0x8000 else (c << 1) & 0xFFFF
        t.append(c)
    return t


_CRC = _crc_table()


def crc16(data: bytes) -> int:
    crc, T = 0xFFFF, _CRC
    for b in data:
        crc = ((crc << 8) & 0xFFFF) ^ T[(crc >> 8) ^ b]
    return crc


def envelope(fed: int, payload: bytes) -> bytes:
    """One FED block: a header and a trailer of 64 bits around the payload (FEDHeader, FEDTrailer). The trailer holds the
    length in words of 64 bits and a checksum over the whole block."""
    payload = bytes(payload) + b"\0" * ((-len(payload)) % 8)
    words = len(payload) // 8 + 2
    head = (0x5 << 60) | (1 << 56) | (rf.LV1 << 32) | (rf.BX << 20) | (fed << 8)
    tail = (0xA << 60) | (words << 32)
    body = head.to_bytes(8, "little") + payload
    crc = crc16(body + tail.to_bytes(8, "little"))
    return body + (tail | (crc << 16)).to_bytes(8, "little")


def open_envelope(block: bytes):
    head, tail = int.from_bytes(block[:8], "little"), int.from_bytes(block[-8:], "little")
    if head >> 60 != 0x5 or tail >> 60 != 0xA:
        raise ValueError("not a FED block")
    if (tail >> 32) & 0xFFFFFF != len(block) // 8:
        raise ValueError("FED block of the wrong length")
    if crc16(block[:-8] + (tail & ~(0xFFFF << 16)).to_bytes(8, "little")) != (tail >> 16) & 0xFFFF:
        raise ValueError("checksum of a FED block")
    return (head >> 8) & 0xFFF, block[8:-8], dict(lv1=(head >> 32) & 0xFFFFFF, bx=(head >> 20) & 0xFFF)


def write_raw(path: Path, blocks: dict):
    path.write_bytes(b"".join(blocks[f] for f in sorted(blocks)))


def read_raw(path: Path) -> dict:
    """The raw event from its file: the length of a block is in its trailer, so the file is walked from its end."""
    data = path.read_bytes()
    out, end = {}, len(data)
    while end > 0:
        tail = int.from_bytes(data[end - 8:end], "little")
        n = ((tail >> 32) & 0xFFFFFF) * 8
        blk = data[end - n:end]
        out[(int.from_bytes(blk[:8], "little") >> 8) & 0xFFF] = blk
        end -= n
    return dict(sorted(out.items()))


# ------------------------------------------------------------------ pixels: one word of 32 bits per pixel
def pix_split(key):
    key = key.astype(np.int64)
    iu, iv, top = (key & 0x1FFFF) - 65536, ((key >> 17) & 0xFFFF) - 32768, key >> 33
    R, Cn = rf.PIX_ROC
    return (top * 4096 + iv // Cn + 2048) * 4096 + iu // R + 2048, iu % R, iv % Cn


def pack_pixels(D):
    roc_key, row, col = pix_split(D["pix_key"])
    uroc, inv = np.unique(roc_key, return_inverse=True)
    n = len(uroc)
    index = (np.arange(n) * rf.PIX_ROCS) // n if n <= rf.PIX_ROCS else np.arange(n)       # [ours] the chips with data, spread over the 29 696 of the detector
    idx = index[inv]
    link, per = idx // rf.PIX_ROCS_PER_LINK, rf.PIX_LINKS_PER_FED
    fed = rf.FED_FIRST["pixels"] + link // per
    W = rf.PIX_WORD
    word = ((link % per + 1) << W["link"][0]) | ((idx % rf.PIX_ROCS_PER_LINK + 1) << W["roc"][0]) | ((col // 2) << W["dcol"][0]) | ((2 * row + col % 2 + 2) << W["pxid"][0]) | D["pix_adc"].astype(np.int64)
    order = np.lexsort((word, fed))
    fed, word = fed[order], word[order]
    edges = np.flatnonzero(np.diff(fed)) + 1
    out = {}
    for f, w in zip(fed[np.r_[0, edges]], np.split(word, edges)):
        w = w.astype("<u4")
        if len(w) % 2:
            w = np.append(w, np.uint32(0))
        out[int(f)] = w.tobytes()
    return out, dict(index=index, roc_key=uroc), dict(word=word, key=D["pix_key"][order], adc=D["pix_adc"][order])


def unpack_pixels(payloads: dict, cab):
    keys, adcs = [], []
    W, per = rf.PIX_WORD, rf.PIX_LINKS_PER_FED
    R, Cn = rf.PIX_ROC
    for fed, p in payloads.items():
        w = np.frombuffer(p, "<u4").astype(np.int64)
        w = w[w != 0]
        link, roc = (w >> W["link"][0]) & 63, (w >> W["roc"][0]) & 31
        dcol, pxid, adc = (w >> W["dcol"][0]) & 31, (w >> W["pxid"][0]) & 255, w & 255
        idx = ((fed - rf.FED_FIRST["pixels"]) * per + link - 1) * rf.PIX_ROCS_PER_LINK + roc - 1
        rk = cab["roc_key"][np.searchsorted(cab["index"], idx)]
        row, col = (pxid - 2) // 2, dcol * 2 + (pxid - 2) % 2
        iu, iv, top = ((rk & 4095) - 2048) * R + row, (((rk >> 12) & 4095) - 2048) * Cn + col, rk >> 24
        keys.append((top << 33) | ((iv + 32768) << 17) | (iu + 65536)); adcs.append(adc)
    return np.concatenate(keys) if keys else np.zeros(0, np.int64), np.concatenate(adcs) if adcs else np.zeros(0, np.int64)


# ------------------------------------------------------------------ strips: clusters of 8-bit pulse heights per pair of chips
def place_strips(D, keep, noise_keep):
    """Every written strip gets a FED channel (a pair of APV25 chips, 256 strips) and a place in it, 0..255. [ours] our
    strips are numbered around a whole layer, not per module: the stretches of 256 strips that hold charge are laid on
    the 36 392 channels of the detector in the order of their position, and within a channel the clusters follow one
    another with one empty strip between them. The number of channels, clusters and strips is right; the address is ours."""
    chan, sort, adc, key = [], [], [], []
    off = 0
    for name, d in STRIP_DETS:
        k_all = D["str_key"][D["str_det"] == d].astype(np.int64)
        m = np.flatnonzero((D["str_det"] == d) & keep)
        k = D["str_key"][m].astype(np.int64)
        nch = rd.STRIP_N[name] // rf.STRIP_CHANNEL
        u = np.unique(k_all >> 8)
        chan.append(off + (np.searchsorted(u, k >> 8) * nch) // len(u)); sort.append(k); adc.append(rd.strip_adc(D["str_amp"][m])); key.append(k)
        fk = noise_keep[name]
        blk = D[f"free_{name}_blk"][fk].astype(np.int64)
        chan.append(off + np.minimum(blk // 2, nch - 1)); sort.append((1 << 62) + blk * 128 + D[f"free_{name}_pos"][fk].astype(np.int64))
        adc.append(rd.strip_adc(D[f"free_{name}_amp"][fk])); key.append(np.full(len(blk), -1, np.int64))
        off += nch
    chan, sort, adc, key = (np.concatenate(v) for v in (chan, sort, adc, key))
    order = np.lexsort((sort, chan))
    chan, sort, adc, key = chan[order], sort[order], adc[order].astype(np.int64), key[order]
    n = len(chan)
    newch = np.ones(n, bool); newch[1:] = chan[1:] != chan[:-1]
    start = newch.copy(); start[1:] |= sort[1:] != sort[:-1] + 1
    first = np.flatnonzero(newch)
    idx = np.arange(n)
    f0 = np.repeat(first, np.diff(np.r_[first, n]))
    cl = np.cumsum(start) - 1
    pos = (idx - f0) + (cl - cl[f0])
    if pos.max() > 255:
        raise SystemExit("a strip channel with more than 256 places: the cabling of place_strips() is too tight")
    return dict(chan=chan, pos=pos, adc=adc, key=key, channels=int(off), fullest=int(pos.max()) + 1)


def pack_strips(S):
    chan, pos, adc = S["chan"], S["pos"], S["adc"]
    n = len(chan)
    per = rf.STRIP_CHANNELS_PER_FED
    nfed = -(-S["channels"] // per)
    nch = nfed * per
    start = np.ones(n, bool)
    start[1:] = (chan[1:] != chan[:-1]) | (pos[1:] != pos[:-1] + 1)
    ncl, nst = np.bincount(chan[start], minlength=nch), np.bincount(chan, minlength=nch)
    nbytes = rf.STRIP_CHANNEL_HEADER + rf.STRIP_CLUSTER_HEADER * ncl + nst
    choff = np.concatenate([[0], np.cumsum(nbytes)])
    buf = np.zeros(int(choff[-1]), np.uint8)
    buf[choff[:-1]] = nbytes & 255; buf[choff[:-1] + 1] = nbytes >> 8; buf[choff[:-1] + 2] = rf.STRIP_PACKET_CODE
    first = np.concatenate([[0], np.cumsum(nst)])[:-1]
    clrank = np.cumsum(start) - 1
    at = choff[chan] + rf.STRIP_CHANNEL_HEADER + rf.STRIP_CLUSTER_HEADER * (clrank - clrank[first[chan]] + 1) + (np.arange(n) - first[chan])
    buf[at] = adc
    si = np.flatnonzero(start)
    width = np.diff(np.append(si, n))
    buf[at[si] - 2] = pos[si]; buf[at[si] - 1] = width & 255
    head = bytes([0xED]) + bytes(rf.STRIP_SPECIAL_HEADER - 1)
    out = {}
    for f in range(nfed):
        body = buf[choff[f * per]:choff[(f + 1) * per]].tobytes()
        fe = b"".join(int(choff[f * per + (u + 1) * 12] - choff[f * per + u * 12]).to_bytes(2, "little") + bytes(rf.STRIP_FE_HEADER - 2) for u in range(rf.STRIP_FE_UNITS))
        out[rf.FED_FIRST["strips"] + f] = head + fe + body
    return out, dict(clusters=int(start.sum()), channels_with_data=int((nst > 0).sum()), channels=int(nch), feds=int(nfed),
                     bytes_channel_headers=int(rf.STRIP_CHANNEL_HEADER * nch), bytes_clusters=int(rf.STRIP_CLUSTER_HEADER * start.sum()), bytes_strips=int(n),
                     bytes_fed_headers=int(nfed * (16 + rf.STRIP_SPECIAL_HEADER + rf.STRIP_FE_UNITS * rf.STRIP_FE_HEADER)), widest=int(width.max()) if n else 0)


def unpack_strips(payloads: dict):
    chan, pos, adc = [], [], []
    skip = rf.STRIP_SPECIAL_HEADER + rf.STRIP_FE_UNITS * rf.STRIP_FE_HEADER
    per = rf.STRIP_CHANNELS_PER_FED
    for fed, b in payloads.items():
        p = skip
        c0 = (fed - rf.FED_FIRST["strips"]) * per
        for c in range(per):
            L = b[p] | (b[p + 1] << 8)
            if b[p + 2] != rf.STRIP_PACKET_CODE:
                raise ValueError("strip channel without its packet code")
            q, end = p + rf.STRIP_CHANNEL_HEADER, p + L
            while q < end:
                a, w = b[q], b[q + 1] or 256
                chan += [c0 + c] * w; pos += range(a, a + w); adc += b[q + 2:q + 2 + w]
                q += 2 + w
            p = end
    return np.array(chan, np.int64), np.array(pos, np.int64), np.array(adc, np.int64)


# ------------------------------------------------------------------ ECAL: tower blocks of crystals, three words of 64 bits each
def ecal_cabling(E):
    """For every crystal its FED (a supermodule of the barrel, a sector of 40 degrees of an endcap), its readout unit in
    that FED (a tower, a supercrystal) and its place in the unit; for every trigger tower its FED and its number there."""
    C = {}
    P = E["EB"]
    i = P["codes"] % sim.CODE
    ie, ip = i // 360, i % 360
    tt = np.arange(P["ntt"])
    C["EB"] = dict(fed=rf.FED_FIRST["EB"] + (ie // 85) * 18 + ip // 20, unit=((ie % 85) // 5) * 4 + (ip % 20) // 5, strip=ie % 5, xt=ip % 5,
                   tt_fed=rf.FED_FIRST["EB"] + ((tt // 72) // 17) * 18 + (tt % 72) // 4, tt_unit=((tt // 72) % 17) * 4 + (tt % 72) % 4,
                   unit_fed=rf.FED_FIRST["EB"] + ((tt // 72) // 17) * 18 + (tt % 72) // 4, unit_id=((tt // 72) % 17) * 4 + (tt % 72) % 4, unit_of=P["tt"])
    P = E["EE"]
    i = P["codes"] % sim.CODE
    side, ix, iy = i // (sim.NX_EE * sim.NX_EE), (i // sim.NX_EE) % sim.NX_EE, i % sim.NX_EE
    g = np.arange(24 * 24)
    phi = np.arctan2((g % 24) * 5 + 2.5 - sim.NX_EE / 2, (g // 24) * 5 + 2.5 - sim.NX_EE / 2)
    sector = np.clip(np.floor((phi + math.pi) / (2 * math.pi / 9)).astype(np.int64), 0, 8)
    rank = np.zeros(len(g), np.int64)
    for s in range(9):
        m = np.flatnonzero(sector == s)
        rank[m] = np.arange(len(m))
    base = np.array([rf.FED_FIRST["EE_minus"], rf.FED_FIRST["EE_plus"]])
    sc = P["sc"]
    tt = np.arange(P["ntt"])
    sc_all = np.arange(2 * 24 * 24)
    C["EE"] = dict(fed=base[side] + sector[sc % 576], unit=rank[sc % 576], strip=ix % 5, xt=iy % 5,
                   tt_fed=base[tt // (11 * 72)] + (tt % 72) // 8, tt_unit=((tt // 72) % 11) * 8 + (tt % 72) % 8,
                   unit_fed=base[sc_all // 576] + sector[sc_all % 576], unit_id=rank[sc_all % 576], unit_of=sc)
    return C


def _fields16(a) -> bytes:
    """Fields of 16 bits, four to a word of 64."""
    a = np.asarray(a, "<u2").ravel()
    if len(a) % 4:
        a = np.concatenate([a, np.zeros(4 - len(a) % 4, "<u2")])
    return a.tobytes()


def pack_ecal(D, E, C):
    out, stat = {}, dict(frames=0, towers=0, tp=0, flags=0)
    for name in ("EB", "EE"):
        P, K = E[name], C[name]
        w = np.flatnonzero(P["written"])
        samp = (D[f"{name}_gid"][w].astype(np.int64) << rf.ECAL_SAMPLE["gain"][0]) | D[f"{name}_adc"][w].astype(np.int64)
        rec = np.zeros((len(w), 4 * rf.ECAL_CRYSTAL_WORDS), "<u2")
        rec[:, 0] = K["strip"][w] | (K["xt"][w] << 4)
        rec[:, 1:11] = samp
        fed_w, unit_w = K["fed"][w], K["unit"][w]
        tp = P["count"].astype(np.int64) | (np.where(P["tt_high"], 3, np.where(P["tt_mid"], 1, 0)) << rf.ECAL_TP["flag"][0])
        flag = np.where(P["unit_full"], rf.ECAL_SR_FULL, rf.ECAL_SR_ZS)
        for fed in np.unique(K["tt_fed"]):
            tsel = np.flatnonzero(K["tt_fed"] == fed)
            tsel = tsel[np.argsort(K["tt_unit"][tsel])]
            usel = np.flatnonzero(K["unit_fed"] == fed)
            usel = usel[np.argsort(K["unit_id"][usel])]
            nu = int(K["unit_id"][usel].max()) + 1
            fl = np.zeros(nu, np.int64); fl[K["unit_id"][usel]] = flag[usel]
            nib = np.zeros(-(-nu // 16) * 16, np.uint64); nib[:nu] = fl
            srw = (nib.reshape(-1, 16) << (np.arange(16, dtype=np.uint64) * np.uint64(4))).sum(axis=1).astype("<u8")
            m = np.flatnonzero(fed_w == fed)
            m = m[np.lexsort((rec[m, 0], unit_w[m]))]
            units, cnt = np.unique(unit_w[m], return_counts=True)
            head = [len(tsel) | (nu << 16) | (len(units) << 32)] + [0] * (rf.ECAL_DCC_HEADER - 1)
            parts = [np.array(head, "<u8").tobytes(), ((0x6 << 60) | len(tsel)).to_bytes(8, "little"), _fields16(tp[tsel]), (0x6 << 60).to_bytes(8, "little"),
                     ((0x7 << 60) | nu).to_bytes(8, "little"), srw.tobytes()]
            j = 0
            for u, c in zip(units, cnt):
                parts.append(((0xC << 60) | int(u) | (10 << 8) | (int(c) << 16) | (rf.BX << 32) | (rf.LV1 << 44)).to_bytes(8, "little"))
                parts.append(rec[m[j:j + c]].tobytes())
                j += c
            out[int(fed)] = b"".join(parts)
            stat["frames"] += len(m); stat["towers"] += len(units); stat["tp"] += len(tsel); stat["flags"] += nu
    return out, stat


def unpack_ecal(payloads: dict):
    """Returns the frames as (fed, unit, strip, crystal, 10 samples of 14 bits), the primitives and the flags per FED."""
    fr, tps, flags = [], {}, {}
    for fed, b in payloads.items():
        h = int.from_bytes(b[:8], "little")
        ntt, nu, nblk = h & 0xFFFF, (h >> 16) & 0xFFFF, (h >> 32) & 0xFFFF
        p = 8 * rf.ECAL_DCC_HEADER + 8
        n = -(-ntt // 4) * 8
        tps[fed] = np.frombuffer(b[p:p + n], "<u2")[:ntt].astype(np.int64)
        p += n + 8 + 8
        n = -(-nu // 16) * 8
        words = np.frombuffer(b[p:p + n], "<u8")
        flags[fed] = ((words[:, None] >> (np.arange(16, dtype=np.uint64) * np.uint64(4))) & np.uint64(15)).ravel()[:nu].astype(np.int64)
        p += n
        for _ in range(nblk):
            th = int.from_bytes(b[p:p + 8], "little")
            unit, c = th & 0xFF, (th >> 16) & 0xFFFF
            p += 8
            rec = np.frombuffer(b[p:p + 24 * c], "<u2").reshape(c, 12).astype(np.int64)
            p += 24 * c
            fr.append(np.column_stack([np.full(c, fed), np.full(c, unit), rec[:, 0] & 15, rec[:, 0] >> 4, rec[:, 1:11]]))
    return (np.concatenate(fr) if fr else np.zeros((0, 14), np.int64)), tps, flags


# ------------------------------------------------------------------ preshower: one word of 64 bits per strip
def es_split(code):
    i = code % sim.CODE
    sp, a, b = i // (2048 * 64), (i // 64) % 2048, i % 64
    return rf.FED_FIRST["ES"] + sp * 10 + a // rf.ES_SLICE - 2, (a % rf.ES_SLICE) * 64 + b


def pack_es(D, keep):
    code = D["ES_code"][keep].astype(np.int64)
    adc = D["ES_adc"][keep].astype(np.int64)
    n_noise = int(D["ES_free_above_threshold"])
    if n_noise:                                                          # [ours] the noise strips of chapter 11 have a number and no address: they get a free one
        rng = np.random.default_rng(13)
        used, extra = set(D["ES_code"].tolist()), []
        while len(extra) < n_noise:
            c = int(sim.ES * sim.CODE + ((rng.integers(4) * 2048 + rng.integers(400, 1650)) * 64 + rng.integers(20, 44)))
            if c not in used:
                used.add(c); extra.append(c)
        code = np.concatenate([code, np.array(extra, np.int64)])
        a = np.full((n_noise, 3), int(rd.ES_PEDESTAL), np.int64)
        a[:, 1] += int(rd.ES_THR_ADC) + rng.geometric(0.5, n_noise) - 1
        adc = np.concatenate([adc, a])
    fed, sid = es_split(code)
    word = sid.astype(np.uint64) | (adc[:, 0].astype(np.uint64) << np.uint64(16)) | (adc[:, 1].astype(np.uint64) << np.uint64(32)) | (adc[:, 2].astype(np.uint64) << np.uint64(48))
    out = {}
    for f in range(rf.FED_FIRST["ES"], rf.FED_FIRST["ES"] + rf.ES_FEDS):
        m = np.flatnonzero(fed == f)
        m = m[np.argsort(sid[m])]
        head = np.zeros(rf.ES_DCC_HEADER, "<u8"); head[0] = len(m)
        out[f] = head.tobytes() + word[m].astype("<u8").tobytes()
    return out, dict(code=code, adc=adc)


def unpack_es(payloads: dict):
    code, adc = [], []
    for fed, b in payloads.items():
        n = int.from_bytes(b[:8], "little")
        w = np.frombuffer(b[8 * rf.ES_DCC_HEADER:8 * rf.ES_DCC_HEADER + 8 * n], "<u8")
        sid = (w & np.uint64(0xFFFF)).astype(np.int64)
        k = fed - rf.FED_FIRST["ES"]
        a = (k % 10 + 2) * rf.ES_SLICE + sid // 64
        code.append(sim.ES * sim.CODE + ((k // 10) * 2048 + a) * 64 + sid % 64)
        adc.append(np.stack([((w >> np.uint64(s)) & np.uint64(0xFFFF)).astype(np.int64) for s in (16, 32, 48)], axis=1))
    return np.concatenate(code), np.concatenate(adc)


# ------------------------------------------------------------------ HCAL: words of 16 bits, uHTR boards in uTCA crates
def hcal_cabling(D, L):
    """[ours] the board of every channel and of every trigger tower: a crate (FED) per 20 degrees of HB and HE, six for
    the HF, twelve boards per crate; the channels of a board numbered in the order of their code."""
    rows = {}
    for name in ("HB", "HE"):
        code = D[f"{name}_code"].astype(np.int64)
        i = code % sim.CODE
        ip, side = i % 72, i // (72 * 8 * 32)
        rows[name] = (code, rf.FED_FIRST["HBHE"] + ip // 4, (side * 2 + (name == "HE")) * 3 + ((ip % 4) * 3) // 4)
    code = D["HF_code"].astype(np.int64)
    i = code % sim.CODE
    rows["HF"] = (code, rf.FED_FIRST["HF"] + (i % 36) // 6, (i // (16 * 2 * 36)) * 6 + (i % 36) % 6)
    cab = {}
    for name, (code, fed, slot) in rows.items():
        board = fed * 16 + slot
        order = np.lexsort((code, board))
        chan = np.zeros(len(code), np.int64)
        b = board[order]
        firsts = np.r_[0, np.flatnonzero(np.diff(b)) + 1]
        chan[order] = np.arange(len(code)) - np.repeat(firsts, np.diff(np.r_[firsts, len(code)]))
        cab[name] = dict(code=code, board=board, chan=chan)
    tcode, tboard, tcount = [], [], []
    for name in ("HB", "HE", "HF"):
        ieta, iphi = L[f"tp_{name}_ieta"].astype(np.int64), L[f"tp_{name}_iphi"].astype(np.int64)
        side = (ieta > 0).astype(np.int64)
        if name == "HF":
            board = (rf.FED_FIRST["HF"] + iphi // 12) * 16 + side * 6 + (iphi % 12) // 2
        else:
            board = (rf.FED_FIRST["HBHE"] + iphi // 4) * 16 + (side * 2 + (name == "HE")) * 3 + ((iphi % 4) * 3) // 4
        tcode.append((side * 64 + np.abs(ieta)) * 72 + iphi); tboard.append(board); tcount.append(L[f"tp_{name}_count"].astype(np.int64))
    tcode, tboard, tcount = (np.concatenate(v) for v in (tcode, tboard, tcount))
    order = np.lexsort((tcode, tboard))
    tid = np.zeros(len(tcode), np.int64)
    b = tboard[order]
    firsts = np.r_[0, np.flatnonzero(np.diff(b)) + 1]
    tid[order] = np.arange(len(tcode)) - np.repeat(firsts, np.diff(np.r_[firsts, len(tcode)]))
    cab["TP"] = dict(code=tcode, board=tboard, chan=tid, count=tcount)
    return cab


def pack_hcal(D, H, cab):
    F = rf.HCAL_FLAVOR
    recs = {}                                                            # board -> list of arrays of 16-bit words

    def add(board, words):
        for bd in np.unique(board):
            recs.setdefault(int(bd), []).append(words[board == bd].ravel())
    soi11 = np.zeros(10, np.int64); soi11[rd.HCAL_SOI] = 1 << 14
    for name in ("HB", "HE"):
        K = cab[name]
        w = np.flatnonzero(H[name]["written"])
        w = w[np.lexsort((K["chan"][w], K["board"][w]))]
        words = np.zeros((len(w), 11), np.int64)
        words[:, 0] = 0x8000 | (F["QIE11"] << 12) | K["chan"][w]
        words[:, 1:] = D[f"{name}_qie"][w].astype(np.int64) | soi11[None, :]
        add(K["board"][w], words)
    K = cab["HF"]
    q = D["HF_qie"].astype(np.int64)
    w = np.lexsort((K["chan"], K["board"]))
    words = np.zeros((len(w), 1 + 2 * q.shape[1]), np.int64)
    words[:, 0] = 0x8000 | (F["QIE10"] << 12) | K["chan"][w]
    words[:, 1::2] = q[w]
    words[:, 1 + 2 * rd.HF_SOI] |= 1 << 14
    add(K["board"][w], words)
    K = cab["TP"]
    w = np.lexsort((K["chan"], K["board"]))
    words = np.stack([0x8000 | (F["TP"] << 12) | K["chan"][w], K["count"][w] | (1 << 14)], axis=1)
    add(K["board"][w], words)
    out = {}
    feds = list(range(rf.FED_FIRST["HBHE"], rf.FED_FIRST["HBHE"] + rf.HCAL_HBHE_FEDS)) + list(range(rf.FED_FIRST["HF"], rf.FED_FIRST["HF"] + rf.HCAL_HF_FEDS))
    for fed in feds:
        boards, sizes = [], []
        for slot in range(rf.HCAL_SLOTS):
            body = np.concatenate(recs.get(fed * 16 + slot, [np.zeros(0, np.int64)]))
            n = rf.HCAL_UHTR_HEADER + len(body) + rf.HCAL_UHTR_TRAILER
            pad = (-n) % 4
            n += pad
            head = [n & 0xFFFF, n >> 16, rf.LV1 & 0xFFFF, rf.LV1 >> 16, rf.BX, slot, 10, 1]
            check = int(body.sum()) & 0xFFFFFFFF
            blk = np.concatenate([np.array(head, np.int64), body, np.full(pad, 0xFFFF, np.int64), np.array([check & 0xFFFF, check >> 16], np.int64)]).astype("<u2")
            boards.append(blk.tobytes()); sizes.append(n // 4)
        amc = [(0x13 << 56) | rf.HCAL_SLOTS] + [s | (slot << 32) for slot, s in enumerate(sizes)]
        out[fed] = np.array(amc, "<u8").tobytes() + b"".join(boards) + (0).to_bytes(8, "little")
    return out


def unpack_hcal(payloads: dict):
    """Returns per flavour the list of (board, channel, samples)."""
    got = {1: [], 2: [], 4: []}
    for fed, b in payloads.items():
        amc = np.frombuffer(b[:8 * (1 + rf.HCAL_SLOTS)], "<u8")
        p = 8 * (1 + rf.HCAL_SLOTS)
        for k in range(rf.HCAL_SLOTS):
            n = int(amc[1 + k] & np.uint64(0xFFFFFF)) * 8
            w = np.frombuffer(b[p:p + n], "<u2").astype(np.int64)[rf.HCAL_UHTR_HEADER:-rf.HCAL_UHTR_TRAILER]
            p += n
            heads = np.flatnonzero(w & 0x8000)
            for i, h in enumerate(heads):
                fl = (w[h] >> 12) & 7
                if fl == rf.HCAL_FLAVOR["PAD"]:
                    continue
                end = heads[i + 1] if i + 1 < len(heads) else len(w)
                got[int(fl)].append((fed * 16 + k, int(w[h] & 0xFF), w[h + 1:end]))
    return got


# ------------------------------------------------------------------ the muon chambers
def csc_fed(chamber):
    ch, ring, st5 = chamber % 40, (chamber // 40) % 4, chamber // 160
    wide = (st5 % 5 > 1) & (ring == 1)
    return rf.FED_FIRST["CSC"] + (st5 // 5) * 18 + np.where(wide, ch, ch // 2) % 18


def pack_csc(D, M):
    C = M["C"]
    ks, kw = np.flatnonzero(M["keep_s"]), np.flatnonzero(M["keep_w"])
    key_s, adc_s = D["mu_CSC_key"][ks].astype(np.int64), D["mu_CSC_adc"][ks].astype(np.int64)
    ch_s, loc_s = C["ch_s"][ks], C["local"][C["lay_s"][ks]]
    key_w, word_w = D["mu_CSCwire_key"][kw].astype(np.int64), D["mu_CSCwire_word"][kw].astype(np.int64)
    ch_w, loc_w = C["ch_w"][kw], C["local"][C["lay_w"][kw]]
    chambers = np.unique(np.concatenate([ch_s, ch_w]))
    per_fed = {}
    stat = dict(chambers=int(len(chambers)), cfebs=0, strips_packed=0)
    T = adc_s.shape[1] if len(adc_s) else 8
    for c in chambers:
        ms, mw = np.flatnonzero(ch_s == c), np.flatnonzero(ch_w == c)
        nlay = int(max(loc_s[ms].max() if len(ms) else 0, loc_w[mw].max() if len(mw) else 0)) + 1
        nlay = max(nlay, rf.CSC_CFEB_LAYERS)
        strip, lay = key_s[ms] % 128, loc_s[ms]
        boards = np.unique(strip // rf.CSC_CFEB_STRIPS)
        words = [0x9C5C, int(c), nlay, len(boards), len(mw), 0, 0, 0]
        for i in mw:
            v = (int(loc_w[i]) << 24) | (int(key_w[i] % 256) << 16) | int(word_w[i])
            words += [v & 0xFFFF, v >> 16]
        for bd in boards:
            A = np.zeros((T, nlay, rf.CSC_CFEB_STRIPS), np.int64)
            m = ms[strip // rf.CSC_CFEB_STRIPS == bd]
            A[:, loc_s[m], key_s[m] % 128 % rf.CSC_CFEB_STRIPS] = adc_s[m].T
            words.append(0xCFE0 | int(bd))
            for t in range(T):
                words += A[t].ravel().tolist() + [0x7000 | t] * rf.CSC_CFEB_CONTROL
            stat["cfebs"] += 1; stat["strips_packed"] += nlay * rf.CSC_CFEB_STRIPS
        words += [0xF000 | k for k in range(rf.CSC_DMB_TRAILER)]
        per_fed.setdefault(int(csc_fed(c)), []).append(np.array(words, "<u2").tobytes())
    out = {}
    for fed in range(rf.FED_FIRST["CSC"], rf.FED_FIRST["CSC"] + 36):
        body = b"".join(per_fed.get(fed, []))
        body += b"\xff" * ((-len(body)) % 8)
        out[fed] = np.array([len(per_fed.get(fed, [])), 0, 0], "<u8").tobytes() + body + bytes(8 * rf.CSC_DDU_TRAILER)
    return out, stat


def unpack_csc(payloads: dict):
    strips, wires = [], []                                               # (chamber, local layer, strip, 8 samples); (chamber, local layer, wire group, word)
    for fed, b in payloads.items():
        nch = int.from_bytes(b[:8], "little")
        w = np.frombuffer(b[8 * rf.CSC_DDU_HEADER:len(b) - 8 * rf.CSC_DDU_TRAILER], "<u2").astype(np.int64)
        p = 0
        for _ in range(nch):
            if w[p] != 0x9C5C:
                raise ValueError("CSC chamber without its header")
            c, nlay, ncfeb, nw = (int(v) for v in w[p + 1:p + 5])
            p += rf.CSC_DMB_HEADER
            for _ in range(nw):
                v = int(w[p]) | (int(w[p + 1]) << 16)
                wires.append((c, v >> 24, (v >> 16) & 255, v & 0xFFFF)); p += 2
            for _ in range(ncfeb):
                bd = int(w[p] & 15); p += 1
                per = nlay * rf.CSC_CFEB_STRIPS + rf.CSC_CFEB_CONTROL
                A = w[p:p + 8 * per].reshape(8, per)[:, :nlay * rf.CSC_CFEB_STRIPS].reshape(8, nlay, rf.CSC_CFEB_STRIPS)
                p += 8 * per
                for la in range(nlay):
                    for s in range(rf.CSC_CFEB_STRIPS):
                        strips.append((c, la, bd * rf.CSC_CFEB_STRIPS + s, tuple(int(v) for v in A[:, la, s])))
            p += rf.CSC_DMB_TRAILER
    return strips, wires


def pack_small_muons(D, M):
    """DT, RPC and GEM. [ours] one word of 32 bits per drift-tube and RPC digi, a block of three words of 64 bits per
    GEM readout chip (VFAT): its number and one bit for each of its 128 strips."""
    out, cab = {}, {}
    key, tdc = D["mu_DT_key"].astype(np.int64), D["mu_DT_tdc"].astype(np.int64)
    u = np.unique(key)
    cab["DT"] = u
    wheel = ((key >> 22) & 7) - 2
    fed = rf.FED_FIRST["DT"] + np.where(wheel < 0, 0, np.where(wheel == 0, 1, 2))
    word = (np.searchsorted(u, key) << 14) | tdc
    for f in range(rf.FED_FIRST["DT"], rf.FED_FIRST["DT"] + 3):
        w = np.sort(word[fed == f]).astype("<u4")
        out[f] = (np.append(w, np.uint32(0xFFFFFFFF)) if len(w) % 2 else w).tobytes()
    kr = np.flatnonzero(M["keep_r"])
    key, bx = D["mu_RPC_key"][kr].astype(np.int64), D["mu_RPC_bx"][kr].astype(np.int64)
    u = np.unique(D["mu_RPC_key"].astype(np.int64))
    cab["RPC"] = u
    t = key >> 28
    fed = np.where((t >> 1) & 1, rf.FED_FIRST["RPC"], rf.FED_FIRST["RPC"] + 1 + (t & 1))
    word = (np.searchsorted(u, key) << 8) | ((bx + 8) << 4)
    nbx = D["mu_RPC_noise_bx"][M["keep_n"]].astype(np.int64)
    nword = ((0xFFFFF0 - np.arange(len(nbx))) << 8) | ((nbx + 8) << 4)       # a noise strip: a crossing and no address in the file of chapter 11
    for f in range(rf.FED_FIRST["RPC"], rf.FED_FIRST["RPC"] + 3):
        w = np.sort(np.concatenate([word[fed == f], nword if f == rf.FED_FIRST["RPC"] else np.zeros(0, np.int64)])).astype("<u4")
        out[f] = (np.append(w, np.uint32(0xFFFFFFFF)) if len(w) % 2 else w).tobytes()
    key = np.unique(D["mu_GEM_key"][M["keep_g"]].astype(np.int64))
    for side in (0, 1):
        k = key[(key >> 16) == side]
        blocks = []
        for v in np.unique(k >> 7):
            mask = 0
            for s in k[(k >> 7) == v] & 127:
                mask |= 1 << int(s)
            blocks.append(np.array([(0xE << 60) | int(v), mask & 0xFFFFFFFFFFFFFFFF, mask >> 64], "<u8").tobytes())
        out[rf.FED_FIRST["GEM"] + side] = b"".join(blocks)
    return out, cab, dict(dt=(D["mu_DT_key"].astype(np.int64), tdc), rpc=(key if False else D["mu_RPC_key"][kr].astype(np.int64), bx), rpc_noise=nbx, gem=key)


def unpack_small_muons(payloads: dict, cab):
    dt, rpc, rpc_noise, gem = [], [], [], []
    for fed, b in payloads.items():
        if rf.FED_RANGES["DT"][0] <= fed <= rf.FED_RANGES["DT"][1]:
            w = np.frombuffer(b, "<u4").astype(np.int64)
            w = w[w != 0xFFFFFFFF]
            dt += list(zip(cab["DT"][w >> 14].tolist(), (w & 0x3FFF).tolist()))
        elif rf.FED_RANGES["RPC"][0] <= fed <= rf.FED_RANGES["RPC"][1]:
            w = np.frombuffer(b, "<u4").astype(np.int64)
            w = w[w != 0xFFFFFFFF]
            idx, bx = w >> 8, ((w >> 4) & 15) - 8
            real = idx < len(cab["RPC"])
            rpc += list(zip(cab["RPC"][idx[real]].tolist(), bx[real].tolist())); rpc_noise += bx[~real].tolist()
        else:
            w = np.frombuffer(b, "<u8")
            for j in range(0, len(w), rf.GEM_VFAT_WORDS):
                v, mask = int(w[j]) & 0xFFFFFFF, int(w[j + 1]) | (int(w[j + 2]) << 64)
                gem += [(v << 7) | s for s in range(128) if (mask >> s) & 1]
    return dt, rpc, rpc_noise, gem


# ------------------------------------------------------------------ the record of the Level-1 trigger
def tower_words(L):
    et, e, h = (L[k].astype(np.int64) for k in ("tow", "ecal", "hcal"))
    zero = (e == 0) | (h == 0)
    le, lh = np.floor(np.log2(np.maximum(e, 1))).astype(np.int64), np.floor(np.log2(np.maximum(h, 1))).astype(np.int64)
    ratio = np.where(zero, 0, np.minimum(np.abs(le - lh), 7))
    return np.minimum(et, rl.TOWER_MAX) | (ratio << 9) | (zero.astype(np.int64) << 12) | ((e >= h).astype(np.int64) << 13)


SUMS = ("ETT", "ETTHF", "HTT", "HTTHF", "ETM", "ETMHF", "HTM", "HTMHF", "MBT0HFM", "MBT0HFP")


def pack_trigger(L, NL):
    out = {}
    tw = tower_words(L)
    for k, fed in enumerate((1354, 1356, 1358)):
        out[fed] = _fields16(tw[:, 24 * k:24 * k + 24])
    jets = [j for j in NL["jet_list"] if j["sent"]]
    words = [len(jets)] + [j["hw"] | ((j["mp"] + 64) << 12) | (j["iphi"] << 20) for j in jets] + [(k << 28) | NL["sums"][s]["hw"] for k, s in enumerate(SUMS)]
    out[rf.FED_FIRST["layer2"]] = np.array(words + [0] * (len(words) % 2), "<u4").tobytes()
    mus = []
    for c in NL["muons"]["candidates"]:
        mus.append(int(c["et"] / rl.MU_PT_LSB) | (c["quality"] << 9) | (int(c["charge"] > 0) << 13) | ((int(round(c["eta"] / 0.010875)) & 0xFFFF) << 16)
                   | ((int(round(c["phi"] / (2 * math.pi / 576))) % 576) << 32) | (c["index"] << 44))
    out[rf.FED_FIRST["uGMT"]] = np.array([len(mus)] + mus, "<u8").tobytes()
    bits = [0] * 8
    for f in NL["menu"]["fired"]:
        bits[f["index"] // 64] |= 1 << (f["index"] % 64)
    out[rf.FED_FIRST["uGT"]] = np.array(bits * 3 + [int(NL["menu"]["final_or"])], "<u8").tobytes()      # the bits before the prescales, after them, and final
    return out, dict(towers=tw, jets=[(j["hw"], j["mp"], j["iphi"]) for j in jets], fired=sorted(f["index"] for f in NL["menu"]["fired"]))


def unpack_trigger(payloads: dict):
    tw = np.concatenate([np.frombuffer(payloads[f], "<u2").astype(np.int64).reshape(80, 24) for f in (1354, 1356, 1358)], axis=1)
    w = np.frombuffer(payloads[rf.FED_FIRST["layer2"]], "<u4").astype(np.int64)
    jets = [(int(v & 0xFFF), int((v >> 12) & 0xFF) - 64, int((v >> 20) & 0xFF)) for v in w[1:1 + int(w[0])]]
    g = np.frombuffer(payloads[rf.FED_FIRST["uGT"]], "<u8")
    fired = [k * 64 + i for k in range(8) for i in range(64) if (int(g[16 + k]) >> i) & 1]
    return tw, jets, fired, bool(int(g[24])), int(np.frombuffer(payloads[rf.FED_FIRST["uGMT"]], "<u8")[0])


# ------------------------------------------------------------------ the whole raw event, and back
def digi2raw(D, L, NL, E, H, R):
    """Every packer in turn; returns the blocks (FED number -> bytes) and what each packer was given, for the round trip."""
    payload, given, cab = {}, {}, {}
    p, cab["pix"], given["pix"] = pack_pixels(D)
    payload.update(p)
    S = place_strips(D, R["keep_str"], R["noise_keep"])
    p, st_strip = pack_strips(S)
    payload.update(p); given["strips"] = S
    cab["ecal"] = ecal_cabling(E)
    p, st_ecal = pack_ecal(D, E, cab["ecal"])
    payload.update(p)
    p, given["es"] = pack_es(D, R["es_keep"])
    payload.update(p)
    cab["hcal"] = hcal_cabling(D, L)
    payload.update(pack_hcal(D, H, cab["hcal"]))
    p, st_csc = pack_csc(D, R["mu"])
    payload.update(p)
    p, cab["mu"], given["mu"] = pack_small_muons(D, R["mu"])
    payload.update(p)
    p, given["trigger"] = pack_trigger(L, NL)
    payload.update(p)
    blocks = {fed: envelope(fed, b) for fed, b in payload.items()}
    return blocks, cab, given, dict(strips=st_strip, ecal=st_ecal, csc=st_csc)


def raw2digi(blocks: dict, cab, D, L, E, H, R, given):
    """The unpackers, and the comparison with what was packed: the same channel and the same content."""
    pay, by = {}, {}
    for fed, blk in blocks.items():
        f, p, _ = open_envelope(blk)
        by.setdefault(rf.system_of(f), {})[f] = p
    rt = {}

    def same(name, packed, unpacked, n_packed, n_unpacked, note=""):
        rt[name] = dict(packed=int(n_packed), unpacked=int(n_unpacked), identical=bool(packed == unpacked), note=note)
    k, a = unpack_pixels(by["pixels"], cab["pix"])
    same("pixel digis", sorted(zip(D["pix_key"].tolist(), D["pix_adc"].tolist())), sorted(zip(k.tolist(), a.tolist())), len(D["pix_key"]), len(k))
    S = given["strips"]
    c, p_, a = unpack_strips(by["strips"])
    o = np.lexsort((p_, c))
    same("strip digis", (S["chan"].tolist(), S["pos"].tolist(), S["adc"].tolist()), (c[o].tolist(), p_[o].tolist(), a[o].tolist()), len(S["chan"]), len(c))
    fr, tps, flags = unpack_ecal(by["ECAL"])
    n_tp = n_fl = 0
    ok_tp = ok_fl = True
    packed, got = [], []
    for name in ("EB", "EE"):
        P, K = E[name], cab["ecal"][name]
        w = np.flatnonzero(P["written"])
        samp = (D[f"{name}_gid"][w].astype(np.int64) << 12) | D[f"{name}_adc"][w].astype(np.int64)
        packed += [tuple(r) for r in np.column_stack([K["fed"][w], K["unit"][w], K["strip"][w], K["xt"][w], samp]).tolist()]
        tp = P["count"].astype(np.int64)
        for fed in np.unique(K["tt_fed"]):
            sel = np.flatnonzero(K["tt_fed"] == fed)
            sel = sel[np.argsort(K["tt_unit"][sel])]
            ok_tp &= bool(np.array_equal(tps[int(fed)] & 0xFF, tp[sel])); n_tp += len(sel)
            us = np.flatnonzero(K["unit_fed"] == fed)
            ok_fl &= bool(np.array_equal(flags[int(fed)][K["unit_id"][us]] == rf.ECAL_SR_FULL, P["unit_full"][us])); n_fl += len(us)
    got = [tuple(r) for r in fr.tolist()]
    same("ECAL frames (EB, EE)", sorted(packed), sorted(got), len(packed), len(got))
    rt["ECAL trigger primitives"] = dict(packed=n_tp, unpacked=int(sum(len(v) for v in tps.values())), identical=ok_tp, note="")
    rt["ECAL selective-readout flags"] = dict(packed=n_fl, unpacked=n_fl, identical=ok_fl, note="")
    code, adc = unpack_es(by["ES"])
    same("preshower strips", sorted(zip(given["es"]["code"].tolist(), map(tuple, given["es"]["adc"].tolist()))), sorted(zip(code.tolist(), map(tuple, adc.tolist()))),
         len(given["es"]["code"]), len(code))
    got = unpack_hcal(by["HCAL"])
    Kc = cab["hcal"]
    packed11, n11 = [], 0
    for name in ("HB", "HE"):
        w = np.flatnonzero(H[name]["written"])
        packed11 += list(zip(Kc[name]["board"][w].tolist(), Kc[name]["chan"][w].tolist(), map(tuple, D[f"{name}_qie"][w].astype(int).tolist())))
    same("HB, HE frames", sorted(packed11), sorted((b, c_, tuple(int(v & 0xFF) for v in s)) for b, c_, s in got[1]), len(packed11), len(got[1]))
    same("HF frames", sorted(zip(Kc["HF"]["board"].tolist(), Kc["HF"]["chan"].tolist(), map(tuple, D["HF_qie"].astype(int).tolist()))),
         sorted((b, c_, tuple(int(v & 0xFF) for v in s[0::2])) for b, c_, s in got[2]), len(D["HF_qie"]), len(got[2]))
    same("HCAL trigger primitives", sorted(zip(Kc["TP"]["board"].tolist(), Kc["TP"]["chan"].tolist(), Kc["TP"]["count"].tolist())),
         sorted((b, c_, int(s[0] & 0xFF)) for b, c_, s in got[4]), len(Kc["TP"]["count"]), len(got[4]))
    M = R["mu"]
    C = M["C"]
    strips, wires = unpack_csc(by["CSC"])
    ks, kw = np.flatnonzero(M["keep_s"]), np.flatnonzero(M["keep_w"])
    ps = {(int(c), int(l), int(k % 128)): tuple(int(v) for v in a_) for c, l, k, a_ in zip(C["ch_s"][ks], C["local"][C["lay_s"][ks]], D["mu_CSC_key"][ks], D["mu_CSC_adc"][ks])}
    us = {(c, l, s): a_ for c, l, s, a_ in strips}
    extra = sum(1 for k_, a_ in us.items() if k_ not in ps and not any(a_))
    rt["CSC strip digis"] = dict(packed=len(ps), unpacked=len(us), identical=bool(all(us.get(k_) == a_ for k_, a_ in ps.items()) and len(us) - extra == len(ps)),
                                 note=f"{extra} more with zero samples: the other strips of the boards that were read" if extra else "")
    pw = sorted(zip(C["ch_w"][kw].tolist(), C["local"][C["lay_w"][kw]].tolist(), (D["mu_CSCwire_key"][kw] % 256).tolist(), D["mu_CSCwire_word"][kw].tolist()))
    same("CSC wire digis", pw, sorted(wires), len(pw), len(wires))
    dt, rpc, rpc_noise, gem = unpack_small_muons({**by.get("DT", {}), **by.get("RPC", {}), **by.get("GEM", {})}, cab["mu"])
    g = given["mu"]
    same("DT digis", sorted(zip(g["dt"][0].tolist(), g["dt"][1].tolist())), sorted(dt), len(g["dt"][0]), len(dt))
    same("RPC digis", (sorted(zip(g["rpc"][0].tolist(), g["rpc"][1].tolist())), sorted(g["rpc_noise"].tolist())), (sorted(rpc), sorted(rpc_noise)),
         len(g["rpc"][0]) + len(g["rpc_noise"]), len(rpc) + len(rpc_noise))
    same("GEM digis", sorted(g["gem"].tolist()), sorted(gem), len(g["gem"]), len(gem))
    tw, jets, fired, final_or, nmu = unpack_trigger(by["trigger"])
    T = given["trigger"]
    same("Level-1 towers", T["towers"].tolist(), tw.tolist(), T["towers"].size, tw.size)
    same("Level-1 jets", T["jets"], jets, len(T["jets"]), len(jets))
    same("Level-1 algorithm bits", T["fired"], fired, len(T["fired"]), len(fired), note=f"final OR {int(final_or)}")
    return rt


def raw_summary(blocks: dict, digis: dict):
    by = {}
    for fed, blk in blocks.items():
        s = by.setdefault(rf.system_of(fed), dict(feds=0, bytes=0, fed_list=[]))
        s["feds"] += 1; s["bytes"] += len(blk); s["fed_list"].append([int(fed), len(blk)])
    tot = sum(s["bytes"] for s in by.values())
    for name, s in by.items():
        s["kb"] = s["bytes"] / 1024.0; s["share"] = s["bytes"] / tot
        s["digis"] = int(digis.get(name, 0))
        s["bytes_per_digi"] = s["bytes"] / s["digis"] if s["digis"] else None
    sizes = sorted(([int(f), len(b)] for f, b in blocks.items()), key=lambda x: -x[1])
    return dict(feds=len(blocks), bytes=int(tot), kb=tot / 1024.0, by=by, largest=sizes[:10], smallest=sizes[-3:][::-1],
                envelope_bytes=int(16 * len(blocks)))


# ---------------------------------------------------------------------------------------------------- words of our jet, bit by bit
def example_words(D, E, H, R, cab, axis):
    """One channel of our jet from each kind of FED, as the bits it becomes in the raw event."""
    ex = {}
    eta0, phi0 = axis

    def near(eta, phi, mask):
        dphi = (phi - phi0 + math.pi) % (2 * math.pi) - math.pi
        d = (eta - eta0) ** 2 + dphi ** 2
        d = np.where(mask, d, 9e9)
        return int(np.argmin(d))
    for name in ("EB", "EE"):
        P = E[name]
        m = P["written"] & (P["E_in"][:, O_SIG] > 0)
        if not m.any():
            continue
        dphi = (P["phi"] - phi0 + math.pi) % (2 * math.pi) - math.pi
        inc = m & ((P["eta"] - eta0) ** 2 + dphi ** 2 < R_JET ** 2)
        if not inc.any():
            continue
        i = int(np.argmax(np.where(inc, P["E_in"][:, O_SIG], -1)))
        K = cab["ecal"][name]
        samp = [(int(g) << 12) | int(a) for g, a in zip(D[f"{name}_gid"][i], D[f"{name}_adc"][i])]
        ex.setdefault("crystal", dict(det=name, fed=int(K["fed"][i]), unit=int(K["unit"][i]), strip=int(K["strip"][i]), xtal=int(K["xt"][i]), adc=[int(a) for a in D[f"{name}_adc"][i]],
                                      gain=[int(g) for g in D[f"{name}_gid"][i]], bits=[rd.bits(s, 16) for s in samp], e_in=float(P["E_in"][i, O_SIG]),
                                      filter=float(P["a_zs"][i]), full=bool(P["full_cr"][i])))
    P = H["HB"] if abs(eta0) < 1.3 else H["HE"]
    name = "HB" if abs(eta0) < 1.3 else "HE"
    i = near(P["eta"], P["phi"], P["written"] & (P["E_in"][:, O_SIG] > 0.5))
    K = cab["hcal"][name]
    q = D[f"{name}_qie"][i].astype(int)
    ex["tile"] = dict(det=name, fed=int(K["board"][i] // 16), slot=int(K["board"][i] % 16), channel=int(K["chan"][i]), qie=q.tolist(), level=int(P["level"][i]),
                      header=rd.bits(0x8000 | (1 << 12) | int(K["chan"][i]), 16), bits=[rd.bits(int(v) | ((1 << 14) if k == rd.HCAL_SOI else 0), 16) for k, v in enumerate(q)],
                      e_in=float(P["E_in"][i, O_SIG]))
    S = R["placed"]
    key = S["key"]
    m = np.flatnonzero(key >= 0)
    link = np.zeros(len(D["str_key"]), np.int8)
    order = np.argsort(D["str_key"], kind="stable")
    pos = np.searchsorted(D["str_key"][order], key[m])
    src = order[np.clip(pos, 0, len(order) - 1)]
    e, p = np.arcsinh(D["str_z"][src] / np.maximum(np.hypot(D["str_x"][src], D["str_y"][src]), 1e-9)), np.arctan2(D["str_y"][src], D["str_x"][src])
    j = near(e, p, D["str_link"][src] == O_SIG)
    i0 = m[j]
    a = i0
    while a > 0 and S["chan"][a - 1] == S["chan"][i0] and S["pos"][a - 1] == S["pos"][a] - 1:
        a -= 1
    b = a
    while b + 1 < len(key) and S["chan"][b + 1] == S["chan"][i0] and S["pos"][b + 1] == S["pos"][b] + 1:
        b += 1
    ex["strip_cluster"] = dict(fed=int(rf.FED_FIRST["strips"] + S["chan"][i0] // rf.STRIP_CHANNELS_PER_FED), channel=int(S["chan"][i0] % rf.STRIP_CHANNELS_PER_FED),
                               first=int(S["pos"][a]), width=int(b - a + 1), adc=S["adc"][a:b + 1].tolist(),
                               bytes=[rd.bits(int(S["pos"][a]), 8), rd.bits(int(b - a + 1), 8)] + [rd.bits(int(v), 8) for v in S["adc"][a:b + 1]])
    G = R["pix_given"]
    roc_key, row, col = pix_split(G["key"])
    e, p = np.arcsinh(D["pix_z"] / np.maximum(np.hypot(D["pix_x"], D["pix_y"]), 1e-9)), np.arctan2(D["pix_y"], D["pix_x"])
    i = near(e, p, (D["pix_link"] == O_SIG) & (D["pix_det"] == sim.PXB) & (D["pix_lay"] == 1))
    j = int(np.flatnonzero(G["key"] == D["pix_key"][i])[0])
    w = int(G["word"][j])
    W = rf.PIX_WORD
    ex["pixel"] = dict(word=rd.bits(w, 32), link=(w >> W["link"][0]) & 63, roc=(w >> W["roc"][0]) & 31, dcol=(w >> W["dcol"][0]) & 31, pxid=(w >> W["pxid"][0]) & 255, adc=w & 255,
                       groups=[rd.bits((w >> W[k][0]) & ((1 << W[k][1]) - 1), W[k][1]) for k in ("link", "roc", "dcol", "pxid", "adc")])
    return ex


# ---------------------------------------------------------------------------------------------------- narration
def narrate(N, say, vv):
    ro, mu, raw, rt = N["readout"], N["readout"]["muon"], N.get("raw"), N.get("roundtrip")
    A = N["accept"]
    say(f"[0] the answer of the first checkpoint: {A['n_fired']} of {A['algorithms']} algorithms fire; the OR is {'yes' if A['final_or'] else 'no'}"
        + (f" (the largest Level-1 jet has {A['best_jet']:.1f} GeV)" if A.get("best_jet") else ""))
    if not A["final_or"]:
        say("    no accept: nothing is read out, the cells of the memories are overwritten")
        return
    say(f"    the yes reaches the front ends {rl.L1_LATENCY_BX} crossings after ours; each hands over what it kept: {N['input']['pixels']:,} pixel digis,"
        f" charge on {N['input']['strips_charged']:,} strips, {N['input']['calo_frames']:,} calorimeter frames, {N['input']['muon']:,} muon digis")
    say("")
    say("[1] the tracker")
    say(f"    pixels  {ro['pixels']['digis']:,}: cut in their chip (chapter 11), written as they are")
    s = ro["strips"]["all"]
    say(f"    strips  FED: above {rd.STRIP_HIGH:.0f} sigma, or above {rd.STRIP_LOW:.0f} sigma with a neighbour above {rd.STRIP_LOW:.0f}: {s['written']:,} of {s['strips']:,} strips written"
        f" ({s['five']:,} alone, {s['pair']:,} as neighbours, {s['noise']:,} of pure noise); family {s['by']['signal']:,}, in time {s['by']['intime']:,},"
        f" early {s['by']['early']:,}, late {s['by']['late']:,}")
    say("            written strips of earlier crossings: " + ", ".join(f"bx {b}: {n:,}" for b, n in sorted(s["early_by_bx"].items(), reverse=True) if n))
    say("")
    say("[2] the crystals: the selective readout")
    for nm in ("EB", "EE"):
        r = ro[nm]
        unit = "towers" if nm == "EB" else "supercrystals"
        say(f"    {nm}      {r['towers_high']} towers of high interest (>= {rd.ECAL_TT_HIGH:.0f} GeV), {r['towers_mid']} of medium (>= {rd.ECAL_TT_MID:.0f} GeV),"
            f" {r['towers_neighbour']} neighbours: {r['units_full']} {unit} read in full = {r['frames_full']} frames;"
            f" {r['frames_zs']} more pass the filter ({r['zs_adc']} counts = {r['zs_gev']:.3f} GeV): {r['frames']:,} of {r['cells']:,} frames written")
        say(f"            the family left {r['e_signal_in']:.2f} GeV in {r['n_signal_in']:,} crystals in its own crossing; the {r['n_signal_written']} written ones hold {r['e_written_signal_in']:.2f} GeV;"
            f" above 1 GeV: {r['signal_above']['1'][0]} of {r['signal_above']['1'][1]} written; {r['frames_no_signal']:,} written frames have nothing of the family")
    say("")
    say("[3] the preshower and the tiles")
    r = ro["ES"]
    say(f"    ES      {r['frames']:,} strips above {rd.ES_THR_ADC:.0f} counts ({r['noise']} of pure noise), of {r['hit']:,} with a deposit; of the family {r['e_signal_written_mev']:.1f} of {r['e_signal_in_mev']:.1f} MeV")
    for nm in ("HB", "HE"):
        r = ro[nm]
        say(f"    {nm}      {r['frames']:,} of {r['cells']:,} channels at or above their level (mean {r['level_mean']:.1f} codes); {r['frames_empty']} of them received nothing;"
            f" of the family {r['e_signal_written']:.1f} of {r['e_signal_in']:.1f} GeV are in written channels")
    say(f"    HF      {ro['HF']['frames']:,}: no threshold")
    say("")
    c = mu["csc"]
    say(f"[4] the muon chambers: read by their trigger{' (--mu-all: everything is written)' if mu['everything'] else ''}")
    say(f"    CSC     strips: {c['chambers_read']} of {c['chambers']} chambers have a stub within bx {rf.CSC_PRETRIGGER_BX[0]:+d}..{rf.CSC_PRETRIGGER_BX[1]:+d}: {mu['written']['CSC']:,} of {mu['held']['CSC']:,} digis;"
        f" wires: {c['wire_chambers_read']} of {c['wire_chambers']} chambers (bx {rf.CSC_ALCT_BX[0]:+d}..{rf.CSC_ALCT_BX[1]:+d}): {mu['written']['CSCwire']} of {mu['held']['CSCwire']}")
    say("            not written, by origin: " + ", ".join(f"{o} {n:,}" for o, n in c["dropped_by"].items() if n))
    say(f"    GEM     {mu['gem']['in_window']} of {mu['held']['GEM']} hits within bx {rf.GEM_BX[0]:+d}..{rf.GEM_BX[1]:+d}, written at bx 0: {mu['written']['GEM']} digis;"
        f"  RPC {mu['written']['RPC']} of {mu['held']['RPC']} (bx {rf.RPC_BX[0]:+d}..{rf.RPC_BX[1]:+d});  DT {mu['written']['DT']} of {mu['held']['DT']}")
    say(f"    muons   {mu['written_all']:,} of {mu['held_all']:,} digis")
    say("")
    say(f"    in all {ro['total']:,} digis are written, of {ro['held']:,} channels the front ends held")
    c = N["circle"]
    rr = c["rows"]
    say("")
    say(f"[5] what it costs: the circle of our jet (DeltaR < {R_JET}), in GeV of transverse momentum")
    say(f"    family {rr['pt_read'][0]:.2f}; + in-time crowd {rr['pt_read'][1]:.2f}; + early crossings {rr['pt_read'][2]:.2f}; + late {rr['pt_read'][3]:.2f};"
        f" with noise {rr['pt_frames']:.2f}; written {rr['pt_written']:.2f}")
    say(f"    ECAL {c['ecal']['written']} of {c['ecal']['cells']} crystals written, HCAL {c['hcal']['written']} of {c['hcal']['cells']} channels;"
        f" of the family {c['ecal']['et_lost_signal'] + c['hcal']['et_lost_signal']:.2f} GeV is in frames that are not written"
        f" ({c['ecal']['et_lost_signal']:.2f} in crystals, {c['hcal']['et_lost_signal']:.2f} in tiles)")
    if raw is None:
        return
    say("")
    say(f"[6] DIGI2RAW: {raw['feds']} FEDs, {raw['bytes']:,} bytes = {raw['kb']:.1f} kB; {raw['envelope_bytes']:,} of them are the headers and trailers of 64 bits")
    say("    subsystem             FEDs       bytes        kB   share   bytes per digi")
    for name in rf.SYSTEMS:
        if name in raw["by"]:
            s = raw["by"][name]
            say(f"    {rf.SYSTEM_NAME[name]:20s} {s['feds']:5d} {s['bytes']:11,d} {s['kb']:9.1f} {100 * s['share']:6.1f}%   "
                + (f"{s['bytes_per_digi']:.1f}  ({s['digis']:,} digis)" if s["bytes_per_digi"] else ""))
    st = N["pack"]["strips"]
    say(f"    strips: {st['clusters']:,} clusters in {st['channels_with_data']:,} of {st['channels']:,} channels (pairs of chips): {st['bytes_strips']:,} bytes of pulse heights,"
        f" {st['bytes_clusters']:,} of cluster headers, {st['bytes_channel_headers']:,} of channel headers, {st['bytes_fed_headers']:,} of FED headers")
    e = N["pack"]["ecal"]
    say(f"    ECAL: {e['frames']:,} frames of 24 bytes in {e['towers']} tower blocks; without the selective readout {N['raw_no_sr_bytes']:,} bytes more")
    if vv:
        say("    the largest blocks: " + ", ".join(f"FED {f} ({rf.SYSTEM_NAME[rf.system_of(f)]}) {n:,}" for f, n in raw["largest"][:5]))
        say("    the smallest: " + ", ".join(f"FED {f} ({rf.SYSTEM_NAME[rf.system_of(f)]}) {n}" for f, n in raw["smallest"]))
        x = N.get("words", {})
        if "pixel" in x:
            p = x["pixel"]
            say(f"    a pixel of the family in layer 1, 32 bits: {' '.join(p['groups'])}  (link {p['link']}, chip {p['roc']}, double column {p['dcol']}, pixel {p['pxid']}, ADC {p['adc']})")
        if "strip_cluster" in x:
            p = x["strip_cluster"]
            say(f"    a strip cluster of the family, FED {p['fed']} channel {p['channel']}: {' '.join(p['bytes'])}  (first strip {p['first']}, {p['width']} strips, ADC {p['adc']})")
        if "crystal" in x:
            p = x["crystal"]
            say(f"    the crystal of our jet with the most energy ({p['e_in']:.2f} GeV), FED {p['fed']}, tower {p['unit']}, strip {p['strip']}, crystal {p['xtal']}: samples {p['adc']}")
            say("       as 16 bits each (2 of gain, 12 of ADC): " + " ".join(p["bits"][:5]) + " ...")
        if "tile" in x:
            p = x["tile"]
            say(f"    a tile of our jet ({p['e_in']:.1f} GeV), FED {p['fed']}, board {p['slot']}, channel {p['channel']}: header {p['header']}, codes {p['qie']} (level {p['level']})")
    say("")
    say("[7] RAW2DIGI: the raw event read back from its file and unpacked")
    for name, r in rt.items():
        say(f"    {name:30s} {r['packed']:9,d} packed {r['unpacked']:9,d} unpacked   {'identical' if r['identical'] else 'DIFFERENT'}" + (f"   ({r['note']})" if r["note"] else ""))
    say(f"    {'every collection comes back' if N['roundtrip_ok'] else 'NOT every collection comes back'}: what the FEDs write, the second checkpoint receives; what they drop, nobody does")


def run(a):
    D = dict(np.load(a.digis, allow_pickle=False))
    L = dict(np.load(a.l1t, allow_pickle=False))
    NL = json.loads(a.l1json.read_text())
    axis = tuple(float(v) for v in D["axis"])
    G = NL["menu"]
    N = dict(axis=list(axis), sample=a.sample, options=dict(eb_zs=a.eb_zs, ee_zs=a.ee_zs, selective=not a.no_sr, mu_all=a.mu_all), input=NL["input"])
    best = max((j["hw"] * LSB for j in NL["jet_list"]), default=0.0)
    N["accept"] = dict(final_or=bool(G["final_or"]), n_fired=G["n_fired"], algorithms=G["algorithms"], best_jet=best, menu=G["menu"])
    N["true_jets"], N["jet_list"] = NL["true_jets"], NL["jet_list"]
    if not G["final_or"]:
        return N, None
    E = l1.ecal_primitives(D)
    for nm in ("EB", "EE"):
        if not np.array_equal(E[nm]["count"], L[f"{nm}_tt_count"]):
            raise SystemExit(f"the {nm} primitives of {a.l1t.name} are not those of {a.digis.name}: run standalone_L1T.py first")
        E[nm]["S"] = D[f"truth_{nm}_samples"].astype(float)          # GeV seen by the photodetector, by origin
    H = l1.hcal_cells(D)
    zs = {"EB": a.eb_zs, "EE": a.ee_zs}
    ro = {}
    ro["strips"], keep_str, noise_keep = readout_strips(D)
    ro.update(readout_ecal(E, zs, selective=not a.no_sr))
    rest, es_keep = readout_rest(D, H)
    ro.update(rest)
    ro["muon"], M = readout_muons(D, NL["muons"]["stubs"], everything=a.mu_all)
    n_mu = ro["muon"]["held_all"]
    ro["total"] = int(ro["pixels"]["digis"] + ro["strips"]["all"]["written"] + sum(ro[k]["frames"] for k in ("EB", "EE", "ES", "HB", "HE", "HF")) + ro["muon"]["written_all"])
    ro["tracker"] = int(ro["pixels"]["digis"] + ro["strips"]["all"]["written"])
    ro["held"] = int(N["input"]["pixels"] + sum(rd.STRIP_N.values()) + sum(N["input"]["frames"][k] for k in ("EB", "EE", "HB", "HE", "HF")) + ro["ES"]["hit"] + n_mu)
    N["readout"] = ro
    N["circle"] = jet_circle(E, H, axis)
    R = dict(D=D, E=E, H=H, keep_str=keep_str, noise_keep=noise_keep, es_keep=es_keep, mu=M)
    if a.no_raw:
        return N, R
    blocks, cab, given, N["pack"] = digi2raw(D, L, NL, E, H, R)
    R.update(placed=given["strips"], pix_given=given["pix"], blocks=blocks)
    mu = ro["muon"]["written"]
    digis = dict(strips=ro["strips"]["all"]["written"], pixels=ro["pixels"]["digis"], HCAL=ro["HB"]["frames"] + ro["HE"]["frames"] + ro["HF"]["frames"], ES=ro["ES"]["frames"],
                 ECAL=ro["EB"]["frames"] + ro["EE"]["frames"], CSC=mu["CSC"] + mu["CSCwire"], DT=mu["DT"], RPC=mu["RPC"], GEM=mu["GEM"])
    N["raw"] = raw_summary(blocks, digis)
    not_written = (ro["EB"]["cells"] - ro["EB"]["frames"]) + (ro["EE"]["cells"] - ro["EE"]["frames"])
    N["raw_no_sr_bytes"] = int(not_written * 8 * rf.ECAL_CRYSTAL_WORDS)
    path = a.raw
    write_raw(path, blocks)
    back = read_raw(path)
    N["raw"]["file_identical"] = bool(back == dict(sorted(blocks.items())))
    N["roundtrip"] = raw2digi(back, cab, D, L, E, H, R, given)
    N["roundtrip_ok"] = bool(all(r["identical"] for r in N["roundtrip"].values()))
    N["words"] = example_words(D, E, H, R, cab, axis)
    return N, R


def save(path: Path, N, R):
    E, H, M = R["E"], R["H"], R["mu"]
    d = dict(axis=np.array(N["axis"]), accept=np.array(True), str_written=R["keep_str"], ES_written=R["es_keep"])
    for nm, fk in R["noise_keep"].items():
        d[f"free_{nm}_written"] = fk
    for nm in ("EB", "EE"):
        d[f"{nm}_written"] = E[nm]["written"]; d[f"{nm}_full"] = E[nm]["full_cr"]; d[f"{nm}_tt_full"] = E[nm]["full_tt"]
        d[f"{nm}_e_read"] = E[nm]["e_read"].astype(np.float32); d[f"{nm}_filter"] = E[nm]["a_zs"].astype(np.float32)
    for nm in ("HB", "HE"):
        d[f"{nm}_written"] = H[nm]["written"]
    d["mu_CSC_written"] = M["keep_s"]; d["mu_CSCwire_written"] = M["keep_w"]; d["mu_GEM_written"] = M["keep_g"]; d["mu_RPC_written"] = M["keep_r"]
    np.savez_compressed(path, **d)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", default="mixed", help="signal, intime or mixed: which digi file of chapter 11 (default mixed)")
    ap.add_argument("--digis", type=Path, help="the digi file, if not ../../DIGI/digis_<sample>.npz")
    ap.add_argument("--l1t", type=Path, help="the file of chapter 12, if not ../../L1T/l1t_<sample>.npz")
    ap.add_argument("--eb-zs", type=float, default=rd.ECAL_ZS_ADC["EB"], help="barrel threshold of the six-weight filter in counts (default 9.5; 2024: 6.5)")
    ap.add_argument("--ee-zs", type=float, default=rd.ECAL_ZS_ADC["EE"], help="endcap threshold in counts (default 6.0)")
    ap.add_argument("--no-sr", action="store_true", help="no selective readout: every crystal is written")
    ap.add_argument("--mu-all", action="store_true", help="every muon digi is written, whatever the trigger saw")
    ap.add_argument("--no-raw", action="store_true", help="stop after the zero suppression: no packing")
    ap.add_argument("--tag", default="", help="suffix of the output files")
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("-v", "--verbose", action="count", default=0)
    ap.add_argument("--log", type=Path, help="write the narration to this file")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    if a.digis is None:
        a.digis = HERE.parent.parent / "DIGI" / f"digis_{a.sample}.npz"
    if a.l1t is None:
        a.l1t = HERE.parent.parent / "L1T" / f"l1t_{a.sample}.npz"
    a.l1json = rf.L1TDIR / f"standalone_L1T_{a.sample}.json"
    tag = a.tag
    if a.eb_zs != rd.ECAL_ZS_ADC["EB"]:
        tag += f"_ebzs{a.eb_zs:g}"
    if a.ee_zs != rd.ECAL_ZS_ADC["EE"]:
        tag += f"_eezs{a.ee_zs:g}"
    for flag, s in ((a.no_sr, "_nosr"), (a.mu_all, "_muall")):
        if flag:
            tag += s
    name = f"{a.sample}{tag}"
    a.raw = HERE.parent / f"raw_{name}.dat"
    t0 = time.time()
    N, R = run(a)
    lines = []
    if a.verbose:
        narrate(N, lines.append, a.verbose > 1)
    (HERE / f"standalone_FED_{name}.json").write_text(json.dumps(l1.to_jsonable(N), indent=1))
    lines.append("")
    if R is None:
        lines.append(f"{name}: not accepted, nothing written  [{time.time() - t0:.1f} s]")
    else:
        if not a.no_save:
            save(HERE.parent / f"fed_{name}.npz", N, R)
        ro = N["readout"]
        lines.append(f"{name}: {ro['total']:,} digis written of {ro['held']:,} channels held; the circle of our jet {N['circle']['rows']['pt_frames']:.2f} -> {N['circle']['rows']['pt_written']:.2f} GeV"
                     + (f"; raw event {N['raw']['feds']} FEDs, {N['raw']['kb']:.1f} kB, round trip {'identical' if N['roundtrip_ok'] else 'DIFFERENT'}" if "raw" in N else "")
                     + f"  [{time.time() - t0:.1f} s]")
    text = "\n".join(lines)
    if a.log:
        a.log.write_text(text + "\n")
    if not a.quiet:
        print(text)


if __name__ == "__main__":
    main()
