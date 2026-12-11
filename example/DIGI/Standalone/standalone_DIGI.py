#!/usr/bin/env python3
"""Chapter 11 of JitJet: the simulated hits become what the electronics write.

Input: the three hit files of chapter 10, all three from Geant4 (../../SIM/simhits_signal.npz, simhits_intime.npz,
simhits_oot.npz): the family, the 63 collisions of its own bunch crossing and the 897 collisions of the fifteen
crossings around it. This script is the DIGI step of CMSSW in NumPy, one digitiser per subdetector, each a port of
the algorithm of the release with the parameters of release_DIGI.py:

  pixels   charge = energy loss / 3.61 eV, drifted with the Lorentz angle and diffusion, shared among pixels of
           100 x 150 um2; accepted within +-12.5 ns; noise, smeared threshold, 8-bit count.
  strips   the same charge, shared among strips and their neighbours (cross-talk), weighted with the APV25 pulse in
           deconvolution mode at the arrival time; noise on every strip. No cut: the chips hold every strip.
  ECAL     photoelectrons (Poisson), the light a crystal still gives, the pulse sampled ten times 25 ns apart with
           the peak in sample 6, correlated noise, pedestal, 12 bits and three gains: a frame for every crystal.
           Preshower: three samples.
  HCAL     HB, HE: photoelectrons in a SiPM (Poisson, dark counts, cross-talk), the pulse of shape 206 integrated in
           ten slices of 25 ns, the non-linear 8-bit code of the QIE11: a frame for every channel.
           HF: photomultipliers, three slices, QIE10.

  muons    DT: the drift time to the wire as a TDC count; CSC: the charge induced on the cathode strips, eight
           samples 50 ns apart on 12 bits, read board by board, and the time bin of each wire group; RPC and GEM: a
           strip and a bunch crossing. Short ports on ideal chambers (the family leaves 82 hits there, the crowd 1320).

The script stops where the front ends stop: every channel has its numbers and they wait in a memory for the answer
of the first checkpoint. Only the pixels have already cut, in their readout chip. The message of the calorimeters to
the checkpoint (the trigger primitives), its answer, and what the electronics behind the wall then write (the rule
of the strip FED, the selective readout of the crystals, the zero suppression of the tiles) are chapter 12:
../../L1T/Standalone/standalone_L1T.py reads the file this script writes.

The HO is not digitised.

The mixing is the addition of chapter 10 (a hit of bunch crossing bx is shifted by 25 ns x bx). Because it is a
simulation, the script can do what no detector can: it keeps the samples of every channel apart by origin (family,
in-time crowd, early crossings, late crossings) until the noise is added, and so it can say what the electronics
read back of each.

  python3 standalone_DIGI.py                    # the family with its crowd, sixteen crossings (two minutes)
  python3 standalone_DIGI.py --mix none         # the family alone
  python3 standalone_DIGI.py --mix intime       # the family and the collisions of its own crossing
  python3 standalone_DIGI.py --bx -3 3          # the crossings -3..+3 only (the Phase-2 window of the release)
  python3 standalone_DIGI.py --no-noise         # no noise, no dark counts
  python3 standalone_DIGI.py --no-ageing        # crystals as transparent as on the first day
  python3 standalone_DIGI.py -v                 # learning mode: narrates every digitiser with the numbers of the event
  python3 standalone_DIGI.py -vv                # ... and prints the frames of the hottest channels of our jet

Output: ../digis_<sample>.npz (what the front ends hold) and standalone_DIGI_<sample>.json (every number), with <sample> = signal,
intime or mixed; the log with --log. A run with --bx, --no-noise, --no-ageing or another --seed adds a suffix to
<sample>, so that it never overwrites the files of the record.
Dependencies: numpy; ../../SIM/Standalone/standalone_SIM.py for the cell codes.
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
SIMDIR = HERE.parent.parent / "SIM" / "Standalone"
sys.path.insert(0, str(SIMDIR))
import standalone_SIM as sim          # noqa: E402  the cell codes and positions of chapter 10
import release_DIGI as rel            # noqa: E402

ORIGINS = ["signal", "early", "intime", "late"]
O_SIG, O_EARLY, O_IN, O_LATE, O_NOISE = 0, 1, 2, 3, 4
LINKS = ORIGINS + ["noise"]
R_JET = 0.4
N_SEG = 10                                    # chargeDivisionsPerStrip / per pixel
STRIP_DIFF = 0.0006                           # cm of diffusion after 300 um of drift
E_PER_UM_MIN = 194.0                          # eV per um: half the mean loss of a minimum-ionising particle in silicon
K_SUB = 0.15                                  # cm: sensors of one layer sit at several radii; this keeps them apart


def origin_of_bx(bx):
    return np.where(bx < 0, O_EARLY, np.where(bx > 0, O_LATE, O_IN)).astype(np.int8)


def charge_sign(pid):
    a = np.abs(pid)
    s = np.sign(pid).astype(float)
    q = np.zeros(len(pid))
    m = np.isin(a, (11, 13, 15)); q[m] = -s[m]
    m = np.isin(a, (211, 321, 2212, 3222, 411, 431, 521, 4122)); q[m] = s[m]
    m = np.isin(a, (3112, 3312, 3334)); q[m] = -s[m]
    q[a > 1000000000] = 1.0
    return q


# ---------------------------------------------------------------------------------------------------- the mixing
def load(folder: Path, mix: str, bx_lo: int, bx_hi: int) -> dict:
    """The hits the digitisers see: tracker hits and calorimeter deposits with absolute time and origin."""
    sg = dict(np.load(folder / "simhits_signal.npz", allow_pickle=False))
    parts = [("signal", sg)]
    if mix in ("intime", "all"):
        parts.append(("intime", dict(np.load(folder / "simhits_intime.npz", allow_pickle=False))))
    if mix == "all":
        parts.append(("oot", dict(np.load(folder / "simhits_oot.npz", allow_pickle=False))))
    T = {k: [] for k in ("det", "lay", "x", "y", "z", "t", "de", "p", "pid", "bx", "origin")}
    C = {k: [] for k in ("code", "e", "t", "bx", "origin")}
    U = {k: [] for k in ("det", "lay", "x", "y", "z", "t", "de", "p", "pid", "bx", "origin")}
    ncol = {b: 0 for b in range(bx_lo, bx_hi + 1)}
    for name, d in parts:
        n = len(d["trk_det"])
        bx = np.zeros(n, np.int8) if name == "signal" else d["trk_bx"]
        keep = (bx >= bx_lo) & (bx <= bx_hi)
        for k in ("det", "lay", "x", "y", "z", "de", "p", "pid"):
            T[k].append(d[f"trk_{k}"][keep])
        T["t"].append((d["trk_t"] + rel.BX_NS * bx)[keep])
        T["bx"].append(bx[keep])
        T["origin"].append(np.zeros(n, np.int8)[keep] if name == "signal" else origin_of_bx(bx)[keep])
        n = len(d["mu_det"])
        bx = np.zeros(n, np.int8) if name == "signal" else d["mu_bx"]
        keep = (bx >= bx_lo) & (bx <= bx_hi)
        for k in ("det", "lay", "x", "y", "z", "de", "p", "pid"):
            U[k].append(d[f"mu_{k}"][keep])
        U["t"].append((d["mu_t"] + rel.BX_NS * bx)[keep])
        U["bx"].append(bx[keep])
        U["origin"].append(np.zeros(n, np.int8)[keep] if name == "signal" else origin_of_bx(bx)[keep])
        n = len(d["cal_code"])
        bx = np.zeros(n, np.int8) if name == "signal" else d["cal_bx"]
        keep = (bx >= bx_lo) & (bx <= bx_hi)
        C["code"].append(d["cal_code"][keep]); C["e"].append(d["cal_e"][keep].astype(float))
        C["t"].append((d["cal_t"] + rel.BX_NS * bx)[keep]); C["bx"].append(bx[keep])
        C["origin"].append(np.zeros(n, np.int8)[keep] if name == "signal" else origin_of_bx(bx)[keep])
        if name != "signal":
            for b in d["col_bx"]:
                if bx_lo <= int(b) <= bx_hi:
                    ncol[int(b)] += 1
    T = {k: np.concatenate(v) for k, v in T.items()}
    C = {k: np.concatenate(v) for k, v in C.items()}
    U = {k: np.concatenate(v) for k, v in U.items()}
    return dict(trk=T, cal=C, mu=U, ncol=ncol, prim_jet0=sg["prim_jet0"])


# ---------------------------------------------------------------------------------------------------- the tracker
def tracker_local(T, m, rng):
    """For the hits m: radius, azimuth, and the tangent of the track to the normal of the sensor along the measuring
    direction (u) and along the other one (v). A particle that comes from the beam line has turned its azimuth by
    asin(r / 2R) at radius r (chapter 10) and has the polar angle of its position. A particle whose momentum does
    not let it come from the beam line (r > 1.9 R: a delta ray, a conversion electron, a looper on its way back) can
    cross at any angle: its direction is drawn from an isotropic flux."""
    x, y, z = T["x"][m].astype(float), T["y"][m].astype(float), T["z"][m].astype(float)
    r = np.hypot(x, y)
    rho = np.sqrt(r * r + z * z)
    pt = np.maximum(T["p"][m].astype(float) * r / rho, 1e-6)
    R = pt / (0.003 * rel.B_TESLA)
    s0 = r / (2.0 * R)
    soft = s0 > 0.95
    sa = np.clip(s0, 0.0, 0.95) * -charge_sign(T["pid"][m])
    barrel = np.isin(T["det"][m], (sim.PXB, sim.TIB, sim.TOB))
    ca = np.sqrt(1.0 - sa * sa)
    tu = np.where(barrel, sa / ca, r / np.maximum(np.abs(z), 1e-6) * sa)
    tv = np.where(barrel, z / np.maximum(r, 1e-6) / ca, r / np.maximum(np.abs(z), 1e-6) * ca)
    c = np.sqrt(rng.random(len(m)))                                    # isotropic flux through a plane: cos(theta) = sqrt(u)
    tt = np.sqrt(1.0 - c * c) / np.maximum(c, 0.05)
    psi = 2.0 * math.pi * rng.random(len(m))
    tu = np.where(soft, tt * np.cos(psi), tu)
    tv = np.where(soft, tt * np.sin(psi), tv)
    return x, y, z, r, np.arctan2(y, x), np.clip(tu, -20, 20), np.clip(tv, -20, 20), barrel, soft


def cap_path(tu, tv, de_gev, thick):
    """A path cannot be longer than the energy it left allows. The angle above is right for a stiff particle from the
    collision; a soft secondary (a delta ray, a looper, a Compton electron: two thirds of the hits) crosses at an
    angle nobody knows. Its path is limited to the energy loss divided by half the mean loss of a minimum-ionising
    particle, 194 eV per um; if that is less than the thickness, the charge is left as a column under the hit."""
    l_max = de_gev * 1e9 / E_PER_UM_MIN * 1e-4                         # cm
    lt = thick * np.sqrt(tu * tu + tv * tv)
    s = np.sqrt(np.maximum(l_max * l_max - thick * thick, 0.0)) / np.maximum(lt, 1e-12)
    s = np.minimum(s, 1.0)
    return tu * s, tv * s


def channel_key(det, lay, side, k, iv, iu):
    return ((((det.astype(np.int64) * 16 + lay) * 2 + side) * 2048 + k) * 65536 + (iv + 32768)) * 131072 + (iu + 65536)


NCAT = 17                                     # 0: the family; 1..16: the crowd of bunch crossing -12..+3
CAT_ORIGIN = np.array([O_SIG] + [O_EARLY] * 12 + [O_IN] + [O_LATE] * 3)


def category(T, m):
    return np.where(T["origin"][m] == O_SIG, 0, T["bx"][m].astype(np.int64) + 13)


def by_origin(Qc):
    """Charges per category (family, crowd of each bunch crossing) summed to the four origins."""
    Q = np.zeros((len(Qc), 4))
    for c in range(NCAT):
        Q[:, CAT_ORIGIN[c]] += Qc[:, c]
    return Q


def accumulate(key, q, cat, hit):
    """Sum the charges per channel, apart by category; the first hit of each channel is kept for the display."""
    uk, first, inv = np.unique(key, return_index=True, return_inverse=True)
    Q = np.zeros((len(uk), NCAT))
    for c in np.unique(cat):
        mo = cat == c
        Q[:, c] = np.bincount(inv[mo], weights=q[mo], minlength=len(uk))
    return uk, Q, hit[first]


def early_late_by_bx(Qc, sel, early=True):
    """For the channels sel, the early (or late) bunch crossing that gave most of the charge."""
    if not sel.any():
        return {}
    cols = np.arange(1, 13) if early else np.arange(14, 17)
    c = cols[np.argmax(np.abs(Qc[sel][:, cols]), axis=1)] - 13
    return {int(b): int(n) for b, n in zip(*np.unique(c, return_counts=True))}


def digitise_pixels(T, rng, noise=True, say=None):
    det = T["det"]
    res = {}
    out = dict(key=[], adc=[], link=[], hit=[])
    for name, d in (("PXB", sim.PXB), ("PXF", sim.PXF)):
        m0 = np.flatnonzero(det == d)
        rr = np.sqrt(T["x"][m0].astype(float) ** 2 + T["y"][m0].astype(float) ** 2 + T["z"][m0].astype(float) ** 2)
        dt = T["t"][m0] - rr / rel.C_CM_NS
        win = (dt > rel.PIX_TOF[0]) & (dt < rel.PIX_TOF[1])
        offered = np.bincount(T["origin"][m0], minlength=4)
        m = m0[win]
        x, y, z, r, phi, tu, tv, barrel, soft = tracker_local(T, m, rng)
        lay = T["lay"][m].astype(np.int64)
        n = len(m)
        f = (np.arange(N_SEG) + 0.5) / N_SEG                                   # depth of each piece of the path
        thick = rel.PIX_THICK
        if d == sim.PXF:
            tu = tu + math.tan(rel.FPIX_TILT)                                  # the blades are turned by 20 degrees
        tu, tv = cap_path(tu, tv, T["de"][m].astype(float), thick)
        drift = (1.0 - f)[None, :] * thick                                     # distance to the readout side
        if d == sim.PXB:
            tla = np.array([0.0] + [rel.PIX_TANLA[i] for i in (1, 2, 3, 4)])[np.clip(lay, 0, 4)] * rel.B_TESLA
        else:
            tla = np.full(n, rel.PIX_TANLA["FPix"] * rel.B_TESLA * math.sin(rel.FPIX_TILT))
        sig = rel.PIX_SIGMA0 * np.sqrt(drift / rel.PIX_DIST300)
        du = (f - 0.5)[None, :] * thick * tu[:, None] + tla[:, None] * drift + sig * rng.standard_normal((n, N_SEG))
        dv = (f - 0.5)[None, :] * thick * tv[:, None] + sig * rng.standard_normal((n, N_SEG))
        u0 = r * phi
        v0 = z if d == sim.PXB else r
        iu = np.floor((u0[:, None] + du) / rel.PIX_PITCH[0]).astype(np.int64)
        iv = np.floor((v0[:, None] + dv) / rel.PIX_PITCH[1]).astype(np.int64)
        k = np.floor((r if d == sim.PXB else np.abs(z)) / K_SUB).astype(np.int64)
        side = (z > 0).astype(np.int64)
        key = channel_key(np.full(n, d)[:, None], lay[:, None], side[:, None], k[:, None], iv, iu).ravel()
        q = np.repeat(T["de"][m].astype(float) * 1e9 / rel.EV_PER_PAIR / N_SEG, N_SEG)
        uk, Qc, hit = accumulate(key, q, np.repeat(category(T, m), N_SEG), np.repeat(m, N_SEG))
        Q = by_origin(Qc)
        qtot = Q.sum(axis=1)
        if noise:
            qtot = qtot + rel.PIX_NOISE * rng.standard_normal(len(uk))
        layk = (uk // (131072 * 65536 * 2048 * 2)) % 16
        l1 = (d == sim.PXB) & (layk == 1)
        thr0 = np.where(l1, rel.PIX_THR["L1"], rel.PIX_THR["BPix"])
        smear = rel.PIX_THR_SMEAR["FPix"] if d == sim.PXF else rel.PIX_THR_SMEAR["BPix"]
        thr = thr0 + (smear * rng.standard_normal(len(uk)) if noise else 0.0)
        keep = qtot >= thr
        adc = np.where(l1, rel.pixel_adc(qtot, "L1"), rel.pixel_adc(qtot, "BPix"))
        link = np.argmax(Q, axis=1)
        nlink = np.bincount(link[keep], minlength=4)
        # how many pixels one hit lights: digis of the family per accepted hit of the family
        sig_hits = int((T["origin"][m] == O_SIG).sum())
        res[name] = dict(offered={o: int(offered[i]) for i, o in enumerate(ORIGINS)}, offered_all=int(len(m0)),
                         in_window={o: int((T["origin"][m] == i).sum()) for i, o in enumerate(ORIGINS)}, in_window_all=int(n),
                         digis=int(keep.sum()), link={o: int(nlink[i]) for i, o in enumerate(ORIGINS)}, noise=0,
                         below_threshold=int((~keep).sum()), soft_hits=int(soft.sum()),
                         per_hit_signal=float(nlink[O_SIG] / max(sig_hits, 1)),
                         adc_median_signal=float(np.median(adc[keep & (link == O_SIG)])) if (keep & (link == O_SIG)).any() else 0.0,
                         adc_quartiles_signal=[float(v) for v in np.percentile(adc[keep & (link == O_SIG)], (25, 75))] if (keep & (link == O_SIG)).any() else [0, 0],
                         saturated_signal=int((adc[keep & (link == O_SIG)] >= 255).sum()),
                         charge_per_um_median=float(np.median(T["de"][m][T["origin"][m] == O_SIG] * 1e9 / rel.EV_PER_PAIR
                                                              / (thick * 1e4 * np.sqrt(1 + tu ** 2 + tv ** 2)[T["origin"][m] == O_SIG]))) if sig_hits else 0.0,
                         early_by_bx=early_late_by_bx(Qc, keep & (link == O_EARLY)))
        out["key"].append(uk[keep]); out["adc"].append(adc[keep]); out["link"].append(link[keep].astype(np.int8)); out["hit"].append(hit[keep])
    D = {k: np.concatenate(v) for k, v in out.items()}
    return D, res


def strip_rows(T, m, name, d, rng):
    """Strip index along the measuring direction and row index (the strip a hit would be on if it had no width)."""
    x, y, z, r, phi, tu, tv, barrel, soft = tracker_local(T, m, rng)
    lay = T["lay"][m].astype(np.int64)
    if name in ("TIB", "TOB"):
        pitch = np.array([rel.STRIP_PITCH.get((name, i), 0.012) for i in range(10)])[np.clip(lay, 0, 9)]
        thick = np.full(len(m), rel.STRIP_THICK[name])
        row = np.floor(z / rel.STRIP_LENGTH[name]).astype(np.int64)
        u0 = r * phi
        k = np.floor(r / K_SUB).astype(np.int64)
        scale = np.ones(len(m))
    else:
        L = rel.STRIP_LENGTH[name]
        row = np.floor(r / L).astype(np.int64)
        rring = (row + 0.5) * L
        pitch = np.full(len(m), rel.STRIP_PITCH[name])
        thick = np.where((name == "TEC") & (r > 60.0), rel.STRIP_THICK["TEC_out"], rel.STRIP_THICK["TEC_in"] if name == "TEC" else rel.STRIP_THICK["TID"])
        u0 = rring * phi                                   # radial strips: the same azimuth is the same strip at every radius
        k = np.floor(np.abs(z) / K_SUB).astype(np.int64)
        scale = rring / np.maximum(r, 1e-6)
    tu, tv = cap_path(tu, tv, T["de"][m].astype(float), thick)
    return dict(lay=lay, pitch=pitch, thick=thick, row=row, u0=u0, k=k, scale=scale, tu=tu, side=(z > 0).astype(np.int64), soft=soft)


def clear_strips(a, sigma):
    """Not a cut of the detector: the strips that stand five times above their noise, the ones a display shows.
    What is written is decided behind the wall, by the FED, after the first checkpoint has said yes (chapter 12)."""
    return a >= rel.STRIP_HIGH * sigma


def digitise_strips(T, rng, noise=True, say=None):
    """The strips as the APV25 chips hold them in their pipelines: for every strip that received charge the height of
    its deconvoluted pulse, noise included, in the counts the FED will measure (247 electrons each). Nothing is cut
    here. Of the nine million strips nobody crossed, only those above twice their noise are kept in the file, since
    no rule of the FED can write the others."""
    det = T["det"]
    res = {}
    out = dict(key=[], amp=[], link=[], hit=[], det=[], ebx=[], lbx=[])
    cand = {}
    for name, d in (("TIB", sim.TIB), ("TID", sim.TID), ("TOB", sim.TOB), ("TEC", sim.TEC)):
        m0 = np.flatnonzero(det == d)
        rr = np.sqrt(T["x"][m0].astype(float) ** 2 + T["y"][m0].astype(float) ** 2 + T["z"][m0].astype(float) ** 2)
        dt = T["t"][m0] - rr / rel.C_CM_NS
        win = np.abs(dt) < rel.STRIP_TOF_CUT
        offered = np.bincount(T["origin"][m0], minlength=4)
        m = m0[win]
        w = rel.apv_deco(-dt[win])                          # a hit that arrives early is read after its peak
        g = strip_rows(T, m, name, d, rng)
        n = len(m)
        f = (np.arange(N_SEG) + 0.5) / N_SEG
        drift = (1.0 - f)[None, :] * g["thick"][:, None]
        tla = rel.STRIP_TANLA[name]
        sig = STRIP_DIFF * np.sqrt(drift / 0.03)
        du = ((f - 0.5)[None, :] * g["thick"][:, None] * g["tu"][:, None] + tla * drift + sig * rng.standard_normal((n, N_SEG))) * g["scale"][:, None]
        iu = np.floor((g["u0"][:, None] + du) / g["pitch"][:, None]).astype(np.int64)
        key = channel_key(np.full(n, d)[:, None], g["lay"][:, None], g["side"][:, None], g["k"][:, None], g["row"][:, None], iu).ravel()
        q = np.repeat(T["de"][m].astype(float) * 1e9 / rel.EV_PER_PAIR / N_SEG * w / rel.STRIP_E_PER_ADC, N_SEG)   # in ADC counts
        uk, Q, hit = accumulate(key, q, np.repeat(category(T, m), N_SEG), np.repeat(m, N_SEG))
        # cross-talk: a share of the charge of every strip appears on its neighbours
        c0, c1, c2 = rel.STRIP_COUPLING[name]
        key2 = np.concatenate([uk, uk - 1, uk + 1, uk - 2, uk + 2])
        Q2 = np.concatenate([Q * c0, Q * c1, Q * c1, Q * c2, Q * c2])
        hit2 = np.tile(hit, 5)
        uk2, first, inv = np.unique(key2, return_index=True, return_inverse=True)
        Qc = np.zeros((len(uk2), NCAT))
        for o in range(NCAT):
            if Q2[:, o].any():
                Qc[:, o] = np.bincount(inv, weights=Q2[:, o], minlength=len(uk2))
        Qs = by_origin(Qc)
        hit = hit2[first]
        sigma = (rel.STRIP_NOISE_E[0] + rel.STRIP_NOISE_E[1] * rel.STRIP_LENGTH[name]) / rel.STRIP_E_PER_ADC
        a = Qs.sum(axis=1) + (sigma * rng.standard_normal(len(uk2)) if noise else 0.0)
        link = np.argmax(np.abs(Qs), axis=1)
        clear = clear_strips(a, sigma)
        nclear = np.bincount(link[clear], minlength=4)
        # strips nobody crossed: pure noise, 128 strips of one APV at a time; those above twice the noise are kept
        nfree = max(rel.STRIP_N[name] - len(uk2), 0)
        c_blk, c_pos, c_amp = np.zeros(0, np.int32), np.zeros(0, np.uint8), np.zeros(0, np.float32)
        n_two, n_five = 0, 0
        if noise:
            nb = nfree // 128
            z = sigma * rng.standard_normal((nb, 128)).astype(np.float32)
            ab = z >= rel.STRIP_LOW * sigma
            bi, pi = np.nonzero(ab)
            c_blk, c_pos, c_amp = bi.astype(np.int32), pi.astype(np.uint8), z[ab]
            n_two, n_five = int(ab.sum()), int((z >= rel.STRIP_HIGH * sigma).sum())
        sig_hits = int((T["origin"][m] == O_SIG).sum())
        lk = link == O_SIG
        res[name] = dict(offered={o: int(offered[i]) for i, o in enumerate(ORIGINS)}, offered_all=int(len(m0)),
                         in_window={o: int((T["origin"][m] == i).sum()) for i, o in enumerate(ORIGINS)}, in_window_all=int(n),
                         strips=rel.STRIP_N[name], sigma_adc=float(sigma), soft_hits=int(g["soft"].sum()),
                         charged=int(len(uk2)), charged_by={o: int((link == i).sum()) for i, o in enumerate(ORIGINS)},
                         clear=int(clear.sum()), clear_by={o: int(nclear[i]) for i, o in enumerate(ORIGINS)},
                         charged_per_hit_signal=float(lk.sum() / max(sig_hits, 1)), clear_per_hit_signal=float((lk & clear).sum() / max(sig_hits, 1)),
                         amp_median_signal=float(np.median(a[lk & clear])) if (lk & clear).any() else 0.0,
                         free=int(nfree), free_above_two=n_two, free_above_five=n_five,
                         early_by_bx=early_late_by_bx(Qc, clear & (link == O_EARLY)), late_by_bx=early_late_by_bx(Qc, clear & (link == O_LATE), early=False))
        out["key"].append(uk2); out["amp"].append(a.astype(np.float32)); out["link"].append(link.astype(np.int8)); out["hit"].append(hit)
        out["det"].append(np.full(len(uk2), d, np.int8))
        out["ebx"].append((np.argmax(np.abs(Qc[:, 1:13]), axis=1) - 12).astype(np.int8))        # the early crossing that gave most: -12 .. -1
        out["lbx"].append((np.argmax(np.abs(Qc[:, 14:17]), axis=1) + 1).astype(np.int8))        # the late one: +1 .. +3
        cand[name] = dict(blk=c_blk, pos=c_pos, amp=c_amp, sigma=float(sigma))
    D = {k: np.concatenate(v) for k, v in out.items()}
    D["free"] = cand
    return D, res


# ---------------------------------------------------------------------------------------------------- calorimeter cells
def all_cells() -> dict:
    """Every cell of the calorimeters of chapter 10, by subdetector."""
    eb = sim.EB * sim.CODE + np.arange(170 * 360, dtype=np.int64)
    ix, iy = np.meshgrid(np.arange(sim.NX_EE), np.arange(sim.NX_EE), indexing="ij")
    rf = np.hypot((ix - sim.NX_EE // 2 + 0.5) * sim.X_EE, (iy - sim.NX_EE // 2 + 0.5) * sim.X_EE)
    ok = (rf >= sim.R_EE_MIN) & (rf <= sim.R_EE_MAX)
    ee = np.concatenate([sim.EE * sim.CODE + (s * sim.NX_EE + ix[ok]) * sim.NX_EE + iy[ok] for s in (0, 1)]).astype(np.int64)
    hb, he = [], []
    for side in (0, 1):
        for ieta in range(1, 30):
            nphi = 72 if ieta <= 20 else 36
            for dd, lst, deps in ((sim.HB, hb, sim.HB_DEPTHS), (sim.HE, he, sim.HE_DEPTHS)):
                for dep in range(1, deps.get(ieta, 0) + 1):
                    lst.append(dd * sim.CODE + ((side * 32 + ieta) * 8 + dep) * 72 + np.arange(nphi, dtype=np.int64))
    hf = []
    for side in (0, 1):
        for it in range(13):
            nphi = 18 if it >= 11 else 36
            for depth in (0, 1):
                hf.append(sim.HF * sim.CODE + ((side * 16 + it) * 2 + depth) * 36 + np.arange(nphi, dtype=np.int64))
    return {"EB": eb, "EE": np.sort(ee), "HB": np.sort(np.concatenate(hb)), "HE": np.sort(np.concatenate(he)), "HF": np.sort(np.concatenate(hf))}


def cell_angles(codes):
    det, x, y, z = sim.cell_position(codes)
    r = np.hypot(x, y)
    return np.arcsinh(z / np.maximum(r, 1e-9)), np.arctan2(y, x), np.sqrt(r * r + z * z)


def borel(n, lam, rng):
    """Optical cross-talk of a SiPM: every fired pixel fires Poisson(lam) more, and those again."""
    tot = n.copy()
    cur = n
    for _ in range(8):
        cur = rng.poisson(lam * cur)
        tot = tot + cur
        if not cur.any():
            break
    return tot


# ---------------------------------------------------------------------------------------------------- the ECAL
def digitise_ecal(Cal, cells, rng, noise=True, ageing=True):
    res, out = {}, {}
    s = np.arange(10)
    for name, d in (("EB", sim.EB), ("EE", sim.EE)):
        codes = cells[name]
        eta, phi, dist = cell_angles(codes)
        light = rel.ecal_light(np.abs(eta)) ** (1.52 if name == "EB" else 1.16) if ageing else np.ones(len(codes))
        m = (Cal["code"] // sim.CODE) == d
        idx = np.searchsorted(codes, Cal["code"][m])
        ok = (idx < len(codes)) & (codes[np.minimum(idx, len(codes) - 1)] == Cal["code"][m])
        idx = idx[ok]
        e = Cal["e"][m][ok]
        org = Cal["origin"][m][ok]
        jit = Cal["t"][m][ok] - dist[idx] / rel.C_CM_NS
        npe = rng.poisson(e * rel.ECAL_PE_GEV[name])                               # photostatistics
        eff = npe / rel.ECAL_PE_GEV[name] * light[idx]
        S = np.zeros((len(codes), 4, 10))
        E_in = np.zeros((len(codes), 4))
        for o in range(4):
            mo = org == o
            if not mo.any():
                continue
            E_in[:, o] = np.bincount(idx[mo], weights=e[mo], minlength=len(codes))
            for k in s:
                S[:, o, k] = np.bincount(idx[mo], weights=eff[mo] * rel.ecal_shape(name, (k - rel.ECAL_SOI) * rel.BX_NS - jit[mo]), minlength=len(codes))
        lsb = rel.ECAL_LSB[name]
        cterm = 1.0 + rel.ECAL_CONSTANT * rng.standard_normal(len(codes)) if noise else np.ones(len(codes))
        analog = S.sum(axis=1) * cterm[:, None] / lsb                              # counts at gain 12 above the pedestal
        if noise:
            Lc, _ = rel.ecal_noise_cholesky(name)
            analog = analog + rel.ECAL_NOISE[name] * rng.standard_normal((len(codes), 10)) @ Lc.T
        # the coder (EcalCoder::encode), sample by sample: the highest of three gains whose count fits (4079 for the
        # gains 12 and 6, 4095 for gain 1); after a switch the lower gain is held for five more samples
        adc = np.zeros(analog.shape); gid = np.ones(analog.shape, np.int8)
        gains = np.array([0.0, 12.0, 6.0, 1.0]); top = np.array([0, rel.ECAL_ADC_SWITCH, rel.ECAL_ADC_SWITCH, rel.ECAL_ADC_MAX])
        state = np.ones(len(codes), np.int8); wait = np.zeros(len(codes), np.int8)
        for k in s:
            state = np.where(wait == 0, 1, state)
            g = state.copy()
            val = np.floor(rel.ECAL_PEDESTAL + analog[:, k] * gains[g] / 12.0 + 0.5)
            for _ in (0, 1):
                over = (val > top[g]) & (g < 3)
                g = np.where(over, g + 1, g).astype(np.int8)
                val = np.where(over, np.floor(rel.ECAL_PEDESTAL + analog[:, k] * gains[g] / 12.0 + 0.5), val)
            wait = np.where(g == 1, 0, np.where(g == state, wait - 1, rel.ECAL_GAIN_HOLD)).astype(np.int8)
            state = g
            adc[:, k], gid[:, k] = np.clip(val, 0, rel.ECAL_ADC_MAX), g
        gain_of = gains[gid]
        lin = (adc - rel.ECAL_PEDESTAL) * 12.0 / gain_of                           # linearised, in gain-12 counts
        # what the frames hold. No amplitude is computed in the detector at this point: the ten samples wait in the
        # pipeline. To put a number on a frame we read its tallest sample above the mean of the first three (the
        # "amplitude above pedestal" of a display), and, by origin, the sample of interest, where an in-time pulse peaks.
        base = lin[:, :3].mean(axis=1)
        amp = lin.max(axis=1) - base
        soi = rel.ECAL_SOI
        cal = lsb / light                                                          # GeV per count, the lost light given back
        e_soi = lin[:, soi] * cal                                                  # the pedestal is known; noise averages to zero
        e_org = np.stack([S[:, o, soi] / light for o in range(4)], axis=1)
        e_tot_in = E_in.sum(axis=1)
        vis = amp >= rel.DISPLAY_ECAL_ADC
        res[name] = dict(cells=int(len(codes)), cells_hit={o: int((E_in[:, i] > 0).sum()) for i, o in enumerate(ORIGINS)}, cells_hit_all=int((e_tot_in > 0).sum()),
                         e_in={o: float(E_in[:, i].sum()) for i, o in enumerate(ORIGINS)},
                         e_soi={o: float(e_org[:, i].sum()) for i, o in enumerate(ORIGINS)}, e_soi_all=float(e_soi.sum()),
                         frames=int(len(codes)), frames_visible=int(vis.sum()), amp_visible=float(amp[vis].sum()),
                         frames_visible_empty=int((vis & (e_tot_in <= 0)).sum()), frames_visible_signal=int((vis & (E_in[:, O_SIG] >= 0.5 * e_tot_in) & (e_tot_in > 0)).sum()),
                         gain_ids={int(g): int(c) for g, c in zip(*np.unique(gid, return_counts=True))},
                         frames_switched=int((gid != 1).any(axis=1).sum()), adc_max=int(adc.max()),
                         presample_width=float(lin[:, :3].std()), noise_gev=float(rel.ECAL_NOISE[name] * lsb),
                         light={"min": float(light.min()), "max": float(light.max()), "mean": float(light.mean())})
        out[name] = dict(codes=codes, adc=adc.astype(np.int16), gid=gid, amp=amp, e_soi=e_soi, e_org=e_org, E_in=E_in, S=S,
                         eta=eta, phi=phi, light=light, cal=cal)
    return out, res


def digitise_es(Cal, rng, noise=True):
    m = (Cal["code"] // sim.CODE) == sim.ES
    codes, inv = np.unique(Cal["code"][m], return_inverse=True)
    det, x, y, z = sim.cell_position(codes)
    dist = np.sqrt(x * x + y * y + z * z)
    jit = Cal["t"][m] - dist[inv] / rel.C_CM_NS
    e, org = Cal["e"][m], Cal["origin"][m]
    S = np.zeros((len(codes), 4, 3))
    E_in = np.zeros((len(codes), 4))
    for o in range(4):
        mo = org == o
        if not mo.any():
            continue
        E_in[:, o] = np.bincount(inv[mo], weights=e[mo], minlength=len(codes))
        for k, ts in enumerate(rel.ES_TIMES):
            S[:, o, k] = np.bincount(inv[mo], weights=e[mo] / rel.ES_MIP_GEV * rel.ES_MIP_ADC * rel.es_shape(ts - jit[mo]), minlength=len(codes))
    adc = np.floor(rel.ES_PEDESTAL + S.sum(axis=1) + (rel.ES_NOISE * rng.standard_normal((len(codes), 3)) if noise else 0.0) + 0.5)
    # the strips nobody crossed: how many of them stand above the threshold the readout will ask for (chapter 12)
    r_in, r_out = sim.Z_ES1 / math.sinh(sim.ETA_ES[1]), sim.Z_ES1 / math.sinh(sim.ETA_ES[0])
    n_strips = int(4 * math.pi * (r_out ** 2 - r_in ** 2) / (0.19 * 6.1))
    n_noise = 0
    if noise:
        p = 0.5 * math.erfc((rel.ES_THR_ADC - 0.5) / rel.ES_NOISE / math.sqrt(2.0))
        n_noise = int(rng.binomial(max(n_strips - len(codes), 0), p))
    amp = adc.max(axis=1) - adc[:, 0]
    vis = amp >= rel.DISPLAY_ECAL_ADC
    res = dict(strips=n_strips, cells_hit={o: int((E_in[:, i] > 0).sum()) for i, o in enumerate(ORIGINS)}, cells_hit_all=int(len(codes)),
               e_in={o: float(E_in[:, i].sum()) for i, o in enumerate(ORIGINS)}, frames=int(len(codes)), free_above_threshold=n_noise,
               frames_visible=int(vis.sum()), amp_visible=float(amp[vis].sum()),
               response_by_bx={int(b): float(rel.es_shape(rel.ES_TIMES[1] - rel.BX_NS * b)) for b in range(-4, 2)})
    return dict(codes=codes, adc=adc.astype(np.int16), E_in=E_in, free_above_threshold=n_noise), res


# ---------------------------------------------------------------------------------------------------- the HCAL
def digitise_hbhe(Cal, cells, rng, noise=True):
    res, out = {}, {}
    contain = float(rel.hcal_slice_fractions(0.0)[0][rel.HCAL_SOI:rel.HCAL_SOI + 2].sum())
    contain1 = float(rel.hcal_slice_fractions(0.0)[0][rel.HCAL_SOI])
    for name, d in (("HB", sim.HB), ("HE", sim.HE)):
        codes = cells[name]
        eta, phi, dist = cell_angles(codes)
        i = codes % sim.CODE
        ieta = (i // (72 * 8)) % 32
        sf = rel.HB_SF[np.clip(ieta - 1, 0, 15)] if name == "HB" else rel.HE_SF[np.clip(ieta - 16, 0, 13)]
        m = (Cal["code"] // sim.CODE) == d
        idx = np.searchsorted(codes, Cal["code"][m])
        ok = (idx < len(codes)) & (codes[np.minimum(idx, len(codes) - 1)] == Cal["code"][m])
        idx = idx[ok]
        e = Cal["e"][m][ok] * sf[idx]                                              # the energy of the shower this light stands for
        org = Cal["origin"][m][ok]
        jit = Cal["t"][m][ok] - dist[idx] / rel.C_CM_NS
        lam = rel.HCAL_XTALK[name]
        fr = rel.hcal_slice_fractions(jit)                                         # (hits, 10)
        mean_pe = np.zeros((len(codes), 4, 10))
        E_in = np.zeros((len(codes), 4))
        for o in range(4):
            mo = org == o
            if not mo.any():
                continue
            E_in[:, o] = np.bincount(idx[mo], weights=e[mo], minlength=len(codes))
            for k in range(10):
                mean_pe[:, o, k] = np.bincount(idx[mo], weights=e[mo] * rel.HCAL_PE_GEV * (1.0 - lam) * fr[mo, k], minlength=len(codes))
        pe = rng.poisson(mean_pe)                                                  # photostatistics
        pe_x = borel(pe, lam, rng)                                                 # ... and cross-talk
        dark_mean = rel.HCAL_DARK_UA[name] * rel.BX_NS / rel.HCAL_FC_PE if noise else 0.0     # uA x ns / (fC per pe)
        dark = borel(rng.poisson(dark_mean, (len(codes), 10)), lam, rng) if noise else np.zeros((len(codes), 10), int)
        fired = pe_x.sum(axis=1) + dark
        fired = rel.HCAL_SIPM_PIX * (1.0 - np.exp(-fired / rel.HCAL_SIPM_PIX))     # a pixel fires once
        ped = rel.HCAL_PED_FC + (rel.HCAL_PED_WIDTH * rng.standard_normal((len(codes), 10)) if noise else 0.0)
        fc = fired * rel.HCAL_FC_PE + ped
        code = rel.qie_code(fc, rel.QIE11_EDGES)
        # the level the back end will ask of the slice of interest after a yes of the trigger (chapter 12): a condition of
        # the channel, an integer code, 25.4 (HB) and 9.0 (HE) on average. It is drawn here and travels with the frames.
        level = np.floor(rel.HCAL_ZS[name]) + (rng.random(len(codes)) < (rel.HCAL_ZS[name] % 1.0))
        # what the frames hold, in GeV: two slices minus the known pedestal, divided by their share of the pulse
        ped_fc = rel.HCAL_PED_FC + dark_mean / (1.0 - lam) * rel.HCAL_FC_PE
        q2 = (rel.qie_charge(code[:, rel.HCAL_SOI:rel.HCAL_SOI + 2], rel.QIE11_EDGES) - ped_fc).sum(axis=1)
        gev_fc = 1.0 / (rel.HCAL_FC_PE * rel.HCAL_PE_GEV)
        e_read = q2 * gev_fc / contain
        e_org = pe_x[:, :, rel.HCAL_SOI:rel.HCAL_SOI + 2].sum(axis=2) / rel.HCAL_PE_GEV / contain
        # the amplitude of a display, in codes: two slices from the slice of interest above the mean of the five before
        amp = code[:, rel.HCAL_SOI:rel.HCAL_SOI + 2].sum(axis=1) - 2.0 * code[:, :rel.HCAL_SOI].mean(axis=1)
        vis = amp >= rel.DISPLAY_HCAL_ADC
        sig_dark = math.sqrt(dark_mean) / (1.0 - lam) ** 1.5 * rel.HCAL_FC_PE if noise else 0.0
        res[name] = dict(cells=int(len(codes)), cells_hit={o: int((E_in[:, k] > 0).sum()) for k, o in enumerate(ORIGINS)}, cells_hit_all=int((E_in.sum(axis=1) > 0).sum()),
                         e_in={o: float(E_in[:, k].sum()) for k, o in enumerate(ORIGINS)}, e_read={o: float(e_org[:, k].sum()) for k, o in enumerate(ORIGINS)},
                         e_read_all=float(e_read.sum()),
                         frames=int(len(codes)), frames_visible=int(vis.sum()), amp_visible=float(amp[vis].sum()),
                         frames_visible_empty=int((vis & (E_in.sum(axis=1) <= 0)).sum()),
                         dark_pe_per_slice=float(dark_mean), dark_fc_width=float(sig_dark),
                         pedestal_fc=float(ped_fc), pedestal_code=float(np.median(code[:, :3])), contain=contain, contain1=contain1,
                         noise_gev_2ts=float(math.sqrt(2.0) * sig_dark * gev_fc / contain), gev_per_fc=float(gev_fc),
                         code_max=int(code.max()))
        out[name] = dict(codes=codes, code=code.astype(np.uint8), level=level.astype(np.uint8), amp=amp, e_read=e_read, e_org=e_org, E_in=E_in, eta=eta, phi=phi,
                         pe=pe_x, ped_fc=float(ped_fc))
    return out, res


def digitise_hf(Cal, cells, rng, noise=True):
    codes = cells["HF"]
    eta, phi, dist = cell_angles(codes)
    m = (Cal["code"] // sim.CODE) == sim.HF
    idx = np.searchsorted(codes, Cal["code"][m])
    ok = (idx < len(codes)) & (codes[np.minimum(idx, len(codes) - 1)] == Cal["code"][m])
    idx = idx[ok]
    npe, org, bx = Cal["e"][m][ok], Cal["origin"][m][ok], Cal["bx"][m][ok].astype(int)
    depth = ((codes % sim.CODE) // 36) % 2
    fcpe = np.where(depth == 0, rel.HF_FC_PE[0], rel.HF_FC_PE[1])
    mean_pe = np.zeros((len(codes), 4, rel.HF_NTS))
    E_in = np.zeros((len(codes), 4))
    for o in range(4):
        mo = org == o
        if not mo.any():
            continue
        E_in[:, o] = np.bincount(idx[mo], weights=npe[mo], minlength=len(codes))
        for j, frac in enumerate(rel.HF_FRACTIONS):                # slice j of the hit's own crossing is slice j + bx of ours
            k = j + bx[mo]
            inside = (k >= 0) & (k < rel.HF_NTS)
            np.add.at(mean_pe[:, o, :], (idx[mo][inside], k[inside]), 6.0 * npe[mo][inside] * frac)
    pe = rng.poisson(mean_pe)
    fc = pe.sum(axis=1) * fcpe[:, None] + rel.HF_PED_FC + (rel.HF_PED_WIDTH * rng.standard_normal((len(codes), rel.HF_NTS)) if noise else 0.0)
    code = rel.qie_code(fc, rel.QIE10_EDGES)
    # read back in the unit of chapter 10, photoelectrons of the fibres, and in GeV with the release's 0.37 per GeV
    q = (rel.qie_charge(code[:, rel.HF_SOI], rel.QIE10_EDGES) - rel.HF_PED_FC) / fcpe / 6.0 / rel.HF_FRACTIONS[rel.HF_SOI]
    pe_org = pe[:, :, rel.HF_SOI] / 6.0 / rel.HF_FRACTIONS[rel.HF_SOI]
    amp = code[:, rel.HF_SOI:rel.HF_SOI + 2].sum(axis=1) - 2.0 * code[:, 0]
    vis = amp >= rel.DISPLAY_HCAL_ADC
    res = dict(cells=int(len(codes)), cells_hit={o: int((E_in[:, k] > 0).sum()) for k, o in enumerate(ORIGINS)}, cells_hit_all=int((E_in.sum(axis=1) > 0).sum()),
               pe_in={o: float(E_in[:, k].sum()) for k, o in enumerate(ORIGINS)}, pe_read={o: float(pe_org[:, k].sum()) for k, o in enumerate(ORIGINS)},
               frames=int(len(codes)), frames_visible=int(vis.sum()), amp_visible=float(amp[vis].sum()),
               pe_read_all=float(q.sum()), code_max=int(code.max()), gev_per_pe=1.0 / 0.37)
    return dict(codes=codes, code=code.astype(np.uint8), amp=amp, pe_read=q, pe_org=pe_org, E_in=E_in, eta=eta, phi=phi), res


# ---------------------------------------------------------------------------------------------------- the muon chambers
def _origin_counts(org, n=4):
    c = np.bincount(org, minlength=n)
    return {o: int(c[i]) for i, o in enumerate(ORIGINS)}


def digitise_muons(U, rng, noise=True):
    """The four kinds of muon chamber. The hits of chapter 10 are in the real chambers; the wires and strips are cut on
    ideal grids (release_DIGI.py says which numbers are the release's and which are ours)."""
    res, out = {}, {}
    x, y, z = U["x"].astype(float), U["y"].astype(float), U["z"].astype(float)
    r, phi = np.hypot(x, y), np.arctan2(y, x) % (2 * math.pi)
    dt_light = U["t"] - np.sqrt(x * x + y * y + z * z) / rel.C_CM_NS                 # time after a particle at the speed of light
    side = (z > 0).astype(np.int64)
    # ---- DT: the electrons drift to the wire in the middle of a cell of 4.2 cm; the digi is the arrival time as a TDC count
    m = np.flatnonzero(U["det"] == sim.DT)
    sec = np.round(phi[m] / (math.pi / 6)).astype(np.int64) % 12
    ps = sec * math.pi / 6
    u = -x[m] * np.sin(ps) + y[m] * np.cos(ps)                                         # along the chamber, across the wires
    rl = x[m] * np.cos(ps) + y[m] * np.sin(ps)                                         # distance of the chamber plane from the beam
    wheel = np.clip(np.round(z[m] / rel.DT_WHEEL_CM), -2, 2).astype(np.int64)
    cell = np.floor(u / rel.DT_CELL).astype(np.int64)
    dist = np.abs(u - (cell + 0.5) * rel.DT_CELL)
    along = np.clip(z[m] - (wheel - 0.5) * rel.DT_WHEEL_CM, 0.0, rel.DT_WHEEL_CM)
    t_dt = dist / rel.DT_VDRIFT + along / rel.DT_VPROP + dt_light[m] + rel.DT_OFFSET + (rel.DT_SMEAR * rng.standard_normal(len(m)) if noise else 0.0)
    key = (((sec * 8 + wheel + 2) * 1024 + np.floor(rl / rel.DT_LAYER_CM).astype(np.int64)) * 4096 + cell + 2048)
    order = np.lexsort((t_dt, key))
    keep = np.zeros(len(m), bool)
    last_key, last_t = None, 0.0
    for j in order:                                                                    # a wire is blind for 150 ns after a pulse
        if t_dt[j] < 0:
            continue
        if key[j] != last_key or t_dt[j] - last_t >= rel.DT_DEAD:
            keep[j] = True
            last_key, last_t = key[j], t_dt[j]
    tdc = np.floor(t_dt / rel.DT_TDC_NS).astype(np.int64)
    res["DT"] = dict(hits=_origin_counts(U["origin"][m]), hits_all=int(len(m)), digis=int(keep.sum()), link=_origin_counts(U["origin"][m][keep]),
                     dead=int((~keep).sum()), wires=int(len(np.unique(key))),
                     time_min=float(t_dt[keep].min()) if keep.any() else 0.0, time_max=float(t_dt[keep].max()) if keep.any() else 0.0,
                     drift_max=float((dist / rel.DT_VDRIFT)[keep].max()) if keep.any() else 0.0)
    out["DT"] = dict(key=key[keep], hit=m[keep], tdc=tdc[keep], time=t_dt[keep], dist=dist[keep], link=U["origin"][m][keep], cell=cell[keep], sec=sec[keep], wheel=wheel[keep])
    # ---- CSC: six layers of gas per chamber; the avalanche on a wire induces charge on the cathode strips under it
    m0 = np.flatnonzero(U["det"] == sim.CSC)
    inw = (dt_light[m0] > rel.CSC_WINDOW[0]) & (dt_light[m0] < rel.CSC_WINDOW[1])
    m = m0[inw]
    st = U["lay"][m].astype(np.int64)
    ring = np.where(st == 1, np.where(r[m] < 275.0, 1, np.where(r[m] < 480.0, 2, 3)), np.where(r[m] < 350.0, 1, 2))
    width = np.where((st > 1) & (ring == 1), math.radians(20.0), math.radians(10.0))
    ch = np.floor(phi[m] / width).astype(np.int64)
    chamber = ((side[m] * 5 + st) * 4 + ring) * 40 + ch
    az = np.abs(z[m])
    order = np.lexsort((az, chamber))
    new = np.ones(len(m), bool)
    if len(m) > 1:
        new[1:] = (chamber[order][1:] != chamber[order][:-1]) | (np.diff(az[order]) > 1.2)   # the layers of a chamber are 2.2 to 2.5 cm apart
    layer = np.empty(len(m), np.int64); layer[order] = np.cumsum(new) - 1
    spos = (phi[m] - ch * width) / width * rel.CSC_STRIPS
    strip = np.clip(np.floor(spos).astype(np.int64), 0, rel.CSC_STRIPS - 1)
    frac = spos - strip
    w_cm = r[m] * width / rel.CSC_STRIPS
    q_fc = U["de"][m].astype(float) * 1e6 * rel.CSC_FC_PER_KEV
    tk = (np.arange(rel.CSC_SCA_BINS) - (rel.CSC_SCA_PEAK - 1)) * rel.CSC_SCA_NS + rel.CSC_SHAPING       # sample times after a prompt hit
    pulse = rel.csc_shape(tk[None, :] - dt_light[m][:, None])                                            # (hits, 8)
    keys, amps, hits, mains = [], [], [], []
    for j in (-2, -1, 0, 1, 2):
        share = rel.gatti_fraction((j - frac) * w_cm, (j + 1 - frac) * w_cm)
        ok = (strip + j >= 0) & (strip + j < rel.CSC_STRIPS)
        keys.append((layer * 128 + strip + j)[ok]); amps.append((q_fc * share)[ok, None] * pulse[ok]); hits.append(np.arange(len(m))[ok]); mains.append(np.full(int(ok.sum()), j == 0))
    keys, amps, hits, mains = np.concatenate(keys), np.concatenate(amps), np.concatenate(hits), np.concatenate(mains)
    uk, inv = np.unique(keys, return_inverse=True)
    A = np.zeros((len(uk), rel.CSC_SCA_BINS)); Qo = np.zeros((len(uk), 4))
    np.add.at(A, inv, amps)
    np.add.at(Qo, (inv, U["origin"][m][hits]), amps.max(axis=1))
    first_hit = np.full(len(uk), -1, np.int64)
    big = np.lexsort((-amps.max(axis=1), inv))
    first_hit[inv[big][::-1]] = hits[big][::-1]                                         # the hit that gave the strip most
    # the strips that are read: the whole board of 16 around a strip under an avalanche, and the next board within 3 strips of its edge
    hit_strip = np.unique((layer * 128 + strip))
    lay_h, s_h = hit_strip // 128, hit_strip % 128
    boards = [lay_h * 8 + s_h // rel.CSC_BOARD]
    lo = (s_h % rel.CSC_BOARD < 3) & (s_h >= rel.CSC_BOARD); hi = (s_h % rel.CSC_BOARD >= rel.CSC_BOARD - 3) & (s_h < rel.CSC_STRIPS - rel.CSC_BOARD)
    boards += [lay_h[lo] * 8 + s_h[lo] // rel.CSC_BOARD - 1, lay_h[hi] * 8 + s_h[hi] // rel.CSC_BOARD + 1]
    boards = np.unique(np.concatenate(boards))
    read = (boards[:, None] // 8 * 128 + boards[:, None] % 8 * rel.CSC_BOARD + np.arange(rel.CSC_BOARD)[None, :]).ravel()
    pos = np.searchsorted(uk, read)
    has = (pos < len(uk)) & (uk[np.minimum(pos, max(len(uk) - 1, 0))] == read) if len(uk) else np.zeros(len(read), bool)
    S8 = np.zeros((len(read), rel.CSC_SCA_BINS)); S8[has] = A[pos[has]]
    ped_noise = rel.CSC_PED_SIGMA * rng.standard_normal(S8.shape) if noise else 0.0
    adc = np.clip(np.floor(rel.CSC_PEDESTAL + rel.CSC_GAIN * S8 + ped_noise + 0.5), 0, rel.CSC_ADC_MAX).astype(np.int64)
    link = np.full(len(read), O_NOISE, np.int8)
    above = S8.max(axis=1) * rel.CSC_GAIN >= 3.0 * rel.CSC_PED_SIGMA                    # a pulse one can see above the pedestal
    link[has & above] = np.argmax(Qo[pos[has & above]], axis=1)
    src = np.full(len(read), -1, np.int64); src[has] = m[first_hit[pos[has]]]
    lay_chamber = np.zeros(layer.max() + 1 if len(m) else 0, np.int64); lay_chamber[layer] = chamber
    ch_read = lay_chamber[read // 128] if len(read) else np.zeros(0, np.int64)
    nl = np.bincount(link, minlength=5)
    res["CSC"] = dict(hits=_origin_counts(U["origin"][m0]), hits_all=int(len(m0)), in_window=int(len(m)), chambers=int(len(np.unique(chamber))),
                      layers=int(layer.max() + 1) if len(m) else 0, boards=int(len(boards)), strips=int(len(read)),
                      link={o: int(nl[i]) for i, o in enumerate(LINKS)}, pedestal_only=int(nl[O_NOISE]),
                      adc_max=int(adc.max()) if len(read) else 0, saturated=int((adc >= rel.CSC_ADC_MAX).any(axis=1).sum()) if len(read) else 0,
                      peak_median=float(np.median((adc.max(axis=1) - rel.CSC_PEDESTAL)[link != O_NOISE])) if (link != O_NOISE).any() else 0.0)
    out["CSC"] = dict(key=read, adc=adc.astype(np.int16), link=link, hit=src, chamber=ch_read, analog=S8)
    # the wires: the group of 5 cm a hit is on and the 25 ns bin of its arrival, as one bit of a 16-bit word
    inw2 = (dt_light[m0] > rel.CSC_WIRE_WINDOW[0]) & (dt_light[m0] < rel.CSC_WIRE_WINDOW[1])
    mw = m0[inw2]
    lay_w = np.full(len(m0), -1, np.int64); lay_w[inw] = layer
    okw = lay_w[inw2] >= 0
    mw, lw = mw[okw], lay_w[inw2][okw]
    wg = np.floor(r[mw] / rel.CSC_WIRE_CM).astype(np.int64)
    tb = np.clip(np.floor(dt_light[mw] / rel.CSC_WIRE_NS + 0.5).astype(np.int64) + rel.CSC_WIRE_BX0, 0, rel.CSC_WIRE_BINS - 1)
    kw = lw * 256 + wg
    ukw, invw = np.unique(kw, return_inverse=True)
    word = np.zeros(len(ukw), np.int64)
    np.bitwise_or.at(word, invw, 1 << tb)
    firstw = np.zeros(len(ukw), np.int64); firstw[invw[::-1]] = np.arange(len(mw))[::-1]
    res["CSCwire"] = dict(hits=int(len(mw)), digis=int(len(ukw)), link=_origin_counts(U["origin"][mw][firstw]) if len(ukw) else _origin_counts(np.zeros(0, np.int8)),
                          bin_min=int(tb.min()) if len(tb) else 0, bin_max=int(tb.max()) if len(tb) else 0)
    out["CSCwire"] = dict(key=ukw, word=word.astype(np.int32), hit=mw[firstw] if len(ukw) else np.zeros(0, np.int64), link=U["origin"][mw][firstw] if len(ukw) else np.zeros(0, np.int8))
    # ---- RPC: a strip and a bunch crossing; efficiency 0.95, on average 1.5 strips; a few noise strips per event
    m = np.flatnonzero(U["det"] == sim.RPC)
    eff = rng.random(len(m)) < rel.RPC_EFF if noise else np.ones(len(m), bool)
    bxr = np.floor((dt_light[m] + (rel.RPC_TIME_RES * rng.standard_normal(len(m)) if noise else 0.0)) / rel.BX_NS + 0.5).astype(np.int64)
    okr = eff & (np.abs(bxr) <= rel.RPC_NBX // 2)
    barrel = (np.abs(z[m]) < 670.0).astype(np.int64)
    s0 = np.floor(r[m] * phi[m] / rel.RPC_STRIP_CM).astype(np.int64)
    two = (rng.random(len(m)) < rel.RPC_CLS - 1.0) if noise else np.zeros(len(m), bool)
    kr = (((U["lay"][m].astype(np.int64) * 2 + barrel) * 2 + side[m]) * 4096 + np.floor(np.where(barrel == 1, np.abs(z[m]), r[m]) / 100.0).astype(np.int64)) * 65536
    keys_r = np.concatenate([(kr + s0)[okr], (kr + s0 + 1)[okr & two]])
    hit_r = np.concatenate([m[okr], m[okr & two]]); bx_r = np.concatenate([bxr[okr], bxr[okr & two]])
    _, fr = np.unique(keys_r * 32 + bx_r + 16, return_index=True)
    n_noise = int(rng.poisson(rel.RPC_NOISE_PER_EVENT)) if noise else 0
    noise_bx = rng.integers(-(rel.RPC_NBX // 2), rel.RPC_NBX // 2 + 1, n_noise)
    res["RPC"] = dict(hits=_origin_counts(U["origin"][m]), hits_all=int(len(m)), digis=int(len(fr)) + n_noise, link=_origin_counts(U["origin"][hit_r[fr]]), noise=n_noise,
                      inefficient=int((~eff).sum()), outside=int((eff & ~okr).sum()))
    out["RPC"] = dict(key=keys_r[fr], hit=hit_r[fr], bx=bx_r[fr].astype(np.int8), link=U["origin"][hit_r[fr]], noise_bx=noise_bx.astype(np.int8))
    # ---- GEM: a particle leaves a hit in each gas gap of a chamber; the chamber gives one strip and the bunch crossing of the hit
    m = np.flatnonzero(U["det"] == sim.GEM)
    wdeg = math.radians(rel.GEM_CHAMBER_DEG)
    chg = np.floor(phi[m] / wdeg).astype(np.int64)
    lay_g = (np.abs(z[m]) > 568.6).astype(np.int64)                                    # the two chambers of a GE1/1 super-chamber
    strip_g = np.floor((phi[m] - chg * wdeg) / wdeg * rel.GEM_STRIPS).astype(np.int64)
    bxg = np.floor((dt_light[m] + (rel.GEM_TIME_RES * rng.standard_normal(len(m)) if noise else 0.0)) / rel.BX_NS + 0.5).astype(np.int64)
    kg = ((((side[m] * 2 + lay_g) * 64 + chg) * 512 + strip_g) * 64 + bxg + 32)
    ukg, fg = np.unique(kg, return_index=True)
    effg = rng.random(len(ukg)) < rel.GEM_EFF if noise else np.ones(len(ukg), bool)
    fg = fg[effg]
    res["GEM"] = dict(hits=_origin_counts(U["origin"][m]), hits_all=int(len(m)), strips_hit=int(len(ukg)), digis=int(len(fg)), link=_origin_counts(U["origin"][m][fg]),
                      bx_min=int(bxg[fg].min()) if len(fg) else 0, bx_max=int(bxg[fg].max()) if len(fg) else 0)
    out["GEM"] = dict(key=ukg[effg] >> 6, hit=m[fg], bx=bxg[fg].astype(np.int8), strip=strip_g[fg], link=U["origin"][m][fg])
    res["total"] = dict(hits=int(len(U["det"])), digis=res["DT"]["digis"] + res["CSC"]["strips"] + res["CSCwire"]["digis"] + res["RPC"]["digis"] + res["GEM"]["digis"])
    return out, res


# ---------------------------------------------------------------------------------------------------- our jet
def jet_circle(E, H, axis):
    """The circle of our jet, Delta R < 0.4: what the cells received and what the frames hold, by origin. For a crystal
    "holds" is its sample of interest above the pedestal, for a tile the two slices from the slice of interest."""
    eta0, phi0 = axis
    px = np.zeros((4, 2)); py = np.zeros((4, 2))
    T = {"ecal": {}, "hcal": {}}
    acc = dict(px=0.0, py=0.0)
    for grp, parts, all_key in (("ecal", [E["EB"], E["EE"]], "e_soi"), ("hcal", [H["HB"], H["HE"]], "e_read")):
        t = dict(cells=0, hit=0, visible=0, et_in=np.zeros(4), et_held=np.zeros(4), et_all=0.0, e_in_signal=0.0)
        for P in parts:
            dphi = (P["phi"] - phi0 + math.pi) % (2 * math.pi) - math.pi
            inc = (P["eta"] - eta0) ** 2 + dphi ** 2 < R_JET ** 2
            ch = np.cosh(P["eta"][inc])
            cutv = rel.DISPLAY_ECAL_ADC if grp == "ecal" else rel.DISPLAY_HCAL_ADC
            t["cells"] += int(inc.sum()); t["hit"] += int((P["E_in"][inc].sum(axis=1) > 0).sum()); t["visible"] += int((P["amp"][inc] >= cutv).sum())
            t["et_in"] += (P["E_in"][inc] / ch[:, None]).sum(axis=0)
            t["et_held"] += (P["e_org"][inc] / ch[:, None]).sum(axis=0)
            t["et_all"] += float((P[all_key][inc] / ch).sum())
            t["e_in_signal"] += float(P["E_in"][inc][:, O_SIG].sum())
            c, s_ = np.cos(P["phi"][inc]), np.sin(P["phi"][inc])
            for o in range(4):
                px[o, 0] += (P["E_in"][inc][:, o] / ch * c).sum(); py[o, 0] += (P["E_in"][inc][:, o] / ch * s_).sum()
                px[o, 1] += (P["e_org"][inc][:, o] / ch * c).sum(); py[o, 1] += (P["e_org"][inc][:, o] / ch * s_).sum()
            acc["px"] += float((P[all_key][inc] / ch * c).sum()); acc["py"] += float((P[all_key][inc] / ch * s_).sum())
        T[grp] = {k: ([float(x) for x in v] if isinstance(v, np.ndarray) else v) for k, v in t.items()}
    order = [O_SIG, O_IN, O_EARLY, O_LATE]
    cum_in, cum_rd = [], []
    for j in range(1, 5):
        sel = order[:j]
        cum_in.append(float(math.hypot(px[sel, 0].sum(), py[sel, 0].sum())))
        cum_rd.append(float(math.hypot(px[sel, 1].sum(), py[sel, 1].sum())))
    rows = dict(order=[ORIGINS[o] for o in order], pt_received=cum_in, pt_held=cum_rd, pt_frames=float(math.hypot(acc["px"], acc["py"])))
    return dict(eta=eta0, phi=phi0, **T, rows=rows)


def jet_by_bx(Cal, cells, E, H, axis):
    """Transverse energy the cells of the circle receive from each bunch crossing, and the weight with which the
    electronics read it: the ECAL sample of our crossing and the two HCAL slices."""
    eta0, phi0 = axis
    out = {}
    for name, P in (("EB", E["EB"]), ("EE", E["EE"]), ("HB", H["HB"]), ("HE", H["HE"])):
        codes = P["codes"]
        dphi = (P["phi"] - phi0 + math.pi) % (2 * math.pi) - math.pi
        inc = (P["eta"] - eta0) ** 2 + dphi ** 2 < R_JET ** 2
        d = {"EB": sim.EB, "EE": sim.EE, "HB": sim.HB, "HE": sim.HE}[name]
        m = (Cal["code"] // sim.CODE) == d
        idx = np.searchsorted(codes, Cal["code"][m])
        ok = (idx < len(codes)) & (codes[np.minimum(idx, len(codes) - 1)] == Cal["code"][m])
        idx = idx[ok]
        e = Cal["e"][m][ok]
        if name in ("HB", "HE"):
            ieta = ((codes % sim.CODE) // (72 * 8)) % 32
            sf = rel.HB_SF[np.clip(ieta - 1, 0, 15)] if name == "HB" else rel.HE_SF[np.clip(ieta - 16, 0, 13)]
            e = e * sf[idx]
        sel = inc[idx] & (Cal["origin"][m][ok] != O_SIG)
        bx = Cal["bx"][m][ok][sel].astype(int)
        et = (e / np.cosh(P["eta"][idx]))[sel]
        out[name] = [float(et[bx == b].sum()) for b in range(-12, 4)]
    return out


# ---------------------------------------------------------------------------------------------------- narration
def narrate(N, say, vv, E, H, F):
    t, c = N["tracker"], N["mix"]
    say("=" * 100)
    say(f"standalone_DIGI: mix = {c['mix']}, bunch crossings {c['bx'][0]:+d} .. {c['bx'][1]:+d}, {c['collisions']} pileup collisions, seed {c['seed']}")
    say(f"  the digitisers receive {c['trk_hits']:,} tracker hits, {c['cal_hits']:,} deposits in calorimeter cells and {c['mu_hits']:,} hits in muon chambers (chapter 10)")
    say("")
    say("[1] THE PIXELS: charge = energy loss / 3.61 eV; accepted within +-12.5 ns of the time of light; threshold 1600 e (layer 1: 2000 e)")
    for nm in ("PXB", "PXF"):
        r = t[nm]
        say(f"  {nm}: {r['offered_all']:,} hits offered, {r['in_window_all']:,} inside the window -> {r['digis']:,} digis"
            f" (family {r['link']['signal']:,}, in time {r['link']['intime']:,}, early {r['link']['early']:,}, late {r['link']['late']:,});"
            f" {r['below_threshold']:,} pixels below threshold")
        say(f"       family: {r['per_hit_signal']:.2f} pixels per accepted hit, median count {r['adc_median_signal']:.0f}"
            f" (quartiles {r['adc_quartiles_signal'][0]:.0f}, {r['adc_quartiles_signal'][1]:.0f}), {r['saturated_signal']} at 255;"
            f" {r['charge_per_um_median']:.0f} electrons per um of path (median)")
        if r["early_by_bx"]:
            say("       early digis by bunch crossing: " + ", ".join(f"{b:+d}: {n}" for b, n in sorted(r["early_by_bx"].items())))
    say("")
    say("[2] THE STRIPS: charge x APV pulse (deconvolution) at the arrival time, accepted within +-50 ns; noise on every strip.")
    say("    Nothing is cut here: the chips hold the pulse height of every strip, and the FED decides after the trigger (chapter 12).")
    say("    'clear' = a strip five times above its noise, the cut of a display")
    for nm in ("TIB", "TID", "TOB", "TEC"):
        r = t[nm]
        say(f"  {nm}: {r['offered_all']:,} hits offered, {r['in_window_all']:,} inside the window -> charge on {r['charged']:,} of {r['strips']:,} strips; clear {r['clear']:,}"
            f" (family {r['clear_by']['signal']:,}, in time {r['clear_by']['intime']:,}, early {r['clear_by']['early']:,}, late {r['clear_by']['late']:,})")
        say(f"       noise of a strip {r['sigma_adc']:.2f} counts; family: charge on {r['charged_per_hit_signal']:.2f} strips per accepted hit, {r['clear_per_hit_signal']:.2f} of them clear,"
            f" median height {r['amp_median_signal']:.0f} counts; of the {r['free']:,} strips nobody crossed {r['free_above_two']:,} are above twice the noise, {r['free_above_five']} above five times")
    st = t["strips"]
    say(f"  strips: charge on {st['charged']:,}; clear {st['clear']:,} = family {st['clear_by']['signal']:,} + in time {st['clear_by']['intime']:,} + early {st['clear_by']['early']:,}"
        f" + late {st['clear_by']['late']:,}; nobody crossed {st['free']:,}, above twice the noise {st['free_above_two']:,}, above five times {st['free_above_five']:,}")
    eb = t["strips_early_by_bx"]
    if eb:
        say("  clear strips of early crossings by bunch crossing: " + ", ".join(f"{b:+d}: {n:,}" for b, n in sorted(eb.items())))
    say("")
    say("[3] THE ECAL: Poisson(E x 2250 [1800]) photoelectrons, times the light the crystal still gives; pulse sampled 10 times; pedestal 200;")
    say("    one count = 34 [58] MeV at gain 12. A frame for every crystal: ten samples of 14 bits wait for the trigger.")
    say("    'visible' = tallest sample 15 counts above the first three, the cut of a display; 'holds' = the sample of interest above the pedestal")
    for nm in ("EB", "EE"):
        r = N["ecal"][nm]
        say(f"  {nm}: {r['cells_hit_all']:,} of {r['cells']:,} crystals with a deposit; received {sum(r['e_in'].values()):.1f} GeV"
            f" (family {r['e_in']['signal']:.1f}, in time {r['e_in']['intime']:.1f}, early {r['e_in']['early']:.1f}, late {r['e_in']['late']:.1f})")
        say(f"       the sample of interest holds: family {r['e_soi']['signal']:.1f}, in time {r['e_soi']['intime']:.1f}, early {r['e_soi']['early']:+.1f},"
            f" late {r['e_soi']['late']:+.1f} GeV")
        say(f"       light left: {r['light']['min']:.3f} .. {r['light']['max']:.3f}; noise of one sample {1e3 * r['noise_gev']:.0f} MeV ({r['presample_width']:.2f} counts in the first three samples)")
        say(f"       frames: {r['frames']:,}, visible {r['frames_visible']:,} with {r['amp_visible']:,.0f} counts ({r['frames_visible_empty']} of them in crystals with no deposit);"
            f" {r['frames_switched']} frames left gain 12; largest count {r['adc_max']}")
    r = N["es"]
    say(f"  ES: {r['cells_hit_all']:,} strips with a deposit of {r['strips']:,}, a frame of three samples each; visible {r['frames_visible']:,}; a pulse of bx -1 is read at"
        f" {r['response_by_bx'].get(-1, 0):.2f} of its height, of bx -2 at {r['response_by_bx'].get(-2, 0):.2f}")
    say("")
    say("[4] THE HCAL: light of the scintillator x sampling factor = shower energy; 40 photoelectrons per GeV; SiPM with dark counts and cross-talk;")
    say("    ten slices of 25 ns (64 % / 25 % / 6 % of a pulse in the first three); QIE11 code. A frame for every channel.")
    say("    'visible' = two slices from the slice of interest 20 codes above the slices before")
    for nm in ("HB", "HE"):
        r = N["hcal"][nm]
        say(f"  {nm}: {r['cells_hit_all']:,} of {r['cells']:,} channels with a deposit; received {sum(r['e_in'].values()):.1f} GeV of shower energy"
            f" (family {r['e_in']['signal']:.1f}, in time {r['e_in']['intime']:.1f}, early {r['e_in']['early']:.1f}, late {r['e_in']['late']:.1f})")
        say(f"       two slices hold: family {r['e_read']['signal']:.1f}, in time {r['e_read']['intime']:.1f}, early {r['e_read']['early']:.1f}, late {r['e_read']['late']:.1f} GeV; with noise and rounding {r['e_read_all']:.1f} GeV")
        say(f"       dark counts {r['dark_pe_per_slice']:.2f} per slice, width {r['dark_fc_width']:.0f} fC = {1e3 * r['noise_gev_2ts'] / math.sqrt(2):.0f} MeV per slice; pedestal {r['pedestal_fc']:.0f} fC, code {r['pedestal_code']:.0f}")
        say(f"       frames: {r['frames']:,}, visible {r['frames_visible']:,} with {r['amp_visible']:,.0f} codes ({r['frames_visible_empty']} in channels with no deposit); largest code {r['code_max']}")
    r = N["hf"]
    say(f"  HF: {r['cells_hit_all']:,} of {r['cells']:,} channels with light; received {sum(r['pe_in'].values()):.0f} photoelectrons"
        f" (family {r['pe_in']['signal']:.0f}, in time {r['pe_in']['intime']:.0f}, early {r['pe_in']['early']:.0f}, late {r['pe_in']['late']:.0f});"
        f" the slice of interest holds family {r['pe_read']['signal']:.0f}, in time {r['pe_read']['intime']:.0f}, early {r['pe_read']['early']:.0f}, late {r['pe_read']['late']:.0f};"
        f" visible {r['frames_visible']:,} frames")
    say("")
    j = N["jet"]
    say(f"[5] OUR JET, the circle Delta R < 0.4 around (eta, phi) = ({j['eta']:.2f}, {j['phi']:.2f})")
    for grp, lab in (("ecal", "crystals"), ("hcal", "HB/HE channels")):
        g = j[grp]
        say(f"  {lab}: {g['cells']} in the circle, {g['hit']} with a deposit, {g['visible']} visible")
        say("       transverse energy received: " + ", ".join(f"{o} {g['et_in'][i]:.1f}" for i, o in enumerate(ORIGINS)) + " GeV")
        say("       held by the frames: " + ", ".join(f"{o} {g['et_held'][i]:+.1f}" for i, o in enumerate(ORIGINS)) + f" GeV; with noise and rounding, all frames {g['et_all']:.1f} GeV")
    rw = j["rows"]
    say("  vector pT of the circle, cumulative (family, + in time, + early, + late): received " + " / ".join(f"{v:.2f}" for v in rw["pt_received"])
        + "; held " + " / ".join(f"{v:.2f}" for v in rw["pt_held"]))
    say(f"  with noise and rounding {rw['pt_frames']:.2f} GeV")
    if "et_bx" in j:
        say("  crowd in the circle by bunch crossing, transverse energy received [GeV] (ECAL / HCAL):")
        ec = np.array(j["et_bx"]["EB"]) + np.array(j["et_bx"]["EE"]); hc = np.array(j["et_bx"]["HB"]) + np.array(j["et_bx"]["HE"])
        say("    " + "  ".join(f"{b:+d}: {ec[i]:.1f}/{hc[i]:.1f}" for i, b in enumerate(range(-12, 4))))
    say("")
    mu = N["muon"]
    say("[6] THE MUON CHAMBERS (ideal wires and strips on the hits of the real chambers)")
    r = mu["DT"]
    say(f"  DT: {r['hits_all']:,} hits on {r['wires']:,} wires -> {r['digis']:,} digis (family {r['link']['signal']}, in time {r['link']['intime']}, early {r['link']['early']}, late {r['link']['late']});"
        f" {r['dead']:,} hits fall in the 150 ns a wire is blind after a pulse")
    if r["digis"]:
        say(f"      drift at 55 um/ns, + 500 ns: times {r['time_min']:.0f} .. {r['time_max']:.0f} ns, in counts of 25/32 ns; longest drift {r['drift_max']:.0f} ns")
    r = mu["CSC"]
    say(f"  CSC strips: {r['hits_all']:,} hits, {r['in_window']:,} within -250 .. +500 ns, in {r['chambers']} chambers and {r['layers']} layers -> {r['boards']} boards of 16 strips = {r['strips']:,} digis")
    say(f"      with a pulse: family {r['link']['signal']}, in time {r['link']['intime']}, early {r['link']['early']}, late {r['link']['late']}; at the pedestal {r['pedestal_only']:,};"
        f" median peak {r['peak_median']:.0f} counts above 600, {r['saturated']} strips reach 4095")
    r = mu["CSCwire"]
    say(f"  CSC wires: {r['digis']:,} wire groups with a time bin (family {r['link']['signal']}, in time {r['link']['intime']}, early {r['link']['early']}, late {r['link']['late']}); bins {r['bin_min']} .. {r['bin_max']}, bin 8 is our crossing")
    r = mu["RPC"]
    say(f"  RPC: {r['hits_all']} hits -> {r['digis']} digis (family {r['link']['signal']}, in time {r['link']['intime']}, early {r['link']['early']}, late {r['link']['late']}, noise {r['noise']});"
        f" {r['inefficient']} lost to the efficiency of 0.95, {r['outside']} outside the nine crossings")
    r = mu["GEM"]
    say(f"  GEM: {r['hits_all']} hits on {r['strips_hit']} (strip, crossing) pairs -> {r['digis']} digis (family {r['link']['signal']}, in time {r['link']['intime']}, early {r['link']['early']}, late {r['link']['late']});"
        f" bunch crossings {r['bx_min']:+d} .. {r['bx_max']:+d}")
    say(f"  muon chambers: {mu['total']['digis']:,} digis from {mu['total']['hits']:,} hits")
    say("")
    if vv:
        say("")
        say("[7] FRAMES of the hottest channels of our jet, and what they are on the wire: bits")
        for line in F:
            say("  " + line)
        for line in N["examples"]["lines"]:
            say("  " + line)
    say("=" * 100)


def frames_of_jet(E, H, axis):
    eta0, phi0 = axis
    lines = []
    for name in ("EB", "EE"):
        P = E[name]
        dphi = (P["phi"] - phi0 + math.pi) % (2 * math.pi) - math.pi
        inc = np.flatnonzero((P["eta"] - eta0) ** 2 + dphi ** 2 < R_JET ** 2)
        if not len(inc):
            continue
        j = inc[np.argmax(P["E_in"][inc, O_SIG])]
        lines.append(f"{name} crystal at (eta, phi) = ({P['eta'][j]:.3f}, {P['phi'][j]:.3f}): received " + ", ".join(f"{o} {P['E_in'][j, i]:.3f}" for i, o in enumerate(ORIGINS)) + " GeV")
        lines.append(f"   ten samples: {' '.join(str(int(v)) for v in P['adc'][j])}   gain ids {' '.join(str(int(v)) for v in P['gid'][j])}")
        lines.append("   as 14 bits each (2 of the gain, 12 of the count): " + " | ".join(rel.ecal_word(v, g) for v, g in zip(P['adc'][j], P['gid'][j])))
        lines.append(f"   tallest sample {P['amp'][j]:.1f} counts above the first three; the sample of interest holds {P['e_soi'][j]:.3f} GeV (light left {P['light'][j]:.3f})")
        lines.append("   samples by origin above pedestal [counts]: " + "; ".join(f"{o}: " + " ".join(f"{v:.1f}" for v in P['S'][j, i] / rel.ECAL_LSB[name]) for i, o in enumerate(ORIGINS)))
    for name in ("HB", "HE"):
        P = H[name]
        dphi = (P["phi"] - phi0 + math.pi) % (2 * math.pi) - math.pi
        inc = np.flatnonzero((P["eta"] - eta0) ** 2 + dphi ** 2 < R_JET ** 2)
        if not len(inc):
            continue
        j = inc[np.argmax(P["E_in"][inc, O_SIG])]
        lines.append(f"{name} channel at (eta, phi) = ({P['eta'][j]:.3f}, {P['phi'][j]:.3f}): received " + ", ".join(f"{o} {P['E_in'][j, i]:.2f}" for i, o in enumerate(ORIGINS)) + " GeV of shower energy")
        lines.append(f"   ten QIE11 codes: {' '.join(str(int(v)) for v in P['code'][j])}")
        lines.append("   as 8 bits each (2 of the range, 6 of the step): " + " | ".join(rel.qie11_word(v) for v in P['code'][j]))
        lines.append(f"   charge [fC]: {' '.join(f'{v:.0f}' for v in rel.qie_charge(P['code'][j]))}")
        lines.append("   photoelectrons by origin: " + "; ".join(f"{o}: " + " ".join(str(int(v)) for v in P['pe'][j, i]) for i, o in enumerate(ORIGINS)))
        lines.append(f"   two slices -> {P['e_read'][j]:.2f} GeV; the back end will ask the slice of interest for code {int(P['level'][j])}")
    return lines


def examples(U, MU, PX, E, H, axis):
    """A handful of digis written out as the bits the electronics store, for the text, the figures and the film."""
    ex, lines = {}, []
    # a pixel of the family: the largest and the median count
    sig = PX["adc"][PX["link"] == O_SIG]
    if len(sig):
        med = int(np.median(sig))
        ex["pixel"] = dict(median=med, bits=rel.bits(med, 8), max=int(sig.max()), bits_max=rel.bits(int(sig.max()), 8))
        lines.append(f"a pixel of the family: median count {med} = {rel.bits(med, 8)} (8 bits); the largest, {int(sig.max())} = {rel.bits(int(sig.max()), 8)}")
    # the muon chambers: prefer a digi of our own crossing, of a muon
    x, y, z = U["x"].astype(float), U["y"].astype(float), U["z"].astype(float)
    def pick(hit, link):
        if not len(hit):
            return None
        score = (link == O_IN) * 4 + (link == O_SIG) * 3 + (np.abs(U["pid"][hit]) == 13) * 8
        return int(np.argmax(score))
    D = MU["DT"]; j = pick(D["hit"], D["link"])
    if j is not None:
        h = D["hit"][j]
        ex["DT"] = dict(link=LINKS[int(D["link"][j])], bx=int(U["bx"][h]), pid=int(U["pid"][h]), dist_cm=float(D["dist"][j]), time=float(D["time"][j]), tdc=int(D["tdc"][j]),
                        bits=rel.bits(D["tdc"][j], 12), r=float(math.hypot(x[h], y[h])), z=float(z[h]))
        e = ex["DT"]
        lines.append(f"a DT wire (hit of bx {e['bx']:+d}, particle {e['pid']}): {10 * e['dist_cm']:.1f} mm from the wire -> {e['time']:.1f} ns with the offset -> TDC count {e['tdc']} = {e['bits']} (12 bits)")
    D = MU["CSC"]
    if len(D["key"]):
        hit = np.where(D["hit"] >= 0, D["hit"], 0)
        score = (D["link"] == O_IN) * 4.0 + (D["link"] == O_SIG) * 3.0 + (np.abs(U["pid"][hit]) == 13) * (D["link"] != O_NOISE) * 8.0 + (D["adc"].max(axis=1) < rel.CSC_ADC_MAX) * 0.5
        score = score + (D["link"] != O_NOISE) * np.minimum(D["adc"].max(axis=1) - rel.CSC_PEDESTAL, 1000) / 4000.0
        j = int(np.argmax(score)); h = int(D["hit"][j])
        lay = D["key"][j] // 128
        same = np.flatnonzero((D["key"] // 128 == lay) & (np.abs(D["key"] % 128 - D["key"][j] % 128) <= 2))
        ex["CSC"] = dict(link=LINKS[int(D["link"][j])], bx=int(U["bx"][h]), pid=int(U["pid"][h]), strip=int(D["key"][j] % 128), samples=[int(v) for v in D["adc"][j]],
                         bits=[rel.bits(v, 12) for v in D["adc"][j]], r=float(math.hypot(x[h], y[h])), z=float(z[h]), de_kev=float(U["de"][h] * 1e6),
                         neighbours={int(D["key"][k] % 128): [int(v) for v in D["adc"][k]] for k in same})
        e = ex["CSC"]
        lines.append(f"a CSC strip (hit of bx {e['bx']:+d}, particle {e['pid']}, {e['de_kev']:.1f} keV in the gas, strip {e['strip']}): eight samples {' '.join(map(str, e['samples']))}")
        lines.append("   as 12 bits each: " + " | ".join(e["bits"]))
        for k, v in sorted(e["neighbours"].items()):
            lines.append(f"   strip {k:>2}: {' '.join(f'{a:>4}' for a in v)}")
    D = MU["CSCwire"]; j = pick(D["hit"], D["link"])
    if j is not None:
        h = D["hit"][j]
        ex["CSCwire"] = dict(link=LINKS[int(D["link"][j])], bx=int(U["bx"][h]), word=int(D["word"][j]), bits=rel.bits(D["word"][j], 16)[::-1])
        lines.append(f"a CSC wire group (hit of bx {ex['CSCwire']['bx']:+d}): time bins 0..15, a 1 where a pulse arrived: {ex['CSCwire']['bits']} (bin 8 is our crossing)")
    D = MU["GEM"]; j = pick(D["hit"], D["link"])
    if j is not None:
        h = D["hit"][j]
        ex["GEM"] = dict(link=LINKS[int(D["link"][j])], pid=int(U["pid"][h]), strip=int(D["strip"][j]), bx=int(D["bx"][j]), bits=rel.bits(D["strip"][j], 9))
        lines.append(f"a GEM strip (particle {ex['GEM']['pid']}): strip {ex['GEM']['strip']} of 384 = {ex['GEM']['bits']} (9 bits), bunch crossing {ex['GEM']['bx']:+d}")
    ex["lines"] = lines
    return ex


def to_jsonable(x):
    if isinstance(x, dict):
        return {str(k): to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_jsonable(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    return x


# ---------------------------------------------------------------------------------------------------- main
def run(a, say=lambda s: None):
    t0 = time.time()
    ss = np.random.SeedSequence(a.seed)
    r_pix, r_str, r_ecal, r_es, r_hcal, r_hf, r_mu = [np.random.default_rng(s) for s in ss.spawn(7)]     # a new digitiser takes a new stream
    M = load(a.hits, a.mix, a.bx[0], a.bx[1])
    T, Cal = M["trk"], M["cal"]
    noise = not a.no_noise
    PX, rp = digitise_pixels(T, r_pix, noise)
    ST, rs = digitise_strips(T, r_str, noise)
    trk = {**rp, **rs}
    PN, SN = ("PXB", "PXF"), ("TIB", "TID", "TOB", "TEC")
    trk["pixels"] = dict(digis=sum(trk[n]["digis"] for n in PN), offered=sum(trk[n]["offered_all"] for n in PN), in_window=sum(trk[n]["in_window_all"] for n in PN),
                         offered_by={o: sum(trk[n]["offered"][o] for n in PN) for o in ORIGINS},
                         in_window_by={o: sum(trk[n]["in_window"][o] for n in PN) for o in ORIGINS},
                         link={o: sum(trk[n]["link"][o] for n in PN) for o in ORIGINS})
    trk["strips"] = dict(offered=sum(trk[n]["offered_all"] for n in SN), in_window=sum(trk[n]["in_window_all"] for n in SN),
                         offered_by={o: sum(trk[n]["offered"][o] for n in SN) for o in ORIGINS},
                         in_window_by={o: sum(trk[n]["in_window"][o] for n in SN) for o in ORIGINS},
                         strips=sum(trk[n]["strips"] for n in SN), charged=sum(trk[n]["charged"] for n in SN), clear=sum(trk[n]["clear"] for n in SN),
                         charged_by={o: sum(trk[n]["charged_by"][o] for n in SN) for o in ORIGINS},
                         clear_by={o: sum(trk[n]["clear_by"][o] for n in SN) for o in ORIGINS},
                         free=sum(trk[n]["free"] for n in SN), free_above_two=sum(trk[n]["free_above_two"] for n in SN),
                         free_above_five=sum(trk[n]["free_above_five"] for n in SN))
    trk["total"] = dict(offered=trk["pixels"]["offered"] + trk["strips"]["offered"], in_window=trk["pixels"]["in_window"] + trk["strips"]["in_window"])
    eb = {}
    for n in SN:
        for b, c in trk[n]["early_by_bx"].items():
            eb[b] = eb.get(b, 0) + c
    trk["strips_early_by_bx"] = eb
    pb = {}
    for n in PN:
        for b, c in trk[n]["early_by_bx"].items():
            pb[b] = pb.get(b, 0) + c
    trk["pixels_early_by_bx"] = pb
    cells = all_cells()
    E, re = digitise_ecal(Cal, cells, r_ecal, noise, not a.no_ageing)
    ES, res_es = digitise_es(Cal, r_es, noise)
    H, rh = digitise_hbhe(Cal, cells, r_hcal, noise)
    HF, rhf = digitise_hf(Cal, cells, r_hf, noise)
    MU, rmu = digitise_muons(M["mu"], r_mu, noise)
    circ = json.loads((SIMDIR / "add_hits_SIM.json").read_text())["circle"]
    axis = (circ["eta"], circ["phi"])
    jet = jet_circle(E, H, axis)
    if a.mix == "all":
        jet["et_bx"] = jet_by_bx(Cal, cells, E, H, axis)
    frames = re["EB"]["frames"] + re["EE"]["frames"] + res_es["frames"] + rh["HB"]["frames"] + rh["HE"]["frames"] + rhf["frames"]
    held = trk["pixels"]["digis"] + trk["strips"]["charged"] + trk["strips"]["free_above_two"] + frames + rmu["total"]["digis"]
    N = dict(mix=dict(mix=a.mix, bx=list(a.bx), collisions=int(sum(M["ncol"].values())), per_bx=M["ncol"], seed=a.seed, noise=noise, ageing=not a.no_ageing,
                      trk_hits=int(len(T["det"])), cal_hits=int(len(Cal["code"])), mu_hits=int(len(M["mu"]["det"]))),
             tracker=trk, ecal=re, es=res_es, hcal=rh, hf=rhf, jet=jet, muon=rmu,
             totals=dict(pixels=trk["pixels"]["digis"], strips_charged=trk["strips"]["charged"], strips_clear=trk["strips"]["clear"],
                         calo_frames=frames, muon=rmu["total"]["digis"], in_file=held),
             seconds=time.time() - t0)
    N["examples"] = examples(M["mu"], MU, PX, E, H, axis)
    F = frames_of_jet(E, H, axis) if a.verbose >= 2 else []
    if a.verbose:
        narrate(N, say, a.verbose >= 2, E, H, F)
    return N, dict(T=T, PX=PX, ST=ST, E=E, ES=ES, H=H, HF=HF, MU=MU, U=M["mu"], axis=axis)


def save(path: Path, N, R):
    """The digi file: what the front ends hold when the first checkpoint is asked. Arrays named truth_* are the
    privilege of a simulation (who deposited what) and are used only for book-keeping."""
    T = R["T"]
    d = dict(axis=np.array(R["axis"]), mix_bx=np.array(N["mix"]["bx"]), seed=np.array(N["mix"]["seed"]))
    D = R["PX"]; h = D["hit"]
    d["pix_det"] = T["det"][h]; d["pix_lay"] = T["lay"][h]
    d["pix_x"] = T["x"][h]; d["pix_y"] = T["y"][h]; d["pix_z"] = T["z"][h]
    d["pix_adc"] = D["adc"].astype(np.int16); d["pix_link"] = D["link"]; d["pix_bx"] = T["bx"][h]
    D = R["ST"]; h = D["hit"]                                       # every strip with charge: pulse height in counts, not yet cut
    d["str_det"] = D["det"]; d["str_lay"] = T["lay"][h]; d["str_key"] = D["key"]
    d["str_x"] = T["x"][h]; d["str_y"] = T["y"][h]; d["str_z"] = T["z"][h]
    d["str_amp"] = D["amp"]; d["str_link"] = D["link"]; d["str_bx"] = T["bx"][h]; d["truth_str_early_bx"] = D["ebx"]; d["truth_str_late_bx"] = D["lbx"]
    for nm in ("TIB", "TID", "TOB", "TEC"):                         # strips nobody crossed, above twice their noise: APV block, strip in it, height
        F = D["free"][nm]
        d[f"free_{nm}_blk"] = F["blk"]; d[f"free_{nm}_pos"] = F["pos"]; d[f"free_{nm}_amp"] = F["amp"]; d[f"free_{nm}_sigma"] = np.array(F["sigma"])
    for nm in ("EB", "EE"):
        P = R["E"][nm]
        d[f"{nm}_code"] = P["codes"]; d[f"{nm}_adc"] = P["adc"]; d[f"{nm}_gid"] = P["gid"]; d[f"{nm}_light"] = P["light"].astype(np.float32)
        d[f"{nm}_amp"] = P["amp"].astype(np.float32); d[f"{nm}_e_soi"] = P["e_soi"].astype(np.float32)
        d[f"truth_{nm}_e_in"] = P["E_in"].astype(np.float32); d[f"truth_{nm}_samples"] = P["S"].astype(np.float32)
    d["ES_code"] = R["ES"]["codes"]; d["ES_adc"] = R["ES"]["adc"]; d["ES_free_above_threshold"] = np.array(R["ES"]["free_above_threshold"])
    d["truth_ES_e_in"] = R["ES"]["E_in"].astype(np.float32)
    for nm in ("HB", "HE"):
        P = R["H"][nm]
        d[f"{nm}_code"] = P["codes"]; d[f"{nm}_qie"] = P["code"]; d[f"{nm}_level"] = P["level"]; d[f"{nm}_ped_fc"] = np.array(P["ped_fc"])
        d[f"{nm}_amp"] = P["amp"].astype(np.float32); d[f"{nm}_e_read"] = P["e_read"].astype(np.float32)
        d[f"truth_{nm}_e_in"] = P["E_in"].astype(np.float32); d[f"truth_{nm}_e_org"] = P["e_org"].astype(np.float32)
    P = R["HF"]
    d["HF_code"] = P["codes"]; d["HF_qie"] = P["code"]; d["HF_amp"] = P["amp"].astype(np.float32); d["HF_pe_read"] = P["pe_read"].astype(np.float32)
    d["truth_HF_pe_org"] = P["pe_org"].astype(np.float32); d["truth_HF_pe_in"] = P["E_in"].astype(np.float32)
    U, MU = R["U"], R["MU"]                                         # the muon digis, with the position of the hit behind each
    for nm in ("DT", "CSC", "CSCwire", "RPC", "GEM"):
        h = MU[nm]["hit"]
        ok = h >= 0
        hh = np.where(ok, h, 0)
        for k in ("x", "y", "z"):
            d[f"mu_{nm}_{k}"] = np.where(ok, U[k][hh], np.nan).astype(np.float32)
        d[f"mu_{nm}_link"] = MU[nm]["link"].astype(np.int8); d[f"mu_{nm}_hitbx"] = np.where(ok, U["bx"][hh], 0).astype(np.int8)
        d[f"mu_{nm}_pid"] = np.where(ok, U["pid"][hh], 0).astype(np.int32)
    d["mu_DT_tdc"] = MU["DT"]["tdc"].astype(np.int32); d["mu_DT_dist"] = MU["DT"]["dist"].astype(np.float32)
    d["mu_CSC_adc"] = MU["CSC"]["adc"]; d["mu_CSC_key"] = MU["CSC"]["key"]; d["mu_CSC_chamber"] = MU["CSC"]["chamber"].astype(np.int32)
    d["mu_CSCwire_word"] = MU["CSCwire"]["word"]; d["mu_CSCwire_key"] = MU["CSCwire"]["key"]
    d["mu_RPC_noise_bx"] = MU["RPC"]["noise_bx"]                  # noise strips: a crossing, no position
    d["mu_RPC_bx"] = MU["RPC"]["bx"]; d["mu_GEM_bx"] = MU["GEM"]["bx"]; d["mu_GEM_strip"] = MU["GEM"]["strip"].astype(np.int16)
    # the channel numbers, for the packers of chapter 13: a pixel, a drift cell, an RPC strip, a GEM strip
    d["pix_key"] = R["PX"]["key"]; d["mu_DT_key"] = MU["DT"]["key"]; d["mu_RPC_key"] = MU["RPC"]["key"]; d["mu_GEM_key"] = MU["GEM"]["key"]
    np.savez_compressed(path, **d)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hits", type=Path, default=HERE.parent.parent / "SIM", help="folder with the three simhits_*.npz of chapter 10")
    ap.add_argument("--mix", choices=("none", "intime", "all"), default="all")
    ap.add_argument("--bx", type=int, nargs=2, default=(-12, 3), metavar=("LO", "HI"), help="bunch crossings mixed (default -12 3)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--no-noise", action="store_true", help="no electronic noise, no dark counts, no threshold smearing")
    ap.add_argument("--no-ageing", action="store_true", help="crystals with all their light")
    ap.add_argument("--tag", default="", help="suffix of the output files")
    ap.add_argument("--no-save", action="store_true", help="do not write the digi file")
    ap.add_argument("-v", "--verbose", action="count", default=0)
    ap.add_argument("--log", type=Path, help="write the narration to this file")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    lines = []

    def say(s=""):
        lines.append(s)
        if not a.quiet:
            print(s)

    N, R = run(a, say)
    # a run that is not the record's (another window, no noise, new crystals, another seed) gets its own file names
    auto = ("" if tuple(a.bx) == (-12, 3) else f"_bx{a.bx[0]:+d}{a.bx[1]:+d}") + ("_nonoise" if a.no_noise else "") + ("_noageing" if a.no_ageing else "") \
        + ("" if a.seed == 1 else f"_seed{a.seed}")
    name = {"none": "signal", "intime": "intime", "all": "mixed"}[a.mix] + (a.tag or auto)
    (HERE / f"standalone_DIGI_{name}.json").write_text(json.dumps(to_jsonable(N), indent=1))
    if not a.no_save:
        save(HERE.parent / f"digis_{name}.npz", N, R)
    if a.log:
        a.log.write_text("\n".join(lines) + "\n")
    t, c = N["tracker"], N["totals"]
    print(f"standalone_DIGI {name}: {t['pixels']['digis']:,} pixel digis (family {t['pixels']['link']['signal']:,}); charge on {t['strips']['charged']:,} strips,"
          f" {t['strips']['clear']:,} clear; a frame for each of {N['ecal']['EB']['frames'] + N['ecal']['EE']['frames']:,} crystals, {N['hcal']['HB']['frames'] + N['hcal']['HE']['frames']:,} tiles,"
          f" {N['hf']['frames']:,} HF channels; {c['muon']:,} muon digis; {N['seconds']:.0f} s")


if __name__ == "__main__":
    main()
