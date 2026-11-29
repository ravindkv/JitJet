#!/usr/bin/env python3
"""Chapter 11 of JitJet: the simulated hits become what the electronics write.

Input: the three hit files of chapter 10, all three from Geant4 (../../SIM/simhits_signal.npz, simhits_intime.npz,
simhits_oot.npz): the family, the 63 collisions of its own bunch crossing and the 897 collisions of the fifteen
crossings around it. This script is the DIGI step of CMSSW in NumPy, one digitiser per subdetector, each a port of
the algorithm of the release with the parameters of release_DIGI.py:

  pixels   charge = energy loss / 3.61 eV, drifted with the Lorentz angle and diffusion, shared among pixels of
           100 x 150 um2; accepted within +-12.5 ns; noise, smeared threshold, 8-bit count.
  strips   the same charge, shared among strips and their neighbours (cross-talk), weighted with the APV25 pulse in
           deconvolution mode at the arrival time; noise on every strip; zero suppression of the FED (5 and 2 sigma).
  ECAL     photoelectrons (Poisson), the light a crystal still gives, the pulse sampled ten times 25 ns apart with
           the peak in sample 6, correlated noise, pedestal, 12 bits and three gains; trigger primitives per tower;
           selective readout (full readout of the towers the primitives flag, zero suppression elsewhere).
           Preshower: three samples, a threshold on the second.
  HCAL     HB, HE: photoelectrons in a SiPM (Poisson, dark counts, cross-talk), the pulse of shape 206 integrated in
           ten slices of 25 ns, the non-linear 8-bit code of the QIE11, zero suppression on the slice of interest.
           HF: photomultipliers, three slices, QIE10, no suppression.

The muon chambers and the HO are not digitised: the family leaves 82 hits there and no energy that a jet needs.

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

Output: ../digis_<sample>.npz (every digi) and standalone_DIGI_<sample>.json (every number), with <sample> = signal,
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
    return dict(trk=T, cal=C, ncol=ncol, prim_jet0=sg["prim_jet0"])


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


def fed_zero_suppression(keys, a, sigma):
    """FED algorithm 4: a strip is written if it is above 5 sigma, or above 2 sigma with a neighbour above 2 sigma."""
    left = np.zeros(len(a)); right = np.zeros(len(a))
    if len(a) > 1:
        adj = keys[1:] == keys[:-1] + 1
        left[1:][adj] = a[:-1][adj]
        right[:-1][adj] = a[1:][adj]
    lo, hi = rel.STRIP_LOW * sigma, rel.STRIP_HIGH * sigma
    return (a >= hi) | ((a >= lo) & ((left >= lo) | (right >= lo)))


def digitise_strips(T, rng, noise=True, say=None):
    det = T["det"]
    res = {}
    out = dict(key=[], adc=[], link=[], hit=[])
    noise_out = {}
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
        keep = fed_zero_suppression(uk2, a, sigma)
        link = np.argmax(np.abs(Qs), axis=1)
        nlink = np.bincount(link[keep], minlength=4)
        adc = rel.strip_adc(a)
        # clusters of the family: runs of adjacent written strips
        ks = uk2[keep & (link == O_SIG)]
        ncl = int(1 + (np.diff(ks) != 1).sum()) if len(ks) else 0
        # strips nobody crossed: pure noise through the same zero suppression, 128 strips of one APV at a time
        nfree = max(rel.STRIP_N[name] - len(uk2), 0)
        n_noise, noise_adc = 0, np.zeros(0, np.int32)
        if noise:
            nb = nfree // 128
            z = sigma * rng.standard_normal((nb, 128)).astype(np.float32)
            lo, hi = rel.STRIP_LOW * sigma, rel.STRIP_HIGH * sigma
            ab = z >= lo
            nei = np.zeros_like(ab); nei[:, 1:] |= ab[:, :-1]; nei[:, :-1] |= ab[:, 1:]
            kn = (z >= hi) | (ab & nei)
            n_noise = int(kn.sum())
            noise_adc = rel.strip_adc(z[kn])
        sig_hits = int((T["origin"][m] == O_SIG).sum())
        lk = keep & (link == O_SIG)
        res[name] = dict(offered={o: int(offered[i]) for i, o in enumerate(ORIGINS)}, offered_all=int(len(m0)),
                         in_window={o: int((T["origin"][m] == i).sum()) for i, o in enumerate(ORIGINS)}, in_window_all=int(n),
                         digis=int(keep.sum()) + n_noise, link={o: int(nlink[i]) for i, o in enumerate(ORIGINS)}, noise=n_noise,
                         strips=rel.STRIP_N[name], sigma_adc=float(sigma), soft_hits=int(g["soft"].sum()), per_hit_signal=float(nlink[O_SIG] / max(sig_hits, 1)),
                         clusters_signal=ncl, cluster_width_signal=float(lk.sum() / max(ncl, 1)),
                         adc_median_signal=float(np.median(adc[lk])) if lk.any() else 0.0,
                         adc_median_noise=float(np.median(noise_adc)) if n_noise else 0.0, adc_max_noise=int(noise_adc.max()) if n_noise else 0,
                         saturated_signal=int((adc[lk] >= 254).sum()),
                         early_by_bx=early_late_by_bx(Qc, keep & (link == O_EARLY)), late_by_bx=early_late_by_bx(Qc, keep & (link == O_LATE), early=False))
        out["key"].append(uk2[keep]); out["adc"].append(adc[keep]); out["link"].append(link[keep].astype(np.int8)); out["hit"].append(hit[keep])
        noise_out[name] = noise_adc
    D = {k: np.concatenate(v) for k, v in out.items()}
    D["noise"] = noise_out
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
        # the coder: the highest of three gains that does not overflow 12 bits
        gid = np.ones(analog.shape, np.int8)
        adc = np.floor(rel.ECAL_PEDESTAL + analog + 0.5)
        for gi, gain in ((2, 6.0), (3, 1.0)):
            over = adc > 4095
            adc = np.where(over, np.floor(rel.ECAL_PEDESTAL + analog * gain / 12.0 + 0.5), adc)
            gid = np.where(over, gi, gid)
        adc = np.clip(adc, 0, 4095)
        gain_of = np.array([0.0, 12.0, 6.0, 1.0])[gid]
        lin = (adc - rel.ECAL_PEDESTAL) * 12.0 / gain_of                           # linearised, in gain-12 counts
        # the trigger tower (barrel: 5 x 5 crystals; endcap: the supercrystal of 5 x 5) and its primitive
        i = codes % sim.CODE
        if name == "EB":
            te, tp = (i // 360) // 5, (i % 360) // 5
            tt = te * 72 + tp
            ntt = 34 * 72
        else:
            side, ix, iy = i // (sim.NX_EE * sim.NX_EE), (i // sim.NX_EE) % sim.NX_EE, i % sim.NX_EE
            tt = (side * 24 + ix // 5) * 24 + iy // 5
            ntt = 2 * 24 * 24
        et_s = np.zeros((ntt, 10))
        for k in s:
            et_s[:, k] = np.bincount(tt, weights=lin[:, k] * lsb / np.cosh(eta), minlength=ntt)
        f0 = rel.ECAL_TP_FIRST
        filt = lambda sh: et_s[:, f0 + sh:f0 + sh + 5] @ rel.ECAL_TP_W
        fm, fc, fp = filt(-1), filt(0), filt(1)
        tp_et = np.where((fc > fm) & (fc >= fp), np.clip(np.floor(fc / rel.ECAL_TP_LSB) * rel.ECAL_TP_LSB, 0, 127.5), 0.0)
        exists = np.bincount(tt, minlength=ntt) > 0
        # the selective readout
        high = tp_et >= rel.ECAL_TT_HIGH
        mid = (tp_et >= rel.ECAL_TT_MID) & ~high
        full = mid | high
        if name == "EB":
            hi2 = high.reshape(34, 72)
            nb = np.zeros_like(hi2)
            for de_ in (-1, 0, 1):
                for dp in (-1, 0, 1):
                    sh = np.roll(hi2, dp, axis=1)
                    if de_ == -1:
                        sh = np.vstack([sh[1:], np.zeros((1, 72), bool)])
                    elif de_ == 1:
                        sh = np.vstack([np.zeros((1, 72), bool), sh[:-1]])
                    nb |= sh
            full = full | nb.ravel()
        else:
            hi2 = high.reshape(2, 24, 24)
            nb = np.zeros_like(hi2)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    sh = np.zeros_like(hi2)
                    xs = slice(max(dx, 0), 24 + min(dx, 0)); xd = slice(max(-dx, 0), 24 + min(-dx, 0))
                    ys = slice(max(dy, 0), 24 + min(dy, 0)); yd = slice(max(-dy, 0), 24 + min(-dy, 0))
                    sh[:, xd, yd] = hi2[:, xs, ys]
                    nb |= sh
            full = full | nb.ravel()
        full &= exists
        z0 = rel.ECAL_ZS_FIRST
        a_zs = lin[:, z0:z0 + 6] @ rel.ECAL_ZS_W
        written = full[tt] | (a_zs >= rel.ECAL_ZS_ADC[name])
        # what the frames say, in GeV: the amplitude of the readout filter, corrected for the light of the crystal
        r0 = rel.filter_response(rel.ECAL_ZS_W, z0, name)[1]
        cal = lsb / light / r0
        e_read = a_zs * cal
        e_org = np.stack([(S[:, o, z0:z0 + 6] @ rel.ECAL_ZS_W) / light / r0 for o in range(4)], axis=1)
        e_tot_in = E_in.sum(axis=1)
        sig_in = E_in[:, O_SIG]
        res[name] = dict(cells=int(len(codes)), cells_hit={o: int((E_in[:, i] > 0).sum()) for i, o in enumerate(ORIGINS)}, cells_hit_all=int((e_tot_in > 0).sum()),
                         e_in={o: float(E_in[:, i].sum()) for i, o in enumerate(ORIGINS)},
                         e_read={o: float(e_org[:, i].sum()) for i, o in enumerate(ORIGINS)},
                         towers=int(exists.sum()), towers_mid=int((mid & exists).sum()), towers_high=int((high & exists).sum()), towers_full=int(full.sum()),
                         tp_n=int((tp_et > 0).sum()), tp_sum=float(tp_et.sum()), tp_max=float(tp_et.max()),
                         frames=int(written.sum()), frames_full=int(full[tt].sum()), frames_zs=int((written & ~full[tt]).sum()),
                         frames_empty=int((written & (e_tot_in <= 0)).sum()),
                         e_written=float(e_read[written].sum()), e_written_signal_in=float(sig_in[written].sum()),
                         signal_above={f"{thr:g}": [int((written & (sig_in > thr)).sum()), int((sig_in > thr).sum())] for thr in (0.1, 0.3325, 1.0)},
                         gain_ids={int(g): int(c) for g, c in zip(*np.unique(gid[written], return_counts=True))},
                         noise_gev=float(rel.ECAL_NOISE[name] * lsb), zs_gev=float(rel.ECAL_ZS_ADC[name] * lsb),
                         noise_filter_adc=float(np.sqrt(rel.ECAL_ZS_W @ rel.ecal_noise_cholesky(name)[1][z0:z0 + 6, z0:z0 + 6] @ rel.ECAL_ZS_W) * rel.ECAL_NOISE[name]),
                         light={"min": float(light.min()), "max": float(light.max()), "mean": float(light.mean())})
        out[name] = dict(codes=codes, adc=adc.astype(np.int16), gid=gid, written=written, a_zs=a_zs, e_read=e_read, e_org=e_org, E_in=E_in, S=S,
                         eta=eta, phi=phi, light=light, tt=tt, tp_et=tp_et, full_tt=full, cal=cal)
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
    keep = adc[:, 1] - rel.ES_PEDESTAL >= rel.ES_THR_ADC
    # the strips nobody crossed
    r_in, r_out = sim.Z_ES1 / math.sinh(sim.ETA_ES[1]), sim.Z_ES1 / math.sinh(sim.ETA_ES[0])
    n_strips = int(4 * math.pi * (r_out ** 2 - r_in ** 2) / (0.19 * 6.1))
    n_noise = 0
    if noise:
        p = 0.5 * math.erfc((rel.ES_THR_ADC - 0.5) / rel.ES_NOISE / math.sqrt(2.0))
        n_noise = int(rng.binomial(max(n_strips - len(codes), 0), p))
    amp = (adc[:, 1] - rel.ES_PEDESTAL)[keep]
    res = dict(strips=n_strips, cells_hit={o: int((E_in[:, i] > 0).sum()) for i, o in enumerate(ORIGINS)}, cells_hit_all=int(len(codes)),
               e_in={o: float(E_in[:, i].sum()) for i, o in enumerate(ORIGINS)}, frames=int(keep.sum()) + n_noise, frames_hit=int(keep.sum()), noise=n_noise,
               adc_sum=float(amp.sum()), response_by_bx={int(b): float(rel.es_shape(rel.ES_TIMES[1] - rel.BX_NS * b)) for b in range(-4, 2)})
    return dict(codes=codes, adc=adc.astype(np.int16), keep=keep, E_in=E_in), res


# ---------------------------------------------------------------------------------------------------- the HCAL
def digitise_hbhe(Cal, cells, rng, noise=True):
    res, out = {}, {}
    contain = float(rel.hcal_slice_fractions(0.0)[0][rel.HCAL_SOI:rel.HCAL_SOI + 2].sum())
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
        level = np.floor(rel.HCAL_ZS[name]) + (rng.random(len(codes)) < (rel.HCAL_ZS[name] % 1.0))
        kept = code[:, rel.HCAL_SOI] >= level
        # what the frames say, in GeV: two slices minus the known pedestal, divided by their share of the pulse
        ped_fc = rel.HCAL_PED_FC + dark_mean / (1.0 - lam) * rel.HCAL_FC_PE
        q2 = (rel.qie_charge(code[:, rel.HCAL_SOI:rel.HCAL_SOI + 2], rel.QIE11_EDGES) - ped_fc).sum(axis=1)
        gev_fc = 1.0 / (rel.HCAL_FC_PE * rel.HCAL_PE_GEV)
        e_read = q2 * gev_fc / contain
        e_org = pe_x[:, :, rel.HCAL_SOI:rel.HCAL_SOI + 2].sum(axis=2) / rel.HCAL_PE_GEV / contain
        sig_dark = math.sqrt(dark_mean) / (1.0 - lam) ** 1.5 * rel.HCAL_FC_PE if noise else 0.0
        res[name] = dict(cells=int(len(codes)), cells_hit={o: int((E_in[:, k] > 0).sum()) for k, o in enumerate(ORIGINS)}, cells_hit_all=int((E_in.sum(axis=1) > 0).sum()),
                         e_in={o: float(E_in[:, k].sum()) for k, o in enumerate(ORIGINS)}, e_read={o: float(e_org[:, k].sum()) for k, o in enumerate(ORIGINS)},
                         frames=int(kept.sum()), frames_empty=int((kept & (E_in.sum(axis=1) <= 0)).sum()),
                         e_written=float(e_read[kept].sum()), dark_pe_per_slice=float(dark_mean), dark_fc_width=float(sig_dark),
                         pedestal_fc=float(ped_fc), pedestal_code=float(np.median(code[:, :3])), contain=contain,
                         noise_gev_2ts=float(math.sqrt(2.0) * sig_dark * gev_fc / contain),
                         zs_level=float(rel.HCAL_ZS[name]), zs_gev=float((float(rel.qie_low(int(math.ceil(rel.HCAL_ZS[name])))) - ped_fc) * gev_fc),
                         code_max=int(code.max()))
        out[name] = dict(codes=codes, code=code.astype(np.uint8), kept=kept, e_read=e_read, e_org=e_org, E_in=E_in, eta=eta, phi=phi, pe=pe_x)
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
    res = dict(cells=int(len(codes)), cells_hit={o: int((E_in[:, k] > 0).sum()) for k, o in enumerate(ORIGINS)}, cells_hit_all=int((E_in.sum(axis=1) > 0).sum()),
               pe_in={o: float(E_in[:, k].sum()) for k, o in enumerate(ORIGINS)}, pe_read={o: float(pe_org[:, k].sum()) for k, o in enumerate(ORIGINS)},
               frames=int(len(codes)), pe_read_all=float(q.sum()), code_max=int(code.max()), gev_per_pe=1.0 / 0.37)
    return dict(codes=codes, code=code.astype(np.uint8), pe_read=q, pe_org=pe_org, E_in=E_in, eta=eta, phi=phi), res


# ---------------------------------------------------------------------------------------------------- our jet
def jet_circle(E, H, axis):
    """The circle of our jet, Delta R < 0.4: what the cells received and what the frames give back, by origin."""
    eta0, phi0 = axis
    px = np.zeros((4, 2)); py = np.zeros((4, 2))
    T = {"ecal": {}, "hcal": {}}
    rows = {}
    acc = dict(read_px=0.0, read_py=0.0, wr_px=0.0, wr_py=0.0)
    for grp, parts, written_key in (("ecal", [E["EB"], E["EE"]], "written"), ("hcal", [H["HB"], H["HE"]], "kept")):
        t = dict(cells=0, hit=0, written=0, et_in=np.zeros(4), et_read=np.zeros(4), et_all=0.0, et_written=0.0, et_lost_signal=0.0, e_in_signal=0.0)
        for P in parts:
            dphi = (P["phi"] - phi0 + math.pi) % (2 * math.pi) - math.pi
            inc = (P["eta"] - eta0) ** 2 + dphi ** 2 < R_JET ** 2
            ch = np.cosh(P["eta"][inc])
            w = P[written_key][inc]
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


def jet_by_bx(Cal, cells, E, H, axis):
    """Transverse energy the cells of the circle receive from each bunch crossing, and the weight with which the
    electronics read it: the ECAL readout filter and the two HCAL slices."""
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
    say(f"  the digitisers receive {c['trk_hits']:,} tracker hits and {c['cal_hits']:,} deposits in calorimeter cells (chapter 10)")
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
    say("[2] THE STRIPS: charge x APV pulse (deconvolution) at the arrival time, accepted within +-50 ns; noise on every strip;")
    say("    the FED writes a strip above 5 sigma, or above 2 sigma next to another above 2 sigma")
    for nm in ("TIB", "TID", "TOB", "TEC"):
        r = t[nm]
        say(f"  {nm}: {r['offered_all']:,} hits offered, {r['in_window_all']:,} inside the window -> {r['digis']:,} digis"
            f" (family {r['link']['signal']:,}, in time {r['link']['intime']:,}, early {r['link']['early']:,}, late {r['link']['late']:,}, noise {r['noise']:,})")
        say(f"       noise of a strip {r['sigma_adc']:.2f} ADC; family: {r['per_hit_signal']:.2f} strips per accepted hit, clusters of {r['cluster_width_signal']:.2f} strips,"
            f" median count {r['adc_median_signal']:.0f}; noise strips: median {r['adc_median_noise']:.0f}, largest {r['adc_max_noise']}")
    tot = t["total"]
    say(f"  tracker: {tot['digis']:,} digis = family {tot['link']['signal']:,} + in time {tot['link']['intime']:,} + early {tot['link']['early']:,}"
        f" + late {tot['link']['late']:,} + noise {tot['noise']:,}")
    eb = t["strips_early_by_bx"]
    if eb:
        say("  strip digis of early crossings by bunch crossing: " + ", ".join(f"{b:+d}: {n:,}" for b, n in sorted(eb.items())))
    say("")
    say("[3] THE ECAL: Poisson(E x 2250 [1800]) photoelectrons, times the light the crystal still gives; pulse sampled 10 times; pedestal 200;")
    say("    one count = 34 [58] MeV at gain 12; selective readout driven by the trigger primitives")
    for nm in ("EB", "EE"):
        r = N["ecal"][nm]
        say(f"  {nm}: {r['cells_hit_all']:,} of {r['cells']:,} crystals with a deposit; received {sum(r['e_in'].values()):.1f} GeV"
            f" (family {r['e_in']['signal']:.1f}, in time {r['e_in']['intime']:.1f}, early {r['e_in']['early']:.1f}, late {r['e_in']['late']:.1f})")
        say(f"       the readout filter gives back: family {r['e_read']['signal']:.1f}, in time {r['e_read']['intime']:.1f}, early {r['e_read']['early']:+.1f},"
            f" late {r['e_read']['late']:+.1f} GeV")
        say(f"       light left: {r['light']['min']:.3f} .. {r['light']['max']:.3f}; noise of one sample {1e3 * r['noise_gev']:.0f} MeV, of the filter {r['noise_filter_adc']:.2f} counts;"
            f" zero suppression at {rel.ECAL_ZS_ADC[nm]} counts = {r['zs_gev']:.3f} GeV")
        say(f"       trigger primitives: {r['tp_n']} above zero, sum {r['tp_sum']:.1f} GeV, largest {r['tp_max']:.1f}; towers flagged mid {r['towers_mid']}, high {r['towers_high']},"
            f" read in full {r['towers_full']} of {r['towers']}")
        say(f"       frames written: {r['frames']:,} ({r['frames_full']:,} in full-readout towers, {r['frames_zs']:,} through the zero suppression, {r['frames_empty']:,} with no deposit);"
            f" they hold {r['e_written']:.1f} GeV")
        sa = r["signal_above"]
        say("       crystals of the family written / all, by deposit: " + ", ".join(f"> {k} GeV: {v[0]} / {v[1]}" for k, v in sa.items()))
    r = N["es"]
    say(f"  ES: {r['cells_hit_all']:,} strips with a deposit of {r['strips']:,}; {r['frames']:,} written ({r['noise']} of them noise); a pulse of bx -1 is read at"
        f" {r['response_by_bx'].get(-1, 0):.2f} of its height, of bx -2 at {r['response_by_bx'].get(-2, 0):.2f}")
    say("")
    say("[4] THE HCAL: light of the scintillator x sampling factor = shower energy; 40 photoelectrons per GeV; SiPM with dark counts and cross-talk;")
    say("    ten slices of 25 ns (64 % / 25 % / 6 % of a pulse in the first three); QIE11 code; zero suppression on the slice of interest")
    for nm in ("HB", "HE"):
        r = N["hcal"][nm]
        say(f"  {nm}: {r['cells_hit_all']:,} of {r['cells']:,} channels with a deposit; received {sum(r['e_in'].values()):.1f} GeV of shower energy"
            f" (family {r['e_in']['signal']:.1f}, in time {r['e_in']['intime']:.1f}, early {r['e_in']['early']:.1f}, late {r['e_in']['late']:.1f})")
        say(f"       two slices give back: family {r['e_read']['signal']:.1f}, in time {r['e_read']['intime']:.1f}, early {r['e_read']['early']:.1f}, late {r['e_read']['late']:.1f} GeV")
        say(f"       dark counts {r['dark_pe_per_slice']:.2f} per slice, width {r['dark_fc_width']:.0f} fC = {1e3 * r['noise_gev_2ts'] / math.sqrt(2):.0f} MeV per slice; pedestal {r['pedestal_fc']:.0f} fC, code {r['pedestal_code']:.0f};"
            f" level {r['zs_level']} = {r['zs_gev']:.2f} GeV above it")
        say(f"       frames kept: {r['frames']:,} of {r['cells']:,} ({r['frames_empty']:,} with no deposit); they hold {r['e_written']:.1f} GeV; largest code {r['code_max']}")
    r = N["hf"]
    say(f"  HF: {r['cells_hit_all']:,} of {r['cells']:,} channels with light; received {sum(r['pe_in'].values()):.0f} photoelectrons"
        f" (family {r['pe_in']['signal']:.0f}, in time {r['pe_in']['intime']:.0f}, early {r['pe_in']['early']:.0f}, late {r['pe_in']['late']:.0f});"
        f" the slice of interest gives back family {r['pe_read']['signal']:.0f}, in time {r['pe_read']['intime']:.0f}, early {r['pe_read']['early']:.0f}, late {r['pe_read']['late']:.0f}")
    say("")
    j = N["jet"]
    say(f"[5] OUR JET, the circle Delta R < 0.4 around (eta, phi) = ({j['eta']:.2f}, {j['phi']:.2f})")
    for grp, lab in (("ecal", "crystals"), ("hcal", "HB/HE channels")):
        g = j[grp]
        say(f"  {lab}: {g['cells']} in the circle, {g['hit']} with a deposit, {g['written']} written")
        say("       transverse energy received: " + ", ".join(f"{o} {g['et_in'][i]:.1f}" for i, o in enumerate(ORIGINS)) + " GeV")
        say("       read back by the electronics: " + ", ".join(f"{o} {g['et_read'][i]:+.1f}" for i, o in enumerate(ORIGINS)) + " GeV")
        say(f"       with noise, all frames {g['et_all']:.1f} GeV; written frames {g['et_written']:.1f} GeV; of the family, {g['et_lost_signal']:.1f} GeV sit in frames not written")
    rw = j["rows"]
    say("  vector pT of the circle, cumulative (family, + in time, + early, + late): received " + " / ".join(f"{v:.2f}" for v in rw["pt_received"])
        + "; read back " + " / ".join(f"{v:.2f}" for v in rw["pt_read"]))
    say(f"  with noise and quantisation {rw['pt_frames']:.2f} GeV; in the frames that are written {rw['pt_written']:.2f} GeV")
    if "et_bx" in j:
        say("  crowd in the circle by bunch crossing, transverse energy received [GeV] (ECAL / HCAL):")
        ec = np.array(j["et_bx"]["EB"]) + np.array(j["et_bx"]["EE"]); hc = np.array(j["et_bx"]["HB"]) + np.array(j["et_bx"]["HE"])
        say("    " + "  ".join(f"{b:+d}: {ec[i]:.1f}/{hc[i]:.1f}" for i, b in enumerate(range(-12, 4))))
    if vv:
        say("")
        say("[6] FRAMES of the hottest channels of our jet")
        for line in F:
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
        lines.append(f"   filter amplitude {P['a_zs'][j]:.1f} counts -> {P['e_read'][j]:.3f} GeV (light left {P['light'][j]:.3f}); written: {bool(P['written'][j])}")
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
        lines.append(f"   charge [fC]: {' '.join(f'{v:.0f}' for v in rel.qie_charge(P['code'][j]))}")
        lines.append("   photoelectrons by origin: " + "; ".join(f"{o}: " + " ".join(str(int(v)) for v in P['pe'][j, i]) for i, o in enumerate(ORIGINS)))
        lines.append(f"   two slices -> {P['e_read'][j]:.2f} GeV; kept: {bool(P['kept'][j])}")
    return lines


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
    r_pix, r_str, r_ecal, r_es, r_hcal, r_hf = [np.random.default_rng(s) for s in ss.spawn(6)]
    M = load(a.hits, a.mix, a.bx[0], a.bx[1])
    T, Cal = M["trk"], M["cal"]
    noise = not a.no_noise
    PX, rp = digitise_pixels(T, r_pix, noise)
    ST, rs = digitise_strips(T, r_str, noise)
    trk = {**rp, **rs}
    tot = dict(digis=sum(v["digis"] for v in trk.values()), noise=sum(v["noise"] for v in trk.values()),
               offered=sum(v["offered_all"] for v in trk.values()), in_window=sum(v["in_window_all"] for v in trk.values()),
               link={o: sum(v["link"][o] for v in trk.values()) for o in ORIGINS})
    for grp, names in (("pixels", ("PXB", "PXF")), ("strips", ("TIB", "TID", "TOB", "TEC"))):
        trk[grp] = dict(digis=sum(trk[n]["digis"] for n in names), noise=sum(trk[n]["noise"] for n in names),
                        offered=sum(trk[n]["offered_all"] for n in names), in_window=sum(trk[n]["in_window_all"] for n in names),
                        offered_by={o: sum(trk[n]["offered"][o] for n in names) for o in ORIGINS},
                        in_window_by={o: sum(trk[n]["in_window"][o] for n in names) for o in ORIGINS},
                        link={o: sum(trk[n]["link"][o] for n in names) for o in ORIGINS})
    trk["total"] = tot
    eb = {}
    for n in ("TIB", "TID", "TOB", "TEC"):
        for b, c in trk[n]["early_by_bx"].items():
            eb[b] = eb.get(b, 0) + c
    trk["strips_early_by_bx"] = eb
    pb = {}
    for n in ("PXB", "PXF"):
        for b, c in trk[n]["early_by_bx"].items():
            pb[b] = pb.get(b, 0) + c
    trk["pixels_early_by_bx"] = pb
    cells = all_cells()
    E, re = digitise_ecal(Cal, cells, r_ecal, noise, not a.no_ageing)
    ES, res_es = digitise_es(Cal, r_es, noise)
    H, rh = digitise_hbhe(Cal, cells, r_hcal, noise)
    HF, rhf = digitise_hf(Cal, cells, r_hf, noise)
    circ = json.loads((SIMDIR / "add_hits_SIM.json").read_text())["circle"]
    axis = (circ["eta"], circ["phi"])
    jet = jet_circle(E, H, axis)
    if a.mix == "all":
        jet["et_bx"] = jet_by_bx(Cal, cells, E, H, axis)
    N = dict(mix=dict(mix=a.mix, bx=list(a.bx), collisions=int(sum(M["ncol"].values())), per_bx=M["ncol"], seed=a.seed, noise=noise, ageing=not a.no_ageing,
                      trk_hits=int(len(T["det"])), cal_hits=int(len(Cal["code"]))),
             tracker=trk, ecal=re, es=res_es, hcal=rh, hf=rhf, jet=jet,
             totals=dict(digis=tot["digis"] + re["EB"]["frames"] + re["EE"]["frames"] + res_es["frames"] + rh["HB"]["frames"] + rh["HE"]["frames"] + rhf["frames"]),
             seconds=time.time() - t0)
    F = frames_of_jet(E, H, axis) if a.verbose >= 2 else []
    if a.verbose:
        narrate(N, say, a.verbose >= 2, E, H, F)
    return N, dict(T=T, PX=PX, ST=ST, E=E, ES=ES, H=H, HF=HF, axis=axis)


def save(path: Path, N, R):
    T = R["T"]
    d = {}
    for nm, D in (("pix", R["PX"]), ("str", R["ST"])):
        h = D["hit"]
        d[f"{nm}_det"] = T["det"][h]; d[f"{nm}_lay"] = T["lay"][h]
        d[f"{nm}_x"] = T["x"][h]; d[f"{nm}_y"] = T["y"][h]; d[f"{nm}_z"] = T["z"][h]
        d[f"{nm}_adc"] = D["adc"].astype(np.int16); d[f"{nm}_link"] = D["link"]; d[f"{nm}_bx"] = T["bx"][h]
    for nm in ("TIB", "TID", "TOB", "TEC"):
        d[f"noise_{nm}"] = R["ST"]["noise"][nm].astype(np.int16)
    for nm in ("EB", "EE"):
        P = R["E"][nm]
        d[f"{nm}_code"] = P["codes"]; d[f"{nm}_adc"] = P["adc"]; d[f"{nm}_gid"] = P["gid"]; d[f"{nm}_written"] = P["written"]
        d[f"{nm}_e_read"] = P["e_read"].astype(np.float32); d[f"{nm}_e_org"] = P["e_org"].astype(np.float32); d[f"{nm}_e_in"] = P["E_in"].astype(np.float32)
        d[f"{nm}_tp"] = P["tp_et"].astype(np.float32); d[f"{nm}_tt"] = P["tt"].astype(np.int32); d[f"{nm}_full"] = P["full_tt"]
        d[f"{nm}_a_zs"] = P["a_zs"].astype(np.float32); d[f"{nm}_light"] = P["light"].astype(np.float32)
    d["ES_code"] = R["ES"]["codes"]; d["ES_adc"] = R["ES"]["adc"]; d["ES_keep"] = R["ES"]["keep"]
    for nm in ("HB", "HE"):
        P = R["H"][nm]
        d[f"{nm}_code"] = P["codes"]; d[f"{nm}_qie"] = P["code"]; d[f"{nm}_kept"] = P["kept"]
        d[f"{nm}_e_read"] = P["e_read"].astype(np.float32); d[f"{nm}_e_org"] = P["e_org"].astype(np.float32); d[f"{nm}_e_in"] = P["E_in"].astype(np.float32)
    P = R["HF"]
    d["HF_code"] = P["codes"]; d["HF_qie"] = P["code"]; d["HF_pe_read"] = P["pe_read"].astype(np.float32); d["HF_pe_org"] = P["pe_org"].astype(np.float32)
    d["HF_pe_in"] = P["E_in"].astype(np.float32)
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
    t = N["tracker"]["total"]
    print(f"standalone_DIGI {name}: {t['digis']:,} tracker digis (family {t['link']['signal']:,}, noise {t['noise']:,}), "
          f"ECAL frames {N['ecal']['EB']['frames']} + {N['ecal']['EE']['frames']}, HB/HE frames {N['hcal']['HB']['frames']} + {N['hcal']['HE']['frames']}; "
          f"{N['seconds']:.0f} s")


if __name__ == "__main__":
    main()
