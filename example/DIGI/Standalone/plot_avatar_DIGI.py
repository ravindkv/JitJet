#!/usr/bin/env python3
"""The hits and their digital avatar, side by side: three small windows of the detector inside the circle of our jet.

  python3 plot_avatar_DIGI.py                 # avatar_DIGI.pdf (three pages, one per window) and plot_avatar_DIGI.json

Each page is one window (the chapter shows it at the end of the subsection of its subdetector), each column one stage,
and under the panels a few of the written numbers are spelled out bit by bit, as the electronics store them:

  left     what Geant4 left there (chapter 10): the hits of the family, in physical units
  middle   the avatar: what the front ends hold for the family digitised alone, in integers
  right    the avatar when the sixteen bunch crossings of the crowd are digitised with the family

  page 1   1.3 mm x 1.35 mm of the first layer of the barrel pixel detector, where most particles of our jet cross it:
           the hits with their energy loss in keV; the pixels written with their 8-bit count
  page 2   9 x 9 barrel crystals in the circle of our jet (the window of the circle in which the family leaves most
           in crystals whose pulse does not stand out): the energy in GeV; the sixth of the ten samples (the one at
           the peak, pedestal of 200 counts included) of every frame
  page 3   the HCAL towers of one azimuth through the hottest tile of our jet, tower index against depth: the shower
           energy in GeV; the QIE11 code of the slice of interest of every frame

Every pixel with a number is above the threshold of its chip. Every crystal and every tile has a frame, so every one
has a number: coloured where the pulse stands out (the display cuts of release_DIGI.py: the tallest sample 15 counts
above the first three; two slices 20 codes above the slices before), grey where it does not. Which of them are
written is decided after the first checkpoint, in chapter 12. Nothing is recomputed for the
calorimeters: the numbers are those of ../digis_signal.npz and ../digis_mixed.npz. The pixel files keep the position of
the hit behind each digi but not the address of the pixel, so the pixel digitiser is run again here, with the seed of
the record: the digis are the same ones.

The small arrays of the three windows go to plot_avatar_DIGI.json; the film reads them from there.
Dependencies: numpy, matplotlib; standalone_DIGI.py, release_DIGI.py.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

import release_DIGI as rel
import standalone_DIGI as dg

HERE = Path(__file__).resolve().parent
sim = dg.sim
PATCH = (0.13, 0.135)                   # cm: the pixel window along r-phi (13 pixels) and along z (9 pixels)
THEMES = {
    "paper": dict(bg="white", fg="black", dim="0.45", grid="0.82", empty="0.95", hit="#c1121f", cm_in="YlOrRd", cm_out="viridis", num_dark="black", num_light="white"),
    "film": dict(bg="#0b0e14", fg="#e8eaf0", dim="#aab2c0", grid="#2a3142", empty="#141a26", hit="#ffee66", cm_in="inferno", cm_out="viridis", num_dark="black", num_light="white"),
}


# ---------------------------------------------------------------------------------------------------- the windows
def pixel_window(axis):
    """The 1.3 mm x 1.35 mm of barrel layer 1 with most particles of the family (hits above 50 keV) inside the circle of our jet, for the family alone and with its crowd."""
    out = {}
    centre = None
    for sample, mix in (("signal", "none"), ("mixed", "all")):
        M = dg.load(dg.HERE.parent.parent / "SIM", mix, -12, 3)
        T = M["trk"]
        r_pix = np.random.default_rng(np.random.SeedSequence(1).spawn(6)[0])          # the generator of the record
        PX, _ = dg.digitise_pixels(T, r_pix, True)
        key = PX["key"]
        iu = key % 131072 - 65536
        iv = (key // 131072) % 65536 - 32768
        rest = key // (131072 * 65536)                                               # (det, layer, side, sub-layer)
        if centre is None:
            # the hits of the family in barrel layer 1 inside the circle
            x, y, z = T["x"].astype(float), T["y"].astype(float), T["z"].astype(float)
            r = np.hypot(x, y)
            eta, phi = np.arcsinh(z / np.maximum(r, 1e-9)), np.arctan2(y, x)
            dphi = (phi - axis[1] + math.pi) % (2 * math.pi) - math.pi
            m = np.flatnonzero((T["det"] == sim.PXB) & (T["lay"] == 1) & (T["origin"] == 0) & ((eta - axis[0]) ** 2 + dphi ** 2 < dg.R_JET ** 2))
            u, v = r[m] * phi[m], z[m]
            ksub = np.floor(r[m] / dg.K_SUB).astype(int)
            stiff = T["de"][m] > 50e-6                                               # a particle crossing the sensor, not a soft electron
            best, arg = -1.0, None
            for i in range(len(m)):
                inside = (np.abs(u - u[i]) < PATCH[0] / 2) & (np.abs(v - v[i]) < PATCH[1] / 2) & (ksub == ksub[i])
                score = float((inside & stiff).sum()) + 1e-3 * float(inside.sum())
                if score > best:
                    best, arg = score, i
            inside = (np.abs(u - u[arg]) < PATCH[0] / 2) & (np.abs(v - v[arg]) < PATCH[1] / 2) & (ksub == ksub[arg])
            uc, vc = float(u[inside].mean()), float(v[inside].mean())
            iu0 = int(round((uc - PATCH[0] / 2) / rel.PIX_PITCH[0])); iv0 = int(round((vc - PATCH[1] / 2) / rel.PIX_PITCH[1]))
            nu, nv = int(round(PATCH[0] / rel.PIX_PITCH[0])), int(round(PATCH[1] / rel.PIX_PITCH[1]))
            side = int(vc > 0)
            tag = ((sim.PXB * 16 + 1) * 2 + side) * 2048 + int(ksub[arg])
            centre = dict(iu0=iu0, iv0=iv0, nu=nu, nv=nv, tag=tag, radius=float(r[m][arg]), z=vc, phi=uc / float(r[m][arg]))
            hm = m[(u >= iu0 * rel.PIX_PITCH[0]) & (u < (iu0 + nu) * rel.PIX_PITCH[0]) & (v >= iv0 * rel.PIX_PITCH[1]) & (v < (iv0 + nv) * rel.PIX_PITCH[1])
                   & (ksub == ksub[arg])]
            rr = np.hypot(T["x"][hm], T["y"][hm]).astype(float)
            out["hits"] = dict(u=[float(a) for a in (rr * np.arctan2(T["y"][hm], T["x"][hm]) / rel.PIX_PITCH[0] - iu0)],
                               v=[float(a) for a in (T["z"][hm] / rel.PIX_PITCH[1] - iv0)], kev=[float(a) * 1e6 for a in T["de"][hm]])
        c = centre
        sel = (rest == c["tag"]) & (iu >= c["iu0"]) & (iu < c["iu0"] + c["nu"]) & (iv >= c["iv0"]) & (iv < c["iv0"] + c["nv"])
        grid = np.zeros((c["nu"], c["nv"]), int)
        link = np.full((c["nu"], c["nv"]), -1, int)
        grid[iu[sel] - c["iu0"], iv[sel] - c["iv0"]] = PX["adc"][sel]
        link[iu[sel] - c["iu0"], iv[sel] - c["iv0"]] = PX["link"][sel]
        out[sample] = dict(adc=grid.tolist(), link=link.tolist())
    out["where"] = centre
    return out


def crystal_window(S, Mx, axis, half=4):
    """(2 half + 1)^2 barrel crystals in the circle of our jet, with clear pulses and with many that are not."""
    code = S["EB_code"] % sim.CODE
    ie, ip = code // 360, code % 360
    det, x, y, z = sim.cell_position(S["EB_code"])
    eta, phi = np.arcsinh(z / np.hypot(x, y)), np.arctan2(y, x)
    # among the windows whose centre is in the circle: the one where the family leaves most in crystals whose pulse
    # does not stand out, with at least four that do (so that both kinds are in the picture)
    dphi = (phi - axis[1] + math.pi) % (2 * math.pi) - math.pi
    g_e = np.zeros((170, 360)); g_w = np.zeros((170, 360), bool)
    g_e[ie, ip] = S["truth_EB_e_in"][:, 0]; g_w[ie, ip] = S["EB_amp"] >= rel.DISPLAY_ECAL_ADC
    best, j = -1.0, None
    for k in np.flatnonzero(((eta - axis[0]) ** 2 + dphi ** 2 < 0.3 ** 2) & (ie >= half) & (ip >= half) & (ip < 360 - half)):
        e = g_e[ie[k] - half:ie[k] + half + 1, ip[k] - half:ip[k] + half + 1]; w = g_w[ie[k] - half:ie[k] + half + 1, ip[k] - half:ip[k] + half + 1]
        if w.sum() >= 4 and e[~w].sum() > best:
            best, j = float(e[~w].sum()), int(k)
    n = 2 * half + 1
    e_in = np.zeros((n, n)); out = {}
    for sample, D in (("signal", S), ("mixed", Mx)):
        peak = np.zeros((n, n), int); wr = np.zeros((n, n), bool); amp = np.zeros((n, n))
        for a in range(n):
            for b in range(n):
                k = int(np.flatnonzero((ie == ie[j] - half + a) & (ip == (ip[j] - half + b) % 360))[0])
                e_in[a, b] = S["truth_EB_e_in"][k, 0]
                peak[a, b] = int(D["EB_adc"][k, rel.ECAL_SOI]); wr[a, b] = bool(D["EB_amp"][k] >= rel.DISPLAY_ECAL_ADC); amp[a, b] = float(D["EB_amp"][k])
        out[sample] = dict(peak=peak.tolist(), visible=wr.tolist(), amp=amp.tolist())
    out["hits"] = dict(gev=e_in.tolist())
    out["where"] = dict(eta=float(eta[j]), phi=float(phi[j]), ieta0=int(ie[j] - half - 85), iphi0=int(ip[j] - half))
    return out


def tile_window(S, Mx, span=(3, 4)):
    """The HB and HE channels of one azimuth through the hottest tile of our jet: tower index against depth."""
    Q = json.loads((HERE / "plot_theory_DIGI.json").read_text())["hcal_frame"]
    cells = {}
    for nm in ("HB", "HE"):
        i = S[f"{nm}_code"] % sim.CODE
        det, x, y, z = sim.cell_position(S[f"{nm}_code"])
        cells[nm] = dict(ip=i % 72, dep=(i // 72) % 8, ieta=(i // (72 * 8)) % 32, side=i // (72 * 8 * 32), eta=np.arcsinh(z / np.hypot(x, y)), phi=np.arctan2(y, x))
    c = cells[Q["det"]]
    j = int(np.argmin((c["eta"] - Q["eta"]) ** 2 + (c["phi"] - Q["phi"]) ** 2))
    ieta_j, ip_j, side_j, phi_j = int(c["ieta"][j]), int(c["ip"][j]), int(c["side"][j]), float(c["phi"][j])
    towers = list(range(ieta_j - span[0], ieta_j + span[1] + 1))
    out = {"hits": {"cells": []}, "signal": {"cells": []}, "mixed": {"cells": []}}
    for nm in ("HB", "HE"):
        c = cells[nm]
        dphi = np.abs((c["phi"] - phi_j + math.pi) % (2 * math.pi) - math.pi)
        for t in towers:
            width = 2 * math.pi / (72 if t <= 20 else 36)
            for k in np.flatnonzero((c["ieta"] == t) & (c["side"] == side_j) & (dphi < width / 2)):
                base = dict(det=nm, ieta=t, depth=int(c["dep"][k]))
                out["hits"]["cells"].append(dict(base, gev=float(S[f"truth_{nm}_e_in"][k, 0])))
                for sample, D in (("signal", S), ("mixed", Mx)):
                    out[sample]["cells"].append(dict(base, code=int(D[f"{nm}_qie"][k, rel.HCAL_SOI]), visible=bool(D[f"{nm}_amp"][k] >= rel.DISPLAY_HCAL_ADC)))
    out["where"] = dict(det=Q["det"], ieta=ieta_j, depth=int(cells[Q["det"]]["dep"][j]), side=-1 if side_j == 0 else 1, phi=phi_j, towers=towers)
    return out


def prepare() -> dict:
    axis = json.loads((dg.SIMDIR / "add_hits_SIM.json").read_text())["circle"]
    S = dict(np.load(HERE.parent / "digis_signal.npz")); Mx = dict(np.load(HERE.parent / "digis_mixed.npz"))
    A = dict(pixel=pixel_window((axis["eta"], axis["phi"])), crystal=crystal_window(S, Mx, (axis["eta"], axis["phi"])), tile=tile_window(S, Mx))
    # the bookkeeping the text quotes
    px = A["pixel"]
    A["numbers"] = dict(
        pixel_hits=len(px["hits"]["kev"]), pixel_kev=float(sum(px["hits"]["kev"])),
        pixel_digis_signal=int((np.array(px["signal"]["adc"]) > 0).sum()), pixel_digis_mixed=int((np.array(px["mixed"]["adc"]) > 0).sum()),
        pixel_crowd_mixed=int((np.array(px["mixed"]["link"]) > 0).sum()),
        crystal_gev=float(np.sum(A["crystal"]["hits"]["gev"])), crystal_hit=int((np.array(A["crystal"]["hits"]["gev"]) > 0).sum()),
        crystal_visible_signal=int(np.sum(A["crystal"]["signal"]["visible"])), crystal_visible_mixed=int(np.sum(A["crystal"]["mixed"]["visible"])),
        crystal_gev_visible_signal=float(np.sum(np.array(A["crystal"]["hits"]["gev"])[np.array(A["crystal"]["signal"]["visible"])])),
        crystal_gev_visible_mixed=float(np.sum(np.array(A["crystal"]["hits"]["gev"])[np.array(A["crystal"]["mixed"]["visible"])])),
        crystal_peak_range_signal=[int(np.min(A["crystal"]["signal"]["peak"])), int(np.max(A["crystal"]["signal"]["peak"]))],
        crystal_peak_range_mixed=[int(np.min(A["crystal"]["mixed"]["peak"])), int(np.max(A["crystal"]["mixed"]["peak"]))],
        crystal_below_pedestal_signal=int((np.array(A["crystal"]["signal"]["peak"]) < 200).sum()),
        crystal_hottest=dict(gev=float(np.max(A["crystal"]["hits"]["gev"])),
                             signal=int(np.array(A["crystal"]["signal"]["peak"]).ravel()[int(np.argmax(A["crystal"]["hits"]["gev"]))]),
                             mixed=int(np.array(A["crystal"]["mixed"]["peak"]).ravel()[int(np.argmax(A["crystal"]["hits"]["gev"]))])),
        tile_cells=len(A["tile"]["hits"]["cells"]), tile_gev=float(sum(c["gev"] for c in A["tile"]["hits"]["cells"])),
        tile_hit=int(sum(c["gev"] > 0 for c in A["tile"]["hits"]["cells"])),
        tile_visible_signal=int(sum(c["visible"] for c in A["tile"]["signal"]["cells"])), tile_visible_mixed=int(sum(c["visible"] for c in A["tile"]["mixed"]["cells"])),
        tile_visible_empty_signal=int(sum(s["visible"] and h["gev"] == 0 for s, h in zip(A["tile"]["signal"]["cells"], A["tile"]["hits"]["cells"]))),
        tile_gev_visible_signal=float(sum(h["gev"] for s, h in zip(A["tile"]["signal"]["cells"], A["tile"]["hits"]["cells"]) if s["visible"])),
        tile_codes_empty_signal=sorted(int(s["code"]) for s, h in zip(A["tile"]["signal"]["cells"], A["tile"]["hits"]["cells"]) if h["gev"] == 0),
        tile_list=[dict(det=h["det"], ieta=h["ieta"], depth=h["depth"], gev=round(h["gev"], 3), code_signal=s["code"], code_mixed=m["code"], vis_signal=s["visible"], vis_mixed=m["visible"])
                   for h, s, m in zip(A["tile"]["hits"]["cells"], A["tile"]["signal"]["cells"], A["tile"]["mixed"]["cells"])])
    return A


# ---------------------------------------------------------------------------------------------------- the drawing
def _frame(ax, th, title, xlabel, ylabel):
    ax.set_facecolor(th["empty"])
    for s in ax.spines.values():
        s.set_color(th["dim"])
    ax.tick_params(colors=th["dim"], labelsize=6.5, length=2)
    ax.set_xlabel(xlabel, color=th["dim"], fontsize=7.5, labelpad=1.5); ax.set_ylabel(ylabel, color=th["dim"], fontsize=7.5, labelpad=1.5)
    if title:
        ax.set_title(title, color=th["fg"], fontsize=8.5, pad=4)


def _num(ax, x, y, s, frac, th, size):
    ax.text(x, y, s, ha="center", va="center", fontsize=size, color=th["num_light"] if frac < 0.55 else th["num_dark"])


def draw_pixel(ax, P, stage, th, title="", fs=6.0, alpha=1.0):
    nu, nv = P["where"]["nu"], P["where"]["nv"]
    _frame(ax, th, title, r"along the beam [pixels of 150 $\mu$m]", r"around the beam [pixels of 100 $\mu$m]")
    ax.set_xlim(0, nv); ax.set_ylim(0, nu); ax.set_aspect(1 / 1.5)
    for i in range(nv + 1):
        ax.axvline(i, color=th["grid"], lw=0.3)
    for i in range(nu + 1):
        ax.axhline(i, color=th["grid"], lw=0.3)
    if stage == "hits":
        h = P["hits"]
        ax.scatter(h["v"], h["u"], s=26 * alpha, color=th["hit"], marker="x", lw=1.2, zorder=5, alpha=alpha)
        done = []
        for u, v, k in sorted(zip(h["u"], h["v"], h["kev"])):
            below = any(abs(u - u2) < 0.9 and abs(v - v2) < 3.0 for u2, v2 in done)        # a neighbour's label is in the way
            done.append((u, v))
            ax.text(v + 0.25, u - 0.95 if below else u + 0.35, f"{k:.0f} keV", color=th["fg"], fontsize=fs + 0.8, zorder=6, alpha=alpha)
        return
    adc, link = np.array(P[stage]["adc"]), np.array(P[stage]["link"])
    cm = plt.get_cmap(th["cm_out"])
    for i, j in zip(*np.nonzero(adc)):
        f = 0.25 + 0.75 * adc[i, j] / 255.0
        ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor=cm(f), edgecolor="#ff3333" if link[i, j] > 0 else "none", lw=0.9, alpha=alpha, zorder=3))
        if alpha > 0.6:
            _num(ax, j + 0.5, i + 0.5, str(adc[i, j]), f, th, fs)


def draw_crystal(ax, C, stage, th, title="", fs=5.0, alpha=1.0):
    n = len(C["hits"]["gev"])
    _frame(ax, th, title, r"crystal index along the beam ($\eta$)", r"crystal index around the beam ($\varphi$)")
    ax.set_xlim(0, n); ax.set_ylim(0, n); ax.set_aspect(1.0)
    ax.set_xticks(np.arange(n) + 0.5); ax.set_yticks(np.arange(n) + 0.5)
    ax.set_xticklabels([str(C["where"]["ieta0"] + i) for i in range(n)]); ax.set_yticklabels([str(C["where"]["iphi0"] + i) for i in range(n)])
    for i in range(n + 1):
        ax.axvline(i, color=th["grid"], lw=0.3); ax.axhline(i, color=th["grid"], lw=0.3)
    e = np.array(C["hits"]["gev"])
    if stage == "hits":
        cm = plt.get_cmap(th["cm_in"])
        for a in range(n):
            for b in range(n):
                if e[a, b] <= 0:
                    continue
                f = float(np.clip((math.log10(max(e[a, b], 1e-3)) + 3) / 3.7, 0.05, 1))
                ax.add_patch(plt.Rectangle((a, b), 1, 1, facecolor=cm(f), edgecolor="none", alpha=alpha, zorder=3))
                if alpha > 0.6 and e[a, b] >= 0.005:
                    ax.text(a + 0.5, b + 0.5, f"{e[a, b]:.2f}", ha="center", va="center", fontsize=fs, color="black" if (th["cm_in"] == "YlOrRd" and f < 0.75) or (th["cm_in"] != "YlOrRd" and f > 0.6) else "white")
        return
    D = C[stage]
    cm = plt.get_cmap(th["cm_out"])
    pk, wr = np.array(D["peak"]), np.array(D["visible"])
    for a in range(n):
        for b in range(n):
            if not wr[a, b]:                                     # a frame like every other; its pulse does not stand out
                if alpha > 0.6:
                    ax.text(a + 0.5, b + 0.5, str(pk[a, b]), ha="center", va="center", fontsize=fs, color=th["dim"])
                continue
            f = float(np.clip(0.25 + 0.75 * math.log10(max(pk[a, b] - 190, 1)) / 2.1, 0.25, 1))
            ax.add_patch(plt.Rectangle((a, b), 1, 1, facecolor=cm(f), edgecolor="none", alpha=alpha, zorder=3))
            if alpha > 0.6:
                _num(ax, a + 0.5, b + 0.5, str(pk[a, b]), f, th, fs)


def draw_tile(ax, T, stage, th, title="", fs=5.5, alpha=1.0):
    tw = T["where"]["towers"]
    _frame(ax, th, title, r"tower index along the beam ($|i\eta|$)", "depth")
    ax.set_xlim(0, len(tw)); ax.set_ylim(0, 7); ax.set_aspect("auto")
    ax.set_xticks(np.arange(len(tw)) + 0.5); ax.set_xticklabels([str(t) for t in tw]); ax.set_yticks(np.arange(7) + 0.5); ax.set_yticklabels([str(d) for d in range(1, 8)])
    cells = T["hits" if stage == "hits" else stage]["cells"]
    cm = plt.get_cmap(th["cm_in"] if stage == "hits" else th["cm_out"])
    for c in T["hits"]["cells"]:
        a, b = tw.index(c["ieta"]), c["depth"] - 1
        ax.add_patch(plt.Rectangle((a, b), 1, 1, facecolor="none", edgecolor="#b5651d" if c["det"] == "HB" else "#cc3333", lw=0.5, zorder=4))
    for c in cells:
        a, b = tw.index(c["ieta"]), c["depth"] - 1
        if stage == "hits":
            if c["gev"] <= 0:
                continue
            f = float(np.clip((math.log10(max(c["gev"], 1e-3)) + 3) / 3.9, 0.05, 1))
            ax.add_patch(plt.Rectangle((a, b), 1, 1, facecolor=cm(f), edgecolor="none", alpha=alpha, zorder=3))
            if alpha > 0.6 and c["gev"] >= 0.005:
                ax.text(a + 0.5, b + 0.5, f"{c['gev']:.2f}", ha="center", va="center", fontsize=fs, color="black" if (th["cm_in"] == "YlOrRd" and f < 0.75) or (th["cm_in"] != "YlOrRd" and f > 0.6) else "white")
        elif not c["visible"]:
            if alpha > 0.6:
                ax.text(a + 0.5, b + 0.5, str(c["code"]), ha="center", va="center", fontsize=fs, color=th["dim"])
        else:
            f = float(np.clip(0.25 + 0.75 * c["code"] / 110.0, 0.25, 1))
            ax.add_patch(plt.Rectangle((a, b), 1, 1, facecolor=cm(f), edgecolor="none", alpha=alpha, zorder=3))
            if alpha > 0.6:
                _num(ax, a + 0.5, b + 0.5, str(c["code"]), f, th, fs)


DRAW = {"pixel": draw_pixel, "crystal": draw_crystal, "tile": draw_tile}
COLUMNS = [("hits", "hits of the family (chapter 10)"), ("signal", "avatar: the family alone"), ("mixed", "avatar: with its crowd")]
ROWS = [("pixel", "pixels, barrel layer 1"), ("crystal", "barrel crystals"), ("tile", "HCAL tiles")]


# ---------------------------------------------------------------------------------------------------- the bits
def bits(value: int, n: int) -> str:
    """A whole number as the n bits the electronics store, most significant first."""
    return format(int(value) & ((1 << n) - 1), f"0{n}b")


def bit_examples(A) -> dict:
    """A few numbers of each window as bits: (label, [(text of a group of bits, kind)], value). The pixel count is 8
    bits; a sample of a crystal is a word of 14 bits, two for the gain (01: x12, 10: x6, 11: x1) and twelve for the
    count; a code of the QIE11 is 8 bits, two for the range and six for the step."""
    out = {}
    adc = np.array(A["pixel"]["signal"]["adc"])
    v = np.sort(adc[adc > 0])
    pick = [int(v[0]), int(v[len(v) // 2]), int(v[-1])] if len(v) else []
    out["pixel"] = [dict(value=c, groups=[(bits(c, 8), "value")]) for c in pick]
    pk = np.array(A["crystal"]["signal"]["peak"])
    v = np.sort(pk.ravel())
    pick = [int(v[0]), int(v[len(v) // 2]), int(v[-1])] if len(v) else []
    out["crystal"] = [dict(value=c, groups=[("01", "head"), (bits(c, 12), "value")]) for c in pick]
    v = np.sort([c["code"] for c in A["tile"]["signal"]["cells"]])
    pick = [int(v[0]), int(v[len(v) // 2]), int(v[-1])] if len(v) else []
    out["tile"] = [dict(value=c, groups=[(bits(c >> 6, 2), "head"), (bits(c & 63, 6), "value")]) for c in pick]
    return out


BIT_TEXT = {"pixel": "as bits, 8 per pixel:",
            "crystal": "as bits, 2 (gain) + 12 (count):",
            "tile": "as bits, 2 (range) + 6 (step):"}


def bit_strip(fig, name, examples, y, th, x0=0.075, fs=8.0):
    """One line under the panels: three of the written numbers as 0s and 1s, one under each panel."""
    fig.text(x0, y, BIT_TEXT[name], fontsize=fs, color=th["fg"], va="center")
    for k, ex in enumerate(examples[:3]):
        x = 0.365 + 0.215 * k
        fig.text(x, y, f"{ex['value']} =", fontsize=fs, color=th["fg"], va="center", ha="right")
        xx = x + 0.012
        for txt, kind in ex["groups"]:
            fig.text(xx, y, txt, fontsize=fs, family="monospace", va="center", color="#c1121f" if kind == "head" else th["fg"],
                     bbox=dict(fc="#fde8e8" if kind == "head" else th["empty"], ec=th["dim"], lw=0.4, pad=1.6))
            xx += 0.0091 * len(txt) + 0.013


def figure(A, out: Path):
    """Three pages: pixels, crystals, tiles. Each has the hits, the avatar of the family alone and the avatar with the crowd,
    and under them three of the written numbers bit by bit."""
    th = THEMES["paper"]
    B = bit_examples(A)
    with PdfPages(out) as pdf:
        for name, rowlab in ROWS:
            fig = plt.figure(figsize=(7.6, 3.25))
            for c, (stage, collab) in enumerate(COLUMNS):
                ax = fig.add_axes([0.075 + 0.315 * c, 0.275, 0.265, 0.615])
                DRAW[name](ax, A[name], stage, th, collab)
                if c == 0:
                    unit = {"pixel": "energy loss [keV]", "crystal": "energy received [GeV]", "tile": "shower energy [GeV]"}[name]
                else:
                    unit = {"pixel": "8-bit count", "crystal": "sample 6 of 10 [counts]", "tile": "QIE11 code, slice 6 of 10"}[name]
                ax.text(0.02, 0.975, unit, transform=ax.transAxes, fontsize=6.5, va="top", color="0.25", bbox=dict(fc="white", ec="none", pad=1.0, alpha=0.8), zorder=9)
            fig.text(0.012, 0.275 + 0.3075, rowlab, rotation=90, fontsize=9, va="center", ha="center", weight="bold")
            bit_strip(fig, name, B[name], 0.055, th)
            pdf.savefig(fig)
            plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-o", "--output", type=Path, default=HERE / "avatar_DIGI.pdf")
    a = ap.parse_args()
    A = prepare()
    A["bits"] = bit_examples(A)
    (HERE / "plot_avatar_DIGI.json").write_text(json.dumps(A, indent=None, separators=(",", ":")))
    figure(A, a.output)
    n, w = A["numbers"], A["pixel"]["where"]
    print(f"pixel window: barrel layer 1 at r = {w['radius']:.2f} cm, z = {w['z']:.2f} cm, phi = {w['phi']:.3f}: {n['pixel_hits']} hits of the family, {n['pixel_kev']:.0f} keV; "
          f"{n['pixel_digis_signal']} pixels above threshold alone, {n['pixel_digis_mixed']} with the crowd ({n['pixel_crowd_mixed']} of them linked to the crowd)")
    print(f"crystal window: 81 crystals around (eta, phi) = ({A['crystal']['where']['eta']:.3f}, {A['crystal']['where']['phi']:.3f}): {n['crystal_hit']} with a deposit of the family, "
          f"{n['crystal_gev']:.2f} GeV; pulses that stand out: {n['crystal_visible_signal']} alone ({n['crystal_gev_visible_signal']:.2f} GeV of the family in them), "
          f"{n['crystal_visible_mixed']} with the crowd ({n['crystal_gev_visible_mixed']:.2f} GeV); sample 6 from {n['crystal_peak_range_signal']} alone, {n['crystal_peak_range_mixed']} with the crowd;"
          f" hottest {n['crystal_hottest']}; {n['crystal_below_pedestal_signal']} below the pedestal alone")
    t = A["tile"]["where"]
    print(f"tile window: {t['det']} tower {t['ieta']} depth {t['depth']}, towers {t['towers'][0]} to {t['towers'][-1]}: {n['tile_cells']} channels, {n['tile_hit']} with light of the family, "
          f"{n['tile_gev']:.1f} GeV; standing out {n['tile_visible_signal']} alone ({n['tile_visible_empty_signal']} of them without any light, {n['tile_gev_visible_signal']:.1f} GeV in them), {n['tile_visible_mixed']} with the crowd;"
          f" codes of the channels without light, alone: {n['tile_codes_empty_signal']}")
    for c in n["tile_list"]:
        if c["gev"] > 0.05 or c["vis_signal"] or c["vis_mixed"]:
            print("   ", c)
    print(f"{a.output} written")


if __name__ == "__main__":
    main()
