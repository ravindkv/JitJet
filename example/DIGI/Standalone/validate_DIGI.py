#!/usr/bin/env python3
"""The digitisers of the release without an event: what its files and formulas predict, next to what
standalone_DIGI.py found on our event and what CMSSW found on its own.

This is the middle column of the chapter's agreement table. Nothing here reads a hit. Each number is computed from
the parameters and pulse shapes of release_DIGI.py alone:

  1  the response of the two ECAL filters (trigger primitive, readout zero suppression) to a pulse of each bunch
     crossing, from the pulse of EBShape.cc / EEShape.cc; the CMSSW companion did the same with the payload;
  2  the weight of the APV25 deconvolution pulse for a hit one crossing early or late (APVShapeDeco_320.txt);
  3  the share of an HB/HE pulse in each time slice (shape 206: SiPM pulse convolved with the light of the tile);
  4  how many strips of an empty tracker pass the zero suppression of the FED, by formula and by a toy;
  5  how many HB and HE channels of an empty calorimeter pass their zero suppression, by a toy of the dark counts;
  6  how many ECAL towers of an empty calorimeter send a trigger primitive, by a toy of the correlated noise through
     the chain of the release (crystal table, strip of five, weights, peak finder, five strips);
  7  the pixel count for the charge of a particle at right angles;
  8  the HB/HE trigger primitive: what a pulse of each bunch crossing leaves after the slice before is subtracted;
  9  the three gains of a crystal: the size of a count and the largest energy of each;
 10  the muon chambers: the longest drift of a DT cell as a TDC count, the share of a CSC strip, the CSC pulse in its
     eight samples.

  python3 validate_DIGI.py > validate_DIGI.log        # ten seconds; writes validate_DIGI.json

Dependencies: numpy.
"""
import json
import math
from pathlib import Path

import numpy as np

import release_DIGI as rel

HERE = Path(__file__).resolve().parent
# CMSSW_15_0_5, 2025 conditions, run 1 event 1 of JitJetSW (chapter_11_DIGI.tex / .md): the right-hand column
CMSSW = dict(
    pix_per_hit=4800 / 1902, pxb_per_hit=3011 / 929, pxf_per_hit=1789 / 973, pix_adc_median=69,
    strip_per_hit=19418 / 8370, strip_noise=12184, strip_cluster=3.0, strip_adc_median=64,
    trk_hits_mixed=2106681, trk_oot_share=1 - (10272 + 125625) / 2106681, pix_digis_mixed=66773, strip_digis_mixed=373891,
    pix_per_offered=66773 / 416362, strip_per_offered=373891 / 1690319,
    strip_early_share=98795 / 373891, strip_early=98795, strip_late=6757, strip_early_bx1=90157, signal_share=23650 / 440664,
    tp_early=-1.997, tp_late=1.056, tp_steady=0.059, zs_steady=0.084,
    eb_frames=(156, 766), ee_frames=(384, 623), eb_full_towers=(4, 18), es_frames=(981, 18287),
    hbhe_kept=(4459, 7075), hbhe_channels=15840, hcal_slices=(0.63, 0.27, 0.06), tp_eb_noise=327 / 2448,
    hf_frames=3456, digis=(44172, 475110),
    # trigger primitives with ET > 0, their sum and the largest [GeV]: signal alone, signal with pileup (trigprim_11_DIGI.txt)
    tp={"EB": ((368, 215.0, 3.0), (428, 292.0, 4.5)), "EE": ((131, 113.5, 6.0), (167, 136.5, 7.0)), "HB": ((69, 35.5, 1.5), (190, 155.0, 15.5)),
        "HE": ((12, 24.0, 10.0), (225, 156.0, 10.5)), "HF": ((40, 148.5, 89.0), (705, 1064.5, 89.0)), "all": ((620, 536.5, 89.0), (1715, 1804.0, 89.0))},
    tp_towers={"EB": 2448, "EE": 1584, "HB": 2304, "HE": 1728, "HF": 792},
    tp_ecal_matched=(32, 49.8, 48.0), tp_ecal_empty=(467, 280.5), tp_ecal_empty_event=(443, 268.5), tp_jet=((29.0, 22.5), (33.5, 26.5)),
    ecal_flags=dict(EB=((4, 0), (10, 1)), EE_mixed=(6, 3), EE_supercrystals=18),
    # muon digis of the signal with its pileup: all, and linked to an in-time / early / late particle
    muon={"DT": (24, 0, 23, 1), "CSC": (7216, 41, 1274, 340), "CSCwire": (263, None, None, None), "RPC": (7, 0, 0, 0), "GEM": (101, 0, 80, 21)},
    muon_hits=dict(DT=70, CSC=710, RPC=9, GEM=49), muon_signal=8, muon_all=7611)


def gauss_tail(x):
    return 0.5 * math.erfc(x / math.sqrt(2.0))


def main():
    rng = np.random.default_rng(11)
    V = {}
    print("validate_DIGI: the digitisers of CMSSW_15_0_5 without an event")
    print()
    print("[1] ECAL filters, response to a unit pulse of bunch crossing bx relative to bx 0")
    for det in ("EB", "EE"):
        for key, name, w, first in (("tp", "trigger primitive", rel.ECAL_TP_W, rel.ECAL_TP_FIRST), ("zs", "zero suppression", rel.ECAL_ZS_W, rel.ECAL_ZS_FIRST)):
            r, r0 = rel.filter_response(w, first, det)
            early = sum(v for b, v in r.items() if b < 0)
            late = sum(v for b, v in r.items() if b > 0)
            p2 = sum(v for b, v in r.items() if -3 <= b <= 3)
            V[f"{det}_{key}"] = dict(in_time=r0, by_bx=r, early=early, late=late, steady=1 + early + late, phase2=p2, three=r[-1] + 1 + r[1])
            print(f"  {det} {name:17s}: early {early:+.3f}, late {late:+.3f}; a crowd equal in all sixteen crossings counts as {1 + early + late:.3f} of one;"
                  f" with bx -1..+1 only {r[-1] + 1 + r[1]:.2f}, with bx -3..+3 {p2:.2f}")
    print(f"  CMSSW companion, payload EcalSimPulseShapePhaseI: early {CMSSW['tp_early']}, late {CMSSW['tp_late']}, steady {CMSSW['tp_steady']} (primitive), {CMSSW['zs_steady']} (zero suppression)")
    print()
    V["apv"] = {str(t): float(rel.apv_deco(t)) for t in (-50, -25, -20, 0, 20, 25, 50)}
    print("[2] APV25 deconvolution pulse: a hit of bx -1 is read 25 ns after its peak at " f"{V['apv']['25']:.3f}, one of bx +1 before its peak at {V['apv']['-25']:.3f},"
          f" one of bx -2 at {V['apv']['50']:.3f}")
    fr = rel.hcal_slice_fractions(0.0)[0]
    V["hcal_slices"] = [float(x) for x in fr]
    print(f"[3] HB/HE pulse, share per slice from the slice of interest on: {' '.join(f'{x:.3f}' for x in fr[rel.HCAL_SOI:])}; two slices hold {fr[rel.HCAL_SOI:rel.HCAL_SOI + 2].sum():.3f}"
          f" (CMSSW, one frame of the b jet: {CMSSW['hcal_slices']})")
    # 4 strips
    p2, p5 = gauss_tail(rel.STRIP_LOW), gauss_tail(rel.STRIP_HIGH)
    inner = p5 + (p2 - p5) * (1 - (1 - p2) ** 2)
    edge = p5 + (p2 - p5) * p2
    p = (126 * inner + 2 * edge) / 128
    n_all = sum(rel.STRIP_N.values())
    z = rng.standard_normal((n_all // 128, 128)).astype(np.float32)
    ab = z >= rel.STRIP_LOW
    nei = np.zeros_like(ab); nei[:, 1:] |= ab[:, :-1]; nei[:, :-1] |= ab[:, 1:]
    toy = int(((z >= rel.STRIP_HIGH) | (ab & nei)).sum())
    V["strip_noise"] = dict(strips=n_all, p=p, formula=n_all * p, toy=toy, by_det={k: v * p for k, v in rel.STRIP_N.items()})
    print(f"[4] strips of an empty tracker written by the FED: {n_all:,} strips x {p:.3e} = {n_all * p:,.0f} (formula), {toy:,} (toy); CMSSW {CMSSW['strip_noise']:,}")
    # 5 HCAL
    V["hcal_noise"] = {}
    tot = 0.0
    for name, nch in (("HB", 9072), ("HE", 6768)):
        lam = rel.HCAL_XTALK[name]
        mu = rel.HCAL_DARK_UA[name] * rel.BX_NS / rel.HCAL_FC_PE
        n = rng.poisson(mu, 400000)
        totpe, cur = n.copy(), n
        for _ in range(8):
            cur = rng.poisson(lam * cur); totpe += cur
        fc = totpe * rel.HCAL_FC_PE + rel.HCAL_PED_FC + rel.HCAL_PED_WIDTH * rng.standard_normal(len(n))
        code = rel.qie_code(fc)
        lvl = np.floor(rel.HCAL_ZS[name]) + (rng.random(len(n)) < rel.HCAL_ZS[name] % 1)
        frac = float((code >= lvl).mean())
        V["hcal_noise"][name] = dict(dark_pe=mu, mean_fc=float(fc.mean()), rms_fc=float(fc.std()), code_median=float(np.median(code)), kept_fraction=frac, kept=frac * nch)
        tot += frac * nch
        print(f"[5] {name}: {mu:.2f} dark counts per slice -> {fc.mean():.0f} +- {fc.std():.0f} fC, code {np.median(code):.0f}; level {rel.HCAL_ZS[name]} keeps {100 * frac:.1f} % = {frac * nch:.0f} of {nch} empty channels")
    V["hcal_noise"]["total"] = tot
    print(f"    HB + HE: {tot:.0f} noise frames expected; CMSSW keeps {CMSSW['hbhe_kept'][0]} for its signal, of which at least 3600 are noise")
    # 6 ECAL tower noise: the chain of the primitive on 25 crystals of pure noise, for the 17 rings of barrel towers
    n_toy = 12000
    Lc, _ = rel.ecal_noise_cholesky("EB")
    light = float(rel.ecal_light(np.array([0.5]))[0] ** 1.52)
    f0 = rel.ECAL_TP_FIRST
    sent, sums, top = 0, 0.0, 0.0
    by_ring = []
    for ring in range(17):
        sin_t = 1.0 / math.cosh((ring + 0.5) * 0.087)
        z = np.floor(rel.ECAL_NOISE["EB"] * rng.standard_normal((n_toy, 5, 5, 10)) @ Lc.T + 0.5)          # (towers, strips, crystals, samples)
        et = (np.maximum(z + rel.ECAL_TP_BASE, 0.0) * rel.ECAL_LSB["EB"] * sin_t / max(light, rel.ECAL_TP_LIGHT_MIN)).sum(axis=2)
        fm, fc_, fp = (np.maximum(et[..., f0 + sh:f0 + sh + 5] @ rel.ECAL_TP_W, 0.0) for sh in (-1, 0, 1))
        tower = np.where((fc_ > fm) & (fc_ > fp), fc_, 0.0).sum(axis=1)
        cnt = np.floor(tower / rel.TP_LSB)
        sent += int((cnt > 0).sum()); sums += float(cnt.sum() * rel.TP_LSB); top = max(top, float(cnt.max() * rel.TP_LSB))
        by_ring.append(float((cnt > 0).mean()))
    frac = sent / (17 * n_toy)
    # the same with the baseline of the table at the pedestal: half of the noise is cut before the weights see it
    z = np.floor(rel.ECAL_NOISE["EB"] * rng.standard_normal((n_toy, 5, 5, 10)) @ Lc.T + 0.5)
    et = (np.maximum(z, 0.0) * rel.ECAL_LSB["EB"] * 0.75 / light).sum(axis=2)
    fm, fc_, fp = (np.maximum(et[..., f0 + sh:f0 + sh + 5] @ rel.ECAL_TP_W, 0.0) for sh in (-1, 0, 1))
    frac_cut = float((np.floor(np.where((fc_ > fm) & (fc_ > fp), fc_, 0.0).sum(axis=1) / rel.TP_LSB) > 0).mean())
    V["tp_noise"] = dict(fraction=frac, fraction_inner=by_ring[0], fraction_outer=by_ring[-1], mean_sent=sums / max(sent, 1), largest=top, light=light,
                         fraction_baseline_at_pedestal=frac_cut, expected_EB=frac * 2448)
    print(f"[6] an empty barrel tower (5 strips of 5 crystals, light {light:.2f} given back): it sends a primitive of at least one count in {100 * frac:.1f} % of the crossings"
          f" ({100 * by_ring[0]:.0f} % at eta = 0, {100 * by_ring[-1]:.0f} % at 1.44), on average {sums / max(sent, 1):.2f} GeV, the largest of {17 * n_toy:,} {top:.1f} GeV;")
    print(f"    {frac * 2448:.0f} of the 2448 barrel towers (CMSSW, a collision that left 0.2 GeV in the barrel: {CMSSW['tp'] and 327} = {100 * CMSSW['tp_eb_noise']:.1f} %);"
          f" with the baseline of the table at the pedestal: {100 * frac_cut:.1f} %")
    q = 84.0 * 285.0
    V["pixel"] = dict(charge=q, adc_all=int(rel.pixel_adc(q)), adc_shared=int(rel.pixel_adc(q / 2.5)), saturation=float(47.0 * (math.atanh((255 - 148) / 203.0) + 0.711) / 0.00171 - 60.0))
    print(f"[7] pixel: {q:.0f} electrons in one pixel -> count {V['pixel']['adc_all']}; shared by 2.5 pixels -> {V['pixel']['adc_shared']}; 255 from {V['pixel']['saturation']:.0f} electrons on")
    # 8 the HB/HE primitive
    w = rel.HCAL_TP_WEIGHT[0] / 256.0
    c1 = rel.hcal_slice_fractions(0.0)[0][rel.HCAL_SOI]
    resp = {b: float((rel.hcal_slice_fractions(25.0 * b)[0][rel.HCAL_SOI] - w * rel.hcal_slice_fractions(25.0 * b)[0][rel.HCAL_SOI - 1]) / c1) for b in range(-4, 2)}
    plain = {b: float(rel.hcal_slice_fractions(25.0 * b)[0][rel.HCAL_SOI] / c1) for b in range(-4, 2)}
    V["hcal_tp"] = dict(weight=w, contain1=float(c1), response=resp, plain=plain, steady=sum(max(v, -9) for v in resp.values()), steady_plain=sum(plain.values()))
    print(f"[8] HB/HE primitive = slice of our crossing - {rel.HCAL_TP_WEIGHT[0]}/256 of the slice before, over the {c1:.3f} of a pulse one slice holds:")
    print("    a pulse of bx " + ", ".join(f"{b:+d}: {resp[b]:+.3f}" for b in range(-4, 2)) + f"   (without the subtraction: " + ", ".join(f"{b:+d}: {plain[b]:.3f}" for b in range(-4, 2)) + ")")
    print(f"    a crowd equal in every crossing counts as {V['hcal_tp']['steady']:.2f} of one crossing (without the subtraction {V['hcal_tp']['steady_plain']:.2f})")
    # 9 the three gains
    V["ecal_gains"] = {}
    for det in ("EB", "EE"):
        g = {}
        for gid, gain in ((1, 12), (2, 6), (3, 1)):
            top = rel.ECAL_ADC_SWITCH if gain > 1 else rel.ECAL_ADC_MAX
            g[str(gain)] = dict(gain_id=gid, bits=rel.bits(gid, 2), count_gev=rel.ECAL_LSB[det] * 12 / gain, max_gev=(top - rel.ECAL_PEDESTAL) * rel.ECAL_LSB[det] * 12 / gain)
        V["ecal_gains"][det] = g
        print(f"[9] {det}: " + "; ".join(f"gain {k} (bits {v['bits']}): one count {1e3 * v['count_gev']:.0f} MeV, up to {v['max_gev']:.0f} GeV" for k, v in g.items()))
    # 10 the muon chambers
    drift = rel.DT_CELL / 2 / rel.DT_VDRIFT
    tk = (np.arange(rel.CSC_SCA_BINS) - (rel.CSC_SCA_PEAK - 1)) * rel.CSC_SCA_NS + rel.CSC_SHAPING
    V["muon"] = dict(dt_drift_max_ns=drift, dt_drift_max_counts=int(drift / rel.DT_TDC_NS), dt_offset_counts=int(rel.DT_OFFSET / rel.DT_TDC_NS),
                     dt_mm_per_count=10 * rel.DT_VDRIFT * rel.DT_TDC_NS,
                     gatti={f"{wd:g}": [float(rel.gatti_fraction(-wd / 2, wd / 2)), float(rel.gatti_fraction(wd / 2, 3 * wd / 2)), float(rel.gatti_fraction(3 * wd / 2, 5 * wd / 2))] for wd in (0.5, 1.0, 1.5)},
                     csc_pulse=[float(v) for v in rel.csc_shape(tk)], csc_fc_full=(rel.CSC_ADC_MAX - rel.CSC_PEDESTAL) / rel.CSC_GAIN)
    m = V["muon"]
    print(f"[10] DT: half a cell of {rel.DT_CELL / 2:.1f} cm at {1e4 * rel.DT_VDRIFT:.0f} um/ns is {drift:.0f} ns = {m['dt_drift_max_counts']} counts of 25/32 ns; one count is {1e3 * m['dt_mm_per_count']:.0f} um of drift")
    print("     CSC: share of the strip under the avalanche / its neighbour / the next, for strips of " + "; ".join(f"{k} cm: " + " / ".join(f"{x:.3f}" for x in v) for k, v in m["gatti"].items()))
    print("     CSC: the pulse of a prompt hit in the eight samples: " + " ".join(f"{v:.2f}" for v in m["csc_pulse"]) + f"; the 12 bits end at {m['csc_fc_full']:.0f} fC")
    V["cmssw"] = CMSSW
    (HERE / "validate_DIGI.json").write_text(json.dumps(V, indent=1))


if __name__ == "__main__":
    main()
