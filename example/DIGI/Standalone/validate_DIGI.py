#!/usr/bin/env python3
"""The digitisers of the release without an event: what its files and formulas predict, next to what
standalone_DIGI.py found on our event and what CMSSW found on its own.

This is the middle column of the chapter's agreement table. Nothing here reads a hit. Each number is computed from
the parameters and pulse shapes of release_DIGI.py alone:

  1  the count of a pixel for the charge of a particle at right angles;
  2  the weight of the APV25 deconvolution pulse for a hit one crossing early or late (APVShapeDeco_320.txt);
  3  how many strips of an empty tracker stand above twice and above five times their noise, by formula and by a toy;
  4  the pulse of a crystal at the sample of interest for a deposit of each bunch crossing (EBShape.cc), and what a
     crowd equal in all sixteen crossings leaves in that sample;
  5  the three gains of a crystal: the size of a count and the largest energy of each;
  6  the share of an HB/HE pulse in each time slice (shape 206: SiPM pulse convolved with the light of the tile),
     and what two slices hold of a pulse of each crossing;
  7  the pedestal of an HB and an HE channel with nothing in it: dark counts, cross-talk, the QIE11 code;
  8  the muon chambers: the longest drift of a DT cell as a TDC count, the share of a CSC strip, the CSC pulse in its
     eight samples.

What is decided after the first checkpoint (the weights of the ECAL filters, the strips the FED writes, the zero
suppression of the tiles, the trigger primitives) is validated in ../../L1T/Standalone.

  python3 validate_DIGI.py > validate_DIGI.log        # two seconds; writes validate_DIGI.json

Dependencies: numpy.
"""
import json
import math
from pathlib import Path

import numpy as np

import release_DIGI as rel

HERE = Path(__file__).resolve().parent
# CMSSW_15_0_5, 2025 conditions, run 1 event 1 of JitJetSW (chapter_11_DIGI.tex / .md, refactored 2026-12): the right-hand
# column. Pairs are (signal alone, signal with its 995 pileup collisions).
CMSSW = dict(
    pix_per_hit=4800 / 1902, pxb_per_hit=3011 / 929, pxf_per_hit=1789 / 973,
    trk_hits=(10272, 2106681), trk_oot_share=1 - (10272 + 125625) / 2106681,
    pix_digis=(4800, 66773), pix_per_offered=66773 / 416362, pix_link=dict(signal=4626, intime=59922, early=2206, late=0, noise=19),
    # the strips of CMSSW are already those the FED will write (a shortcut of its digitiser): chapter 12 compares them
    strip_digis=(31602, 373891), strip_linked_signal=19418, strip_hits_signal=8370,
    # frames at or above the cut of the display (DigiAnalyzer): signal alone, library event 747 alone, mixed
    visible={"EB": (17, 5, 247), "EE": (17, 0, 61), "ES": (377, 21, 7420), "HB": (76, 66, 303), "HE": (186, 5, 901), "HO": (0, 0, 1), "HF": (50, 2, 810)},
    frames={"EB": 61200, "EE": 14648, "ES": (1247, 202, 83554), "HB": 9072, "HE": 6768, "HO": 2160, "HF": 3456},
    amp_visible={"EB": (388, 80, 4932), "EE": (675, 0, 1644), "HB": (1883, 1522, 9493), "HE": (7658, 173, 35790), "HF": (1877, 59, 26433)},
    hcal_slices=(0.63, 0.27, 0.06),
    digis=(134961, 629133), digis_library_event=109991,
    # muon digis of the signal with its pileup: all, and linked to an in-time / early / late particle
    muon={"DT": (24, 0, 23, 1), "CSC": (7216, 41, 1274, 340), "CSCwire": (263, None, None, None), "RPC": (7, 0, 0, 0), "GEM": (101, 0, 80, 21)},
    muon_signal=8, muon_all=7611)


def gauss_tail(x):
    return 0.5 * math.erfc(x / math.sqrt(2.0))


def main():
    rng = np.random.default_rng(11)
    V = {}
    print("validate_DIGI: the digitisers of CMSSW_15_0_5 without an event")
    print()
    q = 84.0 * 285.0
    V["pixel"] = dict(charge=q, adc_all=int(rel.pixel_adc(q)), adc_shared=int(rel.pixel_adc(q / 2.5)), saturation=float(47.0 * (math.atanh((255 - 148) / 203.0) + 0.711) / 0.00171 - 60.0),
                      over_threshold=q / rel.PIX_THR["BPix"], over_noise=q / rel.PIX_NOISE)
    print(f"[1] pixel: {q:.0f} electrons in one pixel -> count {V['pixel']['adc_all']}; shared by 2.5 pixels -> {V['pixel']['adc_shared']}; 255 from {V['pixel']['saturation']:.0f} electrons on;"
          f" the charge is {V['pixel']['over_threshold']:.0f} thresholds and {V['pixel']['over_noise']:.0f} times the noise")
    V["apv"] = {str(t): float(rel.apv_deco(t)) for t in (-50, -25, -20, 0, 20, 25, 50)}
    print("[2] APV25 deconvolution pulse: a hit of bx -1 is read 25 ns after its peak at " f"{V['apv']['25']:.3f}, one of bx +1 before its peak at {V['apv']['-25']:.3f},"
          f" one of bx -2 at {V['apv']['50']:.3f}")
    # 3 strips with nothing on them
    p2, p5 = gauss_tail(rel.STRIP_LOW), gauss_tail(rel.STRIP_HIGH)
    n_all = sum(rel.STRIP_N.values())
    z = rng.standard_normal((n_all // 128, 128)).astype(np.float32)
    V["strip_noise"] = dict(strips=n_all, p_two=p2, p_five=p5, two=n_all * p2, five=n_all * p5, toy_two=int((z >= rel.STRIP_LOW).sum()), toy_five=int((z >= rel.STRIP_HIGH).sum()),
                            sigma_adc={k: (rel.STRIP_NOISE_E[0] + rel.STRIP_NOISE_E[1] * rel.STRIP_LENGTH[k]) / rel.STRIP_E_PER_ADC for k in rel.STRIP_N})
    print(f"[3] strips of an empty tracker: {n_all:,} strips x {p2:.4f} = {n_all * p2:,.0f} above twice their noise (toy {V['strip_noise']['toy_two']:,});"
          f" x {p5:.2e} = {n_all * p5:.1f} above five times (toy {V['strip_noise']['toy_five']})")
    # 4 the crystal: what the sample of interest holds of a pulse of each crossing
    V["ecal_soi"] = {}
    for det in ("EB", "EE"):
        w = {int(b): float(rel.ecal_shape(det, -rel.BX_NS * b)) for b in range(-12, 4)}
        early, late = sum(v for b, v in w.items() if b < 0), sum(v for b, v in w.items() if b > 0)
        V["ecal_soi"][det] = dict(by_bx=w, early=early, late=late, steady=1 + early + late, noise_gev=rel.ECAL_NOISE[det] * rel.ECAL_LSB[det])
        print(f"[4] {det}: the sample of interest holds of a pulse of bx -1: {w[-1]:.3f}, -2: {w[-2]:.3f}, -4: {w[-4]:.3f}, -12: {w[-12]:.3f}, +1: {w[1]:.3f}, +2: {w[2]:.3f};"
              f" twelve early crossings together {early:.2f}, three late {late:.2f}: a crowd equal in all sixteen counts as {1 + early + late:.2f} crossings")
    # 5 the three gains
    V["ecal_gains"] = {}
    for det in ("EB", "EE"):
        g = {}
        for gid, gain in ((1, 12), (2, 6), (3, 1)):
            top = rel.ECAL_ADC_SWITCH if gain > 1 else rel.ECAL_ADC_MAX
            g[str(gain)] = dict(gain_id=gid, bits=rel.bits(gid, 2), count_gev=rel.ECAL_LSB[det] * 12 / gain, max_gev=(top - rel.ECAL_PEDESTAL) * rel.ECAL_LSB[det] * 12 / gain)
        V["ecal_gains"][det] = g
        print(f"[5] {det}: " + "; ".join(f"gain {k} (bits {v['bits']}): one count {1e3 * v['count_gev']:.0f} MeV, up to {v['max_gev']:.0f} GeV" for k, v in g.items()))
    # 6 the tile
    fr = rel.hcal_slice_fractions(0.0)[0]
    two0 = float(fr[rel.HCAL_SOI:rel.HCAL_SOI + 2].sum())
    two = {int(b): float(rel.hcal_slice_fractions(25.0 * b)[0][rel.HCAL_SOI:rel.HCAL_SOI + 2].sum() / two0) for b in range(-12, 4)}
    V["hcal_slices"] = [float(x) for x in fr]
    V["hcal_two"] = dict(contain=two0, by_bx=two, early=sum(v for b, v in two.items() if b < 0), late=sum(v for b, v in two.items() if b > 0))
    print(f"[6] HB/HE pulse, share per slice from the slice of interest on: {' '.join(f'{x:.3f}' for x in fr[rel.HCAL_SOI:])}; two slices hold {two0:.3f}"
          f" (CMSSW, one frame of the b jet: {CMSSW['hcal_slices']})")
    print(f"    two slices hold of a pulse of bx -1: {two[-1]:.3f}, -2: {two[-2]:.3f}, +1: {two[1]:.3f} of what they hold of ours; all early crossings {V['hcal_two']['early']:.2f}, late {V['hcal_two']['late']:.2f}")
    # 7 a channel with nothing in it
    V["hcal_noise"] = {}
    for name in ("HB", "HE"):
        lam = rel.HCAL_XTALK[name]
        mu = rel.HCAL_DARK_UA[name] * rel.BX_NS / rel.HCAL_FC_PE
        n = rng.poisson(mu, 400000)
        totpe, cur = n.copy(), n
        for _ in range(8):
            cur = rng.poisson(lam * cur); totpe += cur
        fc = totpe * rel.HCAL_FC_PE + rel.HCAL_PED_FC + rel.HCAL_PED_WIDTH * rng.standard_normal(len(n))
        code = rel.qie_code(fc)
        gev = 1.0 / (rel.HCAL_FC_PE * rel.HCAL_PE_GEV)
        V["hcal_noise"][name] = dict(dark_pe=mu, mean_fc=float(fc.mean()), rms_fc=float(fc.std()), code_median=float(np.median(code)), code_q=[float(x) for x in np.percentile(code, [16, 84])],
                                     mean_gev=float(fc.mean() * gev), rms_gev=float(fc.std() * gev))
        print(f"[7] {name}: {mu:.2f} dark counts per slice -> {fc.mean():.0f} +- {fc.std():.0f} fC = {fc.mean() * gev:.2f} +- {fc.std() * gev:.2f} GeV, code {np.median(code):.0f}"
              f" (68 % between {np.percentile(code, 16):.0f} and {np.percentile(code, 84):.0f})")
    # 8 the muon chambers
    drift = rel.DT_CELL / 2 / rel.DT_VDRIFT
    tk = (np.arange(rel.CSC_SCA_BINS) - (rel.CSC_SCA_PEAK - 1)) * rel.CSC_SCA_NS + rel.CSC_SHAPING
    V["muon"] = dict(dt_drift_max_ns=drift, dt_drift_max_counts=int(drift / rel.DT_TDC_NS), dt_offset_counts=int(rel.DT_OFFSET / rel.DT_TDC_NS),
                     dt_mm_per_count=10 * rel.DT_VDRIFT * rel.DT_TDC_NS,
                     gatti={f"{wd:g}": [float(rel.gatti_fraction(-wd / 2, wd / 2)), float(rel.gatti_fraction(wd / 2, 3 * wd / 2)), float(rel.gatti_fraction(3 * wd / 2, 5 * wd / 2))] for wd in (0.5, 1.0, 1.5)},
                     csc_pulse=[float(v) for v in rel.csc_shape(tk)], csc_fc_full=(rel.CSC_ADC_MAX - rel.CSC_PEDESTAL) / rel.CSC_GAIN)
    m = V["muon"]
    print(f"[8] DT: half a cell of {rel.DT_CELL / 2:.1f} cm at {1e4 * rel.DT_VDRIFT:.0f} um/ns is {drift:.0f} ns = {m['dt_drift_max_counts']} counts of 25/32 ns; one count is {1e3 * m['dt_mm_per_count']:.0f} um of drift")
    print("    CSC: share of the strip under the avalanche / its neighbour / the next, for strips of " + "; ".join(f"{k} cm: " + " / ".join(f"{x:.3f}" for x in v) for k, v in m["gatti"].items()))
    print("    CSC: the pulse of a prompt hit in the eight samples: " + " ".join(f"{v:.2f}" for v in m["csc_pulse"]) + f"; the 12 bits end at {m['csc_fc_full']:.0f} fC")
    V["cmssw"] = CMSSW
    (HERE / "validate_DIGI.json").write_text(json.dumps(V, indent=1))


if __name__ == "__main__":
    main()
