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
  6  how many ECAL towers of an empty calorimeter send a trigger primitive, by a toy of the correlated noise;
  7  the pixel count for the charge of a particle at right angles.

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
    hf_frames=3456, digis=(44172, 475110))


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
    # 6 ECAL tower noise
    for det, ncry, sin_t in (("EB", 25, 0.75),):
        Lc, _ = rel.ecal_noise_cholesky(det)
        z = rel.ECAL_NOISE[det] * rng.standard_normal((40000, ncry, 10)) @ Lc.T
        et = np.floor(z + 0.5).sum(axis=1) * rel.ECAL_LSB[det] * sin_t
        f0 = rel.ECAL_TP_FIRST
        fm, fc_, fp = (et[:, f0 + s:f0 + s + 5] @ rel.ECAL_TP_W for s in (-1, 0, 1))
        frac = float(((fc_ > fm) & (fc_ >= fp) & (fc_ >= rel.ECAL_TP_LSB)).mean())
        V["tp_noise"] = dict(fraction=frac, sigma_et=float(fc_.std()))
        print(f"[6] an empty barrel tower (25 crystals, sin(theta) = {sin_t}): filter noise {fc_.std():.2f} GeV; it sends a primitive of at least one count in {100 * frac:.1f} % of the crossings"
              f" (CMSSW, a collision that left 0.2 GeV in the barrel: {100 * CMSSW['tp_eb_noise']:.1f} %)")
    q = 84.0 * 285.0
    V["pixel"] = dict(charge=q, adc_all=int(rel.pixel_adc(q)), adc_shared=int(rel.pixel_adc(q / 2.5)), saturation=float(47.0 * (math.atanh((255 - 148) / 203.0) + 0.711) / 0.00171 - 60.0))
    print(f"[7] pixel: {q:.0f} electrons in one pixel -> count {V['pixel']['adc_all']}; shared by 2.5 pixels -> {V['pixel']['adc_shared']}; 255 from {V['pixel']['saturation']:.0f} electrons on")
    V["cmssw"] = CMSSW
    (HERE / "validate_DIGI.json").write_text(json.dumps(V, indent=1))


if __name__ == "__main__":
    main()
