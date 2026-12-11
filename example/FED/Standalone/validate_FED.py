#!/usr/bin/env python3
"""The readout without an event: what the parameters of the release predict, next to what standalone_FED.py found on
our event and what CMSSW found on its own.

This is the middle column of the chapter's agreement table. Each number is computed from release_FED.py and
release_DIGI.py alone, or is a second, independent computation of something the script does:

  1  the six-weight filter of the ECAL readout: its response to a pulse of each bunch crossing;
  2  how many strips of an empty tracker the FED writes, by formula and by a toy;
  3  how many crystals of an empty ECAL pass the filter, from the noise after the six weights;
  4  how many HB and HE channels of an empty calorimeter pass their level, by a toy of the dark counts;
  5  the checksum of the FED trailer on the standard test string;
  6  the size of the raw event from the counts alone (headers + words per digi), against the bytes of the file;
  7  the raw file read by a second, independent reader: every block found from its trailer, every checksum redone;
  8  what the event would weigh without any zero suppression, and what that means at the Level-1 rate.

  python3 validate_FED.py > validate_FED.log        # five seconds; writes validate_FED.json

Dependencies: numpy.
"""
import json
import math
from pathlib import Path

import numpy as np

import release_FED as rf
import standalone_FED as fed
rl, rd = rf.rl, rf.rd

HERE = Path(__file__).resolve().parent
# CMSSW_15_0_5, 2025 conditions, run 1 event 1 of JitJetSW (chapter_13_FED.tex / .md): the right-hand column
CMSSW = dict(
    zs_steady=0.084,
    readout=dict(EB=(766, 61200, 18, 450, 316), EE=(623, 14648, 18, 401, 222), ES=(18287, 83554), HBHE=(7075, 15840), HB=2518, HE=4557, HO=(11, 2160), HF=3456,
                 pixels=66773, strips=373891, strips_no_link=9298, total=472483, held=629133, strip_noise_signal_alone=12184,
                 towers=dict(EB_high=1, EB_mid=10, high_tower=(5, 40, 4.5))),
    muon=dict(written=1601, held=7611, csc_strips=(1456, 7216, 8, 44), csc_wires=(79, 263, 9, 36), csc_comparators=(77, 223), csc_zero_strips=464, dt=24, rpc=(4, 7), gem=(38, 101)),
    signal=dict(EB=(20.58, 67.08), EE=(102.45, 288.62), ecal=(123.0, 355.7), above_1gev=(27, 40), ee_dark=(13, 24.86), es_mev=(228.9, 245.3)),
    raw=dict(feds=678, bytes=1775760, kb=1734.1,
             by=dict(strips=(381, 902.8, 52.1, 2.5), pixels=(108, 263.0, 15.2, 4.0), HCAL=(44, 252.5, 14.6, 24.5), ES=(40, 155.6, 9.0, 8.7), CSC=(36, 77.9, 4.5, 49.5),
                     ECAL=(54, 53.3, 3.1, 39.3), trigger=(7, 26.8, 1.5, None), other=(8, 2.4, 0.1, None))),
    roundtrip=dict(algorithms=54, final_or=1),
    y2024=dict(eb_zs_gev=0.2275, eb_zs_adc=6.5, eb_frames=1489, ecal_signal_gev=159.6, raw_kb=1767.5, hcal_level=(19.0, 6.9)),
    hbhe_noise_frames=3600)


def gauss_tail(x):
    return 0.5 * math.erfc(x / math.sqrt(2.0))


def crc16_bitwise(data: bytes) -> int:
    """The same checksum bit by bit: x^16 + x^15 + x^2 + 1, start value 0xFFFF, the most significant bit first."""
    crc = 0xFFFF
    for byte in data:
        for i in range(7, -1, -1):
            bit = ((byte >> i) & 1) ^ (crc >> 15)
            crc = (crc << 1) & 0xFFFF
            if bit:
                crc ^= rf.CRC_POLY
    return crc


def main():
    rng = np.random.default_rng(13)
    V = {}
    N = json.loads((HERE / "standalone_FED_mixed.json").read_text())
    ro = N["readout"]
    print("validate_FED: the readout after the accept and the raw event of CMSSW_15_0_5 without an event")
    print()
    print("[1] the six-weight filter of the ECAL readout, response to a unit pulse of bunch crossing bx relative to bx 0")
    for det in ("EB", "EE"):
        r, r0 = rd.filter_response(rd.ECAL_ZS_W, rd.ECAL_ZS_FIRST, det)
        early = sum(v for b, v in r.items() if b < 0)
        late = sum(v for b, v in r.items() if b > 0)
        V[f"{det}_zs"] = dict(in_time=r0, by_bx=r, early=early, late=late, steady=1 + early + late, weight_sum=float(np.sum(rd.ECAL_ZS_W)))
        print(f"  {det}: early {early:+.3f}, late {late:+.3f}; a crowd equal in all sixteen crossings counts as {1 + early + late:.3f} of one; the weights add up to {np.sum(rd.ECAL_ZS_W):+.4f}:"
              f" the pedestal drops out")
    print(f"  CMSSW companion, payload EcalSimPulseShapePhaseI: steady {CMSSW['zs_steady']}")
    print()
    p2, p5 = gauss_tail(rd.STRIP_LOW), gauss_tail(rd.STRIP_HIGH)
    inner = p5 + (p2 - p5) * (1 - (1 - p2) ** 2)
    edge = p5 + (p2 - p5) * p2
    p = (126 * inner + 2 * edge) / 128
    n_all = sum(rd.STRIP_N.values())
    z = rng.standard_normal((n_all // 128, 128)).astype(np.float32)
    ab = z >= rd.STRIP_LOW
    nei = np.zeros_like(ab); nei[:, 1:] |= ab[:, :-1]; nei[:, :-1] |= ab[:, 1:]
    toy = int(((z >= rd.STRIP_HIGH) | (ab & nei)).sum())
    V["strip_noise"] = dict(strips=n_all, p=p, p_two=p2, p_five=p5, formula=n_all * p, toy=toy, above_five=n_all * p5)
    print(f"[2] strips of an empty tracker written by the FED: {n_all:,} strips x {p:.3e} = {n_all * p:,.0f} (formula), {toy:,} (toy); of them {n_all * p5:.1f} alone above 5 sigma;"
          f" CMSSW, signal alone: {CMSSW['readout']['strip_noise_signal_alone']:,}")
    print()
    V["ecal_noise"] = {}
    for det, n in (("EB", 61200), ("EE", ro["EE"]["cells"])):
        sig = ro[det]["noise_filter_adc"]
        thr = ro[det]["zs_adc"]
        frac = gauss_tail(thr / sig)
        V["ecal_noise"][det] = dict(sigma_adc=sig, threshold_adc=thr, n_sigma=thr / sig, fraction=frac, expected=frac * n)
        print(f"[3] {det}: the noise after the six weights is {sig:.2f} counts; the threshold of {thr} counts is {thr / sig:.1f} sigma: {frac:.1e} of the empty crystals pass,"
              f" {frac * n:.1f} of {n:,}")
    print()
    V["hcal_noise"] = {}
    tot = 0.0
    for name, nch in (("HB", 9072), ("HE", 6768)):
        lam = rd.HCAL_XTALK[name]
        mu = rd.HCAL_DARK_UA[name] * rd.BX_NS / rd.HCAL_FC_PE
        n = rng.poisson(mu, 400000)
        totpe, cur = n.copy(), n
        for _ in range(8):
            cur = rng.poisson(lam * cur); totpe += cur
        fc = totpe * rd.HCAL_FC_PE + rd.HCAL_PED_FC + rd.HCAL_PED_WIDTH * rng.standard_normal(len(n))
        code = rd.qie_code(fc)
        lvl = np.floor(rd.HCAL_ZS[name]) + (rng.random(len(n)) < rd.HCAL_ZS[name] % 1)
        frac = float((code >= lvl).mean())
        V["hcal_noise"][name] = dict(dark_pe=mu, mean_fc=float(fc.mean()), rms_fc=float(fc.std()), code_median=float(np.median(code)), kept_fraction=frac, kept=frac * nch)
        tot += frac * nch
        print(f"[4] {name}: {mu:.2f} dark counts per slice -> {fc.mean():.0f} +- {fc.std():.0f} fC, code {np.median(code):.0f}; level {rd.HCAL_ZS[name]} keeps {100 * frac:.1f} % = {frac * nch:.0f} of {nch} empty channels")
    V["hcal_noise"]["total"] = tot
    print(f"    HB + HE: {tot:.0f} noise frames expected; CMSSW writes {CMSSW['readout']['HBHE'][0]} with its crowd, of which about {CMSSW['hbhe_noise_frames']} are noise")
    print()
    test = b"123456789"
    a, b = fed.crc16(test), crc16_bitwise(test)
    V["crc"] = dict(table=a, bitwise=b, expected=0xAEE7, ok=bool(a == b == 0xAEE7))
    print(f"[5] the checksum of the trailer (x^16 + x^15 + x^2 + 1, start 0xFFFF) on the test string '123456789': 0x{a:04X} by table, 0x{b:04X} bit by bit; the catalogue value is 0xAEE7")
    print()
    raw, st = N["raw"], N["pack"]["strips"]
    mu = ro["muon"]["written"]
    nfed = {k: v["feds"] for k, v in raw["by"].items()}
    exp = {}
    exp["pixels"] = 16 * nfed["pixels"] + 4 * ro["pixels"]["digis"]
    exp["strips"] = nfed["strips"] * (16 + rf.STRIP_SPECIAL_HEADER + rf.STRIP_FE_UNITS * rf.STRIP_FE_HEADER) + rf.STRIP_CHANNEL_HEADER * st["channels"] \
        + rf.STRIP_CLUSTER_HEADER * st["clusters"] + ro["strips"]["all"]["written"]
    e = N["pack"]["ecal"]
    exp["ECAL"] = nfed["ECAL"] * (16 + 8 * rf.ECAL_DCC_HEADER + 24) + 2 * e["tp"] + e["flags"] / 2 + 8 * e["towers"] + 8 * rf.ECAL_CRYSTAL_WORDS * e["frames"]
    exp["ES"] = nfed["ES"] * (16 + 8 * rf.ES_DCC_HEADER) + 8 * ro["ES"]["frames"]
    n_tp = sum(N["input"]["tp_channels"].values()) if "tp_channels" in N["input"] else 4824
    exp["HCAL"] = nfed["HCAL"] * (16 + 8 * (1 + rf.HCAL_SLOTS) + 8 + rf.HCAL_SLOTS * 2 * (rf.HCAL_UHTR_HEADER + rf.HCAL_UHTR_TRAILER)) \
        + 2 * 11 * (ro["HB"]["frames"] + ro["HE"]["frames"]) + 2 * 7 * ro["HF"]["frames"] + 2 * 2 * n_tp
    c = N["pack"]["csc"]
    exp["CSC"] = nfed["CSC"] * (16 + 8 * (rf.CSC_DDU_HEADER + rf.CSC_DDU_TRAILER)) + 2 * c["chambers"] * (rf.CSC_DMB_HEADER + rf.CSC_DMB_TRAILER) + 4 * mu["CSCwire"] \
        + c["cfebs"] * 2 * (1 + 8 * rf.CSC_CFEB_CONTROL) + 2 * 8 * c["strips_packed"]
    V["size"] = {}
    print("[6] the size of the raw event from the counts alone: headers, and the words of each digi")
    for k in ("strips", "pixels", "HCAL", "ES", "CSC", "ECAL"):
        got = raw["by"][k]["bytes"]
        V["size"][k] = dict(expected=float(exp[k]), file=got, padding=float(got - exp[k]))
        print(f"    {rf.SYSTEM_NAME[k]:20s} {exp[k]:12,.0f} bytes expected, {got:10,d} in the file ({got - exp[k]:+,.0f}: padding to words of 32 and 64 bits)")
    print()
    path = HERE.parent / "raw_mixed.dat"
    data = path.read_bytes()
    end, n, bad, by = len(data), 0, 0, {}
    while end > 0:
        tail = int.from_bytes(data[end - 8:end], "little")
        size = ((tail >> 32) & 0xFFFFFF) * 8
        blk = data[end - size:end]
        head = int.from_bytes(blk[:8], "little")
        crc = crc16_bitwise(blk[:-8] + (tail & ~(0xFFFF << 16)).to_bytes(8, "little")) if size < 2000 else fed.crc16(blk[:-8] + (tail & ~(0xFFFF << 16)).to_bytes(8, "little"))
        bad += int(crc != ((tail >> 16) & 0xFFFF)) + int(head >> 60 != 0x5) + int(tail >> 60 != 0xA)
        s = rf.system_of((head >> 8) & 0xFFF)
        by[s] = by.get(s, 0) + size
        n += 1; end -= size
    V["file"] = dict(bytes=len(data), blocks=n, bad=bad, by=by, same_as_json=bool(len(data) == raw["bytes"] and n == raw["feds"]))
    print(f"[7] {path.name}: {len(data):,} bytes; walked from its end by the lengths in the trailers: {n} blocks, {bad} with a wrong marker or checksum;"
          f" {'the same' if V['file']['same_as_json'] else 'NOT the same'} as standalone_FED.py reports")
    print()
    full = dict(strips=sum(rd.STRIP_N.values()) * 10 / 8, pixels=4 * ro["pixels"]["digis"], ECAL=(ro["EB"]["cells"] + ro["EE"]["cells"]) * 8 * rf.ECAL_CRYSTAL_WORDS,
                HCAL=2 * 11 * (ro["HB"]["cells"] + ro["HE"]["cells"]) + 2 * 7 * ro["HF"]["frames"], ES=137216 * 8)
    tot_full = sum(full.values())
    V["unsuppressed"] = dict(bytes=full, total=tot_full, ratio=tot_full / raw["bytes"], per_s_l1=tot_full * rl.L1_RATE_HZ, per_s_l1_written=raw["bytes"] * rl.L1_RATE_HZ)
    print(f"[8] without zero suppression: strips {full['strips'] / 1e6:.1f} MB (10 bits each), crystals {full['ECAL'] / 1e6:.2f} MB, tiles {full['HCAL'] / 1e6:.2f} MB, preshower {full['ES'] / 1e6:.2f} MB:"
          f" {tot_full / 1e6:.1f} MB per event, {tot_full / raw['bytes']:.1f} times what is written;")
    print(f"    at {rl.L1_RATE_HZ / 1e3:.0f} kHz: {tot_full * rl.L1_RATE_HZ / 1e12:.2f} terabytes per second instead of {raw['bytes'] * rl.L1_RATE_HZ / 1e9:.0f} gigabytes")
    V["cmssw"] = CMSSW
    (HERE / "validate_FED.json").write_text(json.dumps(V, indent=1))


if __name__ == "__main__":
    main()
