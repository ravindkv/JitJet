#!/usr/bin/env python3
"""The first checkpoint without an event: what the files and formulas of the release predict, next to what
standalone_L1T.py found on our event and what CMSSW found on its own.

This is the middle column of the chapter's agreement table. Each number is computed from the parameters of
release_L1T.py and release_DIGI.py alone, or is a second, independent computation of something the script does:

  1  the response of the ECAL trigger-primitive filter to a pulse of each bunch crossing;
  2  the HB/HE primitive: what a pulse of each crossing leaves after the slice before is taken off;
  3  how many towers of an empty ECAL barrel send a primitive (a toy of the correlated noise through the chain);
  4  the Layer-1 tables: which primitives they set to zero;
  5  the jet finder: a literal transcription of the loops of the C++ emulator on our towers, against the vectorised
     version of standalone_L1T.py (seeds, sums, pile-up, calibrated energy must be identical);
  6  the arithmetic of the emulator on the two jets of the CMSSW companion (its pile-up estimate and its calibration
     from the numbers it printed);
  7  the menu: the algorithms by the objects they ask for, and the single-jet ladder;
  8  the clock: rates and latency.

What happens after the yes (the zero suppression of the readout, the raw event) is checked in ../../FED/Standalone.

  python3 validate_L1T.py > validate_L1T.log        # ten seconds; writes validate_L1T.json

Dependencies: numpy.
"""
import json
import math
from pathlib import Path

import numpy as np

import release_L1T as rl
import standalone_L1T as l1
rd = rl.rd

HERE = Path(__file__).resolve().parent
LSB = rl.TOWER_LSB
# CMSSW_15_0_5, 2025 conditions, run 1 event 1 of JitJetSW (chapter_12_L1T.tex / .md): the right-hand column
CMSSW = dict(
    tp={"EB": (2448, 428, 292.0, 4.5), "EE": (1584, 167, 136.5, 7.0), "HB": (2304, 190, 155.0, 15.5), "HE": (1728, 225, 156.0, 10.5),
        "HF": (792, 705, 1064.5, 89.0), "all": (8856, 1715, 1804.0, 89.0)},
    tp_early=-1.997, tp_late=1.056, tp_steady=0.059,
    layer1=dict(towers=1799, of=5760, sum=1443.0, ecal=(428.5, 379.0), hcal=(311.0, 246.0), hf=(1064.5, 818.0)),
    jets=[dict(tag="bbar", et=122.5, eta=-3.74, phi=1.00, seed=44.5, raw=170.0, pu=53.5, net=116.5, mp=33, factor=1.05, gen=115.9),
          dict(tag="b", et=93.5, eta=-1.52, phi=-1.98, seed=14.5, raw=56.0, rings=107.5, pu=13.0, net=43.0, mp=18, factor=2.17, gen=117.8),
          dict(tag="crowd", et=39.0, eta=0.65, phi=-0.41), dict(tag="crowd", et=28.0, eta=0.39, phi=-2.85)],
    sums=dict(ETT=625.0, HTT=132.5, ETM=48.0, ETMHF=78.5, HTM=101.0, HTMHF=66.0), eg=9, tau=12,
    muon=dict(digis=7611, lcts=5, lcts_bx0=0, candidates=0),
    menu=dict(algorithms=465, fired=54, fired_objects=46, fired_jets=22, single_jet90_margin=32.5, single_jet120_margin=2.5, final_or=1))


def gauss_tail(x):
    return 0.5 * math.erfc(x / math.sqrt(2.0))


def jets_by_loops(tow):
    """Stage2Layer2JetAlgorithmFirmwareImp1::create, line by line: loops over the signed ring index and over phi."""
    seed_thr = int(math.floor(rl.L2["jetSeedThreshold"] / LSB))
    col = lambda ieta: ieta + 40 if ieta < 0 else ieta + 39
    get = lambda ieta, iphi: int(tow[col(ieta), iphi % 72]) if 1 <= abs(ieta) <= 40 else 0
    ring_sum = {ieta: int(tow[col(ieta)].sum()) for ieta in list(range(-40, 0)) + list(range(1, 41))}
    jets = []
    for ieta in list(range(-40, 0)) + list(range(1, 41)):
        for iphi in range(72):
            seed = get(ieta, iphi)
            if seed < seed_thr:
                continue
            veto, et = False, 0
            for deta in range(-4, 5):
                for dphi in range(-4, 5):
                    ietat = ieta + deta
                    if ieta > 0 and ietat <= 0:
                        ietat -= 1
                    if ieta < 0 and ietat >= 0:
                        ietat += 1
                    t = get(ietat, iphi + dphi)
                    m = rl.JET_MASK[8 - (dphi + 4)][deta + 4]
                    if (m == 1 and seed < t) or (m == 2 and seed <= t):
                        veto = True
                    et += t
            if veto:
                continue
            lo, hi = ieta - 4, ieta + 4
            if ieta > 0 and lo <= 0:
                lo -= 1
            if ieta < 0 and hi >= 0:
                hi += 1
            pu = sum(ring_sum.get(k, 0) for k in range(lo, hi + 1) if k != 0)
            pu = (pu * 9) // 72
            net = et - pu
            if net <= 0:
                continue
            hw = int(rl.jet_calibration(net, ieta)[0])
            jets.append((ieta, iphi, seed, et, pu, net, hw))
    return sorted(jets, key=lambda j: -j[-1])


def main():
    rng = np.random.default_rng(12)
    V = {}
    print("validate_L1T: the Level-1 trigger of CMSSW_15_0_5 without an event")
    print()
    print("[1] ECAL filters, response to a unit pulse of bunch crossing bx relative to bx 0")
    for det in ("EB", "EE"):
        for key, name, w, first in (("tp", "trigger primitive", rd.ECAL_TP_W, rd.ECAL_TP_FIRST),):
            r, r0 = rd.filter_response(w, first, det)
            early = sum(v for b, v in r.items() if b < 0)
            late = sum(v for b, v in r.items() if b > 0)
            p2 = sum(v for b, v in r.items() if -3 <= b <= 3)
            V[f"{det}_{key}"] = dict(in_time=r0, by_bx=r, early=early, late=late, steady=1 + early + late, phase2=p2, three=r[-1] + 1 + r[1], weight_sum=float(np.sum(w)))
            print(f"  {det} {name:17s}: early {early:+.3f}, late {late:+.3f}; a crowd equal in all sixteen crossings counts as {1 + early + late:.3f} of one;"
                  f" with bx -1..+1 only {r[-1] + 1 + r[1]:.2f}, with bx -3..+3 {p2:.2f}")
    print(f"  CMSSW companion, payload EcalSimPulseShapePhaseI: early {CMSSW['tp_early']}, late {CMSSW['tp_late']}, steady {CMSSW['tp_steady']}")
    print()
    w = rd.HCAL_TP_WEIGHT[0] / 256.0
    c1 = rd.hcal_slice_fractions(0.0)[0][rd.HCAL_SOI]
    resp = {b: float((rd.hcal_slice_fractions(25.0 * b)[0][rd.HCAL_SOI] - w * rd.hcal_slice_fractions(25.0 * b)[0][rd.HCAL_SOI - 1]) / c1) for b in range(-4, 2)}
    plain = {b: float(rd.hcal_slice_fractions(25.0 * b)[0][rd.HCAL_SOI] / c1) for b in range(-4, 2)}
    V["hcal_tp"] = dict(weight=w, contain1=float(c1), response=resp, plain=plain, steady=sum(resp.values()), steady_plain=sum(plain.values()))
    print(f"[2] HB/HE primitive = slice of our crossing - {rd.HCAL_TP_WEIGHT[0]}/256 of the slice before, over the {c1:.3f} of a pulse one slice holds:")
    print("    a pulse of bx " + ", ".join(f"{b:+d}: {resp[b]:+.3f}" for b in range(-4, 2)) + "   (without the subtraction: " + ", ".join(f"{b:+d}: {plain[b]:.3f}" for b in range(-4, 2)) + ")")
    print(f"    a crowd equal in every crossing counts as {V['hcal_tp']['steady']:.2f} of one crossing (without the subtraction {V['hcal_tp']['steady_plain']:.2f})")
    print()
    n_toy = 12000
    Lc, _ = rd.ecal_noise_cholesky("EB")
    light = float(rd.ecal_light(np.array([0.5]))[0] ** 1.52)
    f0 = rd.ECAL_TP_FIRST
    sent, sums, top = 0, 0.0, 0.0
    by_ring = []
    for ring in range(17):
        sin_t = 1.0 / math.cosh((ring + 0.5) * 0.087)
        z = np.floor(rd.ECAL_NOISE["EB"] * rng.standard_normal((n_toy, 5, 5, 10)) @ Lc.T + 0.5)          # (towers, strips, crystals, samples)
        et = (np.maximum(z + rd.ECAL_TP_BASE, 0.0) * rd.ECAL_LSB["EB"] * sin_t / max(light, rd.ECAL_TP_LIGHT_MIN)).sum(axis=2)
        fm, fc_, fp = (np.maximum(et[..., f0 + sh:f0 + sh + 5] @ rd.ECAL_TP_W, 0.0) for sh in (-1, 0, 1))
        tower = np.where((fc_ > fm) & (fc_ > fp), fc_, 0.0).sum(axis=1)
        cnt = np.floor(tower / LSB)
        sent += int((cnt > 0).sum()); sums += float(cnt.sum() * LSB); top = max(top, float(cnt.max() * LSB))
        by_ring.append(float((cnt > 0).mean()))
    frac = sent / (17 * n_toy)
    V["tp_noise"] = dict(fraction=frac, fraction_inner=by_ring[0], fraction_outer=by_ring[-1], mean_sent=sums / max(sent, 1), largest=top, light=light, expected_EB=frac * 2448)
    print(f"[3] an empty barrel tower (5 strips of 5 crystals, light {light:.2f} given back): it sends a primitive of at least one count in {100 * frac:.1f} % of the crossings"
          f" ({100 * by_ring[0]:.0f} % at eta = 0, {100 * by_ring[-1]:.0f} % at 1.44), on average {sums / max(sent, 1):.2f} GeV, the largest of {17 * n_toy:,} {top:.1f} GeV:")
    print(f"    {frac * 2448:.0f} of the 2448 barrel towers")
    print()
    V["layer1"] = {}
    for det, rings in (("ECal", range(1, 29)), ("HCal", range(1, 29)), ("HF", range(30, 42))):
        lut = rl.layer1_lut(det)
        first = [int(np.argmax(lut[i] > 0)) for i in range(lut.shape[0])]
        V["layer1"][det] = dict(first_count_kept={int(r): f for r, f in zip(rings, first)}, factor_first_bin=[float(x) for x in rl.L1_SF[det]["factors"][0]],
                                factor_last_bin=[float(x) for x in rl.L1_SF[det]["factors"][-1]], bins=[float(x) for x in rl.L1_SF[det]["et_bins"]],
                                factor_min=float(rl.L1_SF[det]["factors"][rl.L1_SF[det]["factors"] > 0].min()), factor_max=float(rl.L1_SF[det]["factors"].max()))
    e, h = V["layer1"]["ECal"]["first_count_kept"], V["layer1"]["HCal"]["first_count_kept"]
    print(f"[4] Layer-1: an ECAL primitive survives from {e[1] * LSB:.1f} GeV on in rings 1-25, from {e[26] * LSB:.1f}, {e[27] * LSB:.1f}, {e[28] * LSB:.1f} GeV in rings 26, 27, 28;")
    print(f"    an HCAL primitive from {h[1] * LSB:.1f} GeV in rings 1-15 and from {h[16] * LSB:.1f} GeV beyond; factors between {V['layer1']['ECal']['factor_min']:.2f} and {V['layer1']['ECal']['factor_max']:.2f} (ECAL),"
          f" {V['layer1']['HCal']['factor_min']:.2f} and {V['layer1']['HCal']['factor_max']:.2f} (HCAL), {V['layer1']['HF']['factor_min']:.2f} and {V['layer1']['HF']['factor_max']:.2f} (HF)")
    print()
    f = HERE.parent / "l1t_mixed.npz"
    if f.exists():
        tow = np.load(f)["tow"].astype(np.int64)
        J, _ = l1.find_jets(tow)
        ours = sorted([(j["mp"], j["iphi"], j["seed"], j["raw"], j["pu"], j["net"], j["hw"]) for j in J["all"]], key=lambda j: -j[-1])
        ref = jets_by_loops(tow)
        same = ours == ref
        V["jet_loops"] = dict(jets=len(ref), identical=bool(same), largest=ref[0][-1] * LSB if ref else 0.0)
        print(f"[5] the jet finder, loops of the emulator transcribed line by line, on the {int((tow > 0).sum())} towers of our event: {len(ref)} jets,"
              f" {'identical to' if same else 'DIFFERENT from'} the {len(ours)} of standalone_L1T.py (seed, 81 towers, pile-up, energy); largest {ref[0][-1] * LSB:.1f} GeV")
    print()
    V["cmssw_jets"] = []
    for j in CMSSW["jets"][:2]:
        net = int(j["net"] / LSB)
        hw, mult, add = (int(x) for x in rl.jet_calibration(net, j["mp"]))
        rec = dict(tag=j["tag"], net=j["net"], mult=mult, add=add, ours=hw * LSB, cmssw=j["et"])
        if "rings" in j:
            rec["pu_ours"] = (int(j["rings"] / LSB) * 9 // 72) * LSB; rec["pu_cmssw"] = j["pu"]
        V["cmssw_jets"].append(rec)
        print(f"[6] the {j['tag']} jet of the companion: {j['net']} GeV after the subtraction in ring {j['mp']} -> x {mult}/512 {add:+d} counts = {hw * LSB:.1f} GeV (CMSSW {j['et']})"
              + (f"; rings {j['rings']} GeV x 9/72 = {rec['pu_ours']:.1f} GeV (CMSSW {j['pu']})" if "rings" in j else ""))
    print()
    kinds = {}
    for a in rl.MENU["algorithms"]:
        ts = {o["type"] for o in a["objects"].values()}
        k = "muon" if any(t.startswith("MU") for t in ts) else "e/gamma" if "EG" in ts else "tau" if "TAU" in ts else "anomaly" if {"CICADA", "AXO"} & ts \
            else "jets and sums" if ts else "no object"
        kinds[k] = kinds.get(k, 0) + 1
    ladder = sorted({o["threshold"] for a in rl.MENU["algorithms"] if a["name"].startswith("L1_SingleJet") for o in a["objects"].values() if o["type"] == "JET"})
    V["menu"] = dict(name=rl.MENU["name"], algorithms=len(rl.MENU["algorithms"]), kinds=kinds, single_jet_thresholds=ladder, seeds=rl.HLT_SEEDS)
    print(f"[7] {rl.MENU['name']}: {len(rl.MENU['algorithms'])} algorithms; by the first kind of object: " + ", ".join(f"{k} {v}" for k, v in kinds.items()))
    print("    single-jet thresholds [GeV]: " + " ".join(f"{t:g}" for t in ladder))
    print()
    crossings = rl.ORBIT_HZ * rl.FILLED_BUNCHES
    lam = rl.L1_LATENCY_BX * rl.BX_NS * 1e-9 * rl.L1_RATE_HZ                        # accepts among the crossings on their way
    V["clock"] = dict(bunch_hz=rl.LHC_BUNCH_HZ, orbit_hz=rl.ORBIT_HZ, filled=rl.FILLED_BUNCHES, of=rl.ORBIT_BUNCHES, crossings_hz=crossings,
                      design_filled=rl.DESIGN_BUNCHES, design_hz=rl.ORBIT_HZ * rl.DESIGN_BUNCHES, abort_gap=rl.ABORT_GAP_BX,
                      empty_fraction=1.0 - rl.FILLED_BUNCHES / rl.ORBIT_BUNCHES, l1_hz=rl.L1_RATE_HZ, keep_one_in=crossings / rl.L1_RATE_HZ,
                      keep_one_in_ticks=rl.LHC_BUNCH_HZ / rl.L1_RATE_HZ,
                      latency_bx=rl.L1_LATENCY_BX, latency_us=rl.L1_LATENCY_BX * rl.BX_NS / 1000.0, pipeline=rl.APV_PIPELINE, buffer=rl.APV_BUFFER,
                      queue=rl.L1_LATENCY_BX, queue_filled=rl.L1_LATENCY_BX * rl.FILLED_BUNCHES / rl.ORBIT_BUNCHES, queue_yes=lam,
                      queue_p0=math.exp(-lam), queue_p1=lam * math.exp(-lam), queue_p2=1.0 - math.exp(-lam) * (1.0 + lam),
                      dt_drift_bx=rl.DT_DRIFT_BX, fibre_bx_per_100m=100.0 * rl.FIBRE_NS_PER_M / rl.BX_NS,
                      hlt_hz=rl.HLT_RATE_HZ, hlt_keep_one_in=rl.L1_RATE_HZ / rl.HLT_RATE_HZ, bytes_per_s_untriggered=crossings * rl.EVENT_SIZE_BYTES)
    c = V["clock"]
    print(f"[8] the clock: {rl.ORBIT_BUNCHES} places x {rl.ORBIT_HZ:,.1f} turns per second = {rl.LHC_BUNCH_HZ / 1e6:.2f} million ticks per second (the '40 MHz');"
          f" {rl.FILLED_BUNCHES} places filled ({100 * c['empty_fraction']:.0f} % empty) -> {crossings / 1e6:.1f} million crossings with collisions per second"
          f" (the design filling of {rl.DESIGN_BUNCHES}: {c['design_hz'] / 1e6:.1f} million)")
    print(f"    the readout follows {rl.L1_RATE_HZ / 1e3:.0f} kHz: one filled crossing in {c['keep_one_in']:.0f} (one tick in {c['keep_one_in_ticks']:.0f});"
          f" written without a trigger: {c['bytes_per_s_untriggered'] / 1e12:.0f} terabytes per second")
    print(f"    the answer after {c['latency_bx']} crossings = {c['latency_us']:.0f} microseconds; the strip memory holds {c['pipeline']} cells:"
          f" {c['latency_bx']} for the wait and {c['buffer']} for crossings that got a yes and are not read yet")
    print(f"    on their way through the trigger at any moment: {c['queue']} crossings, {c['queue_filled']:.0f} of them with collisions;"
          f" of these {c['queue_yes']:.2f} will get a yes on average (none: {100 * c['queue_p0']:.0f} %, one: {100 * c['queue_p1']:.0f} %, two or more: {100 * c['queue_p2']:.0f} %)")
    print(f"    why not at once: a drift tube needs up to {c['dt_drift_bx']} crossings to collect its charge; 100 m of fibre are {c['fibre_bx_per_100m']:.0f} crossings")
    print()
    # [9] the two muon candidates of standalone_L1T.py in the truth of chapter 10: which particle, which momentum
    M = json.loads((HERE / "standalone_L1T_mixed.json").read_text())
    Hs = np.load(HERE.parent.parent / "SIM" / "simhits_intime.npz")
    hx, hy, hz, hp, hpid = (Hs[f"mu_{k}"] for k in ("x", "y", "z", "p", "pid"))
    heta, hphi = np.arcsinh(hz / np.hypot(hx, hy)), np.arctan2(hy, hx)
    V["muon_truth"] = []
    print("[9] the muon candidates of our event in the hits of chapter 10 (simhits_intime.npz):")
    for c in M["muons"]["candidates"]:
        m = (np.abs(heta - c["eta"]) < 0.2) & (np.abs((hphi - c["phi"] + math.pi) % (2 * math.pi) - math.pi) < 0.25) & (np.abs(hpid) == 13)
        i = np.argmin(np.abs(hz[m]))
        t = dict(pid=int(hpid[m][i]), hits=int(m.sum()), p_first=float(hp[m][i]), eta_first=float(heta[m][i]), pt_first=float(hp[m][i] / math.cosh(heta[m][i])),
                 p_last=float(hp[m][np.argmax(np.abs(hz[m]))]), l1_pt=c["et"], turn=abs(c["turn"]))
        V["muon_truth"].append(t)
        print(f"    eta {c['eta']:+.2f}: {'mu+' if t['pid'] == -13 else 'mu-'}, {t['hits']} hits; at the first station p = {t['p_first']:.1f} GeV, pT = {t['pt_first']:.1f} GeV;"
              f" at the last p = {t['p_last']:.1f}; our track finder: turn {t['turn']:.3f} rad -> {t['l1_pt']:.1f} GeV")
    V["cmssw"] = CMSSW
    (HERE / "validate_L1T.json").write_text(json.dumps(V, indent=1))


if __name__ == "__main__":
    main()
