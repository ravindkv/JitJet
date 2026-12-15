#!/usr/bin/env python3
"""Checks of the standalone High-Level Trigger of chapter 14, each against something that is not our own code or
against the truth that earlier chapters stored. It also holds the numbers of the CMSSW run of JitJetSW (chapter 14
there, another event: its own seed), which the tables of the chapter print next to ours.

  python3 validate_HLT.py            # prints the checks, writes validate_HLT.json

  1 corrections   our evaluator of the payloads AK4PFHLT against the factors CMSSW prints for its two jets
  2 clustering    anti_kt (nearest-neighbour bookkeeping) against a brute-force anti-kT written here in ten lines;
                  the grid median rho against a plain loop over the cells
  3 round trip    RAW2DIGI of the file of chapter 13 returns every collection
  4 rec-hits      the fitted energies against the energy the crystals and tiles received in our crossing (chapter 11)
  5 tracks        full tracks against the charged particles of the family that Geant4 followed (chapter 10)
  6 vertices      the vertices against the positions of the collisions (chapter 8)
  7 jets          online jets against the true jets (chapter 7)

Dependencies: numpy; release_HLT.py; the files of chapters 7 to 13.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

import release_HLT as rh

HERE = Path(__file__).resolve().parent
EX = HERE.parent.parent
sys.path.insert(0, str(EX / "PU" / "Standalone"))

# ---------------------------------------------------------------------------- the CMSSW run of JitJetSW, chapter 14
CMSSW = dict(
    menu=dict(paths=898, hlt=754, stop_seed=656, start=98, accept=33, accept_signal_jets=16, datasets=45, streams=31),
    raw=dict(kb=1734.1, feds=678),
    rechits=dict(n=9713, et=2556.5), towers=dict(n=1958, et=2195.6),
    rho=dict(calo=26.5, pf=31.7), jets=dict(calo=192, pf=209),
    tracking=dict(pixel_clusters=17842, strip_clusters=99265, pixel_tracks=2251, pixel_vertices=27, kept=3, full=270, iter0=262, doublet=8,
                  pf_vertices=3, z=3.115, dz_um=26),
    pf=dict(n=1392, pt=2337.8),
    b=dict(gen=117.79, visible=79.8, l1=93.5, calo_raw=64.7, calo=90.4, calo_l1=0.852, calo_l2=1.642, pf_raw=79.5, pf=83.8, pf_l1=0.882, pf_l2=1.194, eta=-1.57),
    bbar=dict(gen=115.9, l1=122.5, calo_raw=152.5, calo=119.5, pf_raw=146.5, pf=120.9, pf_l1=0.839, pf_l2=0.984, eta=-3.75),
    decision=dict(best="HLT_PFJet110", margin=10.9, next="HLT_PFJet140", next_margin=-19.1, ak8=125.8, ave=102.3, ht=159.2),
    # the two jets of the log of the analyser: raw pT, eta, phi, area, rho, L1FastJet, L1FastJet x L2Relative, corrected pT
    jec=[dict(raw=146.5, eta=-3.76, phi=1.00, area=0.503, rho=31.7, l1=0.8390, total=0.8254, pt=120.9),
         dict(raw=79.5, eta=-1.57, phi=-2.08, area=0.503, rho=31.7, l1=0.8820, total=1.0533, pt=83.8)],
)


def brute_anti_kt(p4, R):
    """Anti-kT by the book: all distances, the smallest, merge or declare, again."""
    P = [np.array(p) for p in p4]; mem = [[i] for i in range(len(P))]; jets = []
    while P:
        A = np.array(P); pt, eta, phi, y = rh.kin(A)
        inv = 1.0 / np.maximum(pt, 1e-12) ** 2
        d = (y[:, None] - y[None, :]) ** 2 + ((phi[:, None] - phi[None, :] + math.pi) % (2 * math.pi) - math.pi) ** 2
        D = np.minimum(inv[:, None], inv[None, :]) * d / R ** 2
        np.fill_diagonal(D, inv)
        i, j = np.unravel_index(int(np.argmin(D)), D.shape)
        if i == j:
            jets.append((P.pop(i), mem.pop(i)))
        else:
            i, j = min(i, j), max(i, j)
            P[i] = P[i] + P[j]; mem[i] = mem[i] + mem[j]; P.pop(j); mem.pop(j)
    jets.sort(key=lambda t: -math.hypot(t[0][1], t[0][2]))
    return jets


def main():
    out = dict(cmssw=CMSSW)
    N = json.loads((HERE / "standalone_HLT_mixed.json").read_text())
    Z = np.load(HERE.parent / "hlt_mixed.npz")
    say = print
    ok_all = True

    # 1 corrections
    say("1 corrections: payload AK4PFHLT evaluated here, against the factors in the log of the CMSSW analyser")
    rows = []
    for c in CMSSW["jec"]:
        r = rh.correct("AK4PFHLT", c["raw"], c["eta"], c["phi"], c["rho"], c["area"])
        tot = r["l1"] * r["l2"]
        good = abs(r["l1"] - c["l1"]) < 2e-3 and abs(tot - c["total"]) < 2e-3
        ok_all &= good
        rows.append(dict(raw=c["raw"], eta=c["eta"], l1=r["l1"], l1_cmssw=c["l1"], total=tot, total_cmssw=c["total"], pt=c["raw"] * tot, pt_cmssw=c["pt"], ok=bool(good)))
        say(f"   raw {c['raw']:.1f} GeV at eta {c['eta']:+.2f}: L1FastJet {r['l1']:.4f} (CMSSW {c['l1']:.4f}), total {tot:.4f} ({c['total']:.4f}) -> {c['raw'] * tot:.1f} GeV ({c['pt']:.1f})  {'PASS' if good else 'FAIL'}")
    say("   (the inputs are the rounded numbers of the log: three digits of rho, area and eta)")
    out["jec"] = rows

    # 2 clustering
    rng = np.random.default_rng(14)
    pick = rng.choice(len(Z["pf_pt"]), 300, replace=False)
    p4 = rh.p4_of(Z["pf_pt"][pick], Z["pf_eta"][pick], Z["pf_phi"][pick])
    a = rh.anti_kt(p4, pt_min=0.0); b = brute_anti_kt(p4, rh.JET_R)
    same = len(a) == len(b) and all(sorted(x[1]) == sorted(y[1]) for x, y in zip(a, b))
    dmax = max(abs(math.hypot(x[0][1], x[0][2]) - math.hypot(y[0][1], y[0][2])) for x, y in zip(a, b))
    ok_all &= same
    say(f"2 clustering: 300 of our particles, anti_kt gives {len(a)} jets, the brute-force algorithm {len(b)}; same members: {same}; largest difference in pT {dmax:.1e} GeV  {'PASS' if same else 'FAIL'}")
    _, _, _, y = rh.kin(rh.p4_of(Z["pf_pt"], Z["pf_eta"], Z["pf_phi"]))
    rho, grid = rh.fixed_grid_rho(Z["pf_pt"], y, Z["pf_phi"])
    ny, nphi = grid["ny"], grid["nphi"]
    cells = []
    for iy in range(ny):
        for ip in range(nphi):
            lo, hi = -rh.RHO_MAX_Y + iy * 2 * rh.RHO_MAX_Y / ny, -rh.RHO_MAX_Y + (iy + 1) * 2 * rh.RHO_MAX_Y / ny
            f = (Z["pf_phi"] % (2 * math.pi)) / (2 * math.pi) * nphi
            cells.append(Z["pf_pt"][(y >= lo) & (y < hi) & (np.floor(f).astype(int) % nphi == ip)].sum() / grid["cell_area"])
    rho2 = float(np.median(cells))
    g = abs(rho - rho2) < 1e-9
    ok_all &= g
    say(f"   rho: {rho:.4f} from fixed_grid_rho, {rho2:.4f} from a loop over the {ny * nphi} cells  {'PASS' if g else 'FAIL'}")
    out["clustering"] = dict(n=300, jets=len(a), same=bool(same), dpt=float(dmax), rho=float(rho), rho_loop=rho2)

    # 3 round trip
    R = N["raw2digi"]
    ok_all &= R["identical"]
    say(f"3 round trip: {len(R['collections'])} collections unpacked from {R['feds']} blocks ({R['kb']:.1f} kB), all identical: {R['identical']}; the file is the one of chapter 13: {R['file_is_chapter13']}  {'PASS' if R['identical'] else 'FAIL'}")
    out["roundtrip"] = dict(collections=len(R["collections"]), identical=R["identical"])

    # 4 rec-hits
    say("4 rec-hits: the fit against the energy received in our crossing, channels that received more than 1 GeV")
    out["rechits"] = {}
    for det, alt in (("EB", "e_soi"), ("EE", "e_soi"), ("HB", "e_two"), ("HE", "e_two")):
        e, t, s = Z[f"{det}_e"], Z[f"{det}_e_true"], Z[f"{det}_{alt}"]
        m = t > 1.0
        r, rs = e[m] / t[m], s[m] / t[m]
        out["rechits"][det] = dict(n=int(m.sum()), fit_median=float(np.median(r)), fit_rms=float(r.std()), simple_median=float(np.median(rs)), simple_rms=float(rs.std()),
                                   sum_fit=float(e.sum()), sum_simple=float(s.sum()), sum_true=float(t.sum()))
        say(f"   {det}: {m.sum():4d} channels; fit / received: median {np.median(r):.3f}, spread {r.std():.3f}; simple estimate / received: median {np.median(rs):.3f}, spread {rs.std():.3f}")

    # 5 tracks against the charged particles of the family
    S = np.load(EX / "SIM" / "simhits_signal.npz")
    p4 = S["prim_p4"]; pt = np.hypot(p4[:, 1], p4[:, 2]); eta = np.arcsinh(p4[:, 3] / np.maximum(pt, 1e-9)); phi = np.arctan2(p4[:, 2], p4[:, 1])
    npix = np.array([np.unique(S["trk_lay"][(S["trk_prim"] == i) & (S["trk_det"] <= 2)]).size for i in range(len(pt))])
    rprod = np.hypot(S["prim_vtx"][:, 0], S["prim_vtx"][:, 1])
    cand = (S["prim_kind"] == 0) & (pt > 1.0) & (np.abs(eta) < 2.4) & (rprod < 2.0)
    reach = cand & (npix >= 3)
    used = np.zeros(len(Z["trk_pt"]), bool)
    res, found = [], np.zeros(len(pt), bool)
    for i in np.flatnonzero(cand):
        d = np.hypot(Z["trk_eta"] - eta[i], (Z["trk_phi"] - phi[i] + math.pi) % (2 * math.pi) - math.pi)
        d[used] = 9
        j = int(d.argmin()) if len(d) else -1
        if j >= 0 and d[j] < 0.03:
            used[j] = True; found[i] = True; res.append(Z["trk_pt"][j] / pt[i] - 1)
    res = np.array(res)
    core = res[np.abs(res) < 0.5]
    jet0 = cand & (S["prim_jet0"] > 0)
    T = dict(charged=int(cand.sum()), with3=int(reach.sum()), found=int(found.sum()), found_with3=int((found & reach).sum()),
             eff=float(found.sum() / max(cand.sum(), 1)), eff_with3=float((found & reach).sum() / max(reach.sum(), 1)),
             res_median=float(np.median(res)), res_rms=float(core.std()), res_out=int((np.abs(res) >= 0.2).sum()),
             jet_charged=int(jet0.sum()), jet_found=int((found & jet0).sum()), jet_pt=float(pt[jet0].sum()), jet_pt_found=float(pt[found & jet0].sum()),
             tracks=int(len(used)), unmatched=int((~used).sum()), unmatched_pt=float(Z["trk_pt"][~used].sum()))
    say(f"5 tracks: {T['charged']} charged particles of the family above 1 GeV, |eta| < 2.4, born within 2 cm of the beam; {T['with3']} leave hits in three pixel layers")
    say(f"   found as a full track: {T['found']} ({100 * T['eff']:.0f} %), of those with three layers {T['found_with3']} ({100 * T['eff_with3']:.0f} %)")
    say(f"   pT(track) / pT(true) - 1: median {T['res_median']:+.3f}, spread {T['res_rms']:.3f} (within 0.5), {T['res_out']} beyond 20 %")
    say(f"   in our jet: {T['jet_found']} of {T['jet_charged']} found, carrying {T['jet_pt_found']:.1f} of {T['jet_pt']:.1f} GeV")
    say(f"   of the {T['tracks']} full tracks, {T['unmatched']} ({T['unmatched_pt']:.1f} GeV) match none of them: neighbours from the crowd at a kept vertex, softer particles, wrong combinations")
    out["tracks"] = T

    # 6 vertices
    import standalone_pileup as pu
    _, coll, _, _, _ = pu.read_pileup_tables(EX / "PU" / "event_PU.lhe")
    zt = np.array([c["z"] for c in coll if c["bx"] == 0]); zs = [c["z"] for c in coll if c["kind"] == "sig"][0]
    dz = np.array([np.min(np.abs(zt - z)) for z in Z["vtx_z"]])
    near = np.array([np.sum(np.abs(zt - z) < 0.1) for z in Z["vtx_z"]])
    V = dict(collisions=int(len(zt)), vertices=int(len(dz)), z_true=float(zs), z_found=float(Z["vtx_z"][0]), dz_um=float(1e4 * (Z["vtx_z"][0] - zs)),
             within_500um=int((dz < 0.05).sum()), median_um=float(1e4 * np.median(dz)), kept=[dict(z=float(z), nearest_um=float(1e4 * d), within_1mm=int(n)) for z, d, n in zip(Z["vtx_z"][:3], dz[:3], near[:3])],
             merged=float(len(zt) / max(len(dz), 1)))
    g = abs(V["dz_um"]) < 100
    ok_all &= g
    say(f"6 vertices: {V['collisions']} collisions in our crossing, {V['vertices']} vertices; the first at z = {V['z_found']:+.4f} cm, the family's collision at {V['z_true']:+.4f} cm: {V['dz_um']:+.0f} um  {'PASS' if g else 'FAIL'}")
    say(f"   {V['within_500um']} of {V['vertices']} vertices lie within 500 um of a collision (median distance {V['median_um']:.0f} um); the three kept: "
        + "; ".join(f"z {k['z']:+.3f} cm, nearest collision {k['nearest_um']:.0f} um, {k['within_1mm']} collisions within 1 mm" for k in V["kept"]))
    out["vertices"] = V

    # 7 jets
    say("7 jets: online against true (chapter 7), jets of the family above 30 GeV")
    J = []
    for k, t in enumerate(N["true_jets"]):
        c = next((j for j in N["calo"]["list"] if j.get("true") == k), None); p = next((j for j in N["pf"]["list"] if j.get("true") == k), None)
        l1 = next((j for j in N["seeds"]["l1_jets"] if j.get("true_pt") and abs(j["true_pt"] - t["pt"]) < 0.06), None)
        J.append(dict(true=t["pt"], eta=t["eta"], l1=l1["et"] if l1 else None, calo_raw=c["raw"] if c else None, calo=c["pt"] if c else None, pf_raw=p["raw"] if p else None, pf=p["pt"] if p else None))
        f = lambda v: "   -  " if v is None else f"{v:6.1f}"
        say(f"   true {t['pt']:6.1f} at eta {t['eta']:+.2f}: L1 {f(J[-1]['l1'])}, calo {f(J[-1]['calo_raw'])} -> {f(J[-1]['calo'])}, PF {f(J[-1]['pf_raw'])} -> {f(J[-1]['pf'])}")
    r = np.array([j["pf"] / j["true"] for j in J if j["pf"]]); rc = np.array([j["calo"] / j["true"] for j in J if j["calo"]])
    say(f"   corrected / true: PF mean {r.mean():.2f}, spread {r.std():.2f}; calo (stand-in corrections) mean {rc.mean():.2f}, spread {rc.std():.2f}")
    out["jets"] = dict(list=J, pf_mean=float(r.mean()), pf_rms=float(r.std()), calo_mean=float(rc.mean()), calo_rms=float(rc.std()))
    out["all_pass"] = bool(ok_all)
    say("all checks that have a criterion: " + ("PASS" if ok_all else "FAIL"))
    (HERE / "validate_HLT.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
