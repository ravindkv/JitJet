#!/usr/bin/env python3
"""The ladders of the menu and the event: every family of single-object algorithms as a row of thresholds, with the
value of the event on it. The layout is that of the CMSSW page l1t_12_L1T_global_ladders.

  python3 plot_ladders_L1T.py                    # pages/l1t_mixed_12_L1T_ladders.png and plot_ladders_L1T.json
  python3 plot_ladders_L1T.py --sample signal

ticks: the thresholds of the algorithms of L1Menu_Collisions2025_v1_0_0 whose names match the row (read from
release_tables_L1T.json); green: the algorithm fires in standalone_L1T_<sample>.json, red: it does not. Blue triangle:
the value of the event. The e/gamma and tau rows of the CMSSW page are absent: the standalone trigger does not build
these objects.
Dependencies: numpy, matplotlib; release_L1T.py.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import release_L1T as rl

HERE = Path(__file__).resolve().parent
LSB = rl.TOWER_LSB
GREEN, RED, BLUE = "#009900", "#cc0000", "#0000dd"
TITLE = {"signal": "the family alone", "intime": "the family and its own bunch crossing", "mixed": "the family and sixteen bunch crossings"}


def rows_of(N):
    jets = sorted((j["hw"] * LSB, abs(j["eta"])) for j in N["jet_list"] if j.get("sent", True))[::-1]
    lead = lambda cut: next((e for e, a in jets if cut(a)), 0.0)
    cen = [e for e, a in jets if a < 2.52]
    mus = sorted((c["et"] for c in N["muons"]["candidates"] if c["quality"] >= 12), reverse=True)
    S = N["sums"]
    return [("SingleJet", r"leading jet, any $\eta$", r"L1_SingleJet(\d+)$", lead(lambda a: True)),
            ("SingleJet..er2p5", r"leading jet, $|\eta|$ < 2.5", r"L1_SingleJet(\d+)er2p5$", lead(lambda a: a < 2.52)),
            ("SingleJet.._FWD3p0", r"leading jet, $|\eta|$ > 3", r"L1_SingleJet(\d+)_FWD3p0$", lead(lambda a: a > 3.0)),
            ("DoubleJet..er2p5", r"second jet, $|\eta|$ < 2.5", r"L1_DoubleJet(\d+)er2p5$", cen[1] if len(cen) > 1 else 0.0),
            ("HTT..er", r"$H_T$: jets > 30 GeV, $|\eta|$ < 2.5", r"L1_HTT(\d+)er$", S["HTT"]["gev"]),
            ("ETT", r"$E_T^{\mathrm{tot}}$", r"L1_ETT(\d+)$", S["ETT"]["gev"]),
            ("ETMHF", r"$E_T^{\mathrm{miss}}$ with HF", r"L1_ETMHF(\d+)$", S["ETMHF"]["gev"]),
            ("SingleMu", r"leading $\mu$, quality $\geq$ 12", r"L1_SingleMu(\d+)$", mus[0] if mus else 0.0)]


def page(sample, out):
    N = json.loads((HERE / f"standalone_L1T_{sample}.json").read_text())
    fired = {f["name"] for f in N["menu"]["fired"]}
    rows = rows_of(N)
    fig = plt.figure(figsize=(13.96, 8.7))
    ax = fig.add_axes([0.05, 0.08, 0.53, 0.83])
    ax.set_xlim(0, 1); ax.set_ylim(-0.6, len(rows) - 0.25); ax.set_xticks([]); ax.set_yticks([])
    x0, x1 = 0.36, 0.95
    Q = dict(sample=sample, rows={})
    notes = []
    for i, (name, sub, rx, val) in enumerate(rows):
        y = len(rows) - 1 - i
        thr = sorted((float(m.group(1)), a["name"]) for a in rl.MENU["algorithms"] for m in [re.match(rx, a["name"])] if m)
        top = max([t for t, _ in thr] + [val]) * 1.06
        pos = lambda v: x0 + (x1 - x0) * (v / top) ** 0.5
        ax.text(0.012, y + 0.05, name, fontsize=14, va="center")
        ax.text(0.012, y - 0.22, sub, fontsize=8.5, va="center", color="0.4")
        ax.plot([x0 - 0.03, x1 + 0.02], [y, y], color="black", lw=1.2)
        last = -1.0
        for k, (t, nm) in enumerate(thr):
            ok = nm in fired
            col = GREEN if ok else RED
            ax.plot([pos(t), pos(t)], [y - 0.12, y + 0.12], color=col, lw=3)
            below = pos(t) - last > 0.035
            ax.text(pos(t), y - 0.19 if below else y + 0.15, f"{t:g}", ha="center", va="top" if below else "bottom", fontsize=9.5, color=col)
            if below:
                last = pos(t)
        ax.plot(pos(val), y + 0.02, "v", color=BLUE, ms=10, zorder=5)
        ax.text(pos(val) + 0.012, y + 0.44, f"{val:.1f}", color=BLUE, fontsize=11, ha="left", va="center")
        ts = [t for t, _ in thr]
        passed = [t for t, nm in thr if nm in fired]
        failed = [t for t, nm in thr if nm not in fired]
        txt = []
        if passed:
            txt.append(f"passes {max(passed):g} by {val - max(passed):.1f}")
        if failed:
            txt.append(f"fails {min(failed):g} by {min(failed) - val:.1f}")
        notes.append((name, val, ", ".join(txt)))
        Q["rows"][name] = dict(value=val, thresholds=ts, fired=passed, passes=max(passed) if passed else None, fails=min(failed) if failed else None)
    fig.text(0.05, 0.94, f"the menu and the event: {TITLE[sample]}", fontsize=15)
    x, y = 0.615, 0.925

    def line(t, col="0.1", size=12.5, dy=0.031):
        nonlocal y
        fig.text(x, y, t, fontsize=size, color=col); y -= dy
    line("chapter 12_L1T, standalone (seed 1)", size=13.5)
    line(r"$b\bar{b}$, $\hat{p}_T$ > 100 GeV; 2025 conditions, 13.6 TeV", size=13.5)
    line("no pileup" if sample == "signal" else ("63 pileup collisions, bx 0" if sample == "intime" else "960 pileup collisions, bx -12 .. +3"), size=13.5, dy=0.045)
    line("the ladders of the menu", col=BLUE, size=14, dy=0.036)
    line("ticks: thresholds (GeV); green: fired, red: not", size=11)
    line("blue triangle: the event (square-root scale)", col=BLUE, size=11, dy=0.036)
    for name, val, t in notes:
        line(f"{name}: {val:.1f} GeV", size=11, dy=0.024)
        line(f"   {t}", col="0.45", size=10, dy=0.030)
    y -= 0.008
    line("e/gamma, tau, anomaly scores: not built", col="0.45", size=10.5, dy=0.036)
    M = N["menu"]
    line(f"{M['n_fired']} of {M['algorithms']} algorithms fire, {M['n_unknown']} not evaluated;", size=11.5, dy=0.027)
    line(f"the OR of all: {'yes' if M['final_or'] else 'no'}", size=11.5)
    fig.savefig(out, dpi=100)
    plt.close(fig)
    Q["menu"] = dict(fired=M["n_fired"], algorithms=M["algorithms"], not_evaluated=M["n_unknown"])
    return Q


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", choices=["signal", "intime", "mixed"], default="mixed")
    ap.add_argument("-o", "--outdir", type=Path, default=HERE / "pages")
    a = ap.parse_args()
    a.outdir.mkdir(exist_ok=True)
    out = a.outdir / f"l1t_{a.sample}_12_L1T_ladders.png"
    Q = page(a.sample, out)
    if a.sample == "mixed":
        (HERE / "plot_ladders_L1T.json").write_text(json.dumps(Q, indent=1))
    for k, v in Q["rows"].items():
        print(f"{k}: {v['value']:.1f}  passes {v['passes']}  fails {v['fails']}")
    print(out.name)


if __name__ == "__main__":
    main()
