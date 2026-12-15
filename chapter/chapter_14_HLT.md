# Chapter 14 companion: The Second Checkpoint (HLT)

This is the technical companion of chapter 14, *The Second Checkpoint: High-Level Trigger*
([`chapter_14_HLT.tex`](chapter_14_HLT.tex)). The chapter gives the physics; this page says how to run the
scripts, how to read what they write, how each number of the official packages was obtained, and lists every
table the chapter quotes with the command that produced it. All files are in [`example/HLT/`](../example/HLT/)
unless stated otherwise; the CMSSW side (the 2025 HLT menu on the L1-accepted event) is in
[JitJetSW](https://github.com/ravindkv/JitJetSW), see section 4.2.

The conditions are those of Run 3 in 2025, as in chapters 8 to 13: 13.6 TeV, mu = 60 in the sixteen bunch
crossings bx = -12 ... +3, `CMSSW_15_0_5` with the global tag `150X_mcRun3_2025_realistic_v1`, HLT menu `2025v10`.

**How the book frames this stop.** The HLT is the *online* reconstruction: a lite version of the *offline*
reconstruction of Part III. Every step of the chapter points to the offline chapter that does it in full
(local reconstruction: 15, particle flow: 16, pileup mitigation: 17, jet clustering: 18, the corrections: 20 to
23). The script follows the same idea: real algorithms where a number is decided, a pocket version elsewhere.

**Every number of the chapter is the output of `standalone_HLT.py`** on the raw file of chapter 13 and the
Level-1 decision of chapter 12. Nothing in this stop is random: the script has no seed. The exceptions are the
checks of `validate_HLT.py` (the upper part of the table "checks and the two events") and the CMSSW column
(JitJetSW, another event).

> **KNOWN DEVIATION: the calorimeter-jet corrections are a stand-in.** The HLT corrects its calorimeter jets
> with the payload `AK4CaloHLT` of the global tag. Its Particle-Flow payloads (`AK4PFHLT`, `AK8PFHLT`) are
> public as text files and are ported exactly; `AK4CaloHLT` is not in the public folder. Until it is dumped,
> `release_HLT.py` (`CALO_STANDIN`) scales calorimeter jets with an offset coefficient k(|eta|) and a response
> curve read off thirteen calorimeter jets of the JitJetSW log. It affects the corrected calorimeter jets
> (72.1 GeV for our jet, the `calo` columns, the calorimeter pre-filters) and nothing else; no pre-filter
> decides by less than 14 GeV. **To replace it:** in the CMSSW area of JitJetSW dump the two levels,
> `conddb dump` of the `JetCorrectorParametersCollection` with label `AK4CaloHLT` of the global tag (or a
> `JetCorrectorDBReader` job with `payloadName = 'AK4CaloHLT'`, `printScreen = False`, `createTextFile = True`),
> put the two text files (`..._L1FastJet_AK4CaloHLT.txt`, `..._L2Relative_AK4CaloHLT.txt`) in a directory and run
> `python3 port_release_HLT.py --flat <dir with the four PF files> --calo <that directory>`; then `make figures
> records` for this chapter (`release_HLT.has_calo_payload()` switches the stand-in off) and update the numbers
> marked "stand-in" in the `.tex`.

| | |
|---|---|
| Stage | the raw event of chapter 13 at the HLT: RAW2DIGI, calorimeter jets, pixel tracks and vertices, tracks at the leading vertices, particle flow, online corrections, the decision of the jet paths |
| Standalone scripts | [`standalone_HLT.py`](../example/HLT/Standalone/standalone_HLT.py) (the six steps), [`release_HLT.py`](../example/HLT/Standalone/release_HLT.py) (parameters of the menu with their source, the jet paths, anti-kT, the grid-median rho, the evaluator of the corrections, the list `OURS`), [`port_release_HLT.py`](../example/HLT/Standalone/port_release_HLT.py) and [`release_tables_HLT.json`](../example/HLT/Standalone/release_tables_HLT.json) (the correction payloads), [`validate_HLT.py`](../example/HLT/Standalone/validate_HLT.py), [`tables_HLT.py`](../example/HLT/Standalone/tables_HLT.py), [`plot_theory_HLT.py`](../example/HLT/Standalone/plot_theory_HLT.py), [`plot_display_HLT.py`](../example/HLT/Standalone/plot_display_HLT.py), [`animate_standalone_HLT.py`](../example/HLT/Standalone/animate_standalone_HLT.py) (the film: eight scenes, seventeen narrated phases; `animate_standalone_HLT.mp4` and `.srt` are not in git) |
| Input | `example/FED/raw_<sample>.dat` and `fed_<sample>.npz` (chapter 13), `example/DIGI/digis_<sample>.npz` behind them (chapter 11), `example/L1T/Standalone/standalone_L1T_<sample>.json` (chapter 12) |
| Output | `example/HLT/hlt_<sample>.npz` (towers, rec-hits, tracks, vertices, particles, jets), `Standalone/standalone_HLT_<name>.json` (every number), `standalone_HLT.log` (`-vv`), the record `example/HLT/event_HLT.lhe`, the macros `Standalone/hlt_ledger.tex` |
| CMSSW side | [chapter 14 of JitJetSW (.tex)](https://github.com/ravindkv/JitJetSW/blob/main/Journey/doc/chapter/chapter_14_HLT.tex), [its companion (.md)](https://github.com/ravindkv/JitJetSW/blob/main/Journey/doc/chapter/chapter_14_HLT.md); linked from [`example/HLT/CMSSW/README.md`](../example/HLT/CMSSW/README.md) |

## 1. Running the standalone script

```bash
cd example/HLT/Standalone
python3 standalone_HLT.py                     # the family with its crowd (ten seconds)
python3 standalone_HLT.py --sample signal     # the family alone
python3 standalone_HLT.py -v                  # learning mode: every step with the numbers of the event
python3 standalone_HLT.py -vv --log standalone_HLT.log   # ... and the towers, tracks, particles of our jet
python3 standalone_HLT.py --all-vertices --tag allvtx --no-save    # tracks from every vertex (what offline does)
python3 standalone_HLT.py --no-l1fastjet --tag nol1 --no-save      # no offset correction (rho = 0)
python3 release_HLT.py                        # the constants, the eighteen paths, the list of what is ours
```

Needs `numpy` and `scipy` (non-negative least squares, connected components); on the Mac of the book
`/usr/bin/python3`. `make figures records` runs everything (`HLTDIR` block of the [Makefile](../Makefile)).

### What the script does

| step | what | port of | ours |
|---|---|---|---|
| 0 RAW2DIGI | reads `raw_<sample>.dat`, finds the blocks, checks lengths and CRCs, unpacks, compares with what `standalone_FED.py` packed | the unpackers of chapter 13 (`standalone_FED.read_raw`, `raw2digi`) | the cabling, as in chapter 13 |
| 1 seeds | the Level-1 bits of chapter 12; a path whose seed did not fire stops | `HLTL1TSeed` | 18 jet paths of 898 |
| 2 calorimeter jets | pulse fit with non-negative amplitudes (ECAL: ten crossings on ten samples; HBHE: crossings -1, 0, +1 on slices 1..8), towers with the thresholds of `hltTowerMakerForAll`, anti-kT R = 0.4 on towers above 0.3 GeV, grid-median rho (|y| < 5, spacing 0.55), corrections | multifit, MAHI, `CaloTowersCreator`, FastJet, `FixedGridRhoProducerFastjet` | equal weights in the fit; jet area pi R^2; **stand-in corrections** |
| 3 tracks, vertices | pixel and strip clusters; doublets, a circle through three hits, a fourth hit; vertices along z ranked by sum of pT^2 (pT clamped to 1..20 GeV), kept above 0.3 of the first; pixel tracks within 0.3 cm of a kept vertex followed through the strips | Patatrack pixel tracks and vertices, `hltTrimmedPixelVertices`, iteration 0 | roads and windows, a circle fit instead of a Kalman filter, one iteration |
| 4 particle flow | tracks are charged hadrons; towers within Delta R < 0.15 of a track's entry point are linked; excess over 0.65 sum p by more than 1.2 sqrt(E) is a photon (ECAL part) and a neutral hadron; free towers are photons / neutral hadrons / HF particles; anti-kT R = 0.4 (and 0.8); rho; corrections `AK4PFHLT`, `AK8PFHLT` | `hltParticleFlow` in spirit; the corrections exactly | the whole pocket algorithm and its two numbers |
| 5 decision | the last filter of each path; datasets and stream | the filters of the menu | prescales all 1 |

The seeds and thresholds of the paths are in `release_HLT.PATHS`. The seeds of `HLT_PFJet40/60/80` (`L1_ZeroBias`),
`HLT_PFJet110/140` (`L1_SingleJet90`), the forward, AK8 and dijet paths are those of the JitJetSW chapter
(its table of step 5); the seeds and calorimeter pre-filters of `HLT_PFJet200` and above and the pre-filter
values 10/40/50 of the three lowest paths were written from memory of the menu and are **not** checked against
`menu_14_HLT.txt` of JitJetSW. None of them decides anything on our event (those paths stop at their seed, or
pass their pre-filter by more than 20 GeV).

### The learning modes

`-v` prints seven blocks, `[0]` to `[6]`; `-vv` adds the ten hardest towers, the tracks and the particles of the
circle of our jet and three worked pulse fits. The log of the chapter:

```
[0] RAW2DIGI: raw_mixed.dat, 652 blocks, 2,076,056 bytes = 2027.4 kB; the file is the one chapter 13 wrote: True
       pixel digis            packed    95,764  unpacked    95,764  identical  
       strip digis            packed   514,983  unpacked   514,983  identical  
       ECAL frames (EB, EE)   packed     2,669  unpacked     2,669  identical  
       ECAL trigger primitives packed     4,032  unpacked     4,032  identical  
       ECAL selective-readout flags packed     3,600  unpacked     3,600  identical  
       preshower strips       packed    24,680  unpacked    24,680  identical  
       HB, HE frames          packed     5,737  unpacked     5,737  identical  
       HF frames              packed     1,728  unpacked     1,728  identical  
       HCAL trigger primitives packed     4,824  unpacked     4,824  identical  
       CSC strip digis        packed     3,040  unpacked     4,496  identical  1456 more with zero samples: the other strips of the boards that were read
       CSC wire digis         packed       175  unpacked       175  identical  
       DT digis               packed       132  unpacked       132  identical  
       RPC digis              packed        17  unpacked        17  identical  
       GEM digis              packed        74  unpacked        74  identical  
       Level-1 towers         packed     5,760  unpacked     5,760  identical  
       Level-1 jets           packed         8  unpacked         8  identical  
       Level-1 algorithm bits packed        48  unpacked        48  identical  final OR 1
[1] THE SEEDS: 48 of 465 Level-1 algorithms fired; L1 jets [GeV]: 86.0 at (-1.35, -2.75), 72.0 at (-3.58, 0.65), 59.0 at (0.22, -0.83), 58.0 at (-2.11, -1.35)
       L1_SingleJet60: fired, margin +26.0 GeV
       L1_SingleJet90: did not fire, margin -4.0 GeV
       L1_SingleJet120: did not fire, margin -34.0 GeV
       L1_SingleJet180: did not fire, margin -94.0 GeV
       of the 18 jet paths followed, 7 start their reconstruction and 11 stop at their seed: HLT_PFJet110, HLT_PFJet140, HLT_PFJet200, HLT_PFJet260, HLT_PFJet320, HLT_PFJet400, HLT_PFJet450, HLT_PFJet
...
[2] CALORIMETER JETS: rec-hits by a fit of pulses with non-negative amplitudes; towers; anti-kT R = 0.4; rho; corrections
       EB: 1,837 rec-hits, sum E 279.3 GeV, sum ET 193.2, max ET 3.23; above the tower threshold 614; fit 279.3 GeV against 506.5 of the simple estimate and 296.2 received in our crossing; other cross
       EE: 832 rec-hits, sum E 504.4 GeV, sum ET 116.3, max ET 6.69; above the tower threshold 327; fit 504.4 GeV against 1176.1 of the simple estimate and 447.6 received in our crossing; other crossi
       HB: 1,932 rec-hits, sum E 676.2 GeV, sum ET 500.4, max ET 6.56; above the tower threshold 519; fit 676.2 GeV against 877.1 of the simple estimate and 428.8 received in our crossing; other cross
       HE: 3,805 rec-hits, sum E 3377.5 GeV, sum ET 630.9, max ET 4.91; above the tower threshold 1,994; fit 3377.5 GeV against 7470.6 of the simple estimate and 3754.7 received in our crossing; other
       HF: 1,728 rec-hits, sum E 75768.9 GeV, sum ET 2114.8, max ET 17.26; above the tower threshold 1,573
       towers: 2,389 with 3347.7 GeV of ET (barrel 479.5, endcap 718.7, HF 2149.5); EM / HAD 913.5 / 2434.1
       rho = 41.86 GeV per unit area (median of 198 cells of 0.317); a jet of area 0.503 holds 21.0 GeV of it
       188 jets from 1,892 towers above 0.3 GeV; above 30 GeV: 37 raw, 6 corrected; 8 fail the identification; CORRECTIONS: STAND-IN, the payload AK4CaloHLT is not public
       calo jet   72.1 GeV (raw   55.2 x 0.777 x 1.680) at (-1.39, -2.77), 33 towers, EM fraction 0.47  <- true jet 99.8
...
[3] TRACKS AND VERTICES: pixel clusters -> doublets -> three or four hits on a helix -> vertices -> full tracks around the kept ones
       28,171 pixel clusters from 95,764 pixels; 148,884 strip clusters from 508,099 written strips
       331,735 doublets, 14,041 triplets on a circle from the beam line, 14,041 distinct sets of three or four hits, 9,752 pass pT > 0.9 GeV and the fit; 373 quadruplets, 756 triplets kept of 1768 (th
       31 pixel vertices; kept (sum pT^2 >= 0.3 x the first): 3
       vertex 0: z = +0.1540 cm, 58 tracks, sum pT^2 = 1177.4 GeV^2  kept
       vertex 1: z = +0.2877 cm, 33 tracks, sum pT^2 = 441.7 GeV^2  kept
       vertex 2: z = -0.0733 cm, 15 tracks, sum pT^2 = 438.1 GeV^2  kept
...
[4] PARTICLE FLOW: a track is a charged hadron; calorimeter energy the tracks do not explain is neutral
       charged hadron         172  sum pT    469.4 GeV
       photon                 288  sum pT    215.6 GeV
       neutral hadron         587  sum pT    656.3 GeV
       HF hadronic            771  sum pT   1526.9 GeV
       HF electromagnetic     712  sum pT    648.0 GeV
       all 2,530 particles, sum pT 3516.2 GeV; 102 groups of tracks and towers (1318 GeV of tracks on 1304 GeV of towers), 41 with an excess
       rho = 48.87 GeV per unit area; 181 jets; above 30 GeV: 44 raw, 6 corrected (payload AK4PFHLT)
       PF jet   92.9 GeV (raw   90.0 x 0.851 x 1.213) at (-1.42, -2.71), 26 particles: charged 0.78, photons 0.16, neutral 0.06, HF 0.00  <- true jet 99.8
...
[5] THE DECISION
       leading: PF jet 92.9, second 68.1, forward 68.1, AK8 107.0, calo jet 72.1, average 80.5, HT 258.1 GeV
       HLT_PFJet40          seed L1_ZeroBias              accept    value   92.9, margin  +52.9 GeV
       HLT_PFJet60          seed L1_ZeroBias              accept    value   92.9, margin  +32.9 GeV
       HLT_PFJet80          seed L1_ZeroBias              accept    value   92.9, margin  +12.9 GeV
...
[6] OUR JET, Delta R < 0.4 around the axis of chapter 7
       true jet 99.83 GeV; Level-1 jet 86.0 GeV; towers in the circle: 49 with 64.0 GeV (EM 29.2, HAD 34.8)
       calo jet: raw 55.2 x 0.777 x 1.680 = 72.1 GeV
       tracks in the circle: 16 with 70.3 GeV; from the first vertex 10 with 51.7 GeV; the hardest 17.1 GeV
       PF jet: 26 particles (16 charged hadron 70.3, 5 photon 14.6, 5 neutral hadron 5.5), raw 90.0 x 0.851 x 1.213 = 92.9 GeV

```

## 2. Reading the record

`example/HLT/event_HLT.lhe` is the record of chapter 13 with five tables appended by `tables_HLT.py`:

```
 --------  Standalone HLT Summary  (standalone_HLT.py: the family alone, with all sixteen crossings, and two variants)  ----------
 == signal (the family alone)
 raw event: 652 blocks, 575.6 kB, unpacked identical: True
 calorimeters: 5401 rec-hits, 1017 towers with 463.4 GeV, rho 2.68, 54 jets
 tracker: 1799 pixel and 8419 strip clusters, 67 pixel tracks, 2 vertices (1 kept), 45 full tracks
 particle flow: 759 particles with 514.4 GeV, rho 2.44, 70 jets
 our jet: true 99.83, L1 92.5, calo 44.5 -> 73.3, PF 71.4 x 0.996 x 1.217 -> 86.5 GeV
 decision: 5 of 18 jet paths accept: HLT_PFJet40 HLT_PFJet60 HLT_PFJet80 HLT_AK8PFJet80 HLT_PFHT180
 == mixed (with its crowd)
 ...
 --------  Standalone HLT PF Jet Listing  (corrected pT, raw pT [GeV], eta, phi, mass, particles, fractions charged / photon / neutral / HF, L1FastJet, L2Relative, true jet pT)  ----------
   0   92.89   89.96  -1.423  -2.706  14.24  26  0.78  0.16  0.06  0.00 0.8513 1.2128   99.83
   1   68.12   94.38  -3.359   0.617  20.71  28  0.00  0.00  0.00  1.00 0.6641 1.0868   94.09
   2   59.29   64.45  -2.096  -1.251  11.57  21  0.52  0.24  0.24  0.00 0.7163 1.2842   40.74
   3   55.29   56.64   0.291  -0.793   9.41  16  0.54  0.46  0.00  0.00 0.8501 1.1484   48.12
   4   50.68   55.53  -2.468  -2.508  10.90  19  0.38  0.16  0.47  0.00 0.6609 1.3807   46.40
   5   39.51   65.21  -3.403   1.447  15.68  29  0.00  0.00  0.00  1.00 0.5321 1.1388   60.45
   6   29.59   33.97  -0.926   2.016   5.29  11  0.82  0.07  0.11  0.00 0.7094 1.2280       -
 ...
 --------  Standalone HLT Vertex Listing  (z [cm], pixel tracks, sum pT^2 [GeV^2], kept)  ----------
   0   0.1540   58   1177.43 1
   1   0.2877   33    441.68 1
   2  -0.0733   15    438.07 1
   3   1.0777   82    240.72 0
   4   6.7868   28    207.84 0
 ...
 --------  Standalone HLT Decision  (path, seed, seed fired, stage reached, value, margin [GeV])  ----------
 HLT_PFJet40        L1_ZeroBias              1 accept     92.89  +52.89
 HLT_PFJet60        L1_ZeroBias              1 accept     92.89  +32.89
 HLT_PFJet80        L1_ZeroBias              1 accept     92.89  +12.89
 HLT_PFJet110       L1_SingleJet90           0 seed           -       -
 HLT_PFJet140       L1_SingleJet90           0 seed           -       -
```

Row 0 of the PF jet listing is the jet of the ledger (92.89 GeV, raw 89.96, factors 0.8513 and 1.2128). The
arrays behind the tables are in `example/HLT/hlt_mixed.npz`: `tow_*` (towers), `EB_e`, `EB_e_soi`, `EB_e_true`,
... (rec-hits: fit, simple estimate, energy received in our crossing), `pix_*` (pixel tracks), `trk_*` (full
tracks, with `trk_vertex`), `vtx_*`, `pf_*` (particles, `pf_kind` 0..4 = charged hadron, photon, neutral hadron,
HF hadronic, HF electromagnetic), `calojet_*`, `pfjet_*`, `ak8jet_*`.

## 3. Drawing the event and rendering the film

```bash
python3 plot_theory_HLT.py -o theory_HLT.pdf      # six pages, one per subsection; writes plot_theory_HLT.json
python3 plot_display_HLT.py                       # pages/hlt_mixed_14_HLT_etaphi.png, pages/hlt_signal_14_HLT_etaphi.png
../../compress_png.sh pages/hlt_*_etaphi.png
python3 animate_standalone_HLT.py --stills animate_standalone_HLT_stills.pdf --no-video   # ten key frames
python3 animate_standalone_HLT.py --print-script          # the narration, phase by phase
python3 animate_standalone_HLT.py --jobs 8                # the film (mp4 and srt; not in git), 1920x1080
```

`animate_standalone_HLT.py` is the film: eight scenes, seventeen narrated phases, built on the stage and the `Scene`
class of the film of chapter 12 and on the clock of `example/soundtrack.py` (voice alone, no music; narration clips
cached in `build/narration/HLT/`). It reads only the files of `standalone_HLT.py` (the three JSON files, `validate_HLT.json`,
`../hlt_mixed.npz` and the crystal line of `standalone_HLT.log`), so rerun the script with `-vv` before rendering. The turn-on curves of page 6 of
`theory_HLT.pdf` are a model (error functions with assumed resolutions of 12 % online and 20 % at Level-1 and
the Level-1 scale 0.86 of our jet), not a measurement: `plot_theory_HLT.json` holds its numbers (plateau of
`HLT_PFJet80` at 111 GeV, of `HLT_PFJet110` at 196 GeV, of its PF cut alone at 153; at 99.8 GeV: 0.95, 0.08,
seed 0.41). The six TikZ sketches are `chapter/tikz/hlt_{path,farm,tracks,pf,jec,efficiency}.tex`.

## 4. Validation from official packages

### 4.1 Checks against references (`validate_HLT.py`)

```bash
python3 validate_HLT.py > validate_HLT.log        # writes validate_HLT.json
```

```
1 corrections: payload AK4PFHLT evaluated here, against the factors in the log of the CMSSW analyser
   raw 146.5 GeV at eta -3.76: L1FastJet 0.8390 (CMSSW 0.8390), total 0.8254 (0.8254) -> 120.9 GeV (120.9)  PASS
   raw 79.5 GeV at eta -1.57: L1FastJet 0.8819 (CMSSW 0.8820), total 1.0532 (1.0533) -> 83.7 GeV (83.8)  PASS
   (the inputs are the rounded numbers of the log: three digits of rho, area and eta)
2 clustering: 300 of our particles, anti_kt gives 127 jets, the brute-force algorithm 127; same members: True; largest difference in pT 0.0e+00 GeV  PASS
   rho: 48.8746 from fixed_grid_rho, 48.8746 from a loop over the 198 cells  PASS
3 round trip: 17 collections unpacked from 652 blocks (2027.4 kB), all identical: True; the file is the one of chapter 13: True  PASS
4 rec-hits: the fit against the energy received in our crossing, channels that received more than 1 GeV
   EB:   68 channels; fit / received: median 0.898, spread 0.115; simple estimate / received: median 1.011, spread 0.123
   EE:  100 channels; fit / received: median 0.901, spread 0.395; simple estimate / received: median 1.217, spread 3.420
   HB:  104 channels; fit / received: median 0.878, spread 0.281; simple estimate / received: median 1.004, spread 0.218
   HE:  962 channels; fit / received: median 0.863, spread 0.293; simple estimate / received: median 1.568, spread 1.062
5 tracks: 46 charged particles of the family above 1 GeV, |eta| < 2.4, born within 2 cm of the beam; 40 leave hits in three pixel layers
   found as a full track: 44 (96 %), of those with three layers 39 (98 %)
   pT(track) / pT(true) - 1: median -0.002, spread 0.054 (within 0.5), 2 beyond 20 %
   in our jet: 12 of 13 found, carrying 62.5 of 66.9 GeV
   of the 172 full tracks, 128 (290.8 GeV) match none of them: neighbours from the crowd at a kept vertex, softer particles, wrong combinations
6 vertices: 64 collisions in our crossing, 31 vertices; the first at z = +0.1540 cm, the family's collision at +0.1570 cm: -30 um  PASS
   27 of 31 vertices lie within 500 um of a collision (median distance 61 um); the three kept: z +0.154 cm, nearest collision 20 um, 4 collisions within 1 mm; z +0.288 cm, nearest collision 87 um, 2 collisions within 1 mm; z -0.073 cm, nearest collision 7 um, 1 collisions within 1 mm
7 jets: online against true (chapter 7), jets of the family above 30 GeV
   true   99.8 at eta -1.44: L1   86.0, calo   55.2 ->   72.1, PF   90.0 ->   92.9
   true   94.1 at eta -3.45: L1   72.0, calo   92.4 ->   64.1, PF   94.4 ->   68.1
   true   60.5 at eta -3.39: L1   35.5, calo   63.7 ->   35.1, PF   65.2 ->   39.5
   true   48.1 at eta +0.28: L1   59.0, calo   41.8 ->   53.9, PF   56.6 ->   55.3
   true   46.4 at eta -2.52: L1   29.5, calo   36.8 ->   28.3, PF   55.5 ->   50.7
   true   40.7 at eta -2.07: L1   58.0, calo   48.1 ->   50.6, PF   64.4 ->   59.3
   corrected / true: PF mean 1.00, spread 0.27; calo (stand-in corrections) mean 0.83, spread 0.26
all checks that have a criterion: PASS
```

The correction payloads are the public text files of
[cms-jet/JECDatabase](https://github.com/cms-jet/JECDatabase/tree/master/textFiles/Winter24HLT_V1_MC)
(`Winter24HLT_V1_MC_L1FastJet_AK4PFHLT.txt`, `..._L2Relative_AK4PFHLT.txt`, and the two `AK8PFHLT` files),
ported once by `port_release_HLT.py --flat <dir>` into `release_tables_HLT.json` (committed). Check 1 evaluates
them on the two jets whose factors the JitJetSW analyser prints (`hlt_14_HLT.log`, lines `PFJet 0`, `PFJet 1`);
the inputs are the rounded numbers of that log. Check 2 is against a brute-force anti-kT written inside the
validation script; FastJet itself was validated against this algorithm in chapter 7. The fit / received median
of 0.86 to 0.90 in check 4 is a bias of our fit (equal weights, the template of the digitiser) that we leave
uncorrected. In check 5 the hardest track of our jet is the one outlier that matters: 14.27 GeV true, 14.17
from its pixel hits, 17.13 after our strip road.

### 4.2 CMSSW (JitJetSW)

The numbers of the CMSSW columns are read from chapter 14 of JitJetSW (its `.tex` and `.md`, linked above) and
are held in the dictionary `CMSSW` of `validate_HLT.py`: the menu (898 paths, 754 `HLT_`/`DST_`, 656 stop at
their seed, 98 start, 33 accept, 16 of them on the two signal jets; 45 datasets, 31 streams), the raw event
(1734.1 kB, 678 FEDs), 9,713 rec-hits, 1,958 towers with 2,195.6 GeV, rho 26.5 (calo) and 31.7 (PF), 17,842
pixel clusters, 2,251 pixel tracks, 27 pixel vertices of which 3 are kept, 270 tracks (262 + 8), the signal
vertex 26 um from the truth, 1,392 PF candidates with 2,337.8 GeV, 209 PF jets; the b jet (gen 117.8, visible
79.8, L1 93.5, calo 64.7 -> 90.4 = x 0.852 x 1.642, PF 79.5 -> 83.8 = x 0.882 x 1.194), the bbar jet in the HF
(gen 115.9, L1 122.5, PF 146.5 -> 120.9), and the decision (`HLT_PFJet110` accepted by 10.9 GeV, `HLT_PFJet140`
fails by 19.1). The figure `example/HLT/CMSSW/hlt_14_HLT_seed_ladders_run1_event1.png` is a product of that
chapter. It is another event (its own seed), so the two columns agree in kind, not in value.

## 5. The full tables

`tables_HLT.py` writes `hlt_ledger.tex` (the macros below), `hlt_ledger.txt` and the record.

| macro | table of the chapter | source |
|---|---|---|
| `\hltNumbersRows` | checks and the two events | `validate_HLT.json`, `standalone_HLT_mixed.json` |
| `\hltRoundRows` | the round trip | `raw2digi.collections` |
| `\hltRechitRows` | rec-hits: fit against the simple estimate | `calo.rechits`, `validate_HLT.json` |
| `\hltParticleRows` | particles online | `pf.cands.by`, `our_jet.pf` |
| `\hltJetRows` | the jets of the family online | `validate_HLT.json` (`jets.list`) |
| `\hltPathRows` | the eighteen jet paths | `decision.paths` |
| `\hltOurJetRows` | our jet under three changes | the four JSON files |
| `\hltJetLedgerRows`, `\hltJetLedgerCmsswRows` | the ledger | `our_jet`, the dictionary `CMSSW` |
| `\hltVertexRows` | (not used in the text; the first six vertices) | `tracking.vertices.list` |

`hlt_ledger.txt`:

```
== signal (the family alone)
raw event: 652 blocks, 575.6 kB, unpacked identical: True
calorimeters: 5401 rec-hits, 1017 towers with 463.4 GeV, rho 2.68, 54 jets
tracker: 1799 pixel and 8419 strip clusters, 67 pixel tracks, 2 vertices (1 kept), 45 full tracks
particle flow: 759 particles with 514.4 GeV, rho 2.44, 70 jets
our jet: true 99.83, L1 92.5, calo 44.5 -> 73.3, PF 71.4 x 0.996 x 1.217 -> 86.5 GeV
decision: 5 of 18 jet paths accept: HLT_PFJet40 HLT_PFJet60 HLT_PFJet80 HLT_AK8PFJet80 HLT_PFHT180
== mixed (with its crowd)
raw event: 652 blocks, 2027.4 kB, unpacked identical: True
calorimeters: 10134 rec-hits, 2389 towers with 3347.7 GeV, rho 41.86, 188 jets
tracker: 28171 pixel and 148884 strip clusters, 1129 pixel tracks, 31 vertices (3 kept), 172 full tracks
particle flow: 2530 particles with 3516.2 GeV, rho 48.87, 181 jets
our jet: true 99.83, L1 86.0, calo 55.2 -> 72.1, PF 90.0 x 0.851 x 1.213 -> 92.9 GeV
decision: 6 of 18 jet paths accept: HLT_PFJet40 HLT_PFJet60 HLT_PFJet80 HLT_AK8PFJet80 HLT_DiPFJetAve80 HLT_PFHT180
== mixednol1_nol1 (no offset correction)
raw event: 652 blocks, 2027.4 kB, unpacked identical: True
calorimeters: 10134 rec-hits, 2389 towers with 3347.7 GeV, rho 41.86, 188 jets
tracker: 28171 pixel and 148884 strip clusters, 1129 pixel tracks, 31 vertices (3 kept), 172 full tracks
particle flow: 2530 particles with 3516.2 GeV, rho 48.87, 181 jets
our jet: true 99.83, L1 86.0, calo 55.2 -> 90.6, PF 90.0 x 1.005 x 1.205 -> 108.9 GeV
decision: 7 of 18 jet paths accept: HLT_PFJet40 HLT_PFJet60 HLT_PFJet80 HLT_PFJetFwd80 HLT_AK8PFJet80 HLT_DiPFJetAve80 HLT_PFHT180
== mixedallvtx_allvtx (tracks of all 31 vertices)
raw event: 652 blocks, 2027.4 kB, unpacked identical: True
calorimeters: 10134 rec-hits, 2389 towers with 3347.7 GeV, rho 41.86, 188 jets
tracker: 28171 pixel and 148884 strip clusters, 1129 pixel tracks, 31 vertices (3 kept), 960 full tracks
particle flow: 2741 particles with 5111.7 GeV, rho 66.53, 194 jets
our jet: true 99.83, L1 86.0, calo 55.2 -> 72.1, PF 88.8 x 0.794 x 1.217 -> 85.8 GeV
decision: 6 of 18 jet paths accept: HLT_PFJet40 HLT_PFJet60 HLT_PFJet80 HLT_AK8PFJet80 HLT_DiPFJetAve80 HLT_PFHT180
```

Numbers quoted in the text and not in a table, all from `standalone_HLT.log`: 10,134 rec-hits; 2,389 towers
with 3,347.7 GeV (HF 2,149.5); 188 calorimeter jets; 28,171 pixel and 148,884 strip clusters; 331,735 doublets,
14,041 triplets, 1,129 pixel tracks (373 + 756); 31 vertices, 3 kept (S = 1,177.4, 441.7, 438.1 GeV^2);
189 seeds, 172 full tracks, 3.6 + 6.3 hits, 70 at the first vertex; 960 full tracks with `--all-vertices`;
2,530 particles, 102 groups, 41 with an excess; 181 PF jets; rho = 48.87, rho A = 24.6 GeV; the worked crystal
(4.68 GeV fitted, 4.84 received) and tile (5.69, 5.96). The budget of 230 ms is 25,600 cores / 110 kHz.
