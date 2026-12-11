# Chapter 12 companion: The First Checkpoint (L1T)

This is the technical companion of chapter 12, *The First Checkpoint: Level-1 Trigger*
([`chapter_12_L1T.tex`](chapter_12_L1T.tex)). The chapter gives the physics; this page says how to run the
scripts, how to read what they write, how each number of the official packages was obtained, and lists every
table the chapter quotes with the command that produced it. All files are in [`example/L1T/`](../example/L1T/)
unless stated otherwise; the CMSSW side (the emulators of the Level-1 trigger on the mixed event) is in [JitJetSW](https://github.com/ravindkv/JitJetSW), see section 4.3.

The conditions are those of Run 3 in 2025, as in chapters 8 to 11: 13.6 TeV, mu = 60 in the sixteen bunch
crossings bx = -12 ... +3, `CMSSW_15_0_5` with the global tag `150X_mcRun3_2025_realistic_v1`, the calorimeter
trigger parameters `caloParams_2025_v0_2` and the menu `L1Menu_Collisions2025_v1_0_0`.

**Every number of the chapter is the output of `standalone_L1T.py`** on the three digi files of chapter 11.
Nothing in this stop is random: the script has no seed. The exceptions are the middle column of the table "The
first checkpoint obtained three ways" (the release without an event, or a second computation,
`validate_L1T.py`) and its right-hand column (CMSSW, JitJetSW).

Since 2026-12-07 this stop is the decision and nothing else. The trigger primitives and the ECAL filter of the
trigger are here (they came from chapter 11 on 2026-12-05); everything that happens to the event after the yes,
the zero suppression of the front-end drivers and the raw event, is [chapter 13](chapter_13_FED.md). The
checkpoint changes nothing: the 1,690 calorimeter frames in the circle of our jet hold 138.28 GeV before and after.

| | |
|---|---|
| Stage | the frames of chapter 11, held in the front ends; the summary sent at every crossing (trigger primitives, muon stubs); Layer-1, Layer-2, the muon track finder, the 465 algorithms of the menu; the answer, 160 crossings later |
| Standalone scripts | [`standalone_L1T.py`](../example/L1T/Standalone/standalone_L1T.py) (the checkpoint), [`release_L1T.py`](../example/L1T/Standalone/release_L1T.py) (every parameter with its source, and the menu evaluator), [`tables_L1T.py`](../example/L1T/Standalone/tables_L1T.py) (the tables and the record) |
| Tables of the release | [`release_tables_L1T.json`](../example/L1T/Standalone/release_tables_L1T.json): the Layer-1 factors, the jet calibration, the pile-up thresholds of the sums and the menu, read from the public files of CMS by [`port_release_L1T.py`](../example/L1T/Standalone/port_release_L1T.py) |
| Input | `example/DIGI/digis_signal.npz`, `digis_intime.npz`, `digis_mixed.npz` (chapter 11; not in git, `make example/DIGI/digis_mixed.npz`), and `example/DIGI/Standalone/jets_DIGI.json` for the true jets |
| Output | `example/L1T/l1t_signal.npz`, `l1t_intime.npz`, `l1t_mixed.npz` (not in git, remade in a second), `Standalone/standalone_L1T_<sample>.json` |
| Event record | [`example/L1T/event_L1T.lhe`](../example/L1T/event_L1T.lhe): the chapter-11 record plus four tables |
| Logs | [`standalone_L1T.log`](../example/L1T/Standalone/standalone_L1T.log) (`-vv`, the family with its crowd), [`standalone_L1T_signal.log`](../example/L1T/Standalone/standalone_L1T_signal.log), [`standalone_L1T_intime.log`](../example/L1T/Standalone/standalone_L1T_intime.log), [`plot_theory_L1T.json`](../example/L1T/Standalone/plot_theory_L1T.json), `plot_tp_L1T.json`, `plot_ladders_L1T.json`, [`l1t_ledger.txt`](../example/L1T/Standalone/l1t_ledger.txt) |
| Validation with official packages | [`validate_L1T.py`](../example/L1T/Standalone/validate_L1T.py): nine checks without our script; log [`validate_L1T.log`](../example/L1T/Standalone/validate_L1T.log) |
| Displays | [`plot_display_L1T.py`](../example/L1T/Standalone/plot_display_L1T.py) -> `Standalone/pages/l1t_<sample>_12_L1T_etaphi.png`; [`plot_ladders_L1T.py`](../example/L1T/Standalone/plot_ladders_L1T.py) -> `Standalone/pages/l1t_mixed_12_L1T_ladders.png` |
| Theory plots | [`plot_theory_L1T.py`](../example/L1T/Standalone/plot_theory_L1T.py) -> `theory_L1T.pdf` (6 pages); [`plot_tp_L1T.py`](../example/L1T/Standalone/plot_tp_L1T.py) -> `tp_L1T.pdf` (the map of the 8,856 towers; the 9 x 9 towers of our jet); [`plot_towers3d_L1T.py`](../example/L1T/Standalone/plot_towers3d_L1T.py) -> `towers3d_L1T.png` (a trigger tower inside the 3D detector of chapter 9) |
| CMSSW figures | `example/L1T/CMSSW/l1t_12_L1T_global_ladders_run1_event1.png` (the lower panel of the ladders). The display of the chapter has the standalone panel only: the page of Level-1 objects of JitJetSW is not copied here yet |
| CMSSW write-up (JitJetSW) | physics: [`chapter_12_L1T.tex`](https://github.com/ravindkv/JitJetSW/blob/main/Journey/doc/chapter/chapter_12_L1T.tex); technical: [`chapter_12_L1T.md`](https://github.com/ravindkv/JitJetSW/blob/main/Journey/doc/chapter/chapter_12_L1T.md) |
| Film | [`animate_standalone_L1T.py`](../example/L1T/Standalone/animate_standalone_L1T.py): six scenes, 24 phases; ten key frames in `animate_standalone_L1T_stills.pdf`. Rendered again on 2026-12-08: it opens with the ring (40 million ticks, 27 million crossings) and the belt of 160 crossings, shows a trigger tower inside the detector and the muon detectors, and has no readout scene (that is the film of chapter 13) |

Contents: [1. Running the standalone script](#1-running-the-standalone-script) ·
[2. Reading the record](#2-reading-the-record) ·
[3. Drawing the event and rendering the film](#3-drawing-the-event-and-rendering-the-film) ·
[4. Validation from official packages](#4-validation-from-official-packages) ·
[5. The full tables](#5-the-full-tables)

## 1. Running the standalone script

Needs numpy only (`/usr/bin/python3` on the author's Mac) and the digi files of chapter 11.

```bash
cd example/L1T/Standalone
python3 standalone_L1T.py --sample mixed  -vv --log standalone_L1T.log        --quiet   # the family with sixteen crossings, 1 s
python3 standalone_L1T.py --sample signal -vv --log standalone_L1T_signal.log --quiet   # the family alone
python3 standalone_L1T.py --sample intime -vv --log standalone_L1T_intime.log --quiet   # with its own crossing
python3 validate_L1T.py > validate_L1T.log                                              # the release without our script, 20 s
python3 tables_L1T.py -v                                                                # the tables and ../event_L1T.lhe
```

or `make example/L1T/event_L1T.lhe`.

| option | what it does |
|---|---|
| `--sample signal / intime / mixed` | which digi file of chapter 11 (default `mixed`) |
| `--digis F` | another digi file, for example one made with `standalone_DIGI.py --bx -3 3` |
| `--seed-gev X` | the seed threshold of a jet (default 4) |
| `--no-pus` | jets without the pile-up subtraction |
| `--no-calib` | jets without the calibration table |
| `--no-layer1` | towers without the Layer-1 factors |
| `--no-prime` | HCAL primitives without the subtraction of the slice before |
| `--tag T`, `--no-save` | a suffix for the output names; write nothing |
| `-v`, `-vv`, `--log F`, `--quiet` | the learning modes, below |

A run with one of the switches writes `standalone_L1T_<sample>_<suffix>.json` and never overwrites the files of
the record. What the switches do to our jet (exercises 3, 5 and 7):

| run | jets | our jet [GeV] | `L1_SingleJet90` | algorithms that fire |
|---|---|---|---|---|
| default | 10 | 86.0 | no, short by 4.0 | 48 |
| `--no-prime` | | 90.5 | yes, by 0.5 | |
| `--no-pus` | 12 | 115.0 (the largest is 148.5 at eta -3.58) | yes | 83 |
| `--no-calib` | 10 | 34.0 | no | |
| `--no-layer1` | | 87.5 | no | |
| `--seed-gev 8` | 4 | 86.0 | no | |

### What the script does

One function per step, each a port of the algorithm of the release (file names under
`$CMSSW_RELEASE_BASE/src`) unless marked (ours):

| function | port of | steps |
|---|---|---|
| `trigger_primitives` (`ecal_primitives`, `hcal_cells`, `hf_cells`) | `SimCalorimetry/EcalTrigPrimAlgos` (`EcalFenixLinearizer`, `EcalFenixAmplitudeFilter`, `EcalFenixPeakFinder`), `SimCalorimetry/HcalTrigPrimAlgos` (`HcalTriggerPrimitiveAlgo.cc`, PFA1') | one transverse energy per trigger tower in 8 bits of 0.5 GeV. ECAL: every sample of a crystal to E_T, the five crystals of a strip added, the weights (-36, -35, 16, 31, 24) / 64 on samples 3 to 7, negative to 0, kept at a peak, five strips added. HB, HE: codes to E_T, depths added, slice of our crossing - 120/256 (110/256 beyond \|ieta\| 20) of the slice before. HF: long + short fibres of the slice of interest |
| `layer1` | `L1Trigger/L1TCaloLayer1` (`UCTCTP7RawData`, the LUTs of `L1TCaloLayer1FetchLUTs.cc`) with `caloParams_2025_v0_2` | factor by ring and E_T bin, product cut to an integer; ECAL + HCAL to a tower of 9 bits; an HF primitive split over 2 or 4 towers |
| `find_jets` | `L1Trigger/L1TCalorimeter/src/firmware/Stage2Layer2JetAlgorithmFirmwareImp1.cc` | seed >= 8 counts, the 9 x 9 mask (>= on one side, > on the other), the "PhiRing1" subtraction (nine rings x 9 / 72, integer division), the calibration `((hw * mult) >> 9) + addend`, six jets per side |
| `energy_sums` | `Stage2Layer2EtSumAlgorithmFirmwareImp1.cc`, `Stage2Layer2JetSumAlgorithmFirmwareImp1.cc` | ETT, HTT, ETM, HTM with and without HF; the tower thresholds from the count of towers in \|ieta\| <= 4 |
| `muon_trigger` | (ours) a pocket version of `L1Trigger/L1TMuonEndCap`, `L1TMuonBarrel`, `L1TMuonOverlap` | stub = at least four layers of one chamber in one crossing; candidate = stubs of at least two stations in a road; pT = 0.2 / \|turn\| |
| `global_trigger` (`release_L1T.Menu`) | `L1Trigger/L1TGlobal` with the menu XML | every algorithm of the menu as a logical expression of conditions; three answers: yes, no, not evaluated |
| `our_jet` | (ours) | the Level-1 jet next to the true jet of chapter 7 |

Seven things are ours, and each is listed in `OURS` of `release_L1T.py`: the tower grid is named from
phi = -pi; the missing energy uses a cosine instead of the CORDIC of the firmware; the six largest jets of each
side are taken without the sorting network; no e/gamma, tau or anomaly-score objects (126 algorithms "not
evaluated"); the minimum-bias bits are read from the HF towers; the pocket muon trigger on the ideal chambers
of chapter 11 (its chambers are slices in azimuth, so a muon in the overlap of two real chambers gives one stub
with more than six layers); the endcap trigger towers cut in (eta, phi) and not by the cabling. The table that
turns a crystal sample into E_T gives back the light the crystal lost, as the linearizer of the release does
with its own payload. The clock (`ORBIT_BUNCHES`, `ORBIT_HZ`, `FILLED_BUNCHES` = 2,400, `L1_LATENCY_BX`,
`APV_PIPELINE`) is at the top of `release_L1T.py`; the filling is a round number for 2025.

### The learning modes

`-v` prints eight blocks, `[0]` to `[7]`, each with the numbers the chapter quotes; `-vv` adds the 9 x 9 towers
of our jet, the bits of its seed tower and the full single-jet ladder:

0. **the crossing as the front ends hold it**, and the clock;
1. **the trigger primitives**: the answer of the weights to a pulse of each crossing; per subdetector the towers
   that send one, their sum and the largest;
2. **Layer-1**: sums before and after, primitives set to zero;
3. **Layer-2, jets**: seeds, the list of jets with seed, window, rings, pile-up, what is left, the table entry;
4. **Layer-2, sums**;
5. **the muon trigger**: stubs by crossing, candidates;
6. **the global trigger**: how many algorithms fire, the ladder, the names;
7. **the event is as it was**: one line that says so, and where the story goes on.

## 2. Reading the record

`example/L1T/event_L1T.lhe` is `example/DIGI/event_DIGI.lhe` followed by:

- `Standalone Level-1 Summary`: the text tables of section 5 (also `Standalone/l1t_ledger.txt`);
- `Standalone Level-1 Jet Listing`: one row per Level-1 jet (10 rows);
- `Standalone Level-1 Tower Listing`: the 81 towers of our jet;
- `Standalone Level-1 Decision`: the 48 algorithms that fire, bit and name.

The arrays are in `l1t_<sample>.npz` (numpy): the primitives per tower, the towers `[80 rings, 72 phi]` in
counts of 0.5 GeV before and after Layer-1, the jets, the muon stubs and the answers of the algorithms.

The excerpts the chapter quotes (`standalone_L1T.log`). The primitives and Layer-1, blocks 1 and 2:

```
    EB   2448 towers,  593 send a primitive,   462.0 GeV, largest  10.5 GeV
    EE   1584 towers,  146 send a primitive,   122.5 GeV, largest  10.0 GeV
    HB   2304 towers,  228 send a primitive,   218.5 GeV, largest   8.0 GeV
    HE   1728 towers,  365 send a primitive,   276.5 GeV, largest   4.0 GeV
    HF    792 towers,  768 send a primitive,  1885.0 GeV, largest  31.5 GeV
    all 8856 towers: 2100 primitives above zero, 2964.5 GeV, largest 31.5 GeV
    ECAL: 493 of the 1979 towers that received 0.25 GeV or more from our crossing send a primitive (438.0 GeV for 471.8 received); 246 primitives (146.5 GeV) come from towers below that
    HB+HE: with the slice before taken off 495.0 GeV; without, 833.0 GeV (weight 120/256, 110/256 beyond |ieta| 20)
    ECAL    584.5 ->   567.0 GeV; 27 primitives (21.5 GeV) set to zero
    HCAL    495.0 ->   425.5 GeV; 139 primitives (69.5 GeV) set to zero
    HF     1885.0 ->  1661.0 GeV
    2690 towers of 5760 above zero, 2653.5 GeV (the primitives held 2964.5); largest 15.5 GeV
```

The jets, block 3:

```
    23 towers reach the seed threshold, 12 are the largest of their window; 2 are left with nothing after the pile-up subtraction: 10 jets, 8 sent to the global trigger
       jet     ET    eta    phi   seed   9x9  rings9    PU   left  x mult/512 + add
      ours   86.0  -1.35  -2.75   14.0  51.5   140.5  17.5   34.0   x 1023/512 +37   (factor 2.53)   true jet 99.8 GeV
    family   72.0  -3.58  +0.65   15.5 123.0   564.0  70.5   52.5   x  705/512  +0   (factor 1.37)   true jet 94.1 GeV
    family   59.0  +0.22  -0.83    6.0  50.5   206.5  25.5   25.0   x 1023/512 +19   (factor 2.36)   true jet 48.1 GeV
    family   58.0  -2.11  -1.35   12.0  49.5   192.0  24.0   25.5   x 1023/512 +15   (factor 2.27)   true jet 40.7 GeV
     crowd   45.0  -0.57  +0.31    8.0  41.0   176.5  22.0   19.0   x 1023/512 +15   (factor 2.37)
    family   35.5  -3.58  +1.53    6.5  92.5   564.0  70.5   22.0   x  827/512  +0   (factor 1.61)   true jet 60.5 GeV
    family   29.5  -2.41  -2.57    5.0  46.5   282.0  35.0   11.5   x 1023/512 +14   (factor 2.57)   true jet 46.4 GeV
     crowd   22.0  -1.00  -2.31    7.0  26.5   157.0  19.5    7.0   x 1023/512 +17   (factor 3.14)
     crowd   12.5  -1.17  +0.65    6.5  21.0   159.5  19.5    1.5   x 1023/512 +20   (factor 8.33)
     crowd   11.0  +0.22  -0.22    4.5  27.5   206.5  25.5    2.0   x 1023/512 +15   (factor 5.50)
    our jet (axis eta -1.44, phi -2.71): the Level-1 jet at DeltaR 0.10; its 81 towers received 70.1 GeV from the family, 28.6 from the in-time crowd, 340.4 from the other crossings
       81 towers 51.5 GeV - 140.5 x 9/72 = 17.5 -> 34.0 GeV; x 1023/512 +37 counts -> 86.0 GeV
       the seed tower as 16 bits: 0010010000011100  (ET 28 counts, ratio 2, one-is-zero 0, ECAL larger 1)
```

A jet is "ours" or "family" if a true jet of the family above 30 GeV (chapter 7, from `jets_DIGI.json`) lies
within Delta R 0.5 of it, "crowd" otherwise. Sums, muons and the menu, blocks 4 to 6:

```
    ETT 992.5 GeV (|ieta| <= 28);  HTT 248.0 GeV from 4 jets above 30 GeV (with HF: 355.5 from 6)
    ETM 57.0 GeV from 625 of 1120 towers;  with HF, ETMHF 20.5 GeV from 645 of 2690;  HTM 120.0, HTMHF 84.5 GeV
    the muon trigger: 8,512 digis in the chambers; 34 stubs (four layers of one chamber in one crossing) ... 9 in ours
      EMTF  stations [1, 2, 3, 4]  eta -1.65  phi -0.90  turn -0.060 rad -> pT 3.0 GeV, charge +1, quality 12; from the intime collisions
      EMTF  stations [1, 2, 3, 4]  eta +2.24  phi +0.58  turn -0.120 rad -> pT 1.5 GeV, charge +1, quality 12; from the intime collisions
    48 fire (42 of them on objects of this event, 12 with a muon), 291 do not, 126 need objects this script does not build (AXO, CICADA, EG, TAU)
      L1_SingleJet60                  60 GeV  fires, by 26.0 GeV
      L1_SingleJet90                  90 GeV  no, short by 4.0 GeV
      L1_SingleJet120                120 GeV  no, short by 34.0 GeV
    the OR of all algorithms: yes. The event is accepted.
```

The last block, 7:

```
[7] the event is as it was: the trigger read a summary and wrote nothing. The frames still wait in the memories of the front ends; what the boards behind the wall write of them after this yes is chapter 13 (standalone_FED.py).
```

## 3. Drawing the event and rendering the film

```bash
cd example/L1T/Standalone
python3 plot_tp_L1T.py                                    # tp_L1T.pdf, 4 s
python3 plot_theory_L1T.py > plot_theory_L1T.log          # theory_L1T.pdf, 6 pages, 6 s
python3 plot_display_L1T.py                               # pages/l1t_<sample>_12_L1T_etaphi.png, 3 s
python3 plot_ladders_L1T.py                               # pages/l1t_mixed_12_L1T_ladders.png, 1 s
python3 plot_towers3d_L1T.py                              # towers3d_L1T.png, 3 s (--dark -o towers3d_L1T_dark.png for the film)
python3 animate_standalone_L1T.py --stills animate_standalone_L1T_stills.pdf --no-video
python3 animate_standalone_L1T.py --jobs 4                # the film (mp4 and srt; not in git), 1920x1080
python3 animate_standalone_L1T.py --fast --scene 4        # a preview of one scene
```

The pages of `theory_L1T.pdf`: 1 the filter of the primitive; 2 primitives against what the towers received;
3 Layer-1; 4 the window and the rings of our jet; 5 the calibration and Level-1 against true jets; 6 the menu.
The chapter shows pages 1, 3, 4 and 5. The eight sketches are `chapter/tikz/l1t_checkpoint.tex`, `l1t_orbit.tex`
(the ring: clock and collisions), `l1t_pipeline.tex` (the belt of 160 crossings and the memory of a strip chip),
`l1t_tp.tex`, `l1t_muon.tex` (the stations, the three track finders, a stub and the turn), `l1t_layer1.tex`,
`l1t_jet.tex` and `l1t_menu.tex`; the sketch of the readout is now
`chapter/tikz/fed_readout.tex` of chapter 13.

The film has six scenes: the clock (the crossing in its memories, the ring with its empty places, the belt of
160 crossings, the memory of a strip chip); the trigger primitives (a tower inside the detector, the strips, the
weights, the tiles, the map); Layer-1; the Level-1 jet; sums, the muon detectors and the two muons; the menu and
the answer. The narration is written for `example/soundtrack.py`
(edge-tts, cached under `build/narration/L1T`); the scene of the readout after the yes is now the film of
chapter 13.

## 4. Validation from official packages

### 4.1 The release without our script (`validate_L1T.py`)

Nine checks, none of which calls `standalone_L1T.py` for its answer except the fifth, which is a second
implementation compared with it:

| check | result |
|---|---|
| 1 ECAL filters on a unit pulse of each crossing | primitive: early -1.997, late +1.056, steady crowd 0.060 (bx -1..+1 only: 2.25; -3..+3: 1.76). CMSSW with the payload `EcalSimPulseShapePhaseI`: -1.997, 1.056, 0.059 |
| 2 HB, HE primitive | a pulse of bx -1 counts as -0.080 (+0.389 without the subtraction); steady crowd 0.82 (1.53); one slice holds 0.642 of a pulse |
| 3 an empty barrel tower, toy of 204,000 | sends at least one count in 16.5 % of the crossings (27 % at eta 0, 4 % at 1.44): 404 of 2,448 towers |
| 4 Layer-1 zero rules | ECAL kept from 0.5 GeV in rings 1-25, from 3, 6, 9 GeV in rings 26, 27, 28; HCAL from 1.0 GeV in rings 1-15; factors 1.00 to 1.26 (ECAL), 1.00 (HCAL, HF) |
| 5 the jet finder as literal loops of the C++ | on our 2,690 towers: 10 jets, identical to the vectorised ones in seed, window, pile-up and energy |
| 6 the arithmetic on the numbers CMSSW printed | b jet: 43.0 GeV in ring 18 -> x 1023/512 + 16 = 93.5 (CMSSW 93.5), rings 107.5 x 9/72 = 13.0 (13.0); bbar jet: 116.5 in ring 33 -> x 540/512 = 122.5 (122.5) |
| 7 the menu | 465 algorithms: muon 180, e/gamma 94, tau 18, jets and sums 121, anomaly 15, no object 37; single-jet thresholds 8 10 12 16 20 24 35 43 46 60 90 120 140 160 180 200 |
| 8 the clock | 3,564 places x 11,245.5 turns = 40.08 million ticks per second; 2,400 filled (33 % empty) -> 27.0 million crossings with collisions (design filling 2,808: 31.6); 110 kHz is one filled crossing in 245; 54 TB/s without a trigger at 2 MB an event; 160 crossings = 4 microseconds; 192 cells = 160 + 32; on the belt 160 crossings, 108 with collisions, 0.44 kept on average (none 64 %, one 28 %, more 7 %); a drift tube takes 15 crossings, 100 m of fibre 20 |
| 9 the two muons in the truth of chapter 10 (`simhits_intime.npz`) | eta -1.65: mu+, p = 4.3 GeV and pT = 1.7 GeV at the first station, 2.1 GeV at the last; our track finder 3.0 GeV. eta +2.24: mu+, p = 4.8, pT = 1.1, 1.2 at the last; ours 1.5 |

The two checks of the readout (the strip FED and the HCAL level on an empty detector) are now in
`example/FED/Standalone/validate_FED.py`.

### 4.2 Where the public files come from

`release_tables_L1T.json` is made by `port_release_L1T.py --flat DIR` from seven public files of CMS: the
Python fragment `caloParams_2025_v0_2_cfi.py` of `L1Trigger/L1TCalorimeter`, the five LUT text files it names
(from `cms-data/L1Trigger-L1TCalorimeter`), and the menu `L1Menu_Collisions2025_v1_0_0.xml` (from
`cms-l1-dpg/L1MenuRun3`). The JSON is committed, so the port is only needed for another year's parameters.

### 4.3 CMSSW (JitJetSW)

The companion repository runs `SimL1Emulator` of `CMSSW_15_0_5` on its own event (a different
hard collision and a different crowd of 995 collisions) and reads the result with its analyzers; the numbers in
the right-hand columns of the chapter are copied from its chapter 12 (and, for the filters and the strips of
the signal alone, from its chapter 11). They are stored in the dictionary `CMSSW` of `validate_L1T.py`:

| quantity | CMSSW |
|---|---|
| primitives above zero, sum | 1,715; 1,804.0 GeV |
| towers after Layer-1, sum | 1,799; 1,443.0 GeV |
| jets | 4: 122.5 (bbar, eta -3.74, true 115.9), 93.5 (b, true 117.8), 39.0, 28.0 GeV |
| b jet: window, pile-up, left, factor | 56.0, 13.0, 43.0, 2.17 |
| sums | ETT 625, HTT 132.5, ETM 48, ETMHF 78.5, HTM 101, HTMHF 66 GeV |
| muons | 7,611 digis, 5 stubs, none in bx 0, no candidate |
| algorithms that fire | 54; `L1_SingleJet90` by 32.5 GeV |
| digis changed by the trigger | 0 |

## 5. The full tables

All from `python3 tables_L1T.py -v` (`l1t_ledger.tex` for the chapter, `l1t_ledger.txt` to read). Each macro of
`l1t_ledger.tex` is one table body of the chapter:

| table of the chapter | macro | source |
|---|---|---|
| The trigger primitives of our event | `\lonePrimRows` | block 1 of the three logs |
| Layer-1 on our event | `\loneLayerRows` | block 2 |
| The Level-1 jets of our event | `\loneJetRows` | block 3 |
| Our jet at Level-1 with more and more crowd | `\loneOurJetRows` | block 3 of the three logs |
| The single-jet ladder and our event | `\loneLadderRows` | block 6 of the three logs |
| Our jet at this stage (ledger) | `\loneJetLedgerRows`, `\loneJetLedgerCmsswRows` | block 3, and `standalone_DIGI_mixed.json` for the frames of the circle; JitJetSW |

Our jet in the three samples:

| sample | seed | 9 x 9 | nine rings | pile-up | left | jet [GeV] | `L1_SingleJet90` |
|---|---|---|---|---|---|---|---|
| family alone | 12.5 | 46.0 | 67.5 | 8.0 | 38.0 | 92.5 | yes, by 2.5 |
| with bx 0 | 13.0 | 55.5 | 160.5 | 20.0 | 35.5 | 87.5 | no, short by 2.5 |
| sixteen crossings | 14.0 | 51.5 | 140.5 | 17.5 | 34.0 | 86.0 | no, short by 4.0 |

The event in the three samples:

| | family alone | with bx 0 | sixteen crossings |
|---|---|---|---|
| primitives above zero; sum [GeV] | 683; 559.0 | 2,311; 2,900.5 | 2,100; 2,964.5 |
| towers after Layer-1; sum [GeV] | 594; 498.0 | 2,819; 2,585.0 | 2,690; 2,653.5 |
| jets | 6 | 10 | 10 |
| ETT, HTT, ETM [GeV] | 400.0, 133.0, 48.5 | 1,117.0, 264.0, 63.5 | 992.5, 248.0, 57.0 |
| muon digis, stubs, candidates | 78, 0, 0 | 1,439, 9, 2 | 8,512, 34, 2 |
| algorithms: fire, do not, not evaluated | 34, 310, 121 | 49, 290, 126 | 48, 291, 126 |
| digis changed by the checkpoint | 0 | 0 | 0 |
