# Chapter 11 companion: The Digital Avatar of the Hits (DIGI)

This is the technical companion of chapter 11, *The Digital Avatar at the Crossings: The Hits Become Digis*
([`chapter_11_DIGI.tex`](chapter_11_DIGI.tex)). The chapter gives the physics; this page says how to run the
scripts, how to read what they write, how each number of the official packages was obtained, and lists every
table the chapter quotes with the command that produced it. All files are in [`example/DIGI/`](../example/DIGI/)
unless stated otherwise; the CMSSW side (the DIGI step of the signal alone, of one pileup collision alone and of
the mixed event) is in [JitJetSW](https://github.com/ravindkv/JitJetSW), see section 4.3.

The conditions are those of Run 3 in 2025, as in chapters 8 to 10: 13.6 TeV, mu = 60 in the sixteen bunch
crossings bx = -12 ... +3, a 3.8 T field, and for this stop the conditions of the 2025 detector (global tag
`150X_mcRun3_2025_realistic_v1` of `CMSSW_15_0_5`): the noise, the light the crystals have lost, the dark
currents of the SiPMs, the thresholds.

**Every number of the chapter is the output of `standalone_DIGI.py`** on the three Geant4 hit files of chapter
10, with seed 1. The exceptions are the middle column of the table "The digitisation obtained three ways" (the
release without an event, `validate_DIGI.py`) and its right-hand column (CMSSW, JitJetSW).

| | |
|---|---|
| Stage | the hits of chapter 10 (family, in-time crowd, out-of-time crowd) turned into charge, pulses, samples every 25 ns, pedestals, noise and counts; thresholds, zero suppression and selective readout; the muon chambers; the trigger primitives the calorimeter towers send to the Level-1 trigger of chapter 12 |
| Standalone scripts | [`standalone_DIGI.py`](../example/DIGI/Standalone/standalone_DIGI.py) (the digitisers of CMSSW in NumPy: pixels, strips, ECAL with preshower, HB, HE, HF, the muon chambers, and the trigger primitives of the calorimeters), [`release_DIGI.py`](../example/DIGI/Standalone/release_DIGI.py) (every parameter and pulse shape, with its source), [`tables_DIGI.py`](../example/DIGI/Standalone/tables_DIGI.py) (the tables and the record) |
| Input | `example/SIM/simhits_signal.npz`, `simhits_intime.npz`, `simhits_oot.npz` (chapter 10; the last one is not in git, `make sim-oot`) |
| Digis | `example/DIGI/digis_signal.npz`, `digis_intime.npz`, `digis_mixed.npz`; not in git, remade in seconds |
| Event record | [`example/DIGI/event_DIGI.lhe`](../example/DIGI/event_DIGI.lhe): the chapter-10 record plus two tables |
| Logs | [`standalone_DIGI.log`](../example/DIGI/Standalone/standalone_DIGI.log) (`-vv`, the family with its crowd), [`standalone_DIGI_signal.log`](../example/DIGI/Standalone/standalone_DIGI_signal.log) (`-vv`, the family alone), `standalone_DIGI_<sample>.json`, [`plot_theory_DIGI.json`](../example/DIGI/Standalone/plot_theory_DIGI.json), `plot_avatar_DIGI.json`, `plot_tp_DIGI.json`, `plot_muon_DIGI.json`, [`digi_ledger.txt`](../example/DIGI/Standalone/digi_ledger.txt) |
| Validation with official packages | [`validate_DIGI.py`](../example/DIGI/Standalone/validate_DIGI.py): the pulse shapes and formulas of the release without an event; log [`validate_DIGI.log`](../example/DIGI/Standalone/validate_DIGI.log). The shapes are read from the release by [`port_release_DIGI.py`](../example/DIGI/Standalone/port_release_DIGI.py) into `release_shapes_DIGI.npz` |
| Displays | [`plot_digis_DIGI.py`](../example/DIGI/Standalone/plot_digis_DIGI.py) -> `Standalone/pages/digis_<sample>_11_DIGI_etaphi.png` |
| CMSSW figure | `example/DIGI/CMSSW/digiAnalyzer_signal_11_DIGI_etaphi_run1_event1.png`, the lower panel of the chapter's display |
| CMSSW write-up (JitJetSW) | physics: [`chapter_11_DIGI.tex`](https://github.com/ravindkv/JitJetSW/blob/main/Journey/doc/chapter/chapter_11_DIGI.tex); technical: [`chapter_11_DIGI.md`](https://github.com/ravindkv/JitJetSW/blob/main/Journey/doc/chapter/chapter_11_DIGI.md) |
| Film | [`animate_standalone_DIGI.py`](../example/DIGI/Standalone/animate_standalone_DIGI.py): nine scenes, narrated, no music, 9 min 30 s; key frames in `animate_standalone_DIGI_stills.pdf` |
| Hits next to digis | [`plot_avatar_DIGI.py`](../example/DIGI/Standalone/plot_avatar_DIGI.py) -> `Standalone/avatar_DIGI.pdf` (three pages: pixels, crystals, tiles, one at the end of each subsection) and [`plot_avatar_DIGI.json`](../example/DIGI/Standalone/plot_avatar_DIGI.json) |
| Trigger primitives | [`plot_tp_DIGI.py`](../example/DIGI/Standalone/plot_tp_DIGI.py) -> `Standalone/tp_DIGI.pdf` (the map of the 8,856 towers; the 9 x 9 towers of our jet) and `plot_tp_DIGI.json` |
| Muon chambers | [`plot_muon_DIGI.py`](../example/DIGI/Standalone/plot_muon_DIGI.py) -> `Standalone/muon_DIGI.pdf` and `plot_muon_DIGI.json` |

Contents: [1. Running the standalone script](#1-running-the-standalone-script) ·
[2. Reading the record](#2-reading-the-record) ·
[3. Drawing the event and rendering the film](#3-drawing-the-event-and-rendering-the-film) ·
[4. Validation from official packages](#4-validation-from-official-packages) ·
[5. The full tables](#5-the-full-tables)

## 1. Running the standalone script

Needs numpy only (`/usr/bin/python3` on the author's Mac) and the hit files of chapter 10.

```bash
cd example/DIGI/Standalone
python3 standalone_DIGI.py --mix all    -vv --log standalone_DIGI.log        --quiet   # the family with sixteen crossings, 15 s
python3 standalone_DIGI.py --mix none   -vv --log standalone_DIGI_signal.log --quiet   # the family alone, 1 s
python3 standalone_DIGI.py --mix intime --quiet                                        # the family with its own crossing, 3 s
python3 validate_DIGI.py > validate_DIGI.log                                           # the release without an event, 10 s
python3 tables_DIGI.py -v                                                              # the tables and ../event_DIGI.lhe
```

or `make example/DIGI/event_DIGI.lhe`.

| option | what it does |
|---|---|
| `--mix none / intime / all` | the family alone; with the 63 collisions of bx 0; with all 960 collisions (default) |
| `--bx LO HI` | which bunch crossings are mixed (default `-12 3`); `--bx -3 3` is the Phase-2 window of the release |
| `--no-noise` | no electronic noise, no dark counts, no smearing of the pixel threshold, no constant term |
| `--no-ageing` | crystals with all their light |
| `--seed N` | the random numbers of the digitisers (default 1; each digitiser has its own stream, so a switch in one does not move the others) |
| `--no-save`, `--tag T` | do not write the digi file; a suffix for the output names |
| `-v`, `-vv`, `--log F`, `--quiet` | the learning modes, below |

A run with `--bx`, `--no-noise`, `--no-ageing` or another seed writes `standalone_DIGI_<sample>_<suffix>.json` and
`../digis_<sample>_<suffix>.npz`, so it never overwrites the files of the record.

### What the script does

One function per digitiser, each a port of the algorithm of the release (file names under
`$CMSSW_RELEASE_BASE/src`):

| function | port of | steps |
|---|---|---|
| `load` | `SimGeneral/MixingModule` (`Adjuster.cc`) | hits of bx shifted by 25 ns x bx; origin 0 family, 1 early, 2 in time, 3 late |
| `digitise_pixels` | `SimTracker/SiPixelDigitizer/plugins/SiPixelDigitizerAlgorithm.cc` | window +-12.5 ns; charge = dE / 3.61 eV in 10 pieces; Lorentz drift and diffusion; pixels of 100 x 150 um; noise 175 e; threshold 1600 e (L1: 2000) smeared by 245 / 210 e; `missCalibrate` to 8 bits |
| `digitise_strips` | `SimTracker/SiStripDigitizer` (`SiStripDigitizerAlgorithm.cc`, `SiLinearChargeDivider.cc`, `SiTrivialInduceChargeOnStrips.cc`), `SiStripFedZeroSuppression.cc` | window +-50 ns, weight = APV deconvolution pulse at the arrival time; 10 pieces; cross-talk to +-1 and +-2 strips; 247 e per count; noise per strip; FED rule 5 sigma / 2 sigma with a neighbour; the strips nobody crossed in blocks of 128 |
| `digitise_ecal` | `SimCalorimetry/EcalSimAlgos` (`EcalHitResponse.cc`, `EcalCoder.cc`), `EcalTrigPrimAlgos`, `EcalSelectiveReadoutAlgos` | Poisson photoelectrons; light left; pulse at the arrival time in 10 samples; constant term; correlated noise; pedestal 200, three gains, 12 bits; primitive per tower with peak finder; flags at 2 and 4 GeV; zero suppression on the readout filter |
| `digitise_es` | `ESElectronicsSimFast.cc`, `ESZeroSuppressionProducer.cc` | 3 samples of the pulse of `ESShape.cc`, 9 counts per MIP, threshold of 6 counts on sample 2 |
| `digitise_hbhe` | `SimCalorimetry/HcalSimAlgos` (`HcalSimParameters.cc`, `HcalSiPMHitResponse.cc`, `HcalSiPM.cc`), `HcalZSAlgoRealistic.cc` | sampling factor per ring; 40 p.e. per GeV; shares of shape 206 in 10 slices at the arrival time; Poisson, cross-talk (Borel), dark counts, saturation of the 27 370 cells; pedestal; QIE11 code; level on the slice of interest |
| `digitise_hf` | `HFSimParameters.cc`, `CaloHitResponse.cc` | 6 x the photoelectrons of chapter 10, shares 0.012 / 0.848 / 0.140 in 3 slices, QIE10 code, no suppression |
| `trigger_primitives` | `SimCalorimetry/EcalTrigPrimAlgos` (`EcalFenixLinearizer`, `EcalFenixAmplitudeFilter`, `EcalFenixPeakFinder`), `SimCalorimetry/HcalTrigPrimAlgos` (`HcalTriggerPrimitiveAlgo.cc`, PFA1') | one transverse energy per trigger tower in 8 bits of 0.5 GeV. ECAL: every sample of a crystal to E_T (a table, [ours] below), the five crystals of a strip added, the weights (-36, -35, 16, 31, 24) / 64 on samples 3 to 7, negative to 0, kept at a peak, five strips added. HB, HE: codes to E_T, depths added, slice of our crossing - 120/256 (110/256 beyond \|ieta\| 20) of the slice before. HF: long + short fibres of the slice of interest |
| `digitise_muons` | `SimMuon/DTDigitizer`, `SimMuon/CSCDigitizer`, `SimMuon/RPCDigitizer`, `SimMuon/GEMDigitizer` | DT: drift at 55 um/ns to the wire of a 4.2 cm x 1.3 cm cell, + 500 ns, a TDC count of 25/32 ns, a wire blind for 150 ns after a pulse. CSC strips: 40 fC per keV, Gatti shares on the strips, eight samples 50 ns apart on a pedestal of 600 counts, 12 bits, every board of 16 strips with a hit read whole. CSC wires: a 16-bit word, one bit per 25 ns, bit 8 our crossing. RPC and GEM: a strip and a bunch crossing |
| `examples` | (ours) | the bits of a few digis: a pixel count, a DT time, the samples of a CSC strip with its neighbours, a wire word, a GEM strip, the two hottest trigger towers of our jet |
| `jet_circle`, `jet_by_bx` | (ours) | the cells in Delta R < 0.4 of our jet: received and read back by origin and by bunch crossing |

Four things are not in the hits of chapter 10 and are modelled (`tracker_local`, `cap_path`, `channel_key`, `digitise_muons`):

- **the direction of the track in the sensor.** A particle from the beam line has turned its azimuth by
  asin(r / 2R) at radius r and has the polar angle of its position; a particle whose momentum does not let it
  come from the beam line (r > 1.9 R: 69 % of the family's tracker hits: loopers, delta rays, conversion electrons)
  gets a direction from an isotropic flux. A path is never longer than its energy loss divided by 194 eV per um.
- **the channel.** Pixels and strips are cut on ideal cylinders (u = r phi, v = z) and disks (u = r phi, v = r);
  the key also holds the radius (or |z|) of the hit in steps of 1.5 mm, which keeps the overlapping sensors of
  one layer apart.
- **the noise strips** have no position; they are drawn at random places in the display.
- **the wires and strips of the muon chambers.** The hits are those of the real chambers of Geant4, but the
  channels are ideal grids: drift cells of 4.2 cm x 1.3 cm in twelve sectors (all measuring the azimuth, no
  half-cell stagger), 80 radial strips per CSC layer and wire groups of 5 cm, RPC strips of 2.5 cm, 384 GEM
  strips per chamber.

### The learning modes

`-v` prints seven blocks, each with the numbers the chapter quotes; `-vv` adds an eighth:

1. **THE PIXELS**, per subdetector: hits offered, inside the window, digis by link; pixels per hit, the median
   count, the charge per um; early digis by bunch crossing.
2. **THE STRIPS**: the same, with the noise of a strip, the cluster width and the counts of the noise strips;
   the early strips by bunch crossing.
3. **THE ECAL**: energy received and read back by origin; light left, noise, threshold; trigger primitives and
   flagged towers; frames written; how many crystals of the family are written above 0.1, 0.3325 and 1 GeV.
4. **THE HCAL**: the same for HB and HE, with the dark counts, the pedestal and the level; the HF.
5. **OUR JET**: the circle, received and read back by origin, with noise, written; the crowd by bunch crossing.
6. **THE MUON CHAMBERS**: hits, digis by link, dead time, time ranges, boards read, pedestal-only strips.
7. **THE TRIGGER PRIMITIVES**: per subdetector the towers that send one, their sum and the largest, what the
   towers received by origin; the towers above and below 0.25 GeV; the 9 x 9 towers of our jet; the bits of its
   two hottest towers.
8. **FRAMES** (`-vv`): the ten samples of the hottest crystals and tiles of our jet, by origin, **and every one
   of them as the bits on the fibre** (14 bits a crystal sample, 8 a QIE11 code); a pixel count, a DT time, a
   CSC strip with its neighbours, a CSC wire word and a GEM strip as bits.

## 2. Reading the record

`example/DIGI/event_DIGI.lhe` is `example/SIM/event_SIM.lhe` followed by:

- `Standalone Digi Summary`: the text tables of section 5 (also `Standalone/digi_ledger.txt`);
- `Standalone Digi Jet Listing`: one row per calorimeter channel written in the circle of our jet (432 rows):
  detector, eta, phi; GeV received from family / in time / early / late; the ten samples (ECAL: counts on a
  pedestal of 200; HB, HE: QIE11 codes); GeV read back.

The digis themselves are in `digis_<sample>.npz` (numpy):

| arrays | content |
|---|---|
| `pix_*`, `str_*` | one row per pixel / strip written: `det`, `lay`, `x`, `y`, `z` of the first hit that gave it charge, `adc`, `link` (0 family, 1 early, 2 in time, 3 late), `bx` of that hit |
| `noise_TIB` ... `noise_TEC` | the counts of the strips nobody crossed |
| `EB_*`, `EE_*` | every crystal: `code` (cell code of chapter 10), `adc` (10 samples), `gid` (gain id 1, 2, 3 = x12, x6, x1), `written`, `a_zs` (readout-filter amplitude), `e_read`, `e_org` (read back by origin, before noise), `e_in`, `light`; per tower `tp` (primitive, GeV), `full`; `tt` (tower of each crystal) |
| `ES_*` | preshower strips with a deposit: `code`, `adc` (3 samples), `keep` |
| `HB_*`, `HE_*` | every channel: `code`, `qie` (10 codes), `kept`, `e_read`, `e_org`, `e_in` |
| `HF_*` | every channel: `code`, `qie` (3 codes), `pe_read`, `pe_org`, `pe_in` |
| `tp_EB_*` ... `tp_HF_*` | one row per trigger tower: `ieta`, `iphi`, `wphi` (towers in azimuth at that eta), `count` (the 8-bit primitive, x 0.5 GeV), `et_in` (transverse energy received, by origin) |
| `mu_DT_*`, `mu_CSC_*`, `mu_CSCwire_*`, `mu_RPC_*`, `mu_GEM_*` | one row per muon digi: `x`, `y`, `z` of the hit, `link`, `hitbx`, `pid`; `mu_DT_tdc`, `mu_DT_dist`; `mu_CSC_adc` (8 samples), `mu_CSC_key`, `mu_CSC_chamber`; `mu_CSCwire_word`; `mu_RPC_bx`; `mu_GEM_bx`, `mu_GEM_strip` |

The excerpts the chapter quotes. The pixels and strips, family with crowd (`standalone_DIGI.log`, blocks 1, 2):

```
  PXB: 231,578 hits offered, 19,292 inside the window -> 66,454 digis (family 4,234, in time 60,566, early 1,654, late 0); 902 pixels below threshold
  PXF: 158,860 hits offered, 13,320 inside the window -> 29,310 digis (family 1,838, in time 26,926, early 546, late 0); 224 pixels below threshold
  tracker: 610,747 digis = family 34,371 + in time 445,336 + early 116,706 + late 7,450 + noise 6,884
  strip digis of early crossings by bunch crossing: -12: 116, -11: 93, -10: 229, -9: 281, -8: 153, -7: 316, -6: 156, -5: 234, -4: 203, -3: 1,212, -2: 8,208, -1: 103,305
```

The family alone (`standalone_DIGI_signal.log`): PXB 1,307 hits in the window -> 4,204 digis (3.22 per hit, median
count 92, 303 at 255, 78 electrons per um); PXF 811 -> 1,887 (2.33, median 82, 102 at 255); strips 10,284 hits ->
28,919 digis and 9,242 noise strips (TIB 1,782, TID 577, TOB 2,997, TEC 3,886; medians 10 to 14 counts, largest 31).

The barrel crystals (`standalone_DIGI.log`, block 3):

```
  EB: 61,200 of 61,200 crystals with a deposit; received 11178.3 GeV (family 181.0, in time 980.1, early 7831.0, late 2186.2)
       the readout filter gives back: family 177.1, in time 946.7, early -1158.6, late +722.7 GeV
       light left: 0.652 .. 0.652; noise of one sample 112 MeV, of the filter 2.87 counts; zero suppression at 9.5 counts = 0.323 GeV
       trigger primitives: 593 above zero, sum 462.0 GeV, largest 10.5; towers flagged mid 29, high 4, read in full 58 of 2448
       frames written: 1,837 (1,450 in full-readout towers, 387 through the zero suppression, 0 with no deposit); they hold 453.3 GeV
       crystals of the family written / all, by deposit: > 0.1 GeV: 141 / 336, > 0.3325 GeV: 65 / 88, > 1 GeV: 23 / 23
```

Our jet (block 5) and its hottest channels with their bits (block 8, shortened):

```
  crystals: 1404 in the circle, 1354 with a deposit, 302 written
       transverse energy received: signal 36.9, early 115.5, intime 13.3, late 33.5 GeV
       read back by the electronics: signal +36.6, early -18.2, intime +12.9, late +10.9 GeV
       with noise, all frames 45.8 GeV; written frames 36.2 GeV; of the family, 7.5 GeV sit in frames not written
  HB/HE channels: 286 in the circle, 270 with a deposit, 130 written
       transverse energy received: signal 33.2, early 104.0, intime 11.5, late 28.4 GeV
       read back by the electronics: signal +30.2, early +7.6, intime +9.4, late +2.0 GeV
       with noise, all frames 49.0 GeV; written frames 48.2 GeV; of the family, 0.8 GeV sit in frames not written
  vector pT of the circle, cumulative (family, + in time, + early, + late): received 69.35 / 93.58 / 308.52 / 369.31; read back 66.15 / 87.96 / 77.54 / 90.14
  with noise and quantisation 93.53 GeV; in the frames that are written 83.35 GeV

  EB crystal at (eta, phi) = (-1.383, -2.766): received signal 4.749, early 0.039, intime 0.092, late 0.006 GeV
     ten samples: 201 198 200 200 271 294 282 257 238 222   gain ids 1 1 1 1 1 1 1 1 1 1
     as 14 bits each (2 of the gain, 12 of the count): 01 000011001001 | 01 000011000110 | 01 000011001000 | 01 000011001000 | 01 000100001111 | 01 000100100110 | 01 000100011010 | 01 000100000001 | 01 000011101110 | 01 000011011110
     filter amplitude 94.5 counts -> 4.915 GeV (light left 0.652); written: True
  HE channel at (eta, phi) = (-1.435, -2.836): received signal 6.59, early 0.85, intime 0.00, late 0.02 GeV of shower energy
     ten QIE11 codes: 11 5 34 20 17 81 57 28 11 7
     as 8 bits each (2 of the range, 6 of the step): 00 001011 | 00 000101 | 00 100010 | 00 010100 | 00 010001 | 01 010001 | 00 111001 | 00 011100 | 00 001011 | 00 000111
     photoelectrons by origin: signal: 0 0 0 0 0 148 63 17 4 2; early: 0 0 23 11 7 0 0 0 0 0; intime: 0 0 0 0 0 0 0 0 0 0; late: 0 0 0 0 0 0 0 0 0 0
     two slices -> 5.96 GeV; kept: True
  a pixel of the family: median count 90 = 01011010 (8 bits); the largest, 255 = 11111111
  a DT wire (hit of bx -3, particle -13): 4.4 mm from the wire -> 511.1 ns with the offset -> TDC count 654 = 001010001110 (12 bits)
  a CSC strip (hit of bx +0, particle -13, 5.9 keV in the gas, strip 25): eight samples 601 601 602 980 1428 1170 846 682
  a CSC wire group (hit of bx +0): time bins 0..15, a 1 where a pulse arrived: 0000000010000000 (bin 8 is our crossing)
  a GEM strip (particle -13): strip 201 of 384 = 011001001 (9 bits), bunch crossing +0
```

The muon chambers and the trigger primitives (blocks 6 and 7):

```
  DT: 209 hits on 125 wires -> 132 digis (family 0, in time 1, early 103, late 28); 77 hits fall in the 150 ns a wire is blind after a pulse
      drift at 55 um/ns, + 500 ns: times 325 .. 1081 ns, in counts of 25/32 ns; longest drift 381 ns
  CSC strips: 938 hits, 902 within -250 .. +500 ns, in 106 chambers and 363 layers -> 491 boards of 16 strips = 7,856 digis
      with a pulse: family 15, in time 206, early 1001, late 284; at the pedestal 6,350; median peak 51 counts above 600, 17 strips reach 4095
  CSC wires: 321 wire groups with a time bin (family 5, in time 66, early 179, late 71); bins 0 .. 15, bin 8 is our crossing
  RPC: 35 hits -> 38 digis (family 0, in time 5, early 24, late 2, noise 7); 1 lost to the efficiency of 0.95, 8 outside the nine crossings
  GEM: 220 hits on 170 (strip, crossing) pairs -> 165 digis (family 0, in time 11, early 104, late 50); bunch crossings -11 .. +10

  EB:  593 of 2448 towers send a primitive, sum   462.0 GeV, largest  10.5 GeV; the towers received  843.0 GeV from our crossing (family 125.0
  EE:  145 of 1584 towers send a primitive, sum   122.0 GeV, largest  10.0 GeV; the towers received  677.8 GeV from our crossing (family 94.0,
  HB:  228 of 2304 towers send a primitive, sum   218.5 GeV, largest   8.0 GeV; the towers received  429.3 GeV from our crossing (family 79.8,
  HE:  365 of 1728 towers send a primitive, sum   276.5 GeV, largest   4.0 GeV; the towers received  704.6 GeV from our crossing (family 107.3
  HF:  768 of  792 towers send a primitive, sum  1885.0 GeV, largest  31.5 GeV; the towers received 1904.7 GeV from our crossing (family 184.6
  all: 2,099 of 8,856 towers, 2964.0 GeV, largest 31.5 GeV
  ECAL, from our own crossing (family and in-time crowd): 1979 towers received >= 0.25 GeV; 493 of them send a primitive: received 471.8 GeV, sent 438.0 GeV; 1486 with 804.1 GeV send none
        2053 towers received less than 0.25 GeV each, 244.9 GeV together; 245 primitives, 146.0 GeV, come from towers that received less than 0.25 GeV
  our jet: axis in tower (ieta, iphi) = (-17, 4); the 9 x 9 towers around it send 33.5 (ECAL) + 22.5 (HCAL) = 56.0 GeV;
           they received ECAL signal 37.9, early 140.3, intime 14.5, late 39.4; HCAL signal 33.4, early 126.1, intime 15.8, late 34.4 GeV
           hottest ECAL tower (+1, +0) from the axis: received 13.00 GeV, sends 21 x 0.5 = 10.5 GeV, the 8 bits 00010101
           hottest HCAL tower (-1, -1) from the axis: received 8.99 GeV, sends 8 x 0.5 = 4.0 GeV, the 8 bits 00001000
```

The bits are the count written in base 2 with the width of the real data format: 14 bits per crystal sample
(gain id 01, 10, 11 for x12, x6, x1, then 12 bits), 8 per QIE11 code (2 of the range, 6 of the step), 8 per
pixel count and per trigger primitive, 12 per CSC sample. The packing into the words of a FED is not part of this stop.

"Received" in block 5 uses the sampling factors of the release ring by ring (125.4 ... 143.5 in HB, 186 ... 211
in HE); chapter 10 quoted the same circle with 125 and 190: 68.28 / 92.21 / 304.09 / 364.35 GeV.

## 3. Drawing the event and rendering the film

### The (eta, phi) displays

```bash
python3 plot_digis_DIGI.py                 # pages/digis_signal_11_DIGI_etaphi.png and digis_mixed_11_DIGI_etaphi.png, 5 s
python3 plot_digis_DIGI.py --sample intime
../../compress_png.sh pages/digis_*.png    # 256 colours: 0.4 MB -> 0.2 MB
```

The layout is that of the `DigiAnalyzer` page of JitJetSW: tracker digis coloured by their link, ECAL frames as
green squares and HCAL frames as red triangles sized by log(1 + amplitude), the generator jets above 30 GeV as
magenta circles, the muon digis that belong to a hit as teal crosses (the pedestal-only strips of the CSC boards are
counted but not drawn), the exact counts in the right-hand panel. The chapter shows the family alone above the CMSSW
signal alone; the mixed page is the last frame of the film. The script also writes `jets_DIGI.json`.

### The theory plots

```bash
python3 plot_theory_DIGI.py -o theory_DIGI.pdf > plot_theory_DIGI.log      # 30 s; digitises the event again with seed 1
```

| page | equation of the chapter | content |
|---|---|---|
| 1 | pixel count | the response of `missCalibrate`; the counts of the family's pixels |
| 2 | APV pulse, deconvolution | peak mode, the release's deconvolution pulse, the three-weight formula; strips written by bunch crossing |
| 3 | crystal pulse, samples | `EBShape.cc` and the alpha-beta form; the frame of the hottest crystal of our jet by origin |
| 4 | photostatistics and the other terms | the resolution of one barrel crystal and one HB channel, term by term |
| 5 | filter, steady crowd | the answer of the two ECAL filters by bunch crossing; the family's energy in the circle against the threshold |
| 6 | slices | shape 206 with its ingredients and slice shares; the QIE11 code and its relative step |
| 7 | dark counts | codes of the pre-samples in HB and HE with the levels; the frame of the hottest HE channel by origin |
| 8 | one clock | the circle of our jet by bunch crossing, received and multiplied by the weights |

It writes `plot_theory_DIGI.json`, the source of the inline numbers of those sections (the median charge of a
perpendicular hit, the frames, the resolution terms, the kept share at the 2025 thresholds).

### The hits next to their avatar

```bash
python3 plot_avatar_DIGI.py                # avatar_DIGI.pdf (three pages) and plot_avatar_DIGI.json, 6 s
```

Three windows inside the circle of our jet, one page each, every one drawn three times: the hits of the family
(chapter 10), the digis of the family digitised alone, the digis with the sixteen bunch crossings of the crowd.
Since the review of 2026-12-03 each page closes the subsection of its subdetector (`\includegraphics[page=N]`)
instead of one 3 x 3 figure at the start of the chapter, and under the panels three of the counts are written as
their bits (`bit_examples`, also in `plot_avatar_DIGI.json` under `bits`, which the film reads).

| page | window | left column | middle and right columns | bits under the panels |
|---|---|---|---|---|
| 1, pixels | 13 x 9 pixels (1.3 mm x 1.35 mm) of barrel layer 1, the window of the circle with most family hits above 50 keV | hit positions with the energy loss in keV | the pixels written with their 8-bit count (red edge: linked to the crowd) | 8 bits a pixel: 52, 101, 234 |
| 2, crystals | 9 x 9 barrel crystals: the window of the circle in which the family leaves most energy in crystals that are not written, with at least 20 written | energy received from the family in GeV | sample 6 of 10 of every frame written, pedestal included | 2 bits of gain + 12 of count: 193, 201, 264 |
| 3, tiles | the HB and HE channels of one azimuth through the hottest tile of our jet, towers 14 to 21 against depth | shower energy from the family in GeV | the QIE11 code of slice 6 of 10 of every frame kept | 2 bits of range + 6 of step: 9, 29, 85 |

The calorimeter panels read `../digis_signal.npz` and `../digis_mixed.npz`. The digi files keep the position of the
hit behind each pixel digi but not the address of the pixel, so the script runs `digitise_pixels` again with the
random stream of the record (`SeedSequence(1).spawn(6)[0]`); the digis are the same ones. The printout gives the
numbers the chapter quotes: 4 hits and 626 keV -> 12 pixels (13 with the crowd); 80 of 81 crystals with a deposit,
9.44 GeV -> 20 frames holding 6.65 GeV (21 and 6.79 with the crowd); 37 channels, 25 with light, 24.5 GeV -> 16 frames, 2 of them without any light.

### The trigger primitives

```bash
python3 plot_tp_DIGI.py                    # tp_DIGI.pdf (two pages) and plot_tp_DIGI.json, 3 s
```

Page 1 is the (eta, phi) plane with one coloured cell per trigger tower: on the left the hits (the transverse
energy each tower received from our own bunch crossing, family and in-time crowd), on the right the avatar (the
primitive the tower sends), ECAL above, HCAL with HF below; the magenta circle is our jet and the black frame the
9 x 9 towers around its axis. Page 2 shows those 81 towers number by number in the layout of the avatar figures:
what the family left, the primitive of the family alone and with its crowd, and a few counts as their 8 bits.
Nothing is recomputed: the towers are the `tp_*` arrays of `../digis_mixed.npz`.

### The muon chambers

```bash
python3 plot_muon_DIGI.py                  # muon_DIGI.pdf (one page) and plot_muon_DIGI.json, 2 s
```

Left: every DT digi, distance of the hit from its wire against the time written; the points of one bunch crossing
lie on a line of slope 55 um/ns that starts at 500 ns + 25 ns x bx. Middle: the eight samples of five neighbouring
CSC strips crossed by a muon of the in-time crowd. Right: the bunch crossing written by every GEM and RPC digi and
the time bin of every CSC wire group, by the origin of the hit.

### The sketches

Added with the review of 2026-12-03: `digi_frame.tex` (the frame of the hottest crystal of our jet: ten samples of
14 bits, the gain bits in colour, sample 6 = 294 = `01 000100100110`), `digi_gains.tex` (the three amplifiers and
ADCs of a crystal and the energy each gain covers in the barrel, on a logarithmic axis; the bar ends are computed
from `ECAL_LSB` and the switch at 4080 counts, `validate_DIGI.log` [9]), `digi_muon.tex` (a drift cell, the
strips and wires of a CSC layer with the shares 15 % / 70 % / 15 %, an RPC or GEM strip with its crossing) and
`digi_tp.tex` (the two chains that end in the 8 bits a tower sends to the Level-1 trigger).

`chapter/tikz/digi_chain.tex` (the chain and the time windows; it takes the two counts of its end boxes from
`digi_ledger.tex`), `digi_pixel.tex`, `digi_strip.tex`, `digi_ecal.tex`, `digi_hcal.tex`, `digi_flow.tex`.
Added with the review of 2026-12-02: `digi_p5.tex` (where a digi is made and where it goes at Point 5: cavern,
front end, wall, FEDs, level-1 trigger, shaft, surface) and one strip per subdetector,
`digi_where_{pixel,strip,ecal,hcal}.tex`: a real sensor with its dimensions, its front end, the fibre through the
wall, its FED and the digi, with a mark where the threshold is applied (pixels: in the readout chip; strips: in the
FED; crystals: selective readout at the DCC; tiles: in the back end). The hardware numbers in them are those of the
detector papers the chapter cites (1856 pixel modules of 66 560 pixels on 16 chips; 15 148 strip modules, 768
strips on six APV25 of 128 channels with a 192-cell pipeline, 440 FEDs; 61 200 barrel crystals of 2.2 cm x 2.2 cm
x 23 cm with two 5 mm x 5 mm photodiodes, 54 DCCs); the addresses printed in the digi boxes are illustrations.

### The film

```bash
python3 animate_standalone_DIGI.py --print-script                                   # the narration, 31 lines
python3 animate_standalone_DIGI.py --stills animate_standalone_DIGI_stills.pdf --no-video
python3 animate_standalone_DIGI.py --fast -o /tmp/preview.mp4                       # every fourth frame at 60 dpi
python3 animate_standalone_DIGI.py --jobs 8                                         # 1920x1080, 570 s of film, about 15 min
```

Nine scenes: the recap (the hits of chapter 10 in the 3D detector of `../../SIM/Standalone/g4view_SIM.py`), Point 5
(where a digi is made and where it goes), a pixel, a strip, a crystal, the filter and the selective readout, a tile,
the hits next to their avatar (the panels of `plot_avatar_DIGI.py`), the clock and the event. The pixel, strip and
tile scenes open on the real component with its front end and its FED. A word of electronics is explained on the
screen when the voice first uses it (`WORDS` in the script).

Since the review of 2026-12-03 the film shows bits (`bitline`): scene 2 has a phase at the Level-1 racks
(`p5_primitive`: the eight bits `00010101` = 21 x 0.5 GeV = 10.5 GeV of the hottest ECAL tower of our jet appear
one by one; 8,856 towers, 2,099 above zero, 2,964 GeV; "on these bits the trigger says yes or no: the next
stop"); scene 3 writes the 8 bits above each pixel count; scene 5 the 14 bits of sample 6 of the hottest crystal;
scene 7 the 8 bits of the QIE11 code of slice 6; scene 8 three counts of each window as bits. In
`example/soundtrack.py` the map `SPOKEN` now reads "MeV" as "M E V" and "keV" as "kay E V" (a bare "K" after a number would be read as "thousand") (the voice said
"Mev"); the subtitles keep the written form.
Voice `en-GB-RyanNeural` through `example/soundtrack.py`, no music; clips cached in `build/narration/DIGI/`; the
subtitles are `animate_standalone_DIGI.srt`.

## 4. Validation from official packages

### 4.1 The release without an event

There is no installable package for this stop: the digitisers exist only inside CMSSW. The official material
that is public is the source of the release, and `validate_DIGI.py` evaluates it directly:

```bash
python3 port_release_DIGI.py --src /path/to/cmssw      # once: EBShape.cc, EEShape.cc, APVShapeDeco_320.txt -> release_shapes_DIGI.npz
python3 release_DIGI.py                                # prints the shapes at the sampling times and the filter responses
python3 validate_DIGI.py > validate_DIGI.log
```

The three files `port_release_DIGI.py` reads are in <https://github.com/cms-sw/cmssw> at tag `CMSSW_15_0_5`:
`SimCalorimetry/EcalSimAlgos/src/EBShape.cc` and `EEShape.cc` (the hard-coded pulse, 500 values 1 ns apart) and
`SimTracker/SiStripDigitizer/data/APVShapeDeco_320.txt` (2001 values 0.1 ns apart). The HCAL shapes are formulas
and are ported in `release_DIGI.py` (`sipm_pulse`, `y11_time`, `hf_shape`, from
`CalibCalorimetry/HcalAlgos/src/HcalPulseShapes.cc`), as is the code table of the QIE
(`CondFormats/HcalObjects/src/HcalQIEShape.cc`).

`validate_DIGI.log`:

```
[1] ECAL filters, response to a unit pulse of bunch crossing bx relative to bx 0
  EB trigger primitive: early -1.997, late +1.056; a crowd equal in all sixteen crossings counts as 0.060 of one; with bx -1..+1 only 2.25, with bx -3..+3 1.76
  EB zero suppression : early -1.953, late +1.036; a crowd equal in all sixteen crossings counts as 0.083 of one; with bx -1..+1 only 2.38, with bx -3..+3 2.29
  EE trigger primitive: early -2.133, late +1.222; a crowd equal in all sixteen crossings counts as 0.088 of one; with bx -1..+1 only 2.30, with bx -3..+3 1.92
  EE zero suppression : early -2.060, late +1.178; a crowd equal in all sixteen crossings counts as 0.119 of one; with bx -1..+1 only 2.44, with bx -3..+3 2.43
  CMSSW companion, payload EcalSimPulseShapePhaseI: early -1.997, late 1.056, steady 0.059 (primitive), 0.084 (zero suppression)

[2] APV25 deconvolution pulse: a hit of bx -1 is read 25 ns after its peak at 0.121, one of bx +1 before its peak at 0.065, one of bx -2 at -0.108
[3] HB/HE pulse, share per slice from the slice of interest on: 0.642 0.250 0.058 0.020 0.011; two slices hold 0.892 (CMSSW, one frame of the b jet: (0.63, 0.27, 0.06))
[4] strips of an empty tracker written by the FED: 9,316,352 strips x 1.016e-03 = 9,463 (formula), 9,498 (toy); CMSSW 12,184
[5] HB: 9.31 dark counts per slice -> 466 +- 161 fC, code 20; level 25.4 keeps 12.7 % = 1155 of 9072 empty channels
[5] HE: 1.68 dark counts per slice -> 98 +- 68 fC, code 5; level 9.0 keeps 17.4 % = 1179 of 6768 empty channels
    HB + HE: 2333 noise frames expected; CMSSW keeps 4459 for its signal, of which at least 3600 are noise
[6] an empty barrel tower (5 strips of 5 crystals, light 0.65 given back): it sends a primitive of at least one count in 16.4 % of the crossings (25 % at eta = 0, 4 % at 1.44), on average 0.59 GeV, the largest of 204,000 2.5 GeV;
    401 of the 2448 barrel towers (CMSSW, a collision that left 0.2 GeV in the barrel: 327 = 13.4 %); with the baseline of the table at the pedestal: 4.2 %
[7] pixel: 23940 electrons in one pixel -> count 180; shared by 2.5 pixels -> 77; 255 from 35592 electrons on
[8] HB/HE primitive = slice of our crossing - 120/256 of the slice before, over the 0.642 of a pulse one slice holds:
    a pulse of bx -4: +0.002, -3: -0.010, -2: -0.093, -1: -0.080, +0: +1.000, +1: +0.000   (without the subtraction: -4: 0.017, -3: 0.032, -2: 0.090, -1: 0.389, +0: 1.000, +1: 0.000)
    a crowd equal in every crossing counts as 0.82 of one crossing (without the subtraction 1.53)
[9] EB: gain 12 (bits 01): one count 34 MeV, up to 132 GeV; gain 6 (bits 10): one count 68 MeV, up to 263 GeV; gain 1 (bits 11): one count 407 MeV, up to 1587 GeV
[9] EE: gain 12 (bits 01): one count 58 MeV, up to 226 GeV; gain 6 (bits 10): one count 116 MeV, up to 452 GeV; gain 1 (bits 11): one count 698 MeV, up to 2720 GeV
[10] DT: half a cell of 2.1 cm at 55 um/ns is 382 ns = 488 counts of 25/32 ns; one count is 43 um of drift
     CSC: share of the strip under the avalanche / its neighbour / the next, for strips of 0.5 cm: 0.566 / 0.193 / 0.022; 1 cm: 0.851 / 0.074 / 0.001; 1.5 cm: 0.952 / 0.024 / 0.000
     CSC: the pulse of a prompt hit in the eight samples: 0.00 0.00 0.00 0.46 1.00 0.69 0.29 0.10; the 12 bits end at 1748 fC
```

Items [8] to [10] came with the review of 2026-12-03: the HCAL primitive with its subtraction of the slice
before, the three gains of a crystal with their bits and ranges, the drift tube and the Gatti shares of a
cathode strip. Item [6] is now the strip-level ECAL primitive with the table of section 4.2.

The hard-coded pulse of `EBShape.cc` at the ten sampling times is 0, 0, 0, 0.015, 0.774, 1, 0.882, 0.668, 0.470,
0.316: the values the JitJetSW companion printed for the database payload `EcalSimPulseShapePhaseI`.

### 4.2 Where each parameter comes from

`release_DIGI.py` marks every constant:

- **[python]**, a parameter of the release: `SimGeneral/MixingModule/python/SiPixelSimParameters_cfi.py`,
  `SiStripSimParameters_cfi.py`, `SimCalorimetry/EcalSimProducers/python/ecalDigiParameters_cff.py`,
  `SimCalorimetry/EcalSimAlgos/src/EcalCoder.cc`, `SimCalorimetry/HcalSimProducers/python/hcalSimParameters_cfi.py`,
  `CalibCalorimetry/HcalPlugins/python/Hcal_Conditions_forGlobalTag_cff.py` (`hbUpgrade`: 40 fC per
  photoelectron, gain 0.0006252 GeV/fC, pedestal 17.3 fC, shunt 6, cross-talk 0.17, 27 370 cells).
- **[payload]**, a database value of 2025 as printed by the JitJetSW companion (its sections 4.3, 4.5, 4.9,
  4.11): Lorentz angles 0.0358 / 0.0542 / 0.0709 per tesla (BPix L1, L2, L3-4) and 0.0639 (FPix); strip
  thresholds 5 and 2 sigma; ECAL pedestal widths 3.31 (EB) and 1.98 (EE) counts; APD/PN ratios 0.755 (EB), 0.544,
  0.218, 0.013 (EE in three ranges of eta); trigger-primitive weights (-36, -35, 16, 31, 24) / 64; readout
  weights (-0.374, -0.374, -0.3629, 0.2721, 0.4681, 0.3707) and thresholds 9.5 / 6.0 counts; flags at 2 and
  4 GeV; preshower threshold 6 counts; SiPM dark currents 14.9 (HB) and 2.69 uA (HE); zero-suppression levels
  25.4 (HB) and 9.0 (HE); HF pedestal 14.9 fC, width 2.97 fC.
- **[ours]** (`release_DIGI.OURS`), added 2026-12-03: the linearisation table of the ECAL primitive is a database
  payload we do not have, so it is a model with two numbers, `ECAL_TP_BASE` (the baseline of the table sits 20
  counts below the pedestal) and `ECAL_TP_LIGHT_MIN` (the lost light is given back down to a light of 0.1, a
  factor of ten at most), fixed on the companion's count of noise primitives (467 primitives with 280 GeV from
  towers below 0.25 GeV; ours 454 with 259 GeV); with the baseline at the pedestal an empty tower would send a
  primitive in 4 % of the crossings instead of 16 %. The muon chambers: `CSC_FC_PER_KEV` (40 fC on the strips
  per keV lost in the gas), `CSC_STRIPS`, `CSC_WIRE_CM`, `RPC_STRIP_CM` (80 strips per chamber, wire groups of
  5 cm, RPC strips of 2.5 cm), `RPC_NOISE_PER_EVENT` (8), and the DT cells on a grid of 4.2 cm x 1.3 cm.
- **[ours]** (`release_DIGI.OURS`): the noise of a strip, 630 e + 51 e/cm x length; the preshower noise, 2
  counts (it gives the 190 noise strips per event of the companion); the shares 0.012 / 0.848 / 0.140 of an HF
  pulse in its three slices (the frame 2 / 122 / 20 of the companion); the exponents 1.52 (EB) and 1.16 (EE)
  that turn the APD/PN ratio into light, light = ratio^alpha (0.755^1.52 = 0.65, which reproduces the 0.62 of the
  companion's worked crystal).

### 4.3 CMSSW

The CMSSW side of this stop is one job of [JitJetSW](https://github.com/ravindkv/JitJetSW),
`test/11_DIGI/run_11_DIGI.sh` (CMSSW_15_0_5, 13.6 TeV, run 1, event 1, 2025 conditions): the DIGI step of the
signal alone (11a), of library event 747 alone (11b) and of the signal with its 995 collisions in bx -12..+3
(11a+11b). Its commands, configurations, logs and tables are documented there, and this page does not repeat
them:

- physics details: [`chapter_11_DIGI.tex`](https://github.com/ravindkv/JitJetSW/blob/main/Journey/doc/chapter/chapter_11_DIGI.tex);
- technical companion: [`chapter_11_DIGI.md`](https://github.com/ravindkv/JitJetSW/blob/main/Journey/doc/chapter/chapter_11_DIGI.md).

The links are also in [`example/DIGI/CMSSW/README.md`](../example/DIGI/CMSSW/README.md).

What the chapter reads from the output (`test/11_DIGI/out/`):

| number in the chapter | value | file |
|---|---|---|
| pixel digis / hits, signal alone | 4800 / 1902 = 2.52 | `ledger_11_DIGI.txt`, `simHits_signal_10_SIM.log` |
| strip digis linked / hits; noise strips | 19 418 / 8370 = 2.32; 12 184 | `digiAnalyzer_signal_11_DIGI.log` |
| tracker hits offered, mixed; out of time | 2 106 681; 94 % | `step3_MIX_10_SIM.log` |
| pixel / strip digis per hit offered, mixed | 66 773 / 416 362 = 0.16; 373 891 / 1 690 319 = 0.22 | `ledger_11_DIGI.txt` |
| strip digis early / late; of bx -1 | 98 795 (26 %) / 6757; 90 157 | `digiAnalyzer_mixed_11_DIGI.log`, FWLite `linksByBx.py` |
| signal share of the tracker digis | 23 650 / 440 664 = 5.4 % | `ledger_11_DIGI.txt` |
| primitive weights: early, late, steady | -1.997, +1.056, 0.059 | FWLite `ootResponse.py` on the payloads |
| EB / EE frames, signal alone and mixed | 156 / 766; 384 / 623 | `ledger_11_DIGI.txt` |
| EB towers read in full | 4 / 18 | `counts_11_DIGI.txt` (SR flags) |
| empty EB towers with a primitive | 327 of 2448 (library event 747) | `trigprim_11_DIGI.txt` |
| HB + HE frames kept | 4459 / 7075 of 15 840 | `counts_11_DIGI.txt` |
| slices of an HE pulse | 63 % / 27 % / 6 % | codes 118, 93, 51 of the frame of HE (-18, 50), depth 3, decoded with the QIE11 table |
| all digis | 44 172 / 475 110 | `ledger_11_DIGI.txt` |
| b jet: primitives in 9 x 9 towers | 29.0 (ECAL) + 22.5 (HCAL) = 51.5 GeV; 33.5 + 26.5 = 60.0 with pileup | `trigprim_11_DIGI.txt` |
| trigger primitives above zero, signal alone / mixed | 620 with 536.5 GeV / 1 715 with 1 804.0 GeV (EB 368 / 428, EE 131 / 167, HB 69 / 190, HE 12 / 225, HF 40 / 705) | `trigprim_11_DIGI.txt` |
| ECAL primitives from towers below 0.25 GeV, signal alone | 467 with 280.5 GeV (32 more from towers above it: 49.8 GeV received, 48.0 sent) | `trigprim_11_DIGI.txt` |
| muon digis, mixed | 7 611: DT 24, CSC strips 7 216, CSC wires 263, RPC 7, GEM 101 (hits: DT 70, CSC 710, RPC 9, GEM 49) | `digiAnalyzer_mixed_11_DIGI.log` |

The CMSSW event is another event of the same process (571 primaries against our 672; its b jet points at the
endcap, eta = -1.6, ours at the corner of barrel and endcap, eta = -1.44), so counts compare per hit or per
channel, not one to one.

## 5. The full tables

### 5.1 The agreement table

`python3 tables_DIGI.py` writes it as the macro `\digiNumbersRows` of `digi_ledger.tex`. First column from
`standalone_DIGI_signal.json` and `standalone_DIGI_mixed.json`; second from `validate_DIGI.json`; third from
`validate_DIGI.py` (`CMSSW`, the numbers of section 4.3).

| quantity | standalone | release, no event | CMSSW 2025 |
|---|---|---|---|
| pixels written per hit of the family | 2.88 |  | 2.52 |
| strips written per hit of the family | 2.81 |  | 2.32 |
| noise strips written, family alone | 9 242 | 9 463 | 12 184 |
| weight of a strip hit of bx -1 / +1 |  | 0.121 / 0.065 | the same file |
| tracker hits offered, family and crowd | 2 052 945 |  | 2 106 681 |
| out of time | 91 % |  | 94 % |
| pixel digis per pixel hit offered | 0.25 |  | 0.16 |
| strip digis per strip hit offered | 0.31 |  | 0.22 |
| strip digis of early crossings | 22 % |  | 26 % |
| strip digis of late crossings | 7 450 |  | 6 757 |
| family's share of the tracker digis | 5.6 % |  | 5.4 % |
| ECAL primitive, weight of twelve early crossings |  | -1.997 | -1.997 |
| of three late crossings |  | +1.056 | +1.056 |
| a crowd equal in all sixteen |  | 0.060 | 0.059 |
| EB frames written, family alone / with crowd | 589 / 1 837 |  | 156 / 766 |
| EE frames written | 306 / 832 |  | 384 / 623 |
| EB towers read in full | 22 / 58 |  | 4 / 18 |
| empty EB towers that send a primitive |  | 16 % | 13 % |
| ECAL primitives from towers below 0.25 GeV | 454, 259 GeV |  | 467, 280 GeV |
| sent / received in the towers above it | 0.94 |  | 0.96 |
| HB, HE pulse in the slice of interest / the next |  | 0.64 / 0.25 | 0.63 / 0.27 |
| HB, HE frames kept, family alone / with crowd | 2 778 / 5 737 | 2 333 (empty) | 4 459 / 7 075 |
| HB, HE primitive, a pulse of bx -1 / -2 |  | -0.08 / -0.09 | set to zero |
| trigger primitives sent, family alone / with crowd | 682 / 2 099 |  | 620 / 1 715 |
| in the 9x9 towers of the jet [GeV] | 46.5 / 56.0 |  | 51.5 / 60.0 |
| muon digis, family with crowd | 8 512 |  | 7 611 |
| CSC strips with a pulse | 1 506 |  | 1 655 |
| all digis, family alone / with crowd | 51 635 / 654 073 |  | 44 172 / 475 110 |

Where the columns differ, and why:

- **digis per hit, +15 to 20 %**: the direction of the track in the sensor is modelled (section 1), and CMSSW
  reweights the pixel charge for radiation damage and drops pixels in busy readout chips.
- **digis per hit offered, mixed**: the 63 collisions drawn for our crossing are busy ones (172 primaries each
  against 144 in the other crossings, chapter 10), so the in-time share of what is offered is larger than in CMSSW.
- **noise strips, 9 242 against 12 184**: the FED algorithm 4 of CMSSW keeps a few more patterns of neighbours than
  the two of our rule, and adds common-mode noise before subtracting it.
- **EB frames, more of them**: our event leaves 181 GeV in the barrel against 68 GeV for the CMSSW signal, and
  with the crowd 33 of its towers are flagged (29 above 2 GeV, 4 above 4 GeV), so 58 towers are read in full
  against 18; a flagged tower takes its neighbours with it. **EE frames**: the CMSSW signal has its b jet in the
  endcap (294 GeV, 16 supercrystals read in full).
- **primitives of empty towers, 16 % against 13 %**: the strip-level processing is ported, the linearisation
  table is a model with two numbers fixed on the CMSSW count of noise primitives (section 4.2).
- **HF primitives, 1 885 against 1 064 GeV with the crowd**: our HF sums long and short fibres of the cells of
  chapter 10 with one calibration; the release applies its own look-up tables and the response corrections of 2025.
- **DT digis, 132 against 24**: our drift cells are an ideal grid on every DT hit (209 of them); in CMSSW 70 hits
  reach the cells of the real chambers. The CSC, which dominate, agree: 7 856 against 7 216 strips, 1 506 against
  1 655 with a pulse.
- **HB, HE noise frames, 2 333 against 3 600 or more**: the levels and dark currents are per channel in CMSSW, and
  a level one code lower doubles the rate.

### 5.2 The tracker, the calorimeters, the three samples

`digi_ledger.txt`, in full (`\digiTrackerRows`, `\digiEcalRows`, `\digiHcalRows`, `\digiLedgerRows`, `\digiTpRows`,
`\digiMuonRows`, `\digiCircleRows`):

```
== the tracker, family and crowd: hits offered, inside the time window, digis by link ==
            offered  in window   family   in time    early    late   noise     digis  per hit
PXB         231,578     19,292    4,234    60,566    1,654       0       0    66,454     3.22
PXF         158,860     13,320    1,838    26,926      546       0       0    29,310     2.33
TIB         336,792     91,826    6,576    77,258   26,788   2,174   1,235   114,031     3.02
TID         176,185     47,703    2,392    31,980    8,116     871     311    43,670     2.41
TOB         341,176     93,706    6,195    76,120   34,539   1,919   2,579   121,352     3.01
TEC         808,354    224,202   13,136   172,486   45,063   2,486   2,759   235,930     2.72
pixels      390,438     32,612    6,072    87,492    2,200       0       0    95,764     2.88
strips    1,662,507    457,437   28,299   357,844  114,506   7,450   6,884   514,983     2.81
total     2,052,945    490,049   34,371   445,336  116,706   7,450   6,884   610,747     2.82

== the calorimeters, family and crowd: energy received and read back by origin [GeV; HF: GeV at 0.37 p.e. per GeV] ==
       cells     hit | received:   family   in time     early      late | read back:   family   in time     early      late |  frames
EB    61,200  61,200 |               181.0     980.1   7,831.0   2,186.2 |               +177.1    +946.7   -1158.6    +722.7 |   1,837
EE    17,376  16,497 |               457.0   3,163.8  28,327.7   7,766.3 |               +450.3   +3094.3   -4491.3   +2984.9 |     832
HB     9,072   8,632 |               107.1     493.2   3,801.2   1,040.8 |                +92.7    +385.6    +333.6    +128.0 |   1,932
HE     6,768   6,147 |               502.7   3,314.3  34,456.3   9,387.7 |               +463.8   +3031.6   +2127.3   +1948.5 |   3,805
HF     1,728   1,671 |               4,462    63,751   570,968   157,638 |                +4494    +63646     +6742      +765 |   1,728

== the ledger of the digis: the family alone, with its own bunch crossing, with all sixteen ==
collisions                  0           63          960
trk_hits               12,623      175,766    2,052,945
cal_hits               58,651      491,234    5,424,418
PXB                     4,204       64,847       66,454
PXF                     1,887       29,055       29,310
TIB                     8,423       85,953      114,031
TID                     2,983       34,942       43,670
TOB                     9,323       85,885      121,352
TEC                    17,432      190,407      235,930
tracker                44,252      491,089      610,747
tracker_family         35,010       34,776       34,371
tracker_noise           9,242        8,633        6,884
EB_tp                     427          734          593
EB_full                    22           64           58
EB                        589        1,816        1,837
EE                        306          724          832
ES                      1,904       13,446       24,680
HB                      1,193        1,492        1,932
HE                      1,585        2,825        3,805
HF                      1,728        1,728        1,728
DT                          0            1          132
CSC                        64        1,344        7,856
CSCwire                     5           71          321
RPC                         9           12           38
GEM                         0           11          165
muon                       78        1,439        8,512
all                    51,635      514,559      654,073
primitives                682        2,310        2,099

== the trigger primitives: towers above zero, summed ET and largest [GeV]; family alone | with its own crossing | with all sixteen ==
EB     2448 |   427    284.5    9.0 |   734    563.0    9.5 |   593    462.0   10.5
EE     1584 |    97     68.5    9.0 |   271    194.0   10.0 |   145    122.0   10.0
HB     2304 |    74     56.5    3.5 |   196    190.5    8.0 |   228    218.5    8.0
HE     1728 |    34     31.5    4.5 |   356    262.5    4.0 |   365    276.5    4.0
HF      792 |    50    117.5   29.5 |   753   1690.5   30.5 |   768   1885.0   31.5
all    8856 |   682    558.5   29.5 |  2310   2900.5   30.5 |  2099   2964.0   31.5
9 x 9 towers around the axis of our jet, ECAL + HCAL: 27.5 + 19.0 | 35.5 + 23.5 | 33.5 + 22.5

== the muon chambers, family and crowd: hits and digis by link ==
DT       hits   209  digis    132  family    0  in time    1  early   103  late   28
CSC      hits   938  digis   7856  family   15  in time  206  early  1001  late  284
CSCwire  hits   789  digis    321  family    5  in time   66  early   179  late   71
RPC      hits    35  digis     38  family    0  in time    5  early    24  late    2
GEM      hits   220  digis    165  family    0  in time   11  early   104  late   50

== the circle of our jet, Delta R < 0.4 around (-1.44, -2.71): transverse energy received / read back [GeV] ==
signal   crystals    36.9 /   +36.6   HB, HE    33.2 /   +30.2
intime   crystals    13.3 /   +12.9   HB, HE    11.5 /    +9.4
early    crystals   115.5 /   -18.2   HB, HE   104.0 /    +7.6
late     crystals    33.5 /   +10.9   HB, HE    28.4 /    +2.0
with noise, every channel: crystals 45.8, HB, HE 49.0; written frames: 36.2, 48.2
vector pT, cumulative (family, + in time, + early, + late): received 69.35 / 93.58 / 308.52 / 369.31; read back 66.15 / 87.96 / 77.54 / 90.14
with noise 93.53; written frames 83.35
take away: the circle received 369 GeV and the electronics read back 90; of the crowd's 306 GeV (scalar) they read 25; of the family's 70.1 they read 66.8, and 8.3 of that sits in frames not written
```

The EE of the script has 17 376 crystals and the HF 1 728 channels (the cells of chapter 10); CMS has 14 648 and
3 456 (two anodes per HF channel).

### 5.3 The energy ledger and the circle of our jet

`\digiJetRows` and `\digiCircleRows`, from the `jet` block of `standalone_DIGI_mixed.json` and the
`circle_ledger` of `example/SIM/Standalone/add_hits_SIM.json`:

| row | pT [GeV] | cells | Delta |
|---|---|---|---|
| the photograph, ak4 jet [0] (chapter 7) | 99.83 (m 14.83) | 31 | |
| what the cells of its circle received from the family (chapter 10) | 68.28 | 1 316 | |
| from the family and all sixteen crossings (chapter 10) | 364.35 | 1 625 | +296.07 |
| read back by the electronics: the family | 66.15 | | |
| with the in-time crowd | 87.96 | | +21.81 |
| with the early crowd | 77.54 | | -10.42 |
| with the late crowd | 90.14 | | +12.60 |
| with noise, pedestals and rounding to counts | 93.53 | 1 690 | +3.39 |
| the frames that are written | 83.35 | 432 | -10.18 |
| trigger primitives of the 9 x 9 towers at its axis, alone | 46.5 | | |
| with the 960 collisions of sixteen crossings | 56.0 | | +9.5 |

Transverse energy in the circle, received / read back [GeV]:

| origin | crystals | HB, HE | sum |
|---|---|---|---|
| the family | 36.9 / +36.6 | 33.2 / +30.2 | 70.1 / +66.8 |
| in-time crowd | 13.3 / +12.9 | 11.5 / +9.4 | 24.8 / +22.3 |
| early crowd | 115.5 / -18.2 | 104.0 / +7.6 | 219.6 / -10.6 |
| late crowd | 33.5 / +10.9 | 28.4 / +2.0 | 61.9 / +12.9 |
| sum | 199.2 / +42.2 | 177.1 / +49.2 | 376.4 / +91.4 |
| with noise and rounding, every channel | 45.8 | 49.0 | 94.8 |
| in the frames that are written | 36.2 | 48.2 | 84.4 |
| channels in the circle / written | 1 404 / 302 | 286 / 130 | |

The family digitised alone (`standalone_DIGI_signal.json`): read back 66.16 GeV, with noise 62.95, written 57.65;
crystals written 255 of 1 404, HB and HE 95 of 286.

The exercises' variants, for checking (each `-v --no-save`):

| command | result |
|---|---|
| `--bx -3 3` | crystals read back +2.1 of the 29.4 GeV of the early crossings (instead of -18.2 of 115.5); the circle reads 109.6 GeV before noise instead of 90.1 |
| `--no-ageing` | 2 144 EB and 2 608 EE frames written (instead of 1 837 and 832); 6.4 GeV of the family's crystal energy in the circle in frames not written (instead of 7.5) |
| `--no-noise --mix none` | 33 HB and 420 HE frames kept (instead of 1 193 and 1 585); 491 EB frames; no noise strips |

### 5.4 Known limits

Listed in the chapter (section "What this stop is, and what it is not") and in the docstrings: conditions as
averages; ideal tracker channels and modelled track directions; one time per (cell, collision) from chapter 10,
which moves 15 % of the HB energy by more than 25 ns; the muon chambers on ideal grids of wires and strips; no
HO; no pixel inefficiency or radiation-damage reweighting; no TDC of the QIE11; the ECAL trigger primitive with a
model of its linearisation table and no fine-grain bit; the endcap towers are the 5 x 5 supercrystals; the bits
shown are the counts in the widths of the data formats, not the packed words of a FED.
