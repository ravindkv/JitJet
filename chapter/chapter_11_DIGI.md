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
currents of the SiPMs, the pixel thresholds.

**This stop is the digitisation and nothing else** (refactor of 2026-12-05). The script ends where the front
ends end: every channel has its numbers, and they wait in a memory for the answer of the Level-1 trigger. Only
the pixel chip has already cut. The trigger primitives, the trigger's answer, and what the electronics behind
the wall then write (the 5 sigma / 2 sigma rule of the strip FED, the selective readout of the crystals, the
zero suppression of the preshower and of the tiles) are chapter 12:
[`chapter_12_L1T.md`](chapter_12_L1T.md), `example/L1T/Standalone/standalone_L1T.py`, which reads the file this
stop writes.

**Every number of the chapter is the output of `standalone_DIGI.py`** on the three Geant4 hit files of chapter
10, with seed 1. The exceptions are the middle column of the table "The digitisation obtained three ways" (the
release without an event, `validate_DIGI.py`) and its right-hand column (CMSSW, JitJetSW).

| | |
|---|---|
| Stage | the hits of chapter 10 (family, in-time crowd, out-of-time crowd) turned into charge, pulses, samples every 25 ns, pedestals, noise and counts; the pixel threshold; a frame for every strip, crystal and tile; the muon chambers |
| Standalone scripts | [`standalone_DIGI.py`](../example/DIGI/Standalone/standalone_DIGI.py) (the digitisers of CMSSW in NumPy: pixels, strips, ECAL with preshower, HB, HE, HF, the muon chambers), [`release_DIGI.py`](../example/DIGI/Standalone/release_DIGI.py) (every parameter and pulse shape, with its source), [`tables_DIGI.py`](../example/DIGI/Standalone/tables_DIGI.py) (the tables and the record) |
| Input | `example/SIM/simhits_signal.npz`, `simhits_intime.npz`, `simhits_oot.npz` (chapter 10; the last one is not in git, `make sim-oot`) |
| Digis | `example/DIGI/digis_signal.npz`, `digis_intime.npz`, `digis_mixed.npz`: what the front ends hold; not in git, remade in seconds; the input of chapter 12 |
| Event record | [`example/DIGI/event_DIGI.lhe`](../example/DIGI/event_DIGI.lhe): the chapter-10 record plus two tables |
| Logs | [`standalone_DIGI.log`](../example/DIGI/Standalone/standalone_DIGI.log) (`-vv`, the family with its crowd), [`standalone_DIGI_signal.log`](../example/DIGI/Standalone/standalone_DIGI_signal.log) (`-vv`, the family alone), `standalone_DIGI_<sample>.json`, [`plot_theory_DIGI.json`](../example/DIGI/Standalone/plot_theory_DIGI.json), `plot_avatar_DIGI.json`, `plot_muon_DIGI.json`, `tables_DIGI.json`, [`digi_ledger.txt`](../example/DIGI/Standalone/digi_ledger.txt) |
| Validation with official packages | [`validate_DIGI.py`](../example/DIGI/Standalone/validate_DIGI.py): the pulse shapes and formulas of the release without an event; log [`validate_DIGI.log`](../example/DIGI/Standalone/validate_DIGI.log). The shapes are read from the release by [`port_release_DIGI.py`](../example/DIGI/Standalone/port_release_DIGI.py) into `release_shapes_DIGI.npz` |
| Displays | [`plot_digis_DIGI.py`](../example/DIGI/Standalone/plot_digis_DIGI.py) -> `Standalone/pages/digis_<sample>_11_DIGI_etaphi.png` |
| CMSSW figure | `example/DIGI/CMSSW/digiAnalyzer_signal_11_DIGI_etaphi_run1_event1.png`, the lower panel of the chapter's display (see the note in section 4.3) |
| CMSSW write-up (JitJetSW) | physics: [`chapter_11_DIGI.tex`](https://github.com/ravindkv/JitJetSW/blob/main/Journey/doc/chapter/chapter_11_DIGI.tex); technical: [`chapter_11_DIGI.md`](https://github.com/ravindkv/JitJetSW/blob/main/Journey/doc/chapter/chapter_11_DIGI.md) |
| Film | [`animate_standalone_DIGI.py`](../example/DIGI/Standalone/animate_standalone_DIGI.py): nine scenes, narrated, no music, 10 min 32 s; key frames in `animate_standalone_DIGI_stills.pdf` |
| Hits next to digis | [`plot_avatar_DIGI.py`](../example/DIGI/Standalone/plot_avatar_DIGI.py) -> `Standalone/avatar_DIGI.pdf` (three pages: pixels, crystals, tiles, one at the end of each subsection) and [`plot_avatar_DIGI.json`](../example/DIGI/Standalone/plot_avatar_DIGI.json) |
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
| `digitise_pixels` | `SimTracker/SiPixelDigitizer/plugins/SiPixelDigitizerAlgorithm.cc` | window +-12.5 ns; charge = dE / 3.61 eV in 10 pieces; Lorentz drift and diffusion; pixels of 100 x 150 um; noise 175 e; threshold 1600 e (L1: 2000) smeared by 245 / 210 e; `missCalibrate` to 8 bits. **The only cut of this stop** |
| `digitise_strips` | `SimTracker/SiStripDigitizer` (`SiStripDigitizerAlgorithm.cc`, `SiLinearChargeDivider.cc`, `SiTrivialInduceChargeOnStrips.cc`) | window +-50 ns, weight = APV deconvolution pulse at the arrival time; 10 pieces; cross-talk to +-1 and +-2 strips; 247 e per count; noise on every strip. No cut: the pulse height of every strip that got charge is kept (`str_amp`), and the strips nobody crossed are drawn in blocks of 128 (`free_<det>_*`, those above twice their noise) |
| `clear_strips` | (ours) | the display cut: a strip five times above its noise. Not the FED rule, which is chapter 12 |
| `digitise_ecal` | `SimCalorimetry/EcalSimAlgos` (`EcalHitResponse.cc`, `EcalCoder.cc`) | Poisson photoelectrons; light left; pulse at the arrival time in 10 samples; constant term; correlated noise; pedestal 200, three gains, 12 bits. A frame for every crystal |
| `digitise_es` | `ESElectronicsSimFast.cc` | 3 samples of the pulse of `ESShape.cc`, 9 counts per MIP, a frame for every strip with a deposit |
| `digitise_hbhe` | `SimCalorimetry/HcalSimAlgos` (`HcalSimParameters.cc`, `HcalSiPMHitResponse.cc`, `HcalSiPM.cc`) | sampling factor per ring; 40 p.e. per GeV; shares of shape 206 in 10 slices at the arrival time; Poisson, cross-talk (Borel), dark counts, saturation of the 27 370 cells; pedestal; QIE11 code. A frame for every channel; the level the back end will ask for is stored next to it (`*_level`) but not applied |
| `digitise_hf` | `HFSimParameters.cc`, `CaloHitResponse.cc` | 6 x the photoelectrons of chapter 10, shares 0.012 / 0.848 / 0.140 in 3 slices, QIE10 code |
| `digitise_muons` | `SimMuon/DTDigitizer`, `SimMuon/CSCDigitizer`, `SimMuon/RPCDigitizer`, `SimMuon/GEMDigitizer` | DT: drift at 55 um/ns to the wire of a 4.2 cm x 1.3 cm cell, + 500 ns, a TDC count of 25/32 ns, a wire blind for 150 ns after a pulse. CSC strips: 40 fC per keV, Gatti shares on the strips, eight samples 50 ns apart on a pedestal of 600 counts, 12 bits, every board of 16 strips with a hit read whole. CSC wires: a 16-bit word, one bit per 25 ns, bit 8 our crossing. RPC and GEM: a strip and a bunch crossing |
| `examples`, `frames_of_jet` | (ours) | the bits of a few digis: a pixel count, a DT time, the samples of a CSC strip with its neighbours, a wire word, a GEM strip; the frames of the hottest crystals and tiles of our jet |
| `jet_circle`, `jet_by_bx` | (ours) | the cells in Delta R < 0.4 of our jet: received and held by the frames, by origin and by bunch crossing |

Three words of the logs and tables, all three **cuts of a display and not of the detector**:

- a **clear strip** is five times above its noise (`clear_strips`);
- a **visible** (in the chapter: clear) **crystal frame** has its tallest sample 15 counts above the mean of the
  first three (`DISPLAY_ECAL_ADC` of `release_DIGI.py`); a preshower strip, its tallest sample 15 counts above
  its first;
- a **visible tile frame** has the two slices from the slice of interest 20 codes above twice the mean of the
  slices before (`DISPLAY_HCAL_ADC`); for the HF, of its three slices, the last two against twice the first.

And one word of the ledgers: a frame **holds** what its slice of our crossing says above the pedestal. For a
crystal that is the sample of interest (sample 6 of 10) divided by the height of a pulse there (`*_e_soi`); for
an HB or HE channel the two slices from the slice of interest on, divided by the 0.892 of a pulse they hold
(`*_e_read`). The script keeps the samples of every channel apart by origin until the noise is added, so "held"
exists by origin; no detector can do that.

Four things are not in the hits of chapter 10 and are modelled (`tracker_local`, `cap_path`, `channel_key`, `digitise_muons`):

- **the direction of the track in the sensor.** A particle from the beam line has turned its azimuth by
  asin(r / 2R) at radius r and has the polar angle of its position; a particle whose momentum does not let it
  come from the beam line (r > 1.9 R: 69 % of the family's tracker hits: loopers, delta rays, conversion electrons)
  gets a direction from an isotropic flux. A path is never longer than its energy loss divided by 194 eV per um.
- **the channel.** Pixels and strips are cut on ideal cylinders (u = r phi, v = z) and disks (u = r phi, v = r);
  the key also holds the radius (or |z|) of the hit in steps of 1.5 mm, which keeps the overlapping sensors of
  one layer apart.
- **the strips nobody crossed** have no position; they are drawn at random places in the display.
- **the wires and strips of the muon chambers.** The hits are those of the real chambers of Geant4, but the
  channels are ideal grids: drift cells of 4.2 cm x 1.3 cm in twelve sectors (all measuring the azimuth, no
  half-cell stagger), 80 radial strips per CSC layer and wire groups of 5 cm, RPC strips of 2.5 cm, 384 GEM
  strips per chamber.

### The learning modes

`-v` prints six blocks, each with the numbers the chapter quotes; `-vv` adds a seventh:

1. **THE PIXELS**, per subdetector: hits offered, inside the window, digis by link, pixels below threshold;
   pixels per hit, the median count, the charge per um; early digis by bunch crossing.
2. **THE STRIPS**, per subdetector: hits offered and inside the window, strips that hold charge, the clear ones
   by link; the noise of a strip, strips per hit, the median height; of the strips nobody crossed, how many are
   above twice and above five times their noise; the clear strips of early crossings by bunch crossing.
3. **THE ECAL**: energy received and held by the sample of interest, by origin; light left, noise of a sample;
   frames, visible frames, gain switches, the largest count; the preshower.
4. **THE HCAL**: the same for HB and HE (two slices), with the dark counts, the pedestal and its code; the HF.
5. **OUR JET**: the circle, received and held by origin, with noise; the vector pT step by step; the crowd by
   bunch crossing.
6. **THE MUON CHAMBERS**: hits, digis by link, dead time, time ranges, boards read, pedestal-only strips.
7. **FRAMES** (`-vv`): the ten samples of the hottest crystals and tiles of our jet, by origin, **and every one
   of them as the bits on the fibre** (14 bits a crystal sample, 8 a QIE11 code); a pixel count, a DT time, a
   CSC strip with its neighbours, a CSC wire word and a GEM strip as bits.

## 2. Reading the record

`example/DIGI/event_DIGI.lhe` is `example/SIM/event_SIM.lhe` followed by:

- `Standalone Digi Summary`: the text tables of section 5 (also `Standalone/digi_ledger.txt`);
- `Standalone Digi Jet Listing`: one row per calorimeter channel with a clear pulse in the circle of our jet,
  family with crowd (79 rows: 33 crystals, 46 HB and HE channels): detector, eta, phi; GeV received from
  family / in time / early / late; the ten samples (ECAL: counts on a pedestal of 200; HB, HE: QIE11 codes);
  GeV the frame holds (ECAL: sample 6; HB, HE: two slices).

The digis themselves are in `digis_<sample>.npz` (numpy), 121 arrays. Everything a front end holds is there;
the arrays that only a simulation can have start with `truth_`:

| arrays | content |
|---|---|
| `pix_*` | one row per pixel above threshold: `det`, `lay`, `x`, `y`, `z` of the first hit that gave it charge, `adc` (8 bits), `link` (0 family, 1 early, 2 in time, 3 late), `bx` of that hit |
| `str_*` | one row per strip that got charge, **no cut**: the same columns, with `amp` (pulse height in counts, noise included) and `key` (the channel) instead of `adc` |
| `free_TIB_*` ... `free_TEC_*` | the strips nobody crossed that are above twice their noise: `blk` (block of 128), `pos` (strip in the block), `amp`, `sigma` |
| `EB_*`, `EE_*` | every crystal: `code` (cell code of chapter 10), `adc` (10 samples), `gid` (gain id 1, 2, 3 = x12, x6, x1), `light`, `amp` (tallest sample above the first three, counts), `e_soi` (GeV the sample of interest holds) |
| `ES_*` | preshower strips with a deposit: `code`, `adc` (3 samples); `ES_free_above_threshold` (how many of the others would pass the 6 counts of the readout, which chapter 12 applies) |
| `HB_*`, `HE_*` | every channel: `code`, `qie` (10 codes), `amp`, `e_read` (GeV in the two slices), `ped_fc`, `level` (the code the back end will ask of the slice of interest, chapter 12) |
| `HF_*` | every channel: `code`, `qie` (3 codes), `amp`, `pe_read` |
| `mu_DT_*`, `mu_CSC_*`, `mu_CSCwire_*`, `mu_RPC_*`, `mu_GEM_*` | one row per muon digi: `x`, `y`, `z` of the hit, `link`, `hitbx`, `pid`; `mu_DT_tdc`, `mu_DT_dist`; `mu_CSC_adc` (8 samples), `mu_CSC_key`, `mu_CSC_chamber`; `mu_CSCwire_word`; `mu_RPC_bx`; `mu_GEM_bx`, `mu_GEM_strip` |
| `truth_EB_e_in`, `truth_EE_e_in`, `truth_ES_e_in`, `truth_HB_e_in`, `truth_HE_e_in`, `truth_HF_pe_in` | what each channel received, by origin (4 columns) |
| `truth_EB_samples`, `truth_EE_samples` | the ten samples of every crystal by origin, before noise |
| `truth_HB_e_org`, `truth_HE_e_org`, `truth_HF_pe_org` | what the two slices (HF: the slice of interest) hold, by origin, before noise |
| `truth_str_early_bx`, `truth_str_late_bx` | the clear strips of early and late crossings by bunch crossing |
| `axis`, `mix_bx`, `seed` | the axis of our jet, the crossings mixed, the seed |

The excerpts the chapter quotes. The pixels and strips, family with crowd (`standalone_DIGI.log`, blocks 1, 2;
of the four strip subdetectors only the TIB is copied here):

```
  PXB: 231,578 hits offered, 19,292 inside the window -> 66,454 digis (family 4,234, in time 60,566, early 1,654, late 0); 902 pixels below threshold
  PXF: 158,860 hits offered, 13,320 inside the window -> 29,310 digis (family 1,838, in time 26,926, early 546, late 0); 224 pixels below threshold
  TIB: 336,792 hits offered, 91,826 inside the window -> charge on 516,744 of 1,787,904 strips; clear 71,897 (family 4,541, in time 54,047, early 12,874, late 435)
       noise of a strip 4.97 counts; family: charge on 5.82 strips per accepted hit, 2.07 of them clear, median height 59 counts; of the 1,271,160 strips nobody crossed 28,686 are above twice the noise, 0 above five times
  strips: charge on 2,366,487; clear 327,785 = family 19,652 + in time 249,379 + early 57,510 + late 1,244; nobody crossed 6,949,865, above twice the noise 157,887, above five times 1
  clear strips of early crossings by bunch crossing: -12: 59, -11: 62, -10: 121, -9: 179, -8: 85, -7: 171, -6: 109, -5: 155, -4: 111, -3: 677, -2: 4,790, -1: 50,991
```

The family alone (`standalone_DIGI_signal.log`): 6 091 pixels above threshold (2.88 per accepted hit); charge on
59 486 strips (5.8 per accepted hit), 19 878 of them clear (1.93 per hit; median height in the TIB 59 counts); of
the 9.26 million strips nobody crossed, 210 594 are above twice their noise and 1 above five times.

The barrel crystals and the endcap tiles (`standalone_DIGI.log`, blocks 3 and 4):

```
  EB: 61,200 of 61,200 crystals with a deposit; received 11178.3 GeV (family 181.0, in time 980.1, early 7831.0, late 2186.2)
       the sample of interest holds: family 177.5, in time 950.7, early +2026.2, late +539.1 GeV
       light left: 0.652 .. 0.652; noise of one sample 112 MeV (3.70 counts in the first three samples)
       frames: 61,200, visible 410 with 9,293 counts (0 of them in crystals with no deposit); 0 frames left gain 12; largest count 301
  HE: 6,147 of 6,768 channels with a deposit; received 47661.1 GeV of shower energy (family 502.7, in time 3314.3, early 34456.3, late 9387.7)
       two slices hold: family 463.8, in time 3031.6, early 2127.3, late 1948.5 GeV; with noise and rounding 7575.0 GeV
       dark counts 1.68 per slice, width 69 fC = 48 MeV per slice; pedestal 98 fC, code 9
       frames: 6,768, visible 1,056 with 42,983 codes (0 in channels with no deposit); largest code 136
```

Our jet (block 5) and its hottest channels with their bits (block 7, shortened):

```
  crystals: 1404 in the circle, 1354 with a deposit, 33 visible
       transverse energy received: signal 36.9, early 115.5, intime 13.3, late 33.5 GeV
       held by the frames: signal +36.5, early +29.5, intime +12.9, late +7.6 GeV; with noise and rounding, all frames 91.5 GeV
  HB/HE channels: 286 in the circle, 270 with a deposit, 46 visible
       transverse energy received: signal 33.2, early 104.0, intime 11.5, late 28.4 GeV
       held by the frames: signal +30.2, early +7.6, intime +9.4, late +2.0 GeV; with noise and rounding, all frames 49.0 GeV
  vector pT of the circle, cumulative (family, + in time, + early, + late): received 69.35 / 93.58 / 308.52 / 369.31; held 66.04 / 87.80 / 124.12 / 133.47
  with noise and rounding 138.28 GeV

  EB crystal at (eta, phi) = (-1.383, -2.766): received signal 4.749, early 0.039, intime 0.092, late 0.006 GeV
     ten samples: 201 198 200 200 271 294 282 257 238 222   gain ids 1 1 1 1 1 1 1 1 1 1
     as 14 bits each (2 of the gain, 12 of the count): 01 000011001001 | 01 000011000110 | 01 000011001000 | 01 000011001000 | 01 000100001111 | 01 000100100110 | 01 000100011010 | 01 000100000001 | 01 000011101110 | 01 000011011110
     tallest sample 94.3 counts above the first three; the sample of interest holds 4.892 GeV (light left 0.652)
     samples by origin above pedestal [counts]: signal: -0.0 0.0 -0.0 1.6 70.6 90.2 79.4 60.0 42.2 28.4; early: 0.2 0.3 0.5 0.6 0.5 0.4 0.2 0.2 0.1 0.1; intime: -0.0 0.0 -0.0 0.0 1.5 1.9 1.7 1.3 0.9 0.6; late: 0.0 0.0 0.0 0.0 -0.0 0.0 ...
  HE channel at (eta, phi) = (-1.435, -2.836): received signal 6.59, early 0.85, intime 0.00, late 0.02 GeV of shower energy
     ten QIE11 codes: 11 5 34 20 17 81 57 28 11 7
     as 8 bits each (2 of the range, 6 of the step): 00 001011 | 00 000101 | 00 100010 | 00 010100 | 00 010001 | 01 010001 | 00 111001 | 00 011100 | 00 001011 | 00 000111
     charge [fC]: 214 102 986 465 353 6026 2678 763 214 140
     photoelectrons by origin: signal: 0 0 0 0 0 148 63 17 4 2; early: 0 0 23 11 7 0 0 0 0 0; intime: 0 0 0 0 0 0 0 0 0 0; late: 0 0 0 0 0 0 0 0 0 0
     two slices -> 5.96 GeV; the back end will ask the slice of interest for code 9
  a pixel of the family: median count 90 = 01011010 (8 bits); the largest, 255 = 11111111
  a DT wire (hit of bx -3, particle -13): 4.4 mm from the wire -> 511.1 ns with the offset -> TDC count 654 = 001010001110 (12 bits)
  a CSC strip (hit of bx +0, particle -13, 5.9 keV in the gas, strip 25): eight samples 601 601 602 980 1428 1170 846 682
  a CSC wire group (hit of bx +0): time bins 0..15, a 1 where a pulse arrived: 0000000010000000 (bin 8 is our crossing)
  a GEM strip (particle -13): strip 201 of 384 = 011001001 (9 bits), bunch crossing +0
```

The muon chambers (block 6):

```
  DT: 209 hits on 125 wires -> 132 digis (family 0, in time 1, early 103, late 28); 77 hits fall in the 150 ns a wire is blind after a pulse
      drift at 55 um/ns, + 500 ns: times 325 .. 1081 ns, in counts of 25/32 ns; longest drift 381 ns
  CSC strips: 938 hits, 902 within -250 .. +500 ns, in 106 chambers and 363 layers -> 491 boards of 16 strips = 7,856 digis
      with a pulse: family 15, in time 206, early 1001, late 284; at the pedestal 6,350; median peak 51 counts above 600, 17 strips reach 4095
  CSC wires: 321 wire groups with a time bin (family 5, in time 66, early 179, late 71); bins 0 .. 15, bin 8 is our crossing
  RPC: 35 hits -> 38 digis (family 0, in time 5, early 24, late 2, noise 7); 1 lost to the efficiency of 0.95, 8 outside the nine crossings
  GEM: 220 hits on 170 (strip, crossing) pairs -> 165 digis (family 0, in time 11, early 104, late 50); bunch crossings -11 .. +10
  muon chambers: 8,512 digis from 1,402 hits
```

The bits are the count written in base 2 with the width of the real data format: 14 bits per crystal sample
(gain id 01, 10, 11 for x12, x6, x1, then 12 bits), 8 per QIE11 code (2 of the range, 6 of the step), 8 per
pixel count, 12 per CSC sample. The packing into the words of a FED is not part of this stop.

"Received" in block 5 uses the sampling factors of the release ring by ring (125.4 ... 143.5 in HB, 186 ... 211
in HE); chapter 10 quoted the same circle with 125 and 190: 68.28 / 92.21 / 304.09 / 364.35 GeV.

## 3. Drawing the event and rendering the film

### The (eta, phi) displays

```bash
python3 plot_digis_DIGI.py                 # pages/digis_signal_11_DIGI_etaphi.png and digis_mixed_11_DIGI_etaphi.png, 5 s
python3 plot_digis_DIGI.py --sample intime
../../compress_png.sh pages/digis_*.png    # 256 colours
```

The layout is that of the `DigiAnalyzer` page of JitJetSW: tracker digis coloured by their link, ECAL frames as
green squares and HCAL frames as red triangles sized by log(1 + amplitude), the generator jets above 30 GeV as
magenta circles, the muon digis that belong to a hit as teal crosses (the pedestal-only strips of the CSC boards are
counted but not drawn), the exact counts in the right-hand panel. A display cannot draw 9.3 million strips and
179 000 frames, so it draws **what stands out**: the pixels (all of them, the chip has cut), the clear strips, the
visible frames (the three display cuts of section 1). The side panel says so and gives both counts, what the file
holds (2 807 476 numbers-with-an-address for the family with its crowd) and what is drawn (446 428). The chapter
shows the family alone above the CMSSW signal alone; the mixed page is the last frame of the film. The script also
writes `jets_DIGI.json`.

### The theory plots

```bash
python3 plot_theory_DIGI.py -o theory_DIGI.pdf > plot_theory_DIGI.log      # 30 s; digitises the event again with seed 1
```

| page | equation of the chapter | content |
|---|---|---|
| 1 | pixel count | the response of `missCalibrate`; the counts of the family's pixels |
| 2 | APV pulse, deconvolution; noise strips | peak mode, the release's deconvolution pulse, the three-weight formula; the clear strips by bunch crossing |
| 3 | crystal pulse, samples | `EBShape.cc` and the alpha-beta form; the frame of the hottest crystal of our jet by origin |
| 4 | photostatistics and the other terms | the resolution of one barrel crystal and one HB channel, term by term |
| 5 | slices | shape 206 with its ingredients and slice shares; the QIE11 code and its relative step |
| 6 | dark counts | codes of the pre-samples in HB and HE; the frame of the hottest HE channel by origin |
| 7 | one clock | the circle of our jet by bunch crossing: received, and what the frames of our crossing hold of it (crystals: the pulse height in the sample of interest; tiles: the two slices) |

It writes `plot_theory_DIGI.json`, the source of the inline numbers of those sections (the median charge of a
perpendicular hit, the frames, the resolution terms, the weights of the clock). The page of the two ECAL filters
that was here until 2026-12-03 moved to chapter 12 with the filters.

### The hits next to their avatar

```bash
python3 plot_avatar_DIGI.py                # avatar_DIGI.pdf (three pages) and plot_avatar_DIGI.json, 6 s
```

Three windows inside the circle of our jet, one page each, every one drawn three times: the hits of the family
(chapter 10), the digis of the family digitised alone, the digis with the sixteen bunch crossings of the crowd.
Each page closes the subsection of its subdetector (`\includegraphics[page=N]`), and under the panels three of
the counts are written as their bits (`bit_examples`, also in `plot_avatar_DIGI.json` under `bits`, which the
film reads).

| page | window | left column | middle and right columns | bits under the panels |
|---|---|---|---|---|
| 1, pixels | 13 x 9 pixels (1.3 mm x 1.35 mm) of barrel layer 1, the window of the circle with most family hits above 50 keV | hit positions with the energy loss in keV | the pixels above threshold with their 8-bit count (red edge: linked to the crowd) | 8 bits a pixel, three of the counts |
| 2, crystals | 9 x 9 barrel crystals around the hottest crystal of our jet | energy received from the family in GeV | sample 6 of 10 of **every** frame, pedestal included; a frame in which a pulse stands out has a bold edge | 2 bits of gain + 12 of count: 191, 203, 288 |
| 3, tiles | the HB and HE channels of one azimuth through the hottest tile of our jet, towers 14 to 21 against depth | shower energy from the family in GeV | the QIE11 code of slice 6 of 10 of **every** frame; bold edge where a pulse stands out | 2 bits of range + 6 of step: 0, 16, 85 |

The calorimeter panels read `../digis_signal.npz` and `../digis_mixed.npz`. The digi files keep the position of the
hit behind each pixel digi but not the address of the pixel, so the script runs `digitise_pixels` again with the
random stream of the record (`SeedSequence(1).spawn(6)[0]`); the digis are the same ones. The printout gives the
numbers the chapter quotes: 4 hits and 626 keV -> 12 pixels (13 with the crowd); 81 crystals, 33.7 GeV from the
family, sample 6 between 191 and 288 alone and between 194 and 294 with the crowd, 16 samples below the pedestal,
a pulse stands out in 13 (they received 25.1 GeV) and in 16 with the crowd; 37 channels, 24.5 GeV, a pulse stands
out in 10 (23.4 GeV) and in 7 with the crowd, whose early light lifts the slices before (the hottest code goes
from 85 to 81, an empty HE code from 5 to 16).

### The muon chambers

```bash
python3 plot_muon_DIGI.py                  # muon_DIGI.pdf (one page) and plot_muon_DIGI.json, 2 s
```

Left: every DT digi, distance of the hit from its wire against the time written; the points of one bunch crossing
lie on a line of slope 55 um/ns that starts at 500 ns + 25 ns x bx. Middle: the eight samples of five neighbouring
CSC strips crossed by a muon of the in-time crowd. Right: the bunch crossing written by every GEM and RPC digi and
the time bin of every CSC wire group, by the origin of the hit.

### The sketches

In `chapter/tikz/`: `digi_chain.tex` (the chain and the time windows; it takes the counts of its end boxes from
`digi_ledger.tex`, and since the refactor its last box is "held in a memory", with the note that nothing is cut
except by the pixel chip), `digi_flow.tex` (the recipe), `digi_pixel.tex`, `digi_strip.tex`, `digi_hcal.tex`,
`digi_frame.tex` (the frame of the hottest crystal of our jet: ten samples of 14 bits, the gain bits in colour,
sample 6 = 294 = `01 000100100110`), `digi_gains.tex` (the three amplifiers and ADCs of a crystal and the energy
each gain covers in the barrel, on a logarithmic axis; the bar ends are computed from `ECAL_LSB` and the switch
at 4080 counts, `validate_DIGI.log` [5]), `digi_muon.tex` (a drift cell, the strips and wires of a CSC layer with
the shares 15 % / 70 % / 15 %, an RPC or GEM strip with its crossing), `digi_p5.tex` (where a digi is made and
where it goes at Point 5: cavern, front end, wall, FEDs, Level-1 trigger, shaft, surface) and one strip per
subdetector, `digi_where_{pixel,strip,ecal,hcal}.tex`: a real sensor with its dimensions, its front end, the
fibre through the wall, its FED and the digi. In the last three a red note marks the place behind the wall where
"what is written is decided, after the trigger's yes (chapter 12)"; in the pixel strip the mark stays on the
readout chip. The hardware numbers are those of the detector papers the chapter cites (1856 pixel modules of
66 560 pixels on 16 chips; 15 148 strip modules, 768 strips on six APV25 of 128 channels with a 192-cell
pipeline, 440 FEDs; 61 200 barrel crystals of 2.2 cm x 2.2 cm x 23 cm with two 5 mm x 5 mm photodiodes, 54
DCCs); the addresses printed in the digi boxes are illustrations.

`digi_ecal.tex` (the selective readout) and `digi_tp.tex` (the two chains that end in the 8 bits of a trigger
tower) are no longer used by this chapter; they belong to chapter 12.

### The film

```bash
python3 animate_standalone_DIGI.py --print-script                                   # the narration
python3 animate_standalone_DIGI.py --stills animate_standalone_DIGI_stills.pdf --no-video
python3 animate_standalone_DIGI.py --fast -o /tmp/preview.mp4                       # every fourth frame at 60 dpi
python3 animate_standalone_DIGI.py --jobs 8                                         # 1920x1080, 15 176 frames
```

Nine scenes: the recap (the hits of chapter 10 in the 3D detector of `../../SIM/Standalone/g4view_SIM.py`), Point 5
(where a digi is made and where it waits: cavern, front end, the memory, the FEDs behind the wall, the surface), a
pixel, a strip, a crystal (with the train of bunch crossings under its pulse), a tile, the muon chambers (scene 7,
`MuonScene`, added 2026-12-05: where the four kinds sit, a drift tube, five cathode strips, the crossing stamped by
wire groups, GEM and RPC), the hits next to their
avatar (the panels of `plot_avatar_DIGI.py`), the clock and the event. The pixel, strip and tile scenes open on
the real component with its front end and its FED. A word of electronics is explained on the screen when the
voice first uses it (`WORDS` in the script). The film shows bits (`bitline`): the 8 bits above each pixel count,
the 14 bits of sample 6 of the hottest crystal, the 8 bits of the QIE11 code of slice 6, three counts of each
avatar window.

With the refactor of 2026-12-05 the scene of the filter and the selective readout and the phase at the Level-1
racks left the film (they are the business of the next one); new are the phase of the memory in scene 2
(`p5_memory`), the train under the crystal pulse (`crystal_train`), and in the last scene what the frames hold of
the circle (`clock_held`) and the wait for the trigger (`clock_wait`). The film ends on the event as the front
ends hold it and hands over to the first checkpoint.

Voice `en-GB-RyanNeural` through `example/soundtrack.py`, no music; clips cached in `build/narration/DIGI/`; the
subtitles are `animate_standalone_DIGI.srt`. In `soundtrack.py` the map `SPOKEN` reads "MeV" as "M E V" and
"keV" as "kay E V"; the subtitles keep the written form.

## 4. Validation from official packages

### 4.1 The release without an event

There is no installable package for this stop: the digitisers exist only inside CMSSW. The official material
that is public is the source of the release, and `validate_DIGI.py` evaluates it directly:

```bash
python3 port_release_DIGI.py --src /path/to/cmssw      # once: EBShape.cc, EEShape.cc, APVShapeDeco_320.txt -> release_shapes_DIGI.npz
python3 release_DIGI.py                                # prints the shapes at the sampling times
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
validate_DIGI: the digitisers of CMSSW_15_0_5 without an event

[1] pixel: 23940 electrons in one pixel -> count 180; shared by 2.5 pixels -> 77; 255 from 35592 electrons on; the charge is 15 thresholds and 137 times the noise
[2] APV25 deconvolution pulse: a hit of bx -1 is read 25 ns after its peak at 0.121, one of bx +1 before its peak at 0.065, one of bx -2 at -0.108
[3] strips of an empty tracker: 9,316,352 strips x 0.0228 = 211,948 above twice their noise (toy 212,112); x 2.87e-07 = 2.7 above five times (toy 2)
[4] EB: the sample of interest holds of a pulse of bx -1: 0.882, -2: 0.668, -4: 0.316, -12: 0.015, +1: 0.774, +2: 0.015; twelve early crossings together 2.98, three late 0.79: a crowd equal in all sixteen counts as 4.77 crossings
[4] EE: the sample of interest holds of a pulse of bx -1: 0.885, -2: 0.677, -4: 0.339, -12: 0.022, +1: 0.747, +2: 0.116; twelve early crossings together 3.16, three late 0.86: a crowd equal in all sixteen counts as 5.03 crossings
[5] EB: gain 12 (bits 01): one count 34 MeV, up to 132 GeV; gain 6 (bits 10): one count 68 MeV, up to 263 GeV; gain 1 (bits 11): one count 407 MeV, up to 1587 GeV
[5] EE: gain 12 (bits 01): one count 58 MeV, up to 226 GeV; gain 6 (bits 10): one count 116 MeV, up to 452 GeV; gain 1 (bits 11): one count 698 MeV, up to 2720 GeV
[6] HB/HE pulse, share per slice from the slice of interest on: 0.642 0.250 0.058 0.020 0.011; two slices hold 0.892 (CMSSW, one frame of the b jet: (0.63, 0.27, 0.06))
    two slices hold of a pulse of bx -1: 0.345, -2: 0.087, +1: 0.720 of what they hold of ours; all early crossings 0.52, late 0.72
[7] HB: 9.31 dark counts per slice -> 466 +- 161 fC = 0.29 +- 0.10 GeV, code 20 (68 % between 16 and 24)
[7] HE: 1.68 dark counts per slice -> 98 +- 69 fC = 0.06 +- 0.04 GeV, code 5 (68 % between 1 and 9)
[8] DT: half a cell of 2.1 cm at 55 um/ns is 382 ns = 488 counts of 25/32 ns; one count is 43 um of drift
    CSC: share of the strip under the avalanche / its neighbour / the next, for strips of 0.5 cm: 0.566 / 0.193 / 0.022; 1 cm: 0.851 / 0.074 / 0.001; 1.5 cm: 0.952 / 0.024 / 0.000
    CSC: the pulse of a prompt hit in the eight samples: 0.00 0.00 0.00 0.46 1.00 0.69 0.29 0.10; the 12 bits end at 1748 fC
```

What each item checks:

- [1] the pixel count of a perpendicular track (`missCalibrate`), the charge against threshold and noise;
- [2] the weight the deconvolution pulse of the release gives a hit of a neighbouring crossing;
- [3] the strips of an empty tracker above twice and five times their noise: Gaussian tail x 9.3 million strips
  against a toy of the script's own noise model (the equation "noise strips" of the chapter: 212 000 and 2.7);
- [4] what the sample of interest of a crystal holds of a pulse of another crossing, read off `EBShape.cc` and
  `EEShape.cc`, and their sum over the sixteen crossings (the "steady crowd" of the chapter: 4.77 in the barrel);
- [5] the three gains of a crystal with their bits and ranges;
- [6] the shares of an HB or HE pulse per slice, and what the two slices hold of a pulse of another crossing;
- [7] the pedestal of an empty SiPM channel from its dark counts, as charge, energy and code;
- [8] the drift tube and the Gatti shares of a cathode strip.

The responses of the ECAL weights filters, the count of strips the FED rule keeps in an empty tracker, the HCAL
levels and the trigger primitives of empty towers, which were items of this log until 2026-12-03, are validated
in chapter 12 (`example/L1T/Standalone/validate_L1T.py`).

The hard-coded pulse of `EBShape.cc` at the ten sampling times is 0, 0, 0, 0.015, 0.774, 1, 0.882, 0.668, 0.470,
0.316: the values the JitJetSW companion printed for the database payload `EcalSimPulseShapePhaseI`.

### 4.2 Where each parameter comes from

`release_DIGI.py` marks every constant:

- **[python]**, a parameter of the release: `SimGeneral/MixingModule/python/SiPixelSimParameters_cfi.py`,
  `SiStripSimParameters_cfi.py`, `SimCalorimetry/EcalSimProducers/python/ecalDigiParameters_cff.py`,
  `SimCalorimetry/EcalSimAlgos/src/EcalCoder.cc`, `SimCalorimetry/HcalSimProducers/python/hcalSimParameters_cfi.py`,
  `CalibCalorimetry/HcalPlugins/python/Hcal_Conditions_forGlobalTag_cff.py` (`hbUpgrade`: 40 fC per
  photoelectron, gain 0.0006252 GeV/fC, pedestal 17.3 fC, shunt 6, cross-talk 0.17, 27 370 cells).
- **[payload]**, a database value of 2025 as printed by the JitJetSW companion: Lorentz angles 0.0358 / 0.0542 /
  0.0709 per tesla (BPix L1, L2, L3-4) and 0.0639 (FPix); ECAL pedestal widths 3.31 (EB) and 1.98 (EE) counts;
  APD/PN ratios 0.755 (EB), 0.544, 0.218, 0.013 (EE in three ranges of eta); SiPM dark currents 14.9 (HB) and
  2.69 uA (HE); HF pedestal 14.9 fC, width 2.97 fC. The payloads of what is decided after the trigger (strip
  thresholds, readout weights, selective-readout flags, preshower threshold, HCAL levels) are still in the file,
  because chapter 12 imports them from it.
- **[ours]** (`release_DIGI.OURS`): the noise of a strip, 630 e + 51 e/cm x length; the preshower noise, 2
  counts; the shares 0.012 / 0.848 / 0.140 of an HF pulse in its three slices (the frame 2 / 122 / 20 of the
  companion); the exponents 1.52 (EB) and 1.16 (EE) that turn the APD/PN ratio into light, light = ratio^alpha
  (0.755^1.52 = 0.65, which reproduces the 0.62 of the companion's worked crystal); the display cuts
  `DISPLAY_ECAL_ADC` = 15 counts and `DISPLAY_HCAL_ADC` = 20 codes; the muon chambers: `CSC_FC_PER_KEV` (40 fC
  on the strips per keV lost in the gas), `CSC_STRIPS`, `CSC_WIRE_CM`, `RPC_STRIP_CM` (80 strips per chamber,
  wire groups of 5 cm, RPC strips of 2.5 cm), `RPC_NOISE_PER_EVENT` (8), and the DT cells on a grid of
  4.2 cm x 1.3 cm.

### 4.3 CMSSW

The CMSSW side of this stop is one job of [JitJetSW](https://github.com/ravindkv/JitJetSW),
`test/11_DIGI/run_11_DIGI.sh` (CMSSW_15_0_5, 13.6 TeV, run 1, event 1, 2025 conditions): the DIGI step of the
signal alone (11a), of library event 747 alone (11b) and of the signal with its 995 collisions in bx -12..+3
(11a+11b). Its commands, configurations, logs and tables are documented there, and this page does not repeat
them:

- physics details: [`chapter_11_DIGI.tex`](https://github.com/ravindkv/JitJetSW/blob/main/Journey/doc/chapter/chapter_11_DIGI.tex);
- technical companion: [`chapter_11_DIGI.md`](https://github.com/ravindkv/JitJetSW/blob/main/Journey/doc/chapter/chapter_11_DIGI.md).

The links are also in [`example/DIGI/CMSSW/README.md`](../example/DIGI/CMSSW/README.md).

What the chapter reads from it (the numbers are stored in `validate_DIGI.py`, dictionary `CMSSW`):

| number in the chapter | value |
|---|---|
| pixel digis / hits, signal alone | 4 800 / 1 902 = 2.52 |
| pixel digis, mixed; per pixel hit offered | 66 773; 0.16 |
| strip digis, signal alone | 31 602 = 19 418 linked to 8 370 hits (2.32 per hit) + 12 184 noise strips; **after** the FED rule, which the strip digitiser of CMSSW applies itself |
| tracker hits offered, mixed; out of time | 2 106 681; 94 % |
| shares of the tracker digis by link, mixed | signal 5.4 %, in time 68 %, early 23 %, late 1.5 % |
| crystal frames with a clear pulse (the 15-count cut on the unsuppressed frames), signal alone / mixed | EB 17 / 247, EE 17 / 61 |
| preshower strips with a clear pulse | 377 / 7 420 |
| HB / HE / HF frames with a clear pulse | 76 / 303, 186 / 901, 50 / 810 |
| slices of an HE pulse | 63 % / 27 % / 6 % (codes 118, 93, 51 of the frame of HE (-18, 50), depth 3, decoded with the QIE11 table) |
| muon digis, mixed | 7 611: DT 24, CSC strips 7 216, CSC wires 263, RPC 7, GEM 101 (hits: DT 70, CSC 710, RPC 9, GEM 49) |
| the b jet of that event | 117.79 GeV |

Two warnings.

**The strips.** `SiStripDigitizer` of CMSSW writes zero-suppressed strip digis: it applies the rule of the FED
(5 sigma alone, or 2 sigma next to a neighbour) inside the DIGI step, a shortcut of the simulation, because a
collection of 9.3 million pulse heights per event is not wanted. At Point 5 the rule is applied behind the wall
after the trigger has said yes, and that is where the book puts it (chapter 12). So the CMSSW strip count
compares with the strips **written** in chapter 12 and, in this chapter, only per hit (1.93 clear strips per hit
against 2.32 kept by the FED rule, which also keeps 2 sigma neighbours).

**The CMSSW display page** in `example/DIGI/CMSSW/` is still the page made before the refactor: it draws the
event as CMSSW writes it, with every zero suppression on (44 172 digis for the signal alone). The caption of the
chapter says so. A page of the unsuppressed frames with the display cuts of section 1 would be the like-for-like
partner of ours and can be made from the refactored JitJetSW job.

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
| pixels above threshold per hit of the family | 2.88 |  | 2.52 |
| count of a pixel that holds the charge of a track alone |  | 180 | the same formula |
| pixel digis, family alone / with crowd | 6 091 / 95 764 |  | 4 800 / 66 773 |
| pixel digis per pixel hit offered | 0.25 |  | 0.16 |
| tracker hits offered, family and crowd | 2 052 945 |  | 2 106 681 |
| out of time | 91 % |  | 94 % |
| weight of a strip hit of bx -1 / +1 |  | 0.121 / 0.065 | the same file |
| strips nobody crossed above 2 sigma / 5 sigma, family alone | 210 594 / 1 | 211 948 / 2.7 | not kept |
| strips above 5 sigma per hit of the family | 1.93 |  | 2.32 (FED rule) |
| crystal pulse in the sample of interest, bx -1 / +1 |  | 0.882 / 0.774 | the same shape |
| EB frames with a clear pulse, alone / with crowd | 31 / 410 |  | 17 / 247 |
| EE frames with a clear pulse, alone / with crowd | 8 / 67 |  | 17 / 61 |
| ES strips with a clear pulse | 879 / 12 016 |  | 377 / 7 420 |
| HB, HE pulse in the slice of interest / the next |  | 0.64 / 0.25 | 0.63 / 0.27 |
| code of an empty HB / HE channel, family alone | 20 / 5 | 20 / 5 | database |
| HB frames with a clear pulse, alone / with crowd | 123 / 350 |  | 76 / 303 |
| HE frames with a clear pulse, alone / with crowd | 355 / 1 056 |  | 186 / 901 |
| HF frames with a clear pulse, alone / with crowd | 57 / 468 |  | 50 / 810 |
| muon digis, family with crowd | 8 512 |  | 7 611 |
| CSC strips with a pulse | 1 506 |  | 1 655 |
| longest drift in a DT cell [TDC counts] | 487 | 488 | the same constants |

Where the columns differ, and why:

- **pixels per hit, +15 %**: the direction of the track in the sensor is modelled (section 1), and CMSSW
  reweights the pixel charge for radiation damage and drops pixels in busy readout chips.
- **digis per hit offered, mixed**: the 63 collisions drawn for our crossing are busy ones (172 primaries each
  against 144 in the other crossings, chapter 10), so the in-time share of what is offered is larger than in CMSSW.
- **strips per hit, 1.93 against 2.32**: not the same cut (5 sigma against the FED rule with its 2 sigma
  neighbours); see the warning of section 4.3.
- **clear frames in the barrel, 31 against 17**: our event leaves 181 GeV in the barrel against 68 GeV for the
  CMSSW signal; **in the endcap, 8 against 17**: the CMSSW signal has its b jet there.
- **HE alone, 355 against 186, and HF with the crowd, 468 against 810**: other events, and for the HF one
  calibration for long and short fibres of the cells of chapter 10 where the release has its response corrections
  of 2025. With the crowd of our own crossing only, 1 045 HF frames stand out; the fifteen other crossings lift
  the slice before and hide half of them from the display cut.
- **DT digis, 132 against 24**: our drift cells are an ideal grid on every DT hit (209 of them); in CMSSW 70 hits
  reach the cells of the real chambers. The CSC, which dominate, agree: 7 856 against 7 216 strips, 1 506 against
  1 655 with a pulse.

### 5.2 The tracker, the calorimeters, the three samples

`digi_ledger.txt`, in full (`\digiTrackerRows`, `\digiEcalRows`, `\digiHcalRows`, `\digiLedgerRows`,
`\digiMuonRows`, `\digiCircleRows`):

```
== the tracker, family and crowd: hits offered, inside the time window, strips holding charge; pixels above threshold and strips above 5 sigma by link ==
            offered  in window    charged   family   in time    early    late       all  per hit
PXB         231,578     19,292         --    4,234    60,566    1,654       0    66,454     3.22
PXF         158,860     13,320         --    1,838    26,926      546       0    29,310     2.33
TIB         336,792     91,826    516,744    4,541    54,047   12,874     435    71,897     2.06
TID         176,185     47,703    234,077    1,722    22,881    4,119     161    28,883     1.72
TOB         341,176     93,706    487,112    4,356    53,465   18,723     348    76,892     2.09
TEC         808,354    224,202  1,128,554    9,033   118,986   21,794     300   150,113     1.85
pixels      390,438     32,612         --    6,072    87,492    2,200       0    95,764     2.88
strips    1,662,507    457,437  2,366,487   19,652   249,379   57,510   1,244   327,785     1.93
total     2,052,945    490,049         --   25,724   336,871   59,710   1,244   423,549     2.09

== the calorimeters, family and crowd: energy received and held by the frames, by origin [GeV; HF: GeV at 0.37 p.e. per GeV] ==
   (held: ECAL the sample of interest above the pedestal; HB, HE two slices; HF the slice of interest; before noise)
       cells     hit | received:   family   in time     early      late | held:        family   in time     early      late |  frames  clear
EB    61,200  61,200 |               181.0     980.1   7,831.0   2,186.2 |               +177.5    +950.7   +2026.2    +539.1 |  61,200    410
EE    17,376  16,497 |               457.0   3,163.8  28,327.7   7,766.3 |               +442.7   +3034.7   +7757.7   +2174.8 |  17,376     67
HB     9,072   8,632 |               107.1     493.2   3,801.2   1,040.8 |                +92.7    +385.6    +333.6    +128.0 |   9,072    350
HE     6,768   6,147 |               502.7   3,314.3  34,456.3   9,387.7 |               +463.8   +3031.6   +2127.3   +1948.5 |   6,768  1,056
HF     1,728   1,671 |               4,462    63,751   570,968   157,638 |                +4494    +63646     +6742      +765 |   1,728    468

== the ledger of the digis: the family alone, with its own bunch crossing, with all sixteen ==
collisions                      0           63          960
trk_hits                   12,623      175,766    2,052,945
cal_hits                   58,651      491,234    5,424,418
mu_hits                        82          220        1,402
PXB                         4,204       64,847       66,454
PXF                         1,887       29,055       29,310
strips_charged             59,486      793,971    2,366,487
strips_clear               19,878      268,694      327,785
strips_clear_family        19,878       19,711       19,652
free_two                  210,594      194,057      157,887
free_five                       1            2            1
EB                         61,200       61,200       61,200
EB_vis                         31          133          410
EE                         17,376       17,376       17,376
EE_vis                          8           21           67
ES                          1,611       14,390       82,682
ES_vis                        879        7,957       12,016
HB                          9,072        9,072        9,072
HB_vis                        123          311          350
HE                          6,768        6,768        6,768
HE_vis                        355        1,622        1,056
HF                          1,728        1,728        1,728
HF_vis                         57        1,045          468
DT                              0            1          132
CSC                            64        1,344        7,856
CSCwire                         5           71          321
RPC                             9           12           38
GEM                             0           11          165
muon                           78        1,439        8,512
in_file                   374,004    1,193,903    2,807,476
visible                    27,500      375,124      446,428

== the muon chambers, family and crowd: hits and digis by link ==
DT       hits   209  digis    132  family    0  in time    1  early   103  late   28
CSC      hits   938  digis   7856  family   15  in time  206  early  1001  late  284
CSCwire  hits   789  digis    321  family    5  in time   66  early   179  late   71
RPC      hits    35  digis     38  family    0  in time    5  early    24  late    2
GEM      hits   220  digis    165  family    0  in time   11  early   104  late   50

== the circle of our jet, Delta R < 0.4 around (-1.44, -2.71): transverse energy received / held by the frames [GeV] ==
signal   crystals    36.9 /   +36.5   HB, HE    33.2 /   +30.2
intime   crystals    13.3 /   +12.9   HB, HE    11.5 /    +9.4
early    crystals   115.5 /   +29.5   HB, HE   104.0 /    +7.6
late     crystals    33.5 /    +7.6   HB, HE    28.4 /    +2.0
with noise, every channel: crystals 91.5, HB, HE 49.0
vector pT, cumulative (family, + in time, + early, + late): received 69.35 / 93.58 / 308.52 / 369.31; held 66.04 / 87.80 / 124.12 / 133.47
with noise 138.28
take away: the circle received 369 GeV, 69 from the family; the frames of our crossing hold 133 (138 with noise); of the crowd's 306 GeV (scalar) they hold 69, 22 of it from our own crossing; of the family's 70.1 they hold 66.7; family alone: 66.05, with noise 61.50
```

Reading the middle table: `in_file` counts every number-with-an-address the digi file holds (pixels, strips with
charge, strips nobody crossed above twice their noise, every calorimeter frame, the muon digis); `visible` what a
display draws of it. Two lines go down when the fifteen other crossings are added to the in-time sample (HE_vis
1 622 -> 1 056, HF_vis 1 045 -> 468): their early light raises the slices before the slice of interest, against
which the display cut measures.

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
| held by the frames of our crossing: the family | 66.04 | | |
| with the in-time crowd | 87.80 | | +21.75 |
| with the early crowd, bx -12 ... -1 | 124.12 | | +36.32 |
| with the late crowd, bx +1 ... +3 | 133.47 | | +9.36 |
| with noise, pedestals and rounding to counts | 138.28 | 1 690 | +4.81 |

Transverse energy in the circle, received / held by the frames [GeV]:

| origin | crystals | HB, HE | sum |
|---|---|---|---|
| the family | 36.9 / 36.5 | 33.2 / 30.2 | 70.1 / 66.7 |
| in-time crowd | 13.3 / 12.9 | 11.5 / 9.4 | 24.8 / 22.3 |
| early crowd | 115.5 / 29.5 | 104.0 / 7.6 | 219.6 / 37.1 |
| late crowd | 33.5 / 7.6 | 28.4 / 2.0 | 61.9 / 9.6 |
| sum | 199.2 / 86.4 | 177.1 / 49.2 | 376.4 / 135.6 |
| with noise and rounding, every channel | 91.5 | 49.0 | 140.5 |
| channels in the circle / with a clear pulse | 1 404 / 33 | 286 / 46 | |

The ledger stops at "held": the rows "the frames that are written" and "trigger primitives of the 9 x 9 towers"
of the version of 2026-12-03 are now rows of the ledger of chapter 12.

The family digitised alone (`standalone_DIGI_signal.json`): the frames hold 66.05 GeV, with noise 61.50. The
noise term has the opposite sign with the crowd (+4.81): it is one draw of zero-mean noise per sample, summed
over the 1 690 channels of the circle (a width of about 3 GeV, almost all of it in the 1 404 crystals), and the
three samples get different draws. It is a width, not an offset.

The exercises' variants, for checking (each `-v --no-save`, run on 2026-12-05):

| command | result |
|---|---|
| `--mix intime` | clear strips 268 694 (of them family 19 711) instead of 327 785; pixels 93 902 instead of 95 764: the pixel window is +-12.5 ns, the strip window +-50 ns |
| `--bx -3 3` | the crystals of the circle hold 19.7 GeV of the early crossings instead of 29.5 (the circle received 148.55 GeV up to the early crowd instead of 308.52); the circle holds 123.47 GeV before noise instead of 133.47, 126.66 with noise |
| `--no-ageing` | a pulse stands out in 898 EB and 1 733 EE frames (instead of 410 and 67); what the frames hold in GeV does not move (the lost light is given back in `e_soi`); the stochastic and noise terms in GeV shrink |
| `--no-noise --mix none` | a pulse stands out in 84 HB and 372 HE channels (with noise, alone: 123 and 355); 32 EB frames; no strip nobody crossed above twice its noise; the circle holds 66.45 GeV, 64.01 after rounding |

### 5.4 Known limits

Listed in the chapter (section "What this stop is, and what it is not") and in the docstrings: conditions as
averages; ideal tracker channels and modelled track directions; one time per (cell, collision) from chapter 10,
which moves 15 % of the HB energy by more than 25 ns; the muon chambers on ideal grids of wires and strips; no
HO; no pixel inefficiency or radiation-damage reweighting; no TDC of the QIE11; the endcap towers are the 5 x 5
supercrystals; the bits shown are the counts in the widths of the data formats, not the packed words of a FED;
"clear" and "visible" are display cuts of ours, not thresholds of CMS. What CMS cuts after the trigger is
chapter 12.
