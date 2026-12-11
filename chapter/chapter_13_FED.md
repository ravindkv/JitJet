# Chapter 13 companion: The Non-Zero-Suppressed Avatar at the Cavern (FED)

This is the technical companion of chapter 13, *The Non-Zero-Suppressed Avatar at the Cavern: The FED*
([`chapter_13_FED.tex`](chapter_13_FED.tex)). The chapter gives the physics; this page says how to run the
scripts, how to read what they write, how each number of the official packages was obtained, and lists every
table the chapter quotes with the command that produced it. All files are in [`example/FED/`](../example/FED/)
unless stated otherwise; the CMSSW side (the selective readout, the packers and the unpackers of the release on
the mixed event) is in [JitJetSW](https://github.com/ravindkv/JitJetSW), see section 4.2.

The conditions are those of Run 3 in 2025, as in chapters 8 to 12: 13.6 TeV, mu = 60 in the sixteen bunch
crossings bx = -12 ... +3, `CMSSW_15_0_5` with the global tag `150X_mcRun3_2025_realistic_v1`.

**Every number of the chapter is the output of `standalone_FED.py`** on the three digi files of chapter 11 and
the three files of chapter 12. Nothing in this stop is random: the script has no seed. The exceptions are the
middle column of the table "The readout obtained three ways" (`validate_FED.py`) and its right-hand column
(CMSSW, JitJetSW).

This chapter was split off chapter 12 on 2026-12-07. Chapter 12 is the decision and loses nothing; this one is
the assembler, and the one stop where energy is lost. The rules of the zero suppression are those chapter 12
had; two things are new. The muon chambers are now read by their own trigger, as the packers of the release do,
so that 3,438 of 8,512 muon digis are written and the total is 648,999 digis instead of 654,073. And what is
written is packed into a raw event (DIGI2RAW). The unpacking (RAW2DIGI) is still step 7 of the script, but since
2026-12-09 the chapter that tells it is [chapter 14](chapter_14_HLT.md), as in CMS, where the unpackers are the
first modules of the HLT. The calorimeter numbers, and the
83.35 GeV in the circle of our jet, are unchanged.

| | |
|---|---|
| Stage | the yes of chapter 12 reaches the front ends; the front-end drivers (FEDs) write a part of what was held (strip FED, ECAL selective readout, preshower, HCAL level, muon chambers); DIGI2RAW packs it into the raw event (RAW2DIGI, which unpacks it, is told in chapter 14) |
| Standalone scripts | [`standalone_FED.py`](../example/FED/Standalone/standalone_FED.py) (the readout, the packers and the unpackers), [`release_FED.py`](../example/FED/Standalone/release_FED.py) (the muon windows, the FED numbers and the word layouts with their source; the thresholds stay in `release_DIGI.py`), [`tables_FED.py`](../example/FED/Standalone/tables_FED.py) (the tables and the record) |
| Input | `example/DIGI/digis_<sample>.npz` (chapter 11) and `example/L1T/l1t_<sample>.npz` (chapter 12: primitives, stubs, decision); neither is in git, `make example/L1T/l1t_mixed.npz` |
| Output | `example/FED/fed_<sample>.npz` (the flags "written" for every channel), `example/FED/raw_<sample>.dat` (the raw event, 2.1 MB for the mixed sample), neither in git; `Standalone/standalone_FED_<sample>.json` |
| Event record | [`example/FED/event_FED.lhe`](../example/FED/event_FED.lhe): the chapter-12 record plus three tables |
| Logs | [`standalone_FED.log`](../example/FED/Standalone/standalone_FED.log) (`-vv`, the family with its crowd), [`standalone_FED_signal.log`](../example/FED/Standalone/standalone_FED_signal.log), `standalone_FED_intime.log`, [`plot_theory_FED.json`](../example/FED/Standalone/plot_theory_FED.json), [`fed_ledger.txt`](../example/FED/Standalone/fed_ledger.txt) |
| Validation with official packages | [`validate_FED.py`](../example/FED/Standalone/validate_FED.py): eight checks; log [`validate_FED.log`](../example/FED/Standalone/validate_FED.log) |
| Displays | [`plot_display_FED.py`](../example/FED/Standalone/plot_display_FED.py) -> `Standalone/pages/fed_<sample>_13_FED_etaphi.png` |
| Theory plots | [`plot_theory_FED.py`](../example/FED/Standalone/plot_theory_FED.py) -> `theory_FED.pdf` (6 pages) |
| CMSSW figure | `example/FED/CMSSW/digiAnalyzer_13_FED_etaphi_run1_event1.png` (the lower panel of the display) |
| CMSSW write-up (JitJetSW) | physics: [`chapter_13_FED.tex`](https://github.com/ravindkv/JitJetSW/blob/main/Journey/doc/chapter/chapter_13_FED.tex); technical: [`chapter_13_FED.md`](https://github.com/ravindkv/JitJetSW/blob/main/Journey/doc/chapter/chapter_13_FED.md) |
| Film | [`animate_standalone_FED.py`](../example/FED/Standalone/animate_standalone_FED.py): eight scenes, eighteen narrated phases; `animate_standalone_FED.mp4` and `.srt` (not in git), and the ten key frames of `animate_standalone_FED_stills.pdf` |

Contents: [1. Running the standalone script](#1-running-the-standalone-script) ·
[2. Reading the record](#2-reading-the-record) ·
[3. Drawing the event and rendering the film](#3-drawing-the-event-and-rendering-the-film) ·
[4. Validation from official packages](#4-validation-from-official-packages) ·
[5. The full tables](#5-the-full-tables)

## 1. Running the standalone script

Needs numpy only (`/usr/bin/python3` on the author's Mac), the digi files of chapter 11 and the files of
chapter 12.

```bash
cd example/FED/Standalone
python3 standalone_FED.py --sample mixed  -vv --log standalone_FED.log        --quiet   # the family with sixteen crossings, 3 s
python3 standalone_FED.py --sample signal -vv --log standalone_FED_signal.log --quiet   # the family alone
python3 standalone_FED.py --sample intime -vv --log standalone_FED_intime.log --quiet   # with its own crossing
python3 validate_FED.py > validate_FED.log                                              # the release without our script
python3 tables_FED.py                                                                   # the tables and ../event_FED.lhe
```

or `make example/FED/event_FED.lhe`.

| option | what it does |
|---|---|
| `--sample signal / intime / mixed` | which digi file of chapter 11 and which file of chapter 12 (default `mixed`) |
| `--digis F`, `--l1t F` | other input files |
| `--eb-zs X`, `--ee-zs X` | the threshold of the six-weight filter in counts (defaults 9.5 and 6.0; the barrel of 2024 was 6.5) |
| `--no-sr` | no selective readout: every crystal is written |
| `--mu-all` | every muon digi is written, whatever the trigger of the chamber saw |
| `--no-raw` | stop after the zero suppression: no packing |
| `--tag T`, `--no-save` | a suffix for the output names; write nothing |
| `-v`, `-vv`, `--log F`, `--quiet` | the learning modes, below |

A run with one of the switches writes `standalone_FED_<sample>_<suffix>.json` and never overwrites the files of
the record. What the switches do (exercises 4 and 9):

| run | digis written | barrel frames | circle of our jet, written [GeV] | raw event [kB] |
|---|---|---|---|---|
| default | 648,999 | 1,837 | 83.35 | 2,027.4 |
| `--eb-zs 6.5` | 650,250 | 3,088 | 86.79 | 2,062.9 |
| `--no-sr` | 724,906 | 61,200 | 92.79 | 3,826.6 |
| `--mu-all` | 654,048 | 1,837 | 83.35 | |

### What the script does

One function per step, each a port of the algorithm of the release (file names under
`$CMSSW_RELEASE_BASE/src`) unless marked (ours):

| function | port of | steps |
|---|---|---|
| `readout_strips` (`fed_zero_suppression`) | `SimTracker/SiStripDigitizer/src/SiStripFedZeroSuppression.cc` | the FED rule, 5 sigma or 2 sigma with a neighbour above 2; the strips nobody crossed in blocks of 128 |
| `readout_ecal` | `SimCalorimetry/EcalSelectiveReadoutAlgos`, `EcalZeroSuppressionProducer` | towers flagged at 2 and 4 GeV from the primitives of chapter 12, the eight neighbours of a high one; elsewhere six weights on samples 2 to 7 with 9.5 (EB) and 6.0 (EE) counts |
| `readout_rest` | `ESZeroSuppressionProducer.cc`, `HcalZSAlgoRealistic.cc` | preshower: 6 counts; HB, HE: the code of the slice of interest against the level of the channel; HF all |
| `readout_muons` (`csc_chambers`) | `EventFilter/CSCRawToDigi/python/cscPacker_cfi.py`, `gemPacker_cfi.py`, `RPCDigiMerger_cfi.py` | CSC strips if the chamber has a stub in bx -3..+1, wires -3..+3; GEM bx -3..+4; RPC bx -2..+2; DT all |
| `jet_circle` | (ours) | the cells in Delta R < 0.4 of our jet through the readout filters, by origin, and what is written |
| `digi2raw` (`pack_pixels`, `pack_strips`, `pack_ecal`, `pack_es`, `pack_hcal`, `pack_csc`, `pack_small_muons`, `pack_trigger`, `envelope`, `crc16`) | `DataFormats/FEDRawData`, `EventFilter/SiPixelRawToDigi`, `SiStripRawToDigi`, `EcalDigiToRaw`, `HcalRawToDigi`, `CSCRawToDigi` | the words of each subdetector between a header and a trailer of 64 bits with a CRC-16 |
| `write_raw`, `read_raw`, `raw2digi` (`unpack_*`, `open_envelope`) | the unpackers of the same packages | the file, the walk through its blocks, the digis again, the comparison |

Seven things are ours and are listed in `release_FED.py` (`OURS`, printed by `python3 release_FED.py`): the
cabling (channels are numbered in the order of their position, so the bytes are right in number and not in
address); strip blocks without padding between front-end units and with the medians at zero; the length of the
ECAL header blocks; the preshower word; no TDC in the HCAL frames; the words of wires, drift tubes and RPC, and
the pocket-trigger stub as the condition for a chamber; the layout of the Level-1 record.

### The learning modes

`-v` prints eight blocks, `[0]` to `[7]`; `-vv` adds the written strips of each early crossing, the largest and
smallest blocks, and a pixel, a strip cluster, a crystal and a tile of the family as bits:

0. **the answer of the first checkpoint**, and what the front ends hand over;
1. **the tracker**;
2. **the crystals**: the selective readout, and the family in the crystals that are written;
3. **the preshower and the tiles**;
4. **the muon chambers**;
5. **what it costs**: the circle of our jet;
6. **DIGI2RAW**: the raw event by subdetector;
7. **RAW2DIGI**: the round trip (told in chapter 14, section "RAW2DIGI: the way back").

## 2. Reading the record

`example/FED/event_FED.lhe` is `example/L1T/event_L1T.lhe` followed by:

- `Standalone Readout Summary`: the text tables of section 5 (also `Standalone/fed_ledger.txt`);
- `Standalone FED Listing`: one row per FED with data, its subdetector and the bytes of its block (652 rows);
- `Standalone Round Trip`: one row per collection, packed, unpacked, identical or not.

`fed_<sample>.npz` holds, for every channel of chapter 11, the flag "written" (`str_written`, `EB_written`,
`EE_written`, `ES_written`, `HB_written`, `HE_written`, `mu_CSC_written`, ...), and for the crystals also
whether their tower was read in full and the answer of the six weights. `raw_<sample>.dat` is the raw event: the
blocks of the FEDs one after the other, each from its header (`0x5` in the top four bits) to its trailer (`0xA`,
with the length in words of 64 bits and the checksum). It can be walked from its end with nothing but the
lengths, as `validate_FED.py` does; no program of CMS can read it, because the cabling is ours.

The excerpts the chapter quotes (`standalone_FED.log`). The readout, blocks 0 to 5:

```
[0] the answer of the first checkpoint: 48 of 465 algorithms fire; the OR is yes (the largest Level-1 jet has 86.0 GeV)
    the yes reaches the front ends 160 crossings after ours; each hands over what it kept: 95,764 pixel digis, charge on 2,366,487 strips, 178,826 calorimeter frames, 8,512 muon digis

[1] the tracker
    pixels  95,764: cut in their chip (chapter 11), written as they are
    strips  FED: above 5 sigma, or above 2 sigma with a neighbour above 2: 514,983 of 9,316,352 strips written (327,785 alone, 180,314 as neighbours, 6,884 of pure noise); family 28,299, in time 357,844, early 114,506, late 7,450
            written strips of earlier crossings: bx -1: 103,305, bx -2: 8,208, bx -3: 1,212, bx -4: 203, bx -5: 234, bx -6: 156, bx -7: 316, bx -8: 153, bx -9: 281, bx -10: 229, bx -11: 93, bx -12: 116

[2] the crystals: the selective readout
    EB      4 towers of high interest (>= 4 GeV), 29 of medium (>= 2 GeV), 25 neighbours: 58 towers read in full = 1450 frames; 387 more pass the filter (9.5 counts = 0.323 GeV): 1,837 of 61,200 frames written
            the family left 180.97 GeV in 18,128 crystals in its own crossing; the 1077 written ones hold 93.93 GeV; above 1 GeV: 23 of 23 written; 760 written frames have nothing of the family
    EE      2 towers of high interest (>= 4 GeV), 6 of medium (>= 2 GeV), 10 neighbours: 22 supercrystals read in full = 550 frames; 282 more pass the filter (6.0 counts = 0.349 GeV): 832 of 17,376 frames written
            the family left 457.00 GeV in 10,198 crystals in its own crossing; the 668 written ones hold 158.32 GeV; above 1 GeV: 29 of 65 written; 164 written frames have nothing of the family

[3] the preshower and the tiles
    ES      24,680 strips above 6 counts (153 of pure noise), of 82,682 with a deposit; of the family 401.1 of 405.3 MeV
    HB      1,932 of 9,072 channels at or above their level (mean 25.4 codes); 58 of them received nothing; of the family 85.5 of 107.1 GeV are in written channels
    HE      3,805 of 6,768 channels at or above their level (mean 9.0 codes); 110 of them received nothing; of the family 493.6 of 502.7 GeV are in written channels
    HF      1,728: no threshold

[4] the muon chambers: read by their trigger
    CSC     strips: 21 of 106 chambers have a stub within bx -3..+1: 3,040 of 7,856 digis; wires: 25 of 95 chambers (bx -3..+3): 175 of 321
            not written, by origin: signal 15, early 688, intime 29, late 227, noise 3,857
    GEM     86 of 165 hits within bx -3..+4, written at bx 0: 74 digis;  RPC 17 of 38 (bx -2..+2);  DT 132 of 132
    muons   3,438 of 8,512 digis

    in all 648,999 digis are written, of 9,599,454 channels the front ends held

[5] what it costs: the circle of our jet (DeltaR < 0.4), in GeV of transverse momentum
    family 66.15; + in-time crowd 87.96; + early crossings 77.54; + late 90.14; with noise 93.53; written 83.35
    ECAL 302 of 1404 crystals written, HCAL 130 of 286 channels; of the family 8.31 GeV is in frames that are not written (7.51 in crystals, 0.80 in tiles)
```

The raw event and the round trip, blocks 6 and 7:

```
[6] DIGI2RAW: 652 FEDs, 2,076,056 bytes = 2027.4 kB; 10,432 of them are the headers and trailers of 64 bits
    subsystem             FEDs       bytes        kB   share   bytes per digi
    strip tracker          380   1,135,168    1108.6   54.7%   2.2  (514,983 digis)
    pixel tracker          104     384,936     375.9   18.5%   4.0  (95,764 digis)
    HCAL (HB, HE, HF)       24     179,192     175.0    8.6%   24.0  (7,465 digis)
    ECAL preshower          40     200,000     195.3    9.6%   8.1  (24,680 digis)
    CSC                     36      78,544      76.7    3.8%   24.4  (3,215 digis)
    ECAL                    54      84,872      82.9    4.1%   31.8  (2,669 digis)
    Level-1 trigger          6      11,920      11.6    0.6%
    DT                       3         576       0.6    0.0%   4.4  (132 digis)
    RPC                      3         120       0.1    0.0%   7.1  (17 digis)
    GEM                      2         728       0.7    0.0%   9.8  (74 digis)
    strips: 152,833 clusters in 33,039 of 36,480 channels (pairs of chips): 514,983 bytes of pulse heights, 305,666 of cluster headers, 255,360 of channel headers, 57,760 of FED headers
    ECAL: 2,669 frames of 24 bytes in 632 tower blocks; without the selective readout 1,821,768 bytes more
    the largest blocks: FED 850 (CSC) 16,264, FED 860 (CSC) 16,264, FED 846 (CSC) 14,712, FED 1100 (HCAL (HB, HE, HF)) 12,296, FED 1201 (pixel tracker) 12,016
    the smallest: FED 792 (RPC) 16, FED 1370 (DT) 24, FED 1402 (Level-1 trigger) 40
    a pixel of the family in layer 1, 32 bits: 000001 00100 00111 01011111 01011101  (link 1, chip 4, double column 7, pixel 95, ADC 93)
    a strip cluster of the family, FED 337 channel 19: 00001111 00000011 00100000 11010001 01001001  (first strip 15, 3 strips, ADC [32, 209, 73])
    the crystal of our jet with the most energy (4.75 GeV), FED 611, tower 4, strip 0, crystal 1: samples [201, 198, 200, 200, 271, 294, 282, 257, 238, 222]
       as 16 bits each (2 of gain, 12 of ADC): 0001000011001001 0001000011000110 0001000011001000 0001000011001000 0001000100001111 ...
    a tile of our jet (1.0 GeV), FED 1101, board 3, channel 4: header 1001000000000100, codes [0, 9, 7, 17, 38, 41, 20, 3, 28, 24] (level 9)

[7] RAW2DIGI: the raw event read back from its file and unpacked
    pixel digis                       95,764 packed    95,764 unpacked   identical
    strip digis                      514,983 packed   514,983 unpacked   identical
    ECAL frames (EB, EE)               2,669 packed     2,669 unpacked   identical
    ECAL trigger primitives            4,032 packed     4,032 unpacked   identical
    ECAL selective-readout flags       3,600 packed     3,600 unpacked   identical
    preshower strips                  24,680 packed    24,680 unpacked   identical
    HB, HE frames                      5,737 packed     5,737 unpacked   identical
    HF frames                          1,728 packed     1,728 unpacked   identical
    HCAL trigger primitives            4,824 packed     4,824 unpacked   identical
    CSC strip digis                    3,040 packed     4,496 unpacked   identical   (1456 more with zero samples: the other strips of the boards that were read)
    CSC wire digis                       175 packed       175 unpacked   identical
    DT digis                             132 packed       132 unpacked   identical
    RPC digis                             17 packed        17 unpacked   identical
    GEM digis                             74 packed        74 unpacked   identical
    Level-1 towers                     5,760 packed     5,760 unpacked   identical
    Level-1 jets                           8 packed         8 unpacked   identical
    Level-1 algorithm bits                48 packed        48 unpacked   identical   (final OR 1)
    every collection comes back: what the FEDs write, the second checkpoint receives; what they drop, nobody does
```

## 3. Drawing the event and rendering the film

```bash
cd example/FED/Standalone
python3 plot_theory_FED.py                                # theory_FED.pdf, 6 pages
python3 plot_display_FED.py                               # pages/fed_<sample>_13_FED_etaphi.png
../../compress_png.sh pages/fed_*_etaphi.png
python3 animate_standalone_FED.py --stills animate_standalone_FED_stills.pdf --no-video
python3 animate_standalone_FED.py --print-script          # the narration, phase by phase
python3 animate_standalone_FED.py --jobs 8                # the film (mp4 and srt; not in git), 1920x1080
```

The pages of `theory_FED.pdf`: 1 the six weights; 2 the strips under the two thresholds, held and written per
subdetector, the flags of the barrel towers; 3 the HCAL level and the muon chambers; 4 the circle of our jet by
origin; 5 the raw event by FED and by subdetector; 6 the strip block taken apart, the cluster widths, the raw
event of the three samples. The chapter shows all six. The three sketches are `chapter/tikz/fed_chain.tex`,
`fed_readout.tex` (from chapter 12) and `fed_words.tex`.

The film has eight scenes: the yes; where the FEDs stand (Point 5 in section: the yes goes back through the
wall, the avatar crosses it on fibres, and only what is not suppressed leaves the cavern); the strip FED; the
selective readout; the tiles and the muon chambers; what leaves and what it costs our jet; digis as bits and
the raw event; the way out of the cavern. It reuses the stage of the film of chapter 12
(`animate_standalone_L1T.py`) and the cavern of scene 2 of the film of chapter 11
(`animate_standalone_DIGI.py`, `P5Scene`). The round trip is left to the film of chapter 14.

## 4. Validation from official packages

### 4.1 The release without our script (`validate_FED.py`)

Eight checks. The first five do not use our event; the sixth and seventh are second computations on it:

| check | result |
|---|---|
| 1 the six weights on a unit pulse of each crossing | EB: early -1.953, late +1.036, steady crowd 0.083; EE: -2.060, +1.178, 0.119; the weights add up to zero. CMSSW with the payload `EcalSimPulseShapePhaseI`: steady 0.084 |
| 2 the strip FED on an empty tracker | 9,316,352 x 1.016e-3 = 9,463 strips (toy 9,394), 2.7 of them alone above 5 sigma; ours, family alone, 9,242; CMSSW, signal alone, 12,184 |
| 3 the six weights on noise | EB: 2.87 counts, 9.5 counts is 3.3 sigma, 28.0 of 61,200 empty crystals pass; EE: 2.05 counts, 2.9 sigma, 29.2 of 17,376 |
| 4 HB, HE on an empty detector | HB: 9.31 dark counts per slice, code 20, level 25.4 keeps 12.7 % = 1,150 of 9,072; HE: 1.68, code 5, level 9.0 keeps 17.4 % = 1,181 of 6,768; together 2,331. CMSSW writes 7,075 with its crowd, about 3,600 of them noise |
| 5 the checksum | x^16 + x^15 + x^2 + 1 from 0xFFFF on `123456789`: 0xAEE7 by table and bit by bit; the catalogue value is 0xAEE7 |
| 6 the size from the counts alone | strips 1,133,769 bytes expected, 1,135,168 in the file; pixels 384,720, 384,936; HCAL 178,534, 179,192; preshower 200,000, 200,000; CSC 78,512, 78,544; ECAL 84,592, 84,872 (the differences are padding to whole words) |
| 7 the file walked by a second reader | `raw_mixed.dat`, 2,076,056 bytes: 652 blocks, none with a wrong marker or checksum |
| 8 without zero suppression | strips 11.6 MB, crystals 1.89, tiles 0.37, preshower 1.10: 15.4 MB, 7.4 times what is written; at 110 kHz 1.69 TB/s instead of 228 GB/s |

### 4.2 CMSSW (JitJetSW)

The companion repository runs the selective readout, `DigiToRaw` and `RawToDigi` of `CMSSW_15_0_5` on its own
event (a different hard collision and a different crowd of 995 collisions) and reads the result with its
analyzers; the numbers in the right-hand columns of the chapter are copied from its chapter 13 and stored in
the dictionary `CMSSW` of `validate_FED.py`:

| quantity | CMSSW |
|---|---|
| digis written, of held | 472,483 of 629,133 (its strip digitiser has already applied the FED rule) |
| pixels, strips | 66,773; 373,891 |
| EB | 766 of 61,200: 18 towers in full (450 frames) + 316 single crystals; one tower of high interest (4.5 GeV), ten of medium |
| EE | 623 of 14,648: 18 supercrystals (401) + 222 |
| ES, HB, HE, HF | 18,287; 2,518; 4,557; 3,456 |
| muons | 1,601 of 7,611: CSC strips 1,456 of 7,216 in 8 of 44 chambers (464 more unpacked with zeros), wires 79 of 263, DT 24, RPC 4 of 7, GEM 38 of 101 |
| family energy in crystals, own crossing | EB 20.58 of 67.08 GeV, EE 102.45 of 288.62; 27 of 40 crystals above 1 GeV written; 13 dark endcap crystals lose 24.86 GeV |
| raw event | 678 FEDs, 1,734.1 kB: strips 381, 902.8 kB, 52.1 %, 2.5 bytes per digi; pixels 108, 263.0, 15.2 %, 4.0; HCAL 44, 252.5, 14.6 %, 24.5; ES 40, 155.6, 9.0 %, 8.7; CSC 36, 77.9, 4.5 %, 49.5; ECAL 54, 53.3, 3.1 %, 39.3; Level-1 7, 26.8; other 8, 2.4 |
| round trip | tracker and calorimeter digis identical; 54 algorithm bits and the final OR read back |
| with the conditions of 2024 | barrel threshold 6.5 counts (0.2275 GeV): 1,489 barrel frames, 159.6 GeV of the family in written crystals, raw event 1,767.5 kB |

## 5. The full tables

All from `python3 tables_FED.py` (`fed_ledger.tex` for the chapter, `fed_ledger.txt` to read). Each macro of
`fed_ledger.tex` is one table body of the chapter:

| table of the chapter | macro | source |
|---|---|---|
| The selective readout of our event | `\fedSelectiveRows` | block 2; JitJetSW |
| The family in the crystals that are written | `\fedFamilyRows` | block 2 of the three logs; JitJetSW |
| What is written after the accept | `\fedReadoutRows` | blocks 1 to 4 of the three logs; JitJetSW |
| The circle of our jet before and after the readout filters | `\fedOriginRows` | block 5, and `standalone_DIGI_mixed.json` for the column of chapter 11 |
| What the circle of our jet loses, with more and more crowd | `\fedThreeRows` | block 5 of the three logs |
| The raw event by subdetector | `\fedRawRows` | block 6; JitJetSW |
| The raw event with more and more crowd | `\fedRawSampleRows` | block 6 of the three logs |
| The round trip (shown in chapter 14) | `\fedRoundRows` | block 7 |
| Our jet at this stage (ledger) | `\fedJetLedgerRows`, `\fedJetLedgerCmsswRows` | blocks 0 and 5; JitJetSW |

The event in the three samples:

| | family alone | with bx 0 | sixteen crossings |
|---|---|---|---|
| digis written | 51,563 | 514,349 | 648,999 |
| circle of our jet: all frames, written [GeV] | 62.95, 57.65 | 84.79, 73.52 | 93.53, 83.35 |
| raw event [kB] | 575.6 | 1,656.4 | 2,027.4 |
| of which strips [kB] | 369.9 | 919.4 | 1,108.6 |

The strips by origin (mixed sample):

| origin | charged | written |
|---|---|---|
| the family | 55,648 | 28,299 |
| in-time crowd | 712,043 | 357,844 |
| early crossings (bx -12 ... -1) | 1,016,942 | 114,506 (103,305 from bx -1) |
| late crossings (bx +1 ... +3) | 581,854 | 7,450 |
| nobody (noise) | 6,949,865 | 6,884 |
