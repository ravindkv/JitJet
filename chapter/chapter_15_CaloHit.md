# Chapter 15 companion: The Avatars Are Weighed: Calorimeter Rec-Hits

> **Skeleton (2026-12-15).** The sections below follow Constitution rule D; every
> *TODO* marks content still to come. The chapter itself is
> [`chapter_15_CaloHit.tex`](chapter_15_CaloHit.tex).

This is the technical companion of chapter 15, *The Avatars Are Weighed: Calorimeter Rec-Hits*. The chapter gives
the physics; this page says how to run the scripts, how to read what they write, how
each number of the official packages was obtained, and lists every table the chapter
quotes with the command that produced it. All files are in
[`example/CaloHit/`](../example/CaloHit/) of this repository unless stated otherwise; the
CMSSW side is in [JitJetSW](https://github.com/ravindkv/JitJetSW) and is
written up there, see section 4.3.

The conditions are those of Run 3 in 2025, as in chapter 8: 13.6 TeV, mu = 60, the
2025 beam spot and the CMS detector of 2025 (`CMSSW_15_0_5`, `auto:phase1_2025_realistic`,
era `Run3_2025`). The HL-LHC appears only in the exercises and the open problems.

| | |
|---|---|
| Stage | the digis of the ECAL and the HCAL turned into rec-hits (energy and time per cell) and towers |
| Standalone script | `example/CaloHit/Standalone/standalone_CaloHit.py` (TODO: to be written) |
| Input | the unpacked digis of chapter 13/14 (`example/FED/fed_mixed.npz`) |
| Event record | `example/CaloHit/event_CaloHit.*` (TODO) |
| Learning-mode log | `example/CaloHit/Standalone/standalone_CaloHit.log` (`-v`, seed 1) and its summary `standalone_CaloHit.json` (TODO) |
| Validation with official packages | `example/CaloHit/Standalone/validate_CaloHit.py`: the CMSSW multifit and MAHI on the same samples (TODO) |
| CMSSW figure | `example/CaloHit/CMSSW/*_15_CaloHit_*.png`, the lower panel of the chapter's display (TODO) |
| CMSSW write-up (JitJetSW) | physics details: [`chapter_15_CaloHit.tex`](https://github.com/ravindkv/JitJetSW/blob/main/Journey/doc/chapter/chapter_15_CaloHit.tex); technical companion: [`chapter_15_CaloHit.md`](https://github.com/ravindkv/JitJetSW/blob/main/Journey/doc/chapter/chapter_15_CaloHit.md) |
| TikZ sketches | `chapter/tikz/calohit_*.tex` (TODO) |
| Film | the film of this stop in the [JitJet playlist](https://www.youtube.com/playlist?list=PLbSW20iyZFd4) (TODO) |

Contents: [1. Running the standalone script](#1-running-the-standalone-script) ·
[2. Reading the record](#2-reading-the-record) ·
[3. Drawing the event and rendering the film](#3-drawing-the-event-and-rendering-the-film) ·
[4. Validation from official packages](#4-validation-from-official-packages) ·
[5. The full tables](#5-the-full-tables)

## 1. Running the standalone script

TODO (D1): what the script does, its command and options, and what `-v` and `-vv`
print.

```bash
python3 example/CaloHit/Standalone/standalone_CaloHit.py -i <input> -o example/CaloHit/event_CaloHit.<ext> -v
```

### The learning modes

TODO: what `-v` prints, block by block, and what `-vv` adds; the `-v` log of seed 1 is
the source of every number in the chapter's theory section.

## 2. Reading the record

TODO (D2): what the record adds to that of the previous chapter, with the excerpts the
chapter quotes numbers from.

## 3. Drawing the event and rendering the film

TODO (D3): the commands for the (eta, phi) display `example/CaloHit/journey_CaloHit.pdf`,
the theory plots and the film with its stills.

### The (eta, phi) displays

TODO.

### The theory plots

TODO: one plot per equation of the theory section.

### The film

TODO.

## 4. Validation from official packages

### 4.1 The standalone script against the official package

TODO (D4): the CMSSW multifit and MAHI on the same samples.

### 4.2 The same event on identical input

TODO.

### 4.3 CMSSW

The CMSSW side of this stop is one job of
[JitJetSW](https://github.com/ravindkv/JitJetSW), `test/15_CaloHit/run_15_CaloHit.sh`
(CMSSW_15_0_5, 13.6 TeV, run 1, event 1 with the default seeds; TODO: to be written).
Its commands, configurations, logs and tables are documented there, and this page does
not repeat them:

- physics details: [`chapter_15_CaloHit.tex`](https://github.com/ravindkv/JitJetSW/blob/main/Journey/doc/chapter/chapter_15_CaloHit.tex);
- technical companion: [`chapter_15_CaloHit.md`](https://github.com/ravindkv/JitJetSW/blob/main/Journey/doc/chapter/chapter_15_CaloHit.md).

The links are also in [`example/CaloHit/CMSSW/README.md`](../example/CaloHit/CMSSW/README.md).

What the chapter reads from the output (`test/15_CaloHit/out/`):

| number in the chapter | value | file |
|---|---|---|
| TODO | | |

## 5. The full tables

TODO (D5): every number the chapter quotes, with the command that produced it.

### 5.1 The agreement table

TODO.

### 5.2 The energy ledger

TODO.
