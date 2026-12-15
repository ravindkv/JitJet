# Chapter 18 companion: The Familiar Faces: Muons and Electrons

> **Skeleton (2026-12-15).** The sections below follow Constitution rule D; every
> *TODO* marks content still to come. The chapter itself is
> [`chapter_18_Lepton.tex`](chapter_18_Lepton.tex).

This is the technical companion of chapter 18, *The Familiar Faces: Muons and Electrons*. The chapter gives
the physics; this page says how to run the scripts, how to read what they write, how
each number of the official packages was obtained, and lists every table the chapter
quotes with the command that produced it. All files are in
[`example/Lepton/`](../example/Lepton/) of this repository unless stated otherwise; the
CMSSW side is in [JitJetSW](https://github.com/ravindkv/JitJetSW) and is
written up there, see section 4.3.

The conditions are those of Run 3 in 2025, as in chapter 8: 13.6 TeV, mu = 60, the
2025 beam spot and the CMS detector of 2025 (`CMSSW_15_0_5`, `auto:phase1_2025_realistic`,
era `Run3_2025`). The HL-LHC appears only in the exercises and the open problems.

| | |
|---|---|
| Stage | the muon segments, muons, GSF tracks and electrons of the event, and the leptons inside our jet |
| Standalone script | `example/Lepton/Standalone/standalone_Lepton.py` (TODO: to be written) |
| Input | the rec-hits of chapter 15, the tracks of chapter 16 and the unpacked muon digis (`example/FED/fed_mixed.npz`) |
| Event record | `example/Lepton/event_Lepton.*` (TODO) |
| Learning-mode log | `example/Lepton/Standalone/standalone_Lepton.log` (`-v`, seed 1) and its summary `standalone_Lepton.json` (TODO) |
| Validation with official packages | `example/Lepton/Standalone/validate_Lepton.py`: TODO: which package validates the muon and electron fits |
| CMSSW figure | `example/Lepton/CMSSW/*_18_Lepton_*.png`, the lower panel of the chapter's display (TODO) |
| CMSSW write-up (JitJetSW) | physics details: [`chapter_18_Lepton.tex`](https://github.com/ravindkv/JitJetSW/blob/main/Journey/doc/chapter/chapter_18_Lepton.tex); technical companion: [`chapter_18_Lepton.md`](https://github.com/ravindkv/JitJetSW/blob/main/Journey/doc/chapter/chapter_18_Lepton.md) |
| TikZ sketches | `chapter/tikz/lepton_*.tex` (TODO) |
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
python3 example/Lepton/Standalone/standalone_Lepton.py -i <input> -o example/Lepton/event_Lepton.<ext> -v
```

### The learning modes

TODO: what `-v` prints, block by block, and what `-vv` adds; the `-v` log of seed 1 is
the source of every number in the chapter's theory section.

## 2. Reading the record

TODO (D2): what the record adds to that of the previous chapter, with the excerpts the
chapter quotes numbers from.

## 3. Drawing the event and rendering the film

TODO (D3): the commands for the (eta, phi) display `example/Lepton/journey_Lepton.pdf`,
the theory plots and the film with its stills.

### The (eta, phi) displays

TODO.

### The theory plots

TODO: one plot per equation of the theory section.

### The film

TODO.

## 4. Validation from official packages

### 4.1 The standalone script against the official package

TODO (D4): which package validates the muon and electron fits.

### 4.2 The same event on identical input

TODO.

### 4.3 CMSSW

The CMSSW side of this stop is one job of
[JitJetSW](https://github.com/ravindkv/JitJetSW), `test/18_Lepton/run_18_Lepton.sh`
(CMSSW_15_0_5, 13.6 TeV, run 1, event 1 with the default seeds; TODO: to be written).
Its commands, configurations, logs and tables are documented there, and this page does
not repeat them:

- physics details: [`chapter_18_Lepton.tex`](https://github.com/ravindkv/JitJetSW/blob/main/Journey/doc/chapter/chapter_18_Lepton.tex);
- technical companion: [`chapter_18_Lepton.md`](https://github.com/ravindkv/JitJetSW/blob/main/Journey/doc/chapter/chapter_18_Lepton.md).

The links are also in [`example/Lepton/CMSSW/README.md`](../example/Lepton/CMSSW/README.md).

What the chapter reads from the output (`test/18_Lepton/out/`):

| number in the chapter | value | file |
|---|---|---|
| TODO | | |

## 5. The full tables

TODO (D5): every number the chapter quotes, with the command that produced it.

### 5.1 The agreement table

TODO.

### 5.2 The energy ledger

TODO.
