#!/usr/bin/env python3
"""Chapter 13 of JitJet: the constants of the readout after the Level-1 accept and of the raw event, with their source.

The rules of the zero suppression (the strip FED, the ECAL selective readout, the preshower threshold, the HCAL level)
were collected for chapter 11 and stay in ../../DIGI/Standalone/release_DIGI.py; this file imports them (rd) and adds
what chapter 13 needs on top: the windows of the muon readout, the numbers of the front-end drivers (FEDs), and the
layout of the words each of them writes (DIGI2RAW). File names are under $CMSSW_RELEASE_BASE/src of CMSSW_15_0_5.

  python3 release_FED.py          # prints the summary

Dependencies: numpy (through release_L1T.py).
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
L1TDIR = HERE.parent.parent / "L1T" / "Standalone"
sys.path.insert(0, str(L1TDIR))
import release_L1T as rl             # noqa: E402
rd = rl.rd

# ------------------------------------------------------------------------------------------ the muon readout
# EventFilter/CSCRawToDigi/python/cscPacker_cfi.py: usePreTriggers = True, packEverything = False
CSC_PRETRIGGER_BX = (-3, 1)          # preTriggerWindowMin/Max: the strips of a chamber are read if its trigger board saw something here
CSC_ALCT_BX = (-3, 3)                # alctWindowMin/Max: the wires
# EventFilter/GEMRawToDigi/python/gemPacker_cfi.py
GEM_BX = (-3, 4)                     # minBunch, maxBunch; all written at the accepted crossing
# EventFilter/RPCRawToDigi/python/RPCDigiMerger_cfi.py
RPC_BX = (-2, 2)                     # bxMinTwinMux/bxMaxTwinMux, and the same for CPPF
# the DT chambers write every hit of the window their front end keeps

# ------------------------------------------------------------------------------------------ the common envelope
# DataFormats/FEDRawData/src/FEDHeader.cc, FEDTrailer.cc: every block starts and ends with one word of 64 bits
FED_HEADER = dict(boe=(60, 4, 0x5), event_type=(56, 4), lv1=(32, 24), bx=(20, 12), source=(8, 12), version=(4, 4))
FED_TRAILER = dict(eoe=(60, 4, 0xA), length=(32, 24), crc=(16, 16), status=(8, 4), tts=(4, 4))
CRC_POLY = 0x8005                    # FEDRawData/src/FEDTrailer.cc: x^16 + x^15 + x^2 + 1, start value 0xFFFF
LV1, BX = 1, 1                       # event 1 of run 1; the simulation has no orbit: bunch crossing 1

# ------------------------------------------------------------------------------------------ the FED numbers
# DataFormats/FEDRawData/interface/FEDNumbering.h: first number of each range and, where ours, how many FEDs we fill
FED_FIRST = dict(strips=50, ES=520, EB=610, EE_minus=601, EE_plus=646, RPC=790, CSC=831, HBHE=1100, HF=1118, pixels=1200,
                 layer1=1354, layer2=1360, DT=1369, uGMT=1402, uGT=1404, GEM=1467)
FED_RANGES = dict(strips=(50, 489), ES=(520, 575), ECAL=(601, 654), RPC=(790, 792), CSC=(831, 869), HCAL=(1100, 1123), pixels=(1200, 1349),
                  trigger=(1354, 1404), DT=(1369, 1371), GEM=(1467, 1478))
SYSTEMS = ["strips", "pixels", "HCAL", "ES", "CSC", "ECAL", "trigger", "DT", "RPC", "GEM"]
SYSTEM_NAME = dict(strips="strip tracker", pixels="pixel tracker", HCAL="HCAL (HB, HE, HF)", ES="ECAL preshower", CSC="CSC", ECAL="ECAL",
                   trigger="Level-1 trigger", DT="DT", RPC="RPC", GEM="GEM")


def system_of(fed: int) -> str:
    for name in ("DT", "strips", "ES", "ECAL", "RPC", "CSC", "HCAL", "pixels", "GEM", "trigger"):
        lo, hi = FED_RANGES[name]
        if lo <= fed <= hi:
            return name
    return "other"


# ------------------------------------------------------------------------------------------ pixels
# EventFilter/SiPixelRawToDigi/src/PixelDataFormatter.cc (phase 1): one word of 32 bits per pixel above threshold
PIX_WORD = dict(link=(26, 6), roc=(21, 5), dcol=(16, 5), pxid=(8, 8), adc=(0, 8))
PIX_ROC = (80, 52)                   # rows (100 um, along r-phi) and columns (150 um) of one readout chip
PIX_ROCS, PIX_ROCS_PER_LINK, PIX_LINKS_PER_FED = 1856 * 16, 16, 18      # 1 856 modules of 16 chips; [ours] 18 modules per FED: 104 FEDs (CMS: 108)

# ------------------------------------------------------------------------------------------ strips
# EventFilter/SiStripRawToDigi: FedReadoutMode ZERO_SUPPRESSED; a FED channel is one pair of APV25 chips, 256 strips
STRIP_CHANNEL = 256
STRIP_CHANNELS_PER_FED = 96          # 8 front-end units of 12 channels
STRIP_FE_UNITS, STRIP_FE_HEADER = 8, 16                                  # the "full debug" header: 16 bytes per front-end unit
STRIP_SPECIAL_HEADER = 8             # the tracker special header
STRIP_CHANNEL_HEADER = 7             # length (2 bytes), packet code (1), the median of each of the two chips (2 + 2)
STRIP_PACKET_CODE = 0xEA             # zero suppressed
STRIP_CLUSTER_HEADER = 2             # address of the first strip, number of strips; then one byte per strip

# ------------------------------------------------------------------------------------------ ECAL
# EventFilter/EcalDigiToRaw (the data concentrator card, DCC): words of 64 bits made of fields of 16
ECAL_DCC_HEADER = 8                  # words after the common header
ECAL_SAMPLE = dict(adc=(0, 12), gain=(12, 2))                            # one of the ten samples of a crystal
ECAL_CRYSTAL_WORDS = 3               # strip and crystal number, ten samples, one field of padding: 12 x 16 bits
ECAL_TP = dict(et=(0, 8), fine_grain=(8, 1), flag=(9, 3))               # a trigger primitive as the DCC stores it
ECAL_SR_FULL, ECAL_SR_ZS = 3, 1      # the selective-readout flag of a tower: read in full, zero suppressed
ECAL_EB_FEDS, ECAL_EE_FEDS = 36, 18  # one per supermodule (17 x 4 towers); nine sectors of 40 degrees per endcap

# ------------------------------------------------------------------------------------------ preshower
ES_FEDS = 40                         # [ours] four planes x ten slices
ES_SLICE = 148                       # strips of 1.9 mm across one slice
ES_DCC_HEADER = 6

# ------------------------------------------------------------------------------------------ HCAL
# EventFilter/HcalRawToDigi (uHTR in a uTCA crate behind an AMC13): words of 16 bits
HCAL_FLAVOR = dict(QIE11=1, QIE10=2, TP=4, PAD=7)
HCAL_UHTR_HEADER, HCAL_UHTR_TRAILER = 8, 2                              # words of 16 bits
HCAL_SLOTS = 12                      # uHTR boards per crate
HCAL_HBHE_FEDS, HCAL_HF_FEDS = 18, 6

# ------------------------------------------------------------------------------------------ muons [ours in the details]
CSC_CFEB_STRIPS, CSC_CFEB_LAYERS = 16, 6                                # a cathode front-end board: 16 strips of each of the 6 layers
CSC_CFEB_CONTROL = 4                 # words after the 96 samples of one time bin
CSC_DMB_HEADER = CSC_DMB_TRAILER = 8                                     # words of 16 bits around one chamber
CSC_DDU_HEADER = CSC_DDU_TRAILER = 3                                     # words of 64 bits around the chambers of one FED
GEM_VFAT_WORDS = 3                   # a VFAT3 chip: a header and 128 strips, one bit each

OURS = ["the cabling: which channel goes to which FED, link and chip is a table of the conditions database (SiPixelFedCablingMap, SiStripFedCabling, "
        "EcalMappingElectronics, HcalElectronicsMap); ours numbers the channels in the order of their position, so the bytes are right in number and not in address",
        "strips: no padding between front-end units; the medians of the two chips are written as zero (the common mode is not simulated)",
        "ECAL: the header, trigger and selective-readout blocks of a DCC have the right kind of content and our own length",
        "preshower: one word of 64 bits per strip with three samples of 16 bits; the 153 noise strips, which chapter 11 counts without an address, get a free address",
        "HCAL: no time (TDC) in our frames; ten samples per HB and HE frame and three per HF frame, as chapter 11 made them",
        "muons: the front-end boards of the CSC write their 16 strips x 6 layers x 8 samples as the real ones do; the wires, the drift tubes and the RPC are one word of 32 bits per digi;"
        " a chamber is read if the pocket trigger of chapter 12 has a stub in it (one condition for strips and wires)",
        "Level-1 record: the towers, the jets and sums, the muon candidates and the 512 bits of the global trigger, in words of our own layout"]


def main():
    print("release_FED: the readout after the accept and the raw event")
    print(f"  strips: written above {rd.STRIP_HIGH:.0f} sigma, or above {rd.STRIP_LOW:.0f} sigma with a neighbour above {rd.STRIP_LOW:.0f}")
    print(f"  ECAL: towers flagged at {rd.ECAL_TT_MID:.0f} and {rd.ECAL_TT_HIGH:.0f} GeV; elsewhere six weights {rd.ECAL_ZS_W.tolist()} on samples {rd.ECAL_ZS_FIRST + 1}..{rd.ECAL_ZS_FIRST + 6},"
          f" threshold {rd.ECAL_ZS_ADC['EB']} (EB), {rd.ECAL_ZS_ADC['EE']} (EE) counts")
    print(f"  preshower: second sample {rd.ES_THR_ADC:.0f} counts above the pedestal; HB, HE: level {rd.HCAL_ZS['HB']}, {rd.HCAL_ZS['HE']} codes on average")
    print(f"  muons: CSC strips if a stub in bx {CSC_PRETRIGGER_BX}, wires {CSC_ALCT_BX}; GEM bx {GEM_BX}; RPC bx {RPC_BX}; DT all")
    print(f"  words: pixel 32 bits {PIX_WORD}; strip cluster {STRIP_CLUSTER_HEADER} bytes + 1 per strip; crystal {ECAL_CRYSTAL_WORDS} x 64 bits; HCAL sample 16 bits")
    print(f"  FEDs: " + ", ".join(f"{k} {a}-{b}" for k, (a, b) in FED_RANGES.items()))
    for o in OURS:
        print("  [ours]", o)


if __name__ == "__main__":
    main()
