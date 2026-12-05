#!/usr/bin/env python3
"""The numbers and the pulse shapes of the CMSSW digitisers, in one place.

Nothing is computed for an event here. This file holds what the DIGI step of CMSSW_15_0_5 is configured with, so that
standalone_DIGI.py can be read as physics. Every constant names its source. There are three kinds:

  [python]   a parameter of the release, public on https://github.com/cms-sw/cmssw (tag CMSSW_15_0_5);
  [payload]  a number the release reads from the conditions database of 2025 (global tag
             150X_mcRun3_2025_realistic_v1). The database is not public; the values are the averages that the
             CMSSW companion of this stop printed with conddb (JitJetSW, chapter_11_DIGI.md, sections 4.3-4.11);
  [ours]     a choice of this script, where neither of the two is at hand. They are listed in OURS.

  python3 release_DIGI.py          # prints the shapes at the sampling times and the filter responses

Dependencies: numpy.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BX_NS = 25.0
C_CM_NS = 29.9792458
B_TESLA = 3.8

# ----------------------------------------------------------------------------------------------- silicon, both trackers
EV_PER_PAIR = 3.61            # [python] GeVperElectron = 3.61e-9, pixel and strip digitisers
# ----------------------------------------------------------------------------------------------- pixels
# [python] SimGeneral/MixingModule/python/SiPixelSimParameters_cfi.py with the Run-3 modifiers
PIX_THICK = 0.0285            # cm, SensorThick of pixbarladder.xml
PIX_PITCH = (0.0100, 0.0150)  # cm: 100 um along the drift (r-phi), 150 um along the beam (barrel) or the radius (disks)
PIX_THR = {"L1": 2000.0, "BPix": 1600.0, "FPix": 1600.0}       # ThresholdInElectrons
PIX_THR_SMEAR = {"L1": 245.0, "BPix": 245.0, "FPix": 210.0}    # ThresholdSmearing
PIX_NOISE = 175.0             # NoiseInElectrons, per pixel
PIX_TOF = (-12.5, 12.5)       # TofLowerCut, TofUpperCut [ns]
PIX_SIGMA0, PIX_DIST300 = 0.00037, 0.0300                      # diffusion: 3.7 um after 300 um of drift
PIX_VCAL = {"L1": (50.0, -670.0), "BPix": (47.0, -60.0), "FPix": (47.0, -60.0)}   # electrons per VCAL, offset
PIX_RESP = (0.00171, 0.711, 203.0, 148.0)                      # BPix_SignalResponse_p0..p3, used for FPix too
PIX_ADC_MAX = 255
# [payload] SiPixelLorentzAngleSim_phase1_EoR3_HV800_Tr2000: tan(Lorentz angle) per tesla
PIX_TANLA = {1: 0.0358, 2: 0.0542, 3: 0.0709, 4: 0.0709, "FPix": 0.0639}
FPIX_TILT = math.radians(20.0)                                  # the blades of the disks are turned like a turbine

# ----------------------------------------------------------------------------------------------- strips
# [python] SimGeneral/MixingModule/python/SiStripSimParameters_cfi.py, deconvolution mode, Run-2/3 couplings
STRIP_E_PER_ADC = 247.0       # electronPerAdcDec
STRIP_TOF_CUT = 50.0          # TOFCutForDeconvolution [ns]
STRIP_COUPLING = {"TIB": (0.8361, 0.0703, 0.0117), "TID": (0.8571, 0.0608, 0.0106),     # RunIIDecIB1, RunIIDecW1a
                  "TOB": (0.7461, 0.0996, 0.0273), "TEC": (0.7997, 0.0770, 0.0231)}     # RunIIDecOB1, RunIIDecW5
STRIP_CMN = {"TIB": 5.92, "TID": 3.08, "TOB": 1.08, "TEC": 2.44}                        # cmnRMS* [ADC]; removed by the FED, not simulated
# [payload] SiStripThreshold_Ideal_31X_v2: 5 and 2 times the noise of the strip (FedAlgorithm 4)
STRIP_HIGH, STRIP_LOW = 5.0, 2.0
# the detector itself (CMS, JINST 3 S08004): strips, their pitch and length, the active thickness
STRIP_N = {"TIB": 1787904, "TID": 565248, "TOB": 3096576, "TEC": 3866624}
STRIP_PITCH = {("TIB", 1): 0.0080, ("TIB", 2): 0.0080, ("TIB", 3): 0.0120, ("TIB", 4): 0.0120,
               ("TOB", 1): 0.0183, ("TOB", 2): 0.0183, ("TOB", 3): 0.0183, ("TOB", 4): 0.0183, ("TOB", 5): 0.0122, ("TOB", 6): 0.0122,
               "TID": 0.0110, "TEC": 0.0140}
STRIP_LENGTH = {"TIB": 11.7, "TID": 10.0, "TOB": 18.3, "TEC": 15.0}                     # cm
STRIP_THICK = {"TIB": 0.0290, "TID": 0.0290, "TOB": 0.0470, "TEC_in": 0.0290, "TEC_out": 0.0470}   # cm; TEC: thin inside r = 60 cm
STRIP_TANLA = {"TIB": 0.07, "TID": 0.0, "TOB": 0.09, "TEC": 0.0}                         # tan(Lorentz angle) at 3.8 T; disks: E parallel to B
# [ours] the noise of a strip in electrons, a + b x length: the constants of the release's fake-conditions source
STRIP_NOISE_E = (630.0, 51.0)

# ----------------------------------------------------------------------------------------------- ECAL
# [python] SimCalorimetry/EcalSimProducers: ecalSimParameterMap_cff.py, ecalDigiParameters_cff.py; EcalCoder.cc
ECAL_PE_GEV = {"EB": 2250.0, "EE": 1800.0}                      # simHitToPhotoelectrons
ECAL_LSB = {"EB": 1668.3 / (4095 * 12), "EE": 2859.9 / (4095 * 12)}   # GeV per count at gain 12: 0.03395, 0.0582
ECAL_GAINS = (12.0, 6.0, 1.0)                                   # gainId 1, 2, 3 of a sample (EcalMGPASample: bits 12-13; the count is bits 0-11)
ECAL_ADC_SWITCH, ECAL_ADC_MAX = 4079, 4095                      # EcalCoder.h: ADCGAINSWITCH for gains 12 and 6, MAXADC for gain 1
ECAL_GAIN_HOLD = 5                                              # EcalCoder::encode: after a switch the lower gain is held for five more samples
ECAL_PEDESTAL = 200.0
ECAL_CONSTANT = 0.003                                           # ConstantTerm
ECAL_CORR = {"EB": (1.00000, 0.71073, 0.55721, 0.46089, 0.40449, 0.35931, 0.33924, 0.32439, 0.31581, 0.30481),
             "EE": (1.00000, 0.71373, 0.44825, 0.30152, 0.21609, 0.14786, 0.11772, 0.10165, 0.09465, 0.08098)}
ECAL_SOI = 5                                                    # binOfMaximum = 6: the sixth of ten samples, index 5
# [payload] EcalPedestals_2025: width of a sample at gain 12 [ADC]
ECAL_NOISE = {"EB": 3.31, "EE": 1.98}
# [payload] EcalLaserAPDPNRatios_2025: the light a crystal still gives, average per range of |eta|
ECAL_LIGHT = ((1.479, 0.755), (2.0, 0.544), (2.5, 0.218), (9.9, 0.013))
# [payload] EcalTPGWeightIdMap_2018_mc (group 0) on samples 3-7; EcalSRSettings_2024_EBZS9.5_EEZS6.0 on samples 2-7
ECAL_TP_W = np.array([-36, -35, 16, 31, 24]) / 64.0
ECAL_TP_FIRST = 2                                               # index of the first sample the weights act on
ECAL_ZS_W = np.array([-0.374, -0.374, -0.3629, 0.2721, 0.4681, 0.3707])
ECAL_ZS_FIRST = 1
ECAL_ZS_ADC = {"EB": 9.5, "EE": 6.0}                            # 0.3325 and 0.36 GeV in the 35 / 60 MeV units of the readout
ECAL_TP_LSB = 0.5                                               # GeV of transverse energy per count of a primitive
ECAL_TT_MID, ECAL_TT_HIGH = 2.0, 4.0                            # EcalTPGPhysicsConst_2025: flags at 2 and 4 GeV
# preshower [python] ESShape.cc, ESElectronicsSimFast; [payload] ESThresholds_LG_V03_mc: 6 counts on sample 2
ES_MIP_GEV = 81.08e-6
ES_MIP_ADC = 9.0              # low gain
ES_PEDESTAL = 1000.0
ES_THR_ADC = 6.0
ES_TIMES = (-5.0, 20.0, 45.0)
ES_NOISE = 2.0                # [ours] ADC counts: gives the 190 noise strips per event of the companion

# ----------------------------------------------------------------------------------------------- HCAL
# [python] SimCalorimetry/HcalSimProducers/python/hcalSimParameters_cfi.py (Run-3), HcalSiPMHitResponse.cc,
#          CalibCalorimetry/HcalPlugins/python/Hcal_Conditions_forGlobalTag_cff.py (hbUpgrade, heUpgrade, hfUpgrade)
HB_SF = np.array([125.44, 125.54, 125.32, 125.13, 124.46, 125.01, 125.22, 125.48, 124.45, 125.90, 125.83, 127.01, 126.82, 129.73, 131.83, 143.52])
HE_SF = np.array([210.55, 197.93, 186.12, 189.64, 189.63, 190.28, 189.61, 189.60, 190.12, 191.22, 190.90, 193.06, 188.42, 188.42])   # rings 16-29
HCAL_PE_GEV = 40.0            # photoelectrons per GeV of shower energy: gain 0.0006252 GeV/fC at 40 fC per photoelectron
HCAL_FC_PE = 40.0             # photoelectronsToAnalog [fC]
HCAL_XTALK = {"HB": 0.17, "HE": 0.17}                           # SiPMCharacteristics.crosstalk (Hamamatsu, 27370 pixels)
HCAL_SIPM_PIX = 27370
HCAL_PED_FC, HCAL_PED_WIDTH = 17.3, 1.5                         # pedestal and its width [fC]
QIE11_LSB = 3.1 * 6.0         # fC of the first step: 3.1 fC with a shunt factor 6 (qieSlope = 1 / (3.1 x 6))
HCAL_SOI = 5                  # binOfMaximum = 6 of 10 time slices
HCAL_PHASE = 6.0              # timePhase [ns]: the light starts 6 ns before the slice of interest opens
# [payload] HcalSiPMParameters_2025_MOY: dark current [uA]; HcalZSThresholds_2025_MOY: level on the slice of interest [code]
HCAL_DARK_UA = {"HB": 14.9, "HE": 2.69}
HCAL_ZS = {"HB": 25.4, "HE": 9.0}
# forward calorimeter: photomultipliers, QIE10
HF_FC_PE = (2.79, 1.843)      # long, short fibres [fC per photoelectron]
HF_PED_FC, HF_PED_WIDTH = 14.9, 2.97                            # [payload] HF pedestal and width
QIE10_LSB = 3.1
HF_SOI, HF_NTS = 1, 3
HF_FRACTIONS = (0.012, 0.848, 0.140)                            # [ours] share of a pulse in the three slices, from the companion's frame

# ----------------------------------------------------------------------------------------------- trigger primitives
# The grid of the calorimeter trigger: towers |ieta| = 1..28 (barrel and endcaps, 72 in phi) and 30..41 (HF).
TT_ETA = np.array([0.087 * i for i in range(21)] + [1.830, 1.930, 2.043, 2.172, 2.322, 2.500, 2.650, 3.000])     # edges of |ieta| = 1..28
DISPLAY_ECAL_ADC, DISPLAY_HCAL_ADC = 15.0, 20.0                # [ours, as the companion] the cut of a display: no cut of the detector
TP_LSB, TP_MAX = 0.5, 255                                       # 8 bits of 0.5 GeV of transverse energy: at most 127.5 GeV
# ECAL [python] SimCalorimetry/EcalTrigPrimAlgos (the FENIX chips): a sample below the pedestal is set to zero
# (EcalFenixLinearizer), the five crystals of a strip are added, the five weights ECAL_TP_W are applied to the strip
# (EcalFenixAmplitudeFilter: a negative result is set to zero), a peak finder keeps the result only where it is larger
# than both neighbours (EcalFenixPeakFinder, both strict), the five strips of a tower are added (EcalFenixEtTot) and a
# table gives the 8 bits and the flag of the tower (EcalFenixTcpFormatEB). The word of a primitive
# (EcalTriggerPrimitiveSample): bits 0-7 the transverse energy, bit 8 the fine grain, bits 9-11 the flag.
ECAL_STRIP = 5
# [ours] the table of a crystal (EcalTPGLinearizationConst, EcalTPGPedestals) is in the database and not at hand. Two
# numbers stand for it, chosen so that an event without particles sends the primitives the companion counted (one
# tower in nine, 467 of 4032 with 280 GeV; we get 454 with 259 GeV): the baseline sits 20 counts below the pedestal
# (at the pedestal half of the noise would be cut and one tower in two hundred would send one), and the light a
# crystal has lost is given back down to one tenth (below, at |eta| > 2.5, the noise would be multiplied by up to 150).
ECAL_TP_BASE = 20.0           # counts between the baseline of the table and the pedestal
ECAL_TP_LIGHT_MIN = 0.1       # the smallest light yield the table corrects for
# HCAL [python] SimCalorimetry/HcalTrigPrimAlgos/src/HcalTriggerPrimitiveAlgo.cc, CalibCalorimetry/CaloTPG: every
# channel is linearised to transverse energy in steps of 1/16 GeV on 10 bits (negative: zero), the depths of a tower
# are added, and the primitive of a crossing is its slice minus a fraction of the slice before, negative set to zero
# ("PFA1 prime": ((S << 8) - S_before x weight) / 256). The result is divided by 8: steps of 0.5 GeV, 8 bits.
# [payload] HcalTPChannelParameters_2024_v2.0_mc (companion): weight 120 for |ieta| <= 20, 110 beyond.
HCAL_TP_LIN_LSB, HCAL_TP_LIN_MAX = 1.0 / 16.0, 0x3FF
HCAL_TP_WEIGHT = (120, 110)
HCAL_TP_IETA_SPLIT = 20
# HF [python]: the long and the short fibres of a tower added, slice by slice, no filter and no peak finder; two
# crossings are kept per primitive (numberOfSamplesHF = 2: the one before and ours); towers |ieta| = 30..41
HF_TP_SLICES = 2

# ----------------------------------------------------------------------------------------------- muon chambers
# DT [python] SimMuon/DTDigitizer/python/muonDTDigis_cfi.py, DataFormats/DTDigi
DT_CELL = 4.2                 # cm: width of a drift cell, the wire in its middle (CMS, JINST 3 S08004)
DT_VDRIFT = 0.0055            # cm/ns, IdealModelConstantDriftVelocity: 2.1 cm in 380 ns
DT_SMEAR = 2.4                # ns, Smearing
DT_DEAD = 150.0               # ns, deadTime of a wire
DT_OFFSET = 500.0             # ns, offset of DTDigiSyncTOFCorr: added after the time of light is taken off
DT_TDC_NS = 25.0 / 32.0       # one TDC count
DT_VPROP = 24.4               # cm/ns, vPropWire: the signal runs along the wire to the front end
# CSC [python] SimMuon/CSCDigitizer/python/muonCSCDigis_cfi.py, CSCStripElectronicsSim.cc, CSCWireElectronicsSim.cc
CSC_SCA_BINS, CSC_SCA_NS, CSC_SCA_PEAK = 8, 50.0, 5            # eight samples 50 ns apart, the peak in the fifth (scaPeakBin = 5: index 4)
CSC_SHAPING = 100.0           # ns, shapingTime of the strip amplifier
CSC_PEDESTAL, CSC_PED_SIGMA = 600.0, 1.5                        # counts
CSC_GAIN = 2.0                # counts per fC
CSC_ADC_MAX = 4095            # 12 bits
CSC_WINDOW = (-250.0, 500.0)  # signalStartTime, signalStopTime of the strips [ns]
CSC_BOARD = 16                # strips of one front-end board: read together (CSCStripElectronicsSim::channelsToRead)
CSC_WIRE_BX0, CSC_WIRE_NS, CSC_WIRE_BINS = 8, 25.0, 16         # timeBitForBxZero of the wires; a word of 16 time bins
CSC_WIRE_WINDOW = (-200.0, 300.0)
CSC_GAP = 0.475               # cm: distance from the wires to the strips, half the gas gap
CSC_GATTI_K3 = 0.33           # Gatti-Mathieson constant for this geometry
# RPC [python] SimMuon/RPCDigitizer/python/muonRPCDigis_cfi.py (RPCSimAsymmetricCls)
RPC_EFF, RPC_CLS, RPC_TIME_RES, RPC_NBX = 0.95, 1.5, 2.5, 9     # averageEfficiency, averageClusterSize, timeResolution [ns], Nbxing
# GEM [python] SimMuon/GEMDigitizer/plugins/GEMDigiProducer.cc
GEM_EFF, GEM_TIME_RES = 0.98, 10.0                              # averageEfficiency, timeResolution [ns]
GEM_STRIPS, GEM_CHAMBER_DEG = 384, 10.0                         # strips of one chamber in azimuth
# [ours] what the release reads from its geometry or its database
CSC_FC_PER_KEV = 40.0         # fC induced on the strips of a layer per keV lost in its gas (gas gain and collected fraction in one number)
CSC_STRIPS, CSC_WIRE_CM = 80, 5.0                               # strips per chamber in azimuth; width of a wire group
RPC_STRIP_CM = 2.5
DT_LAYER_CM, DT_WHEEL_CM = 1.3, 268.0                           # height of a drift cell; distance between the centres of two wheels
RPC_NOISE_PER_EVENT = 8.0     # noise strips of the release's model per event (companion)

OURS = ["STRIP_NOISE_E: the strip noise 630 e + 51 e/cm x length (the release's fake-conditions source; the payload is per strip)",
        "ES_NOISE: 2 ADC counts, chosen to give the companion's 190 noise strips per event",
        "HF_FRACTIONS: the time profile of an HF pulse, read off the frame 2 / 122 / 20 of the companion",
        "ECAL_LIGHT, HCAL_DARK_UA, HCAL_ZS, ECAL_NOISE: averages over channels where the database has one value per channel",
        "the tracker channels are cut on ideal cylinders and disks (standalone_DIGI.py), not on the 1856 + 15148 modules",
        "CSC_FC_PER_KEV: 40 fC on the strips of a layer per keV lost in the gas (the release simulates the avalanche; its gains are in the database)",
        "CSC_STRIPS, CSC_WIRE_CM, RPC_STRIP_CM: 80 strips per chamber, wire groups of 5 cm, RPC strips of 2.5 cm (the release reads each chamber from the geometry)",
        "RPC_NOISE_PER_EVENT: 8 noise strips per event, the number the companion counted",
        "DT: every cell is cut as a cell that measures the azimuth, on a grid of 4.2 cm x 1.3 cm in each of the twelve sectors (no half-cell stagger, no z cells)",
        "ECAL_TP_BASE, ECAL_TP_LIGHT_MIN: the linearisation table of the ECAL primitives, two numbers fixed on the companion's count of noise primitives",
        "the endcap ECAL has no cabling map here: its trigger towers are cut in (eta, phi), its strips are five crystals of a tower in order of azimuth"]


# ----------------------------------------------------------------------------------------------- pulse shapes
_S = None


def _tables():
    global _S
    if _S is None:
        _S = dict(np.load(HERE / "release_shapes_DIGI.npz"))
    return _S


def ecal_shape(det: str, t):
    """The ECAL pulse of the release (EBShape.cc, EEShape.cc), value at time t [ns] after its peak; peak = 1 in the barrel."""
    a = _tables()["eb" if det == "EB" else "ee"]
    x = np.asarray(t, dtype=float) + float(a.argmax())
    return np.interp(x, np.arange(len(a)), a, left=0.0, right=0.0)


def ecal_alpha_beta(t, alpha=1.138, beta=1.655 * 25.0):
    """The textbook form of the same pulse: (1 + t / (alpha beta))^alpha exp(-t / beta), t after the peak [ns]."""
    x = 1.0 + np.asarray(t, dtype=float) / (alpha * beta)
    return np.where(x > 0, np.power(np.maximum(x, 1e-12), alpha) * np.exp(-np.asarray(t, dtype=float) / beta), 0.0)


def apv_deco(t):
    """The APV25 pulse in deconvolution mode (APVShapeDeco_320.txt), value at time t [ns] after its peak."""
    a = _tables()["apv"]
    x = (np.asarray(t, dtype=float) + 50.0) / 0.1
    return np.interp(x, np.arange(len(a)), a, left=0.0, right=0.0)


def apv_peak(t, tau=50.0):
    """The CR-RC pulse of the APV25 in peak mode, (t/tau) exp(1 - t/tau), t after the START of the pulse [ns]."""
    t = np.asarray(t, dtype=float)
    return np.where(t > 0, t / tau * np.exp(1.0 - t / tau), 0.0)


def apv_deco_formula(t, tau=50.0, dt=25.0):
    """Deconvolution with three weights (Gadomski et al.): w1 p(t) + w2 p(t - dt) + w3 p(t - 2 dt), t after the peak."""
    x = dt / tau
    w = np.array([math.exp(x - 1.0) / x, -2.0 * math.exp(-1.0) / x, math.exp(-x - 1.0) / x])
    t0 = np.asarray(t, dtype=float) + dt
    return w[0] * apv_peak(t0, tau) + w[1] * apv_peak(t0 - dt, tau) + w[2] * apv_peak(t0 - 2 * dt, tau)


def _landau(lam):
    """The Landau density phi(lambda) of TMath::Landau, by direct integration."""
    lam = np.atleast_1d(np.asarray(lam, dtype=float))
    u = np.linspace(1e-6, 60.0, 24001)
    f = np.exp(-u[None, :] * np.log(u[None, :]) - lam[:, None] * u[None, :]) * np.sin(math.pi * u[None, :])
    return np.trapz(f, u, axis=1) / math.pi


def _lognormal(t, sigma, theta, m):
    x = np.maximum(t - theta, 1e-12)
    return np.where(t > theta, np.exp(-np.log(x / m) ** 2 / (2 * sigma * sigma)) / (x * sigma * math.sqrt(2 * math.pi)), 0.0)


def sipm_pulse(t):
    """The electrical pulse of one fired SiPM pixel (HcalPulseShapes::analyticPulseShapeSiPMHE), t in ns."""
    t = np.asarray(t, dtype=float)
    return 5.204 / 6.94419 * _lognormal(t, 0.5387, -0.3976, 4.428) + 1.855 / 6.94419 * _lognormal(t, 0.8132, 7.025, 12.29)


def y11_time(t):
    """When the light of a tile arrives: scintillator and wavelength-shifting fibre (HcalPulseShapes::Y11206), t in ns."""
    t = np.asarray(t, dtype=float)
    s = np.maximum(t - 7.2, 0.0)
    fit = 0.104204 * (1.0 - np.exp(-s / 0.44064)) * np.exp(-s / 10.0186)
    cor = 0.0809882 * _landau(s / 20.0).reshape(s.shape)
    return np.where(t > 7.2, np.maximum(0.89 * fit + 0.11 * cor, 0.0), 0.0)


_H = {}


def hcal_shape(dt=0.5, n=500):
    """Shape 206 of the release: the convolution of the two functions above, normalised to unit area; (t, f)."""
    if "s" not in _H:
        t = np.arange(n) * dt
        f = np.convolve(sipm_pulse(t), y11_time(t))[:n]
        _H["s"] = (t, f / f.sum())
    return _H["s"]


def hcal_slice_fractions(jitter=0.0, nts=10, soi=HCAL_SOI, phase=HCAL_PHASE):
    """Share of the charge of a hit in each time slice: the light starts `phase` ns before the slice of interest
    opens, and `jitter` ns later if the hit is late (CaloHitResponse: tzero = timePhase - jitter - 25 (binOfMaximum - 1))."""
    t, f = hcal_shape()
    c = np.concatenate([[0.0], np.cumsum(f)])
    edges = (np.arange(nts + 1) - soi) * BX_NS + phase            # time after the start of the pulse at the slice edges
    jitter = np.atleast_1d(np.asarray(jitter, dtype=float))
    e = edges[None, :] - jitter[:, None]
    cum = np.interp(e, np.concatenate([t, [t[-1] + t[1]]]), c, left=0.0, right=1.0)
    return np.diff(cum, axis=1)


def hf_shape():
    """The pulse of an HF photomultiplier (HcalPulseShapes::computeHFShape), 25 values 1 ns apart, unit area."""
    j = np.arange(25.0)
    r = j - 4.3
    r = r / np.where(r < 0, 1.355, 1.355 * 2.327)
    v = np.where(r < 0.7956, np.exp(-0.5 * r * r), np.exp(0.5 * 0.7956 ** 2 - 0.7956 * r))
    return v / v.sum()


def es_shape(t):
    """The pulse of a preshower strip (ESShape.cc), t in ns after its start; 1 at the peak, 24.7 ns."""
    t = np.asarray(t, dtype=float)
    wc, n = 0.07291, 1.798
    x = np.maximum(t, 1e-9)
    return np.where(t > 1e-5, np.power(wc / n * x, n) * np.exp(n - wc * x), 0.0)


# ----------------------------------------------------------------------------------------------- codes
def pixel_adc(q, key="BPix"):
    """Charge [electrons] to the 8-bit count of a pixel (SiPixelDigitizerAlgorithm::missCalibrate)."""
    per, off = PIX_VCAL[key]
    p0, p1, p2, p3 = PIX_RESP
    v = (np.asarray(q, dtype=float) - off) / per
    return np.clip(np.floor(p3 + p2 * np.tanh(p0 * v - p1)), 0, PIX_ADC_MAX).astype(np.int32)


def strip_adc(q_adc):
    """The 8-bit word of the FED: 0..253 as they are, 254 for 254..1022, 255 above."""
    a = np.floor(np.asarray(q_adc, dtype=float) + 0.5)
    return np.where(a > 1022, 255, np.where(a > 253, 254, np.maximum(a, 0))).astype(np.int32)


def _qie_edges(lsb):
    """Edges [fC] of the 4 x 64 codes of a QIE10 / QIE11, shape (4, 65): four ranges of 64 codes; in a range 16 steps of
    one unit, 20 of two, 21 of four and 7 of eight; the unit grows by 8 from range to range, and a range starts where
    the fourth-last code of the previous one starts, so that the ranges overlap (CondFormats/HcalObjects/src/HcalQIEShape.cc)."""
    w = np.concatenate([np.full(16, 1.0), np.full(20, 2.0), np.full(21, 4.0), np.full(7, 8.0)])
    e = np.zeros((4, 65))
    e[0, 1:] = np.cumsum(w)
    scale = 1.0
    for r in range(1, 4):
        scale *= 8.0
        e[r, 0] = e[r - 1, 61]
        e[r, 1:] = e[r, 0] + np.cumsum(w) * scale
    return e * lsb


QIE11_EDGES = _qie_edges(QIE11_LSB)
QIE10_EDGES = _qie_edges(QIE10_LSB)


def qie_code(fc, edges=QIE11_EDGES):
    """Charge to code: the chip uses the lowest range the charge still fits in, and the step of that range."""
    fc = np.asarray(fc, dtype=float)
    code = np.full(fc.shape, 255, dtype=np.int32)
    done = np.zeros(fc.shape, dtype=bool)
    for r in range(4):
        here = ~done & (fc < edges[r, 64])
        i = np.clip(np.searchsorted(edges[r], fc, side="right") - 1, 0, 63)
        code = np.where(here, 64 * r + i, code)
        done |= here
    return code


def qie_low(code, edges=QIE11_EDGES):
    c = np.asarray(code, dtype=np.int64)
    return edges[c // 64, c % 64]


def qie_step(code, edges=QIE11_EDGES):
    c = np.asarray(code, dtype=np.int64)
    return edges[c // 64, c % 64 + 1] - edges[c // 64, c % 64]


def qie_charge(code, edges=QIE11_EDGES):
    """The charge a code stands for: the centre of its step."""
    return qie_low(code, edges) + 0.5 * qie_step(code, edges)


def ecal_light(abs_eta):
    """Fraction of its light a crystal still gives in the 2025 conditions."""
    ae = np.asarray(abs_eta, dtype=float)
    out = np.full(ae.shape, ECAL_LIGHT[-1][1])
    for hi, v in reversed(ECAL_LIGHT):
        out = np.where(ae < hi, v, out)
    return out


def ecal_noise_cholesky(det):
    c = np.array(ECAL_CORR[det])
    n = len(c)
    m = np.array([[c[abs(i - j)] for j in range(n)] for i in range(n)])
    return np.linalg.cholesky(m), m


def filter_response(weights, first, det="EB", bxs=range(-12, 4)):
    """Response of a sum-to-zero filter on the ten samples to a unit pulse of bunch crossing bx, relative to bx 0."""
    s = np.arange(10)
    out = {}
    for b in bxs:
        samples = ecal_shape(det, (s - ECAL_SOI) * BX_NS - BX_NS * b)
        out[b] = float(np.dot(weights, samples[first:first + len(weights)]))
    r0 = out[0]
    return {b: v / r0 for b, v in out.items()}, r0


def bits(value, n: int) -> str:
    """A whole number as the n bits the electronics store, most significant bit first."""
    return format(int(value) & ((1 << n) - 1), f"0{n}b")


def ecal_word(adc, gain_id) -> str:
    """One sample of a crystal as its 14 bits (EcalMGPASample): two for the gain, twelve for the count."""
    return bits(gain_id, 2) + " " + bits(adc, 12)


def qie11_word(code) -> str:
    """One code of the QIE11 as its 8 bits: two for the range, six for the step."""
    return bits(int(code) >> 6, 2) + " " + bits(int(code) & 63, 6)


def tt_index(abs_eta):
    """Trigger tower |ieta| = 1..28 of a pseudorapidity (0 outside)."""
    i = np.searchsorted(TT_ETA, np.asarray(abs_eta, dtype=float), side="right")
    return np.where((i >= 1) & (i <= 28), i, 0)


def csc_shape(t, tp=CSC_SHAPING):
    """The pulse of a CSC strip amplifier: a semi-Gaussian that peaks tp after the charge arrives; 1 at the peak."""
    x = np.maximum(np.asarray(t, dtype=float) / tp, 0.0)
    return x ** 4 * np.exp(4.0 * (1.0 - x))


def gatti_fraction(a, b, h=CSC_GAP, k3=CSC_GATTI_K3):
    """Share of the charge induced on a cathode between the distances a and b from the avalanche (Gatti-Mathieson):
    the integral of K1 (1 - tanh^2 K2 x/h) / (1 + K3 tanh^2 K2 x/h)."""
    k2 = math.pi / 2.0 * (1.0 - 0.5 * math.sqrt(k3))
    k1 = k2 * math.sqrt(k3) / (4.0 * math.atan(math.sqrt(k3)))
    f = lambda x: 2.0 * k1 / (k2 * math.sqrt(k3)) * np.arctan(math.sqrt(k3) * np.tanh(k2 * np.asarray(x, dtype=float) / h))
    return f(b) - f(a)


def main():
    s = np.arange(10)
    for det in ("EB", "EE"):
        print(f"{det} pulse at the ten sampling times:", " ".join(f"{v:.3f}" for v in ecal_shape(det, (s - ECAL_SOI) * BX_NS)))
        for name, w, first in (("trigger primitive", ECAL_TP_W, ECAL_TP_FIRST), ("zero suppression", ECAL_ZS_W, ECAL_ZS_FIRST)):
            r, r0 = filter_response(w, first, det)
            early = sum(v for b, v in r.items() if b < 0)
            late = sum(v for b, v in r.items() if b > 0)
            print(f"  {name:18s} in time {r0:.3f}; by bx:", " ".join(f"{b:+d}:{v:+.3f}" for b, v in r.items()))
            print(f"  {'':18s} early {early:+.3f}, late {late:+.3f}, a crowd equal in every crossing adds {1 + early + late:+.3f}")
    print("alpha-beta form at the sampling times:  ", " ".join(f"{v:.3f}" for v in ecal_alpha_beta((s - ECAL_SOI) * BX_NS)))
    print("APV deconvolution pulse at -25, 0, +25, +50 ns:", " ".join(f"{float(apv_deco(x)):+.3f}" for x in (-25, 0, 25, 50)))
    print("three-weight formula at -25, 0, +25, +50 ns:  ", " ".join(f"{float(apv_deco_formula(x)):+.3f}" for x in (-25, 0, 25, 50)))
    fr = hcal_slice_fractions(0.0)[0]
    print("HB/HE shape 206, share per time slice (slice of interest = 6th):", " ".join(f"{v:.3f}" for v in fr))
    print("  a hit of bx -1:", " ".join(f"{v:.3f}" for v in hcal_slice_fractions(-25.0)[0]))
    print("HF pulse, 1 ns bins:", " ".join(f"{v:.3f}" for v in hf_shape()[:12]))
    print("QIE11 low edges [fC] of codes 0, 16, 36, 57, 63, 67, 128, 192, 255:", " ".join(f"{float(qie_low(i)):.0f}" for i in (0, 16, 36, 57, 63, 67, 128, 192, 255)))
    print("QIE11 codes of 100, 1000, 3600, 3700, 1e4, 1e5, 1e6 fC:", qie_code([100, 1000, 3600, 3700, 1e4, 1e5, 1e6]))
    print("pixel ADC at 1600, 9600, 24000, 35600 electrons:", pixel_adc([1600, 9600, 24000, 35600]))
    print("the three rulers of a crystal (gain: GeV per count, GeV at full scale above the pedestal of 200):")
    for det in ("EB", "EE"):
        print(f"  {det}: " + "; ".join(f"x{g:g}: {1e3 * ECAL_LSB[det] * 12 / g:.0f} MeV, {((ECAL_ADC_SWITCH if g > 1 else ECAL_ADC_MAX) - ECAL_PEDESTAL) * ECAL_LSB[det] * 12 / g:.0f} GeV" for g in ECAL_GAINS))
    print("as bits: pixel count 92 =", bits(92, 8), "; crystal sample 294 at gain 12 =", ecal_word(294, 1), "; QIE11 code 81 =", qie11_word(81))
    print("Gatti: share of a CSC strip of 1 cm under the avalanche, and of each neighbour:", f"{float(gatti_fraction(-0.5, 0.5)):.3f}", f"{float(gatti_fraction(0.5, 1.5)):.3f}")
    print("HCAL primitive, slice of interest minus 120/256 of the slice before: a pulse of bx 0 gives", f"{hcal_slice_fractions(0.0)[0][HCAL_SOI]:.3f}",
          "of itself; of bx -1", f"{hcal_slice_fractions(-25.0)[0][HCAL_SOI] - 120 / 256 * hcal_slice_fractions(-25.0)[0][HCAL_SOI - 1]:+.3f}",
          "; of bx +1", f"{hcal_slice_fractions(25.0)[0][HCAL_SOI] - 120 / 256 * hcal_slice_fractions(25.0)[0][HCAL_SOI - 1]:+.3f}")


if __name__ == "__main__":
    main()
