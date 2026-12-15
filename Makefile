# Build JitJet.pdf with pdflatex + bibtex.
#   make           -> JitJet.pdf
#   make quick     -> single pdflatex pass (no bibliography refresh)
#   make cover     -> cover/cover.pdf, the TikZ front cover (first page of the book)
#   make cover-timeline -> cover/cover_timeline.pdf, the alternative timeline-cone cover
#   make cover-timeline-minimal -> cover/cover_timeline_minimal.pdf, the same cone without part labels
#   make cover-timeline-spiral -> cover/cover_timeline_spiral.pdf, the upright cone with the spiral road of the tour
#   make cover-video -> cover/animate_cover_timeline.mp4, the narrated trailer of the cover
#   make cover-video-short -> cover/animate_short_cover_timeline.mp4, the narrated cone-growth trailer (~80 s)
#   make trailer-part1 -> example/trailer/animate_trailer_part1_ch01_07.mp4, the narrated Part I trailer (~100 s)
#   make cover-youtube -> smpost/cover_photo_youtube.png, the 2560x1440 YouTube channel banner
#   make profile-youtube -> smpost/profile_photo_youtube.png, the 800x800 YouTube profile picture
#   make thumbnails-youtube -> smpost/thumbnail/{chapter,trailer}_*.png, the 1280x720 thumbnails of the videos
#   make figures   -> regenerate the figures made from example/ (needs matplotlib)
#   make pages     -> pages per chapter from the table of contents, against the budget of 25 +- 5 pages per stop
#   make clean     -> remove auxiliary files
#   make distclean -> also remove the PDF
#
# Short records and command snippets are typeset with the minted package, which
# calls pygmentize at build time; hence -shell-escape and a working `pygmentize`.
# The Python sources themselves are not printed: the book points to GitHub.
MAIN   := JitJet
TEX    := pdflatex -shell-escape -interaction=nonstopmode -halt-on-error
PYTHON ?= python3

COVER := cover/cover.pdf
# TikZ pictures too heavy to draw at every pass, rendered once into a PDF (rules below)
PRERENDER := chapter/tikz/g4_cms3d.pdf
SRC := $(MAIN).tex preamble.tex $(wildcard chapter/*.tex) reference/JitJet.bib $(COVER) $(PRERENDER)

# The per-chapter .aux files are written to chapter/aux/ (see preamble.tex);
# TeX cannot create the directory, so every build target depends on it.
$(MAIN).pdf: $(SRC) | chapter/aux
	$(TEX) $(MAIN).tex
	bibtex $(MAIN)
	$(TEX) $(MAIN).tex
	$(TEX) $(MAIN).tex
	-$(PYTHON) tools/chapter_pages.py

quick: $(COVER) $(PRERENDER) | chapter/aux
	$(TEX) $(MAIN).tex

chapter/aux:
	mkdir -p $@

# Pages per chapter from the table of contents, against the Constitution's
# budget (25 +- 5 pages per stop, 8 per interlude); exits 1 when a chapter is over the cap.
pages:
	$(PYTHON) tools/chapter_pages.py

# The cover is a standalone TikZ document (no shell escape needed).
cover: $(COVER)

$(COVER): cover/cover.tex
	cd cover && pdflatex -interaction=nonstopmode -halt-on-error cover.tex

# The alternative cover: the jet as a timeline cone (not included in the book
# unless the \includepdf line in JitJet.tex is pointed at it).
cover-timeline: cover/cover_timeline.pdf

cover/cover_timeline.pdf: cover/cover_timeline.tex
	cd cover && pdflatex -interaction=nonstopmode -halt-on-error cover_timeline.tex

# The minimal variant: a slightly smaller cone, no part labels, no caption.
cover-timeline-minimal: cover/cover_timeline_minimal.pdf

cover/cover_timeline_minimal.pdf: cover/cover_timeline_minimal.tex
	cd cover && pdflatex -interaction=nonstopmode -halt-on-error cover_timeline_minimal.tex

# The spiral variant: the cone upright, the book as a spiral road to the top.
cover-timeline-spiral: cover/cover_timeline_spiral.pdf

cover/cover_timeline_spiral.pdf: cover/cover_timeline_spiral.tex
	cd cover && pdflatex -interaction=nonstopmode -halt-on-error cover_timeline_spiral.tex

# The trailer: a narrated flight along the timeline cone (about 5 min, 1080p).
# Needs numpy + Pillow (on this Mac: PYTHON=/usr/bin/python3), ffmpeg, gs and
# the macOS `say` voice; rendering takes a while, so it is not a build product.
cover-video: cover/cover_timeline.pdf
	$(PYTHON) cover/animate_cover_timeline.py

# The short trailer (about 80 s): the cone grows part by part, one narrated line
# per part (neural voice via edge-tts, needs the network; --engine say for the
# macOS voice, --no-narration for music only) over a synthesised score, plus an
# .srt. Compiles cover_timeline.tex once per growth step into
# build/short_cover_frames, where the narration clips are cached as well.
cover-video-short: cover/cover_timeline.tex
	$(PYTHON) cover/animate_short_cover_timeline.py

# The Part I trailer (about 2 min): the eight pages of the CMSSW genJetAnalyzer
# stack one after the other, the particle count of each stage counted up, one
# chapter card and one question per stop, the same voice and score as the
# chapter films (edge-tts, needs the network). The pages are rendered with gs
# into build/trailer_frames and the narration clips cached in build/narration/trailer.
trailer-part1: example/GenJet/CMSSW/genJetAnalyzer_ME_PS_MPI_Had_Decay_GenJet_out.pdf
	$(PYTHON) example/trailer/animate_trailer_part1_ch01_07.py

# The YouTube channel banner: the timeline cone laid out for YouTube's safe
# areas, compiled with pdflatex and rasterised with gs to exactly 2560x1440.
cover-youtube: smpost/cover_photo_youtube.png

smpost/cover_photo_youtube.pdf: smpost/cover_photo_youtube.tex
	cd smpost && pdflatex -interaction=nonstopmode -halt-on-error cover_photo_youtube.tex

smpost/cover_photo_youtube.png: smpost/cover_photo_youtube.pdf
	gs -q -dBATCH -dNOPAUSE -sDEVICE=png16m -r169.3333 -g2560x1440 -dPDFFitPage \
	   -dTextAlphaBits=4 -dGraphicsAlphaBits=4 -sOutputFile=$@ $<

# The YouTube profile picture: a square 800x800 drawn for the circular crop.
profile-youtube: smpost/profile_photo_youtube.png

smpost/profile_photo_youtube.pdf: smpost/profile_photo_youtube.tex
	cd smpost && pdflatex -interaction=nonstopmode -halt-on-error profile_photo_youtube.tex

smpost/profile_photo_youtube.png: smpost/profile_photo_youtube.pdf
	gs -q -dBATCH -dNOPAUSE -sDEVICE=png16m -r254 -g800x800 -dPDFFitPage \
	   -dTextAlphaBits=4 -dGraphicsAlphaBits=4 -sOutputFile=$@ $<

# The video thumbnails: one standalone TikZ page per video of smpost/SMPost.md,
# sharing smpost/thumbnail/thumbnail_common.tex, rasterised to 1280x720.
THUMBS := $(patsubst %.tex,%.png,$(wildcard smpost/thumbnail/chapter_*.tex smpost/thumbnail/trailer_*.tex))

thumbnails-youtube: $(THUMBS)

smpost/thumbnail/%.pdf: smpost/thumbnail/%.tex smpost/thumbnail/thumbnail_common.tex
	cd smpost/thumbnail && pdflatex -interaction=nonstopmode -halt-on-error $(notdir $<)

smpost/thumbnail/%.png: smpost/thumbnail/%.pdf
	gs -q -dBATCH -dNOPAUSE -sDEVICE=png16m -r169.3333 -g1280x720 -dPDFFitPage \
	   -dTextAlphaBits=4 -dGraphicsAlphaBits=4 -sOutputFile=$@ $<

# Figures drawn from the example files. The PDFs are committed, so building the
# book does not need matplotlib; run `make figures` after changing a script.
FIGURES := example/ME/journey_ME.pdf \
           example/ME/Standalone/animate_standalone_qqbar_bbbar_xsec_stills.pdf \
           example/PS/journey_PS.pdf \
           example/PS/Standalone/animate_standalone_parton_showering_stills.pdf \
           example/PS/Standalone/veto_algorithm.pdf \
           example/ME/Standalone/theory_qqbar_bbbar.pdf \
           example/PS/Standalone/theory_parton_showering.pdf \
           example/MnM/animate_whose_child_stills.pdf \
           example/MPI/journey_MPI.pdf \
           example/MPI/Standalone/animate_standalone_multiparton_interactions_stills.pdf \
           example/MPI/Standalone/theory_multiparton_interactions.pdf \
           example/Had/journey_Had.pdf \
           example/Had/Standalone/animate_standalone_hadronisation_stills.pdf \
           example/Had/Standalone/theory_hadronisation.pdf \
           example/Decay/journey_Decay.pdf \
           example/Decay/Standalone/animate_standalone_hadron_decays_stills.pdf \
           example/Decay/Standalone/theory_hadron_decays.pdf \
           example/GenJet/journey_GenJet.pdf \
           example/GenJet/journey_GenJet_nonu.pdf \
           example/GenJet/journey_GenJet_ak8.pdf \
           example/GenJet/Standalone/animate_standalone_genjets_stills.pdf \
           example/GenJet/Standalone/theory_genjets.pdf \
           example/GenJet/Standalone/antiKt.pdf \
           example/GenJet/Standalone/caKt.pdf \
           example/GenJet/Standalone/hotVR.pdf \
           example/GenJet/Standalone/algorithms_genjets.pdf \
           example/PU/journey_PU.pdf \
           example/PU/journey_PU_signal.pdf \
           example/PU/Standalone/theory_pileup.pdf \
           example/PU/Standalone/animate_standalone_pileup_stills.pdf \
                      example/PU/Standalone/minbias_catalogue.tex \
           example/PU/Standalone/overlay_ledger.tex \
           example/G4/journey_G4.pdf \
           example/G4/Standalone/theory_G4.pdf \
           example/G4/Standalone/animate_standalone_G4_stills.pdf \
           example/G4/Standalone/handover_ledger.tex \
           chapter/tikz/g4_cms3d.tex \
           example/SIM/Standalone/sim_ledger.tex \
           example/SIM/Standalone/pages/simHits_mixed_10_SIM_ALL_etaphi.png \
           example/SIM/Standalone/pages/geant4_tracker.png \
           example/SIM/Standalone/theory_SIM.pdf \
           example/SIM/Standalone/animate_standalone_SIM_stills.pdf \
           example/DIGI/Standalone/digi_ledger.tex \
           example/DIGI/Standalone/pages/digis_signal_11_DIGI_etaphi.png \
           example/DIGI/Standalone/theory_DIGI.pdf \
           example/DIGI/Standalone/avatar_DIGI.pdf \
           example/DIGI/Standalone/muon_DIGI.pdf \
           example/DIGI/Standalone/animate_standalone_DIGI_stills.pdf \
           example/L1T/Standalone/l1t_ledger.tex \
           example/L1T/Standalone/tp_L1T.pdf \
           example/L1T/Standalone/theory_L1T.pdf \
          example/L1T/Standalone/towers3d_L1T.png \
           example/L1T/Standalone/pages/l1t_mixed_12_L1T_etaphi.png \
           example/L1T/Standalone/pages/l1t_mixed_12_L1T_ladders.png \
           example/L1T/Standalone/animate_standalone_L1T_stills.pdf \
           example/FED/Standalone/fed_ledger.tex \
           example/FED/Standalone/theory_FED.pdf \
           example/FED/Standalone/pages/fed_mixed_13_FED_etaphi.png \
           example/FED/Standalone/animate_standalone_FED_stills.pdf \
           example/HLT/Standalone/hlt_ledger.tex \
           example/HLT/Standalone/theory_HLT.pdf \
           example/HLT/Standalone/pages/hlt_mixed_14_HLT_etaphi.png \
           example/HLT/Standalone/animate_standalone_HLT_stills.pdf

figures: $(FIGURES)

example/ME/journey_ME.pdf: example/ME/plot_journey_ME.py example/ME/event_ME.lhe
	$(PYTHON) example/ME/plot_journey_ME.py -i example/ME/event_ME.lhe -o $@

example/PS/journey_PS.pdf: example/PS/plot_journey_PS.py example/PS/event_PS.lhe
	$(PYTHON) example/PS/plot_journey_PS.py -i example/PS/event_PS.lhe -o $@

# Stage 3: the event after multiparton interactions, beam remnants and colour reconnection.
example/MPI/journey_MPI.pdf: example/MPI/plot_journey_MPI.py example/PS/plot_journey_PS.py example/MPI/event_MPI.lhe
	$(PYTHON) example/MPI/plot_journey_MPI.py -i example/MPI/event_MPI.lhe -o $@

# Stage 4: the primary hadrons after the Lund string fragmentation.
example/Had/journey_Had.pdf: example/Had/plot_journey_Had.py example/PS/plot_journey_PS.py example/Had/event_Had.lhe
	$(PYTHON) example/Had/plot_journey_Had.py -i example/Had/event_Had.lhe -o $@

# Stage 5: everything the detector will see, after the hadron decays.
example/Decay/journey_Decay.pdf: example/Decay/plot_journey_Decay.py example/PS/plot_journey_PS.py example/Had/plot_journey_Had.py \
		example/Decay/event_Decay.lhe
	$(PYTHON) example/Decay/plot_journey_Decay.py -i example/Decay/event_Decay.lhe -o $@

# Stage 6: the generator-level jets (the three CMSSW collections, one page each).
example/GenJet/journey_GenJet.pdf: example/GenJet/plot_journey_GenJet.py example/PS/plot_journey_PS.py example/Had/plot_journey_Had.py \
		example/GenJet/Standalone/standalone_genjets.py example/GenJet/event_GenJet.lhe
	$(PYTHON) example/GenJet/plot_journey_GenJet.py -i example/GenJet/event_GenJet.lhe -o $@ --collection ak4

example/GenJet/journey_GenJet_nonu.pdf: example/GenJet/plot_journey_GenJet.py example/GenJet/event_GenJet.lhe
	$(PYTHON) example/GenJet/plot_journey_GenJet.py -i example/GenJet/event_GenJet.lhe -o $@ --collection ak4nonu

example/GenJet/journey_GenJet_ak8.pdf: example/GenJet/plot_journey_GenJet.py example/GenJet/event_GenJet.lhe
	$(PYTHON) example/GenJet/plot_journey_GenJet.py -i example/GenJet/event_GenJet.lhe -o $@ --collection ak8

# Key frames of the 3D animation (one page per scene). The film itself takes
# minutes to render and is not a build product: run the script without
# --no-video to make the .mp4.
example/ME/Standalone/animate_standalone_qqbar_bbbar_xsec_stills.pdf: \
		example/ME/Standalone/animate_standalone_qqbar_bbbar_xsec.py \
		example/ME/Standalone/standalone_qqbar_bbbar_xsec.py example/ME/event_ME.lhe
	$(PYTHON) example/ME/Standalone/animate_standalone_qqbar_bbbar_xsec.py --stills $@ --no-video

example/PS/Standalone/animate_standalone_parton_showering_stills.pdf: \
		example/PS/Standalone/animate_standalone_parton_showering.py \
		example/PS/Standalone/standalone_parton_showering.py example/PS/plot_journey_PS.py example/ME/event_ME.lhe
	$(PYTHON) example/PS/Standalone/animate_standalone_parton_showering.py --stills $@ --no-video

# The plots behind the theory sections of chapter 1 (one page per section),
# all computed with the tables and born_weights() of the standalone script;
# page 8 reads scale_scan.json, written by scan_scales.py in the .venv.
example/ME/Standalone/theory_qqbar_bbbar.pdf: example/ME/Standalone/plot_theory_ME.py \
		example/ME/Standalone/standalone_qqbar_bbbar_xsec.py example/ME/Standalone/scale_scan.json example/ME/event_ME.lhe
	$(PYTHON) example/ME/Standalone/plot_theory_ME.py -o $@

# The seven-point scale scan with the full integrator (LHAPDF + PYTHIA alpha_s, about 2 min).
example/ME/Standalone/scale_scan.json: example/ME/Standalone/scan_scales.py example/ME/Standalone/qqbar_bbbar_xsec.py
	example/ME/Standalone/.venv/bin/python example/ME/Standalone/scan_scales.py -o $@

# The plots behind the theory sections of chapter 2 (one page per section): the
# seed-1 shower replayed with the script's classes, the committed record and the
# -v log (about a minute: 1500 proposals per radiator for the survival curves).
example/PS/Standalone/theory_parton_showering.pdf: example/PS/Standalone/plot_theory_PS.py \
		example/PS/Standalone/standalone_parton_showering.py example/PS/plot_journey_PS.py \
		example/PS/event_PS.lhe example/PS/Standalone/standalone_parton_showering.log
	$(PYTHON) example/PS/Standalone/plot_theory_PS.py -o $@

# The plots behind the theory sections of chapter 4 (one page per section): the
# seed-1 MPI event at the CMSSW impact parameter replayed with the script's classes,
# plus the --repeat statistics and the PYTHIA validation files when present (about 30 s).
example/MPI/Standalone/theory_multiparton_interactions.pdf: example/MPI/Standalone/plot_theory_MPI.py \
		example/MPI/Standalone/standalone_multiparton_interactions.py example/MPI/plot_journey_MPI.py \
		example/PS/event_PS.lhe
	$(PYTHON) example/MPI/Standalone/plot_theory_MPI.py -o $@

# Key frames of the MPI animation (one page per scene; the film is not a build product).
example/MPI/Standalone/animate_standalone_multiparton_interactions_stills.pdf: \
		example/MPI/Standalone/animate_standalone_multiparton_interactions.py \
		example/MPI/Standalone/standalone_multiparton_interactions.py example/MPI/plot_journey_MPI.py example/PS/event_PS.lhe
	$(PYTHON) example/MPI/Standalone/animate_standalone_multiparton_interactions.py --stills $@ --no-video

# The plots behind the theory sections of chapter 5 (one page per section): the seed-1
# hadronisation replayed with the script's classes, the --repeat statistics and the PYTHIA
# validation files when present (about 20 s).
example/Had/Standalone/theory_hadronisation.pdf: example/Had/Standalone/plot_theory_Had.py \
		example/Had/Standalone/standalone_hadronisation.py example/Had/plot_journey_Had.py example/MPI/event_MPI.lhe
	$(PYTHON) example/Had/Standalone/plot_theory_Had.py -o $@

# Key frames of the hadronisation animation (one page per scene; the film is not a build product).
example/Had/Standalone/animate_standalone_hadronisation_stills.pdf: \
		example/Had/Standalone/animate_standalone_hadronisation.py \
		example/Had/Standalone/standalone_hadronisation.py example/Had/plot_journey_Had.py example/MPI/event_MPI.lhe
	$(PYTHON) example/Had/Standalone/animate_standalone_hadronisation.py --stills $@ --no-video

# The plots behind the theory sections of chapter 6: the seed-1 decays replayed with the script's
# classes, the --repeat statistics and the PYTHIA validation files when present (about 30 s).
example/Decay/Standalone/theory_hadron_decays.pdf: example/Decay/Standalone/plot_theory_Decay.py \
		example/Decay/Standalone/standalone_hadron_decays.py example/Decay/Standalone/decay_tables.json example/Had/event_Had.lhe
	$(PYTHON) example/Decay/Standalone/plot_theory_Decay.py -o $@

# Key frames of the hadron-decay animation (one page per scene; the film is not a build product).
example/Decay/Standalone/animate_standalone_hadron_decays_stills.pdf: \
		example/Decay/Standalone/animate_standalone_hadron_decays.py \
		example/Decay/Standalone/standalone_hadron_decays.py example/Decay/Standalone/decay_tables.json example/Had/event_Had.lhe
	$(PYTHON) example/Decay/Standalone/animate_standalone_hadron_decays.py --stills $@ --no-video

# The plots behind the theory sections of chapter 7: the seed-1 record clustered again with the script's
# classes (an R scan and a soft-pair scan), the --repeat statistics and the FastJet/PYTHIA validation when present (about a minute).
example/GenJet/Standalone/theory_genjets.pdf: example/GenJet/Standalone/plot_theory_GenJet.py \
		example/GenJet/Standalone/standalone_genjets.py example/Decay/event_Decay.lhe
	$(PYTHON) example/GenJet/Standalone/plot_theory_GenJet.py -o $@

# Chapter 7, the three photographers on nine particles of the event (antiKt.py, caKt.py, hotVR.py)
# and on the whole final state (plot_algorithms_GenJet.py: anti-kT, Cambridge/Aachen, HOTVR side by side).
example/GenJet/Standalone/antiKt.pdf: example/GenJet/Standalone/antiKt.py
	cd example/GenJet/Standalone && $(PYTHON) antiKt.py --no-show -o antiKt.pdf > /dev/null

example/GenJet/Standalone/caKt.pdf: example/GenJet/Standalone/caKt.py
	cd example/GenJet/Standalone && $(PYTHON) caKt.py --no-show -o caKt.pdf > /dev/null

example/GenJet/Standalone/hotVR.pdf: example/GenJet/Standalone/hotVR.py
	cd example/GenJet/Standalone && $(PYTHON) hotVR.py --no-show --quiet --output hotVR.pdf

example/GenJet/Standalone/algorithms_genjets.pdf: example/GenJet/Standalone/plot_algorithms_GenJet.py \
		example/GenJet/Standalone/standalone_genjets.py example/GenJet/Standalone/hotVR.py example/Decay/event_Decay.lhe
	$(PYTHON) example/GenJet/Standalone/plot_algorithms_GenJet.py -o $@

# Key frames of the GenJet animation (one page per scene; the film is not a build product).
example/GenJet/Standalone/animate_standalone_genjets_stills.pdf: \
		example/GenJet/Standalone/animate_standalone_genjets.py \
		example/GenJet/Standalone/standalone_genjets.py example/Decay/event_Decay.lhe
	$(PYTHON) example/GenJet/Standalone/animate_standalone_genjets.py --stills $@ --no-video

# Chapter 8, the crowd on the road: the (eta, phi) display with and without the crowd, the four theory
# pages (the record, the library, the summary and the 400-draw ensemble when present) and the key frames
# of the film. The record itself (example/PU/event_PU.lhe) takes two minutes: see the `records` target.
example/PU/journey_PU.pdf: example/PU/plot_journey_PU.py example/PU/event_PU.lhe example/GenJet/plot_journey_GenJet.py
	$(PYTHON) example/PU/plot_journey_PU.py -i example/PU/event_PU.lhe -o $@

example/PU/journey_PU_signal.pdf: example/PU/plot_journey_PU.py example/PU/event_PU.lhe
	$(PYTHON) example/PU/plot_journey_PU.py -i example/PU/event_PU.lhe -o $@ --signal-only

example/PU/Standalone/theory_pileup.pdf: example/PU/Standalone/plot_theory_PU.py \
		example/PU/Standalone/standalone_pileup.py example/PU/event_PU.lhe example/PU/pileup_library.lhe.gz
	$(PYTHON) example/PU/Standalone/plot_theory_PU.py -o $@

# The catalogue of the minimum-bias library (one line per collision, the summary, the means per kind): three
# LaTeX tabulars that the chapter \inputs. About two minutes (the anti-kT jets of every collision).
example/PU/Standalone/minbias_catalogue.tex: example/PU/Standalone/minbias_catalogue.py \
		example/PU/Standalone/standalone_pileup.py example/PU/event_PU.lhe example/PU/pileup_library.lhe.gz
	$(PYTHON) example/PU/Standalone/minbias_catalogue.py -o example/PU/Standalone/minbias_catalogue

# The ledger of the overlay (the twin of the CMSSW companion's genLedger.py --pu): the final state of the signal,
# of the in-time and of the out-of-time pileup (rebuilt from the library) and of the signal with its in-time pileup, and the
# jets before and after; two LaTeX tabulars the chapter \inputs. Three seconds.
example/PU/Standalone/overlay_ledger.tex: example/PU/Standalone/overlay_ledger.py \
		example/PU/Standalone/standalone_pileup.py example/PU/event_PU.lhe example/PU/pileup_library.lhe.gz
	$(PYTHON) example/PU/Standalone/overlay_ledger.py -o example/PU/Standalone/overlay_ledger > /dev/null

example/PU/Standalone/animate_standalone_pileup_stills.pdf: \
		example/PU/Standalone/animate_standalone_pileup.py \
		example/PU/Standalone/standalone_pileup.py example/PU/event_PU.lhe
	$(PYTHON) example/PU/Standalone/animate_standalone_pileup.py --stills $@ --no-video --no-narration --no-music

# Chapter 9, the gate at the border: the (eta, phi) display of the hand-over, the five theory pages, the key
# frames of the film, the LaTeX ledger of the hand-over (written with the record) and the 3D CMS of the picture
# to carry (chapter/tikz/g4_cms3d.tex). The plots redo the gate on event_PU.lhe in a few seconds.
example/G4/journey_G4.pdf: example/G4/plot_journey_G4.py example/G4/Standalone/standalone_G4.py example/PU/event_PU.lhe
	$(PYTHON) example/G4/plot_journey_G4.py -i example/PU/event_PU.lhe -o $@

example/G4/Standalone/theory_G4.pdf: example/G4/Standalone/plot_theory_G4.py \
		example/G4/Standalone/standalone_G4.py example/PU/event_PU.lhe example/PU/pileup_library.lhe.gz
	$(PYTHON) example/G4/Standalone/plot_theory_G4.py -o $@

example/G4/Standalone/animate_standalone_G4_stills.pdf: example/G4/Standalone/animate_standalone_G4.py \
		example/G4/Standalone/standalone_G4.py example/G4/Standalone/draw_cms3d.py example/PU/event_PU.lhe
	$(PYTHON) example/G4/Standalone/animate_standalone_G4.py --stills $@ --no-video --no-narration --no-music

example/G4/Standalone/handover_ledger.tex: example/G4/event_G4.lhe

# The picture of the book is example/G4/Standalone/cms3d_tgeo.png, ray-traced through the CMS geometry with ROOT's
# TGeo (needs PyROOT: not remade by make figures):  make cms3d-tgeo
cms3d-tgeo:
	PYTHONPATH=$$(root-config --libdir) example/ME/Standalone/.venv/bin/python example/G4/Standalone/draw_cms3d_tgeo.py

chapter/tikz/g4_cms3d.tex: example/G4/Standalone/draw_cms3d.py
	$(PYTHON) example/G4/Standalone/draw_cms3d.py -o $@

# Its 6639 quads cost ~15 s of every pdflatex pass when drawn inside the book, so
# g4_gate.tex places this PDF instead; remade only when g4_cms3d.tex changes.
chapter/tikz/g4_cms3d.pdf: chapter/tikz/g4_cms3d_page.tex chapter/tikz/g4_cms3d.tex
	mkdir -p build/g4_cms3d
	pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build/g4_cms3d $<
	cp build/g4_cms3d/g4_cms3d_page.pdf $@

# Chapter 3: one frame per beat of the ten-second film (the film itself is not a build product).
example/MnM/animate_whose_child_stills.pdf: example/MnM/animate_whose_child.py
	$(PYTHON) example/MnM/animate_whose_child.py --stills $@ --no-video

# The four steps of the Sudakov veto algorithm with the numbers of the seed-1
# shower (imports AlphaStrong from the shower script; needs matplotlib).
example/PS/Standalone/veto_algorithm.pdf: example/PS/Standalone/plot_veto_algorithm.py \
		example/PS/Standalone/standalone_parton_showering.py
	$(PYTHON) example/PS/Standalone/plot_veto_algorithm.py -o $@

# Event records produced by the standalone scripts. They are committed; run
# `make records` after changing a script (needs numpy + scipy).
RECORDS := example/PS/event_PS.lhe example/MPI/event_MPI.lhe example/Had/event_Had.lhe example/Decay/event_Decay.lhe example/GenJet/event_GenJet.lhe \
           example/PU/event_PU.lhe example/G4/event_G4.lhe example/SIM/event_SIM.lhe example/DIGI/event_DIGI.lhe example/L1T/event_L1T.lhe example/FED/event_FED.lhe example/HLT/event_HLT.lhe

records: $(RECORDS)

example/PS/event_PS.lhe: example/PS/Standalone/standalone_parton_showering.py example/ME/event_ME.lhe
	$(PYTHON) example/PS/Standalone/standalone_parton_showering.py -i example/ME/event_ME.lhe -o $@

# Chapter 4 adds the rest of the two protons to the showered record. The impact parameter is
# fixed to the one of the CMSSW event (b = 0.3136 <b>), so that the two can be compared;
# without --impact the script draws b itself (seed 1 then gives a peripheral collision).
example/MPI/event_MPI.lhe: example/MPI/Standalone/standalone_multiparton_interactions.py example/PS/event_PS.lhe
	$(PYTHON) example/MPI/Standalone/standalone_multiparton_interactions.py -i example/PS/event_PS.lhe -o $@ --impact 0.3136

# Chapter 5 hadronises the record of chapter 4 (seed 1; the hadron table is embedded, no PYTHIA needed).
example/Had/event_Had.lhe: example/Had/Standalone/standalone_hadronisation.py example/MPI/event_MPI.lhe
	$(PYTHON) example/Had/Standalone/standalone_hadronisation.py -i example/MPI/event_MPI.lhe -o $@

# Chapter 6 decays the primary hadrons of chapter 5 (seed 1; the decay tables are in decay_tables.json, no PYTHIA needed).
example/Decay/event_Decay.lhe: example/Decay/Standalone/standalone_hadron_decays.py example/Decay/Standalone/decay_tables.json example/Had/event_Had.lhe
	$(PYTHON) example/Decay/Standalone/standalone_hadron_decays.py -i example/Had/event_Had.lhe -o $@

# Chapter 7 clusters the final state of chapter 6 into the three GenJet collections (anti-kT written out, no FastJet needed; about 15 s).
example/GenJet/event_GenJet.lhe: example/GenJet/Standalone/standalone_genjets.py example/Decay/event_Decay.lhe
	$(PYTHON) example/GenJet/Standalone/standalone_genjets.py -i example/Decay/event_Decay.lhe -o $@

# Chapter 8: the signal of chapter 7 in a bunch crossing of Run 3 (2025: mu = 60, bx = -12 ... +3, the 2025
# beam spot), with the library of minimum-bias collisions at 13.6 TeV made once by make_pileup_library.py
# in the ME venv. About two minutes.
example/PU/event_PU.lhe: example/PU/Standalone/standalone_pileup.py example/GenJet/event_GenJet.lhe example/PU/pileup_library.lhe.gz
	$(PYTHON) example/PU/Standalone/standalone_pileup.py -i example/GenJet/event_GenJet.lhe -o $@ -v --log example/PU/Standalone/standalone_pileup.log --summary example/PU/Standalone/standalone_pileup.json --quiet

# Chapter 9: the hand-over of the window of chapter 8 to Geant4 (Generator.cc, the StackingAction, the PPS
# transport), with the out-of-time collisions rebuilt from the library; also writes the -v log, the summary, the
# LaTeX ledger and the library scan. Ten seconds.
example/G4/event_G4.lhe: example/G4/Standalone/standalone_G4.py example/PU/event_PU.lhe example/PU/pileup_library.lhe.gz
	$(PYTHON) example/G4/Standalone/standalone_G4.py -i example/PU/event_PU.lhe -o $@ -v --log example/G4/Standalone/standalone_G4.log \
		--summary example/G4/Standalone/standalone_G4.json --tables example/G4/Standalone/handover_ledger --quiet
	$(PYTHON) example/G4/Standalone/standalone_G4.py --library-scan example/G4/Standalone/standalone_G4_library.json > example/G4/Standalone/standalone_G4_library.log

# Chapter 10: the primaries of chapter 9 through the detector, all of them through Geant4 itself in the CMS
# geometry (geant4_SIM.py; interpreter G4PY, see venv-sim). Three samples, three files: the family (one minute on
# 10 processes), the 63 collisions of its bunch crossing (five minutes) and the 897 collisions of the fifteen
# crossings around it (most of an hour; that file is not in git). The crowd does not depend on the family, so its
# two files are made only when they are missing: a change of geant4_SIM.py or of the signal does not simulate
# the crowd again. `make sim-intime sim-oot` does it on purpose. add_hits_SIM.py then adds the hits and writes
# the record and the tables, and compress_png.sh brings every page down to 256 colours.
SIMDIR := example/SIM/Standalone
G4PY := $(SIMDIR)/.venv/bin/python
GDML := example/G4/geometry/cmsSimGeo2021.gdml
SIMHITS := example/SIM/simhits_signal.npz example/SIM/simhits_intime.npz example/SIM/simhits_oot.npz
# the interpreter with Geant4: its first import downloads Geant4's data tables (2 GB) to ~/.geant4_pybind
venv-sim:
	example/ME/Standalone/.venv/bin/python -m venv $(SIMDIR)/.venv
	$(SIMDIR)/.venv/bin/pip install numpy scipy geant4-pybind
	echo Y | $(G4PY) -c "import geant4_pybind"
# the CMS geometry as GDML, from the TGeo dump of chapter 9 (needs ROOT)
gdml $(GDML): $(SIMDIR)/export_gdml_SIM.py
	PYTHONPATH=$$(root-config --libdir) example/ME/Standalone/.venv/bin/python $(SIMDIR)/export_gdml_SIM.py
$(SIMDIR)/field_map_SIM.npz: $(SIMDIR)/field_map_SIM.py | $(GDML)
	$(G4PY) $(SIMDIR)/field_map_SIM.py > $(SIMDIR)/field_map_SIM.log
shapes example/SIM/cms_shapes_SIM.npz: $(SIMDIR)/dump_shapes_SIM.py | $(GDML)
	$(G4PY) $(SIMDIR)/dump_shapes_SIM.py > $(SIMDIR)/dump_shapes_SIM.log
example/SIM/simhits_signal.npz: $(SIMDIR)/geant4_SIM.py $(SIMDIR)/field_map_SIM.npz example/G4/event_G4.lhe | $(GDML)
	$(G4PY) $(SIMDIR)/geant4_SIM.py --sample signal -v --log $(SIMDIR)/geant4_SIM.log --quiet
example/SIM/g4tracks_signal.npz: example/SIM/simhits_signal.npz
# the family again with the physics switched on one family of processes at a time (the stage table); two minutes
$(SIMDIR)/geant4_SIM_signal_B_Decay_EM.json: $(SIMDIR)/geant4_SIM.py example/SIM/simhits_signal.npz
	for s in transport B B_Decay B_Decay_EM; do $(G4PY) $(SIMDIR)/geant4_SIM.py --sample signal --stage $$s --quiet || exit 1; done
# the crowd: order-only prerequisites, so that it is simulated once and kept
example/SIM/simhits_intime.npz: | $(GDML) $(SIMDIR)/field_map_SIM.npz
	$(G4PY) $(SIMDIR)/geant4_SIM.py --sample intime
example/SIM/simhits_oot.npz: | $(GDML) $(SIMDIR)/field_map_SIM.npz
	$(G4PY) $(SIMDIR)/geant4_SIM.py --sample oot
sim-intime:
	$(G4PY) $(SIMDIR)/geant4_SIM.py --sample intime
sim-oot:
	$(G4PY) $(SIMDIR)/geant4_SIM.py --sample oot
# the hand-written script, the readable version of the same physics: it is only compared with Geant4 (sim-validate)
$(SIMDIR)/standalone_SIM_signal.json: $(SIMDIR)/standalone_SIM.py example/G4/event_G4.lhe
	$(PYTHON) $(SIMDIR)/standalone_SIM.py --sample signal -v --log $(SIMDIR)/standalone_SIM.log --quiet
# the five 3D pages of the family inside the Geant4 detector
$(SIMDIR)/pages/geant4_tracker.png: $(SIMDIR)/display_geant4_SIM.py $(SIMDIR)/g4view_SIM.py example/SIM/simhits_signal.npz example/SIM/cms_shapes_SIM.npz
	$(PYTHON) $(SIMDIR)/display_geant4_SIM.py
	example/compress_png.sh -w 1600 $(SIMDIR)/pages/geant4_*.png
example/SIM/event_SIM.lhe: $(SIMDIR)/add_hits_SIM.py $(SIMHITS) $(SIMDIR)/geant4_SIM_signal_B_Decay_EM.json
	$(PYTHON) $(SIMDIR)/add_hits_SIM.py -v > $(SIMDIR)/add_hits_SIM.log
$(SIMDIR)/sim_ledger.tex: example/SIM/event_SIM.lhe
$(SIMDIR)/pages/simHits_mixed_10_SIM_ALL_etaphi.png: $(SIMDIR)/plot_simhits_SIM.py example/SIM/event_SIM.lhe
	$(PYTHON) $(SIMDIR)/plot_simhits_SIM.py
	example/compress_png.sh $(SIMDIR)/pages/simHits_*.png
# single particles through Geant4 for the theory plots (twenty minutes), and the hand-written script against
# Geant4 for the table "three ways" (five minutes)
$(SIMDIR)/guns_SIM.json: $(SIMDIR)/guns_SIM.py example/SIM/simhits_signal.npz
	$(G4PY) $(SIMDIR)/guns_SIM.py > $(SIMDIR)/guns_SIM.log
sim-validate $(SIMDIR)/validate_SIM.json: $(SIMDIR)/validate_SIM.py example/SIM/simhits_signal.npz
	$(G4PY) $(SIMDIR)/validate_SIM.py > $(SIMDIR)/validate_SIM.log
$(SIMDIR)/theory_SIM.pdf: $(SIMDIR)/plot_theory_SIM.py example/SIM/event_SIM.lhe $(SIMDIR)/validate_SIM.json $(SIMDIR)/guns_SIM.json
	$(PYTHON) $(SIMDIR)/plot_theory_SIM.py -o $@ > $(SIMDIR)/plot_theory_SIM.log
$(SIMDIR)/animate_standalone_SIM_stills.pdf: $(SIMDIR)/animate_standalone_SIM.py $(SIMDIR)/pages/geant4_tracker.png $(SIMDIR)/pages/simHits_mixed_10_SIM_ALL_etaphi.png example/SIM/event_SIM.lhe
	$(PYTHON) $(SIMDIR)/animate_standalone_SIM.py --stills $@ --no-video

# Chapter 11: the digitisers of CMSSW in NumPy (standalone_DIGI.py) on the three Geant4 hit files of chapter 10.
# Three samples: the family alone, with its own bunch crossing, with all sixteen (a second, three seconds, twelve).
# release_shapes_DIGI.npz holds the pulse shapes of the release and is committed; `make digi-shapes CMSSW_SRC=...`
# remakes it from a checkout of cms-sw/cmssw. tables_DIGI.py writes the tables of the chapter and the record.
DIGIDIR := example/DIGI/Standalone
DIGIS := example/DIGI/digis_signal.npz example/DIGI/digis_intime.npz example/DIGI/digis_mixed.npz
DIGISRC := $(DIGIDIR)/standalone_DIGI.py $(DIGIDIR)/release_DIGI.py $(DIGIDIR)/release_shapes_DIGI.npz
digi-shapes:
	$(PYTHON) $(DIGIDIR)/port_release_DIGI.py --src $(CMSSW_SRC)
example/DIGI/digis_signal.npz: $(DIGISRC) example/SIM/simhits_signal.npz
	$(PYTHON) $(DIGIDIR)/standalone_DIGI.py --mix none -vv --log $(DIGIDIR)/standalone_DIGI_signal.log --quiet
example/DIGI/digis_intime.npz: $(DIGISRC) example/SIM/simhits_signal.npz example/SIM/simhits_intime.npz
	$(PYTHON) $(DIGIDIR)/standalone_DIGI.py --mix intime --quiet
example/DIGI/digis_mixed.npz: $(DIGISRC) $(SIMHITS)
	$(PYTHON) $(DIGIDIR)/standalone_DIGI.py --mix all -vv --log $(DIGIDIR)/standalone_DIGI.log --quiet
digi-validate $(DIGIDIR)/validate_DIGI.json: $(DIGIDIR)/validate_DIGI.py $(DIGIDIR)/release_DIGI.py
	$(PYTHON) $(DIGIDIR)/validate_DIGI.py > $(DIGIDIR)/validate_DIGI.log
example/DIGI/event_DIGI.lhe: $(DIGIDIR)/tables_DIGI.py $(DIGIS) $(DIGIDIR)/validate_DIGI.json example/SIM/event_SIM.lhe
	$(PYTHON) $(DIGIDIR)/tables_DIGI.py
$(DIGIDIR)/digi_ledger.tex: example/DIGI/event_DIGI.lhe
$(DIGIDIR)/pages/digis_signal_11_DIGI_etaphi.png: $(DIGIDIR)/plot_digis_DIGI.py $(DIGIS)
	$(PYTHON) $(DIGIDIR)/plot_digis_DIGI.py
	example/compress_png.sh $(DIGIDIR)/pages/digis_*.png
$(DIGIDIR)/theory_DIGI.pdf: $(DIGIDIR)/plot_theory_DIGI.py $(DIGISRC) $(SIMHITS)
	$(PYTHON) $(DIGIDIR)/plot_theory_DIGI.py -o $@ > $(DIGIDIR)/plot_theory_DIGI.log
# The hits next to their avatar: three windows in the circle of our jet, one page each (also plot_avatar_DIGI.json,
# with the bits of a few counts, which the film reads).
$(DIGIDIR)/avatar_DIGI.pdf: $(DIGIDIR)/plot_avatar_DIGI.py $(DIGISRC) $(DIGIS) $(DIGIDIR)/theory_DIGI.pdf
	$(PYTHON) $(DIGIDIR)/plot_avatar_DIGI.py -o $@
# The muon chambers (drift times, strip charges, wire and strip times), from the family with its crowd.
$(DIGIDIR)/muon_DIGI.pdf: $(DIGIDIR)/plot_muon_DIGI.py $(DIGISRC) $(DIGIS)
	$(PYTHON) $(DIGIDIR)/plot_muon_DIGI.py -o $@
$(DIGIDIR)/animate_standalone_DIGI_stills.pdf: $(DIGIDIR)/animate_standalone_DIGI.py $(DIGIDIR)/theory_DIGI.pdf $(DIGIDIR)/pages/digis_signal_11_DIGI_etaphi.png example/DIGI/event_DIGI.lhe $(DIGIDIR)/avatar_DIGI.pdf
	$(PYTHON) $(DIGIDIR)/animate_standalone_DIGI.py --stills $@ --no-video

# Chapter 12: the Level-1 trigger (standalone_L1T.py) on the three digi files of
# chapter 11; a second per sample, no random numbers. release_tables_L1T.json holds the Layer-1 factors, the jet
# calibration and the menu of the release and is committed; `make l1t-tables L1T_FLAT=dir` remakes it from the
# seven public files (see chapter/chapter_12_L1T.md, section 4.2).
L1TDIR := example/L1T/Standalone
L1TS := example/L1T/l1t_signal.npz example/L1T/l1t_intime.npz example/L1T/l1t_mixed.npz
L1TSRC := $(L1TDIR)/standalone_L1T.py $(L1TDIR)/release_L1T.py $(L1TDIR)/release_tables_L1T.json
l1t-tables:
	$(PYTHON) $(L1TDIR)/port_release_L1T.py --flat $(L1T_FLAT)
example/L1T/l1t_signal.npz: $(L1TSRC) example/DIGI/digis_signal.npz
	$(PYTHON) $(L1TDIR)/standalone_L1T.py --sample signal -vv --log $(L1TDIR)/standalone_L1T_signal.log --quiet
example/L1T/l1t_intime.npz: $(L1TSRC) example/DIGI/digis_intime.npz
	$(PYTHON) $(L1TDIR)/standalone_L1T.py --sample intime -vv --log $(L1TDIR)/standalone_L1T_intime.log --quiet
example/L1T/l1t_mixed.npz: $(L1TSRC) example/DIGI/digis_mixed.npz
	$(PYTHON) $(L1TDIR)/standalone_L1T.py --sample mixed -vv --log $(L1TDIR)/standalone_L1T.log --quiet
l1t-validate $(L1TDIR)/validate_L1T.json: $(L1TDIR)/validate_L1T.py $(L1TSRC) example/L1T/l1t_mixed.npz
	$(PYTHON) $(L1TDIR)/validate_L1T.py > $(L1TDIR)/validate_L1T.log
example/L1T/event_L1T.lhe: $(L1TDIR)/tables_L1T.py $(L1TS) $(L1TDIR)/validate_L1T.json example/DIGI/event_DIGI.lhe
	$(PYTHON) $(L1TDIR)/tables_L1T.py
$(L1TDIR)/l1t_ledger.tex: example/L1T/event_L1T.lhe
$(L1TDIR)/tp_L1T.pdf: $(L1TDIR)/plot_tp_L1T.py $(L1TS)
	$(PYTHON) $(L1TDIR)/plot_tp_L1T.py -o $@
$(L1TDIR)/theory_L1T.pdf: $(L1TDIR)/plot_theory_L1T.py $(L1TS)
	$(PYTHON) $(L1TDIR)/plot_theory_L1T.py -o $@ > $(L1TDIR)/plot_theory_L1T.log
$(L1TDIR)/pages/l1t_mixed_12_L1T_etaphi.png: $(L1TDIR)/plot_display_L1T.py $(L1TS)
	$(PYTHON) $(L1TDIR)/plot_display_L1T.py
	example/compress_png.sh $(L1TDIR)/pages/l1t_*_etaphi.png
$(L1TDIR)/pages/l1t_mixed_12_L1T_ladders.png: $(L1TDIR)/plot_ladders_L1T.py $(L1TS)
	$(PYTHON) $(L1TDIR)/plot_ladders_L1T.py
	example/compress_png.sh $(L1TDIR)/pages/l1t_*_ladders.png
$(L1TDIR)/towers3d_L1T.png: $(L1TDIR)/plot_towers3d_L1T.py $(L1TS) example/G4/Standalone/draw_cms3d.py
	$(PYTHON) $(L1TDIR)/plot_towers3d_L1T.py -o $@
	$(PYTHON) $(L1TDIR)/plot_towers3d_L1T.py --dark -o $(L1TDIR)/towers3d_L1T_dark.png
	example/compress_png.sh $@
$(L1TDIR)/animate_standalone_L1T_stills.pdf: $(L1TDIR)/animate_standalone_L1T.py $(L1TDIR)/theory_L1T.pdf $(L1TDIR)/towers3d_L1T.png example/L1T/event_L1T.lhe
	$(PYTHON) $(L1TDIR)/animate_standalone_L1T.py --stills $@ --no-video

# Chapter 13: the readout after the accept and the raw event (standalone_FED.py) on the digi files of chapter 11 and
# the primitives, stubs and decision of chapter 12; three seconds per sample, no random numbers. The film exists as
# its stills only.
FEDDIR := example/FED/Standalone
FEDS := example/FED/fed_signal.npz example/FED/fed_intime.npz example/FED/fed_mixed.npz
FEDSRC := $(FEDDIR)/standalone_FED.py $(FEDDIR)/release_FED.py $(L1TDIR)/release_L1T.py
example/FED/fed_signal.npz: $(FEDSRC) example/DIGI/digis_signal.npz example/L1T/l1t_signal.npz
	$(PYTHON) $(FEDDIR)/standalone_FED.py --sample signal -vv --log $(FEDDIR)/standalone_FED_signal.log --quiet
example/FED/fed_intime.npz: $(FEDSRC) example/DIGI/digis_intime.npz example/L1T/l1t_intime.npz
	$(PYTHON) $(FEDDIR)/standalone_FED.py --sample intime -vv --log $(FEDDIR)/standalone_FED_intime.log --quiet
example/FED/fed_mixed.npz: $(FEDSRC) example/DIGI/digis_mixed.npz example/L1T/l1t_mixed.npz
	$(PYTHON) $(FEDDIR)/standalone_FED.py --sample mixed -vv --log $(FEDDIR)/standalone_FED.log --quiet
fed-validate $(FEDDIR)/validate_FED.json: $(FEDDIR)/validate_FED.py $(FEDSRC) example/FED/fed_mixed.npz
	$(PYTHON) $(FEDDIR)/validate_FED.py > $(FEDDIR)/validate_FED.log
example/FED/event_FED.lhe: $(FEDDIR)/tables_FED.py $(FEDS) $(FEDDIR)/validate_FED.json example/L1T/event_L1T.lhe
	$(PYTHON) $(FEDDIR)/tables_FED.py
$(FEDDIR)/fed_ledger.tex: example/FED/event_FED.lhe
$(FEDDIR)/theory_FED.pdf: $(FEDDIR)/plot_theory_FED.py $(FEDS)
	$(PYTHON) $(FEDDIR)/plot_theory_FED.py -o $@
$(FEDDIR)/pages/fed_mixed_13_FED_etaphi.png: $(FEDDIR)/plot_display_FED.py $(FEDS)
	$(PYTHON) $(FEDDIR)/plot_display_FED.py
	example/compress_png.sh $(FEDDIR)/pages/fed_*_etaphi.png
$(FEDDIR)/animate_standalone_FED_stills.pdf: $(FEDDIR)/animate_standalone_FED.py $(L1TDIR)/animate_standalone_L1T.py example/DIGI/Standalone/animate_standalone_DIGI.py $(FEDDIR)/theory_FED.pdf example/FED/event_FED.lhe
	$(PYTHON) $(FEDDIR)/animate_standalone_FED.py --stills $@ --no-video

# Chapter 14: the High-Level Trigger (standalone_HLT.py) on the raw file of chapter 13 and the Level-1 decision of
# chapter 12: RAW2DIGI, calorimeter jets, tracks and vertices, particle flow, online corrections, eighteen jet paths.
# release_tables_HLT.json (the public AK4PFHLT / AK8PFHLT text files, ported by port_release_HLT.py) is committed.
HLTDIR := example/HLT/Standalone
HLTS := example/HLT/hlt_signal.npz example/HLT/hlt_mixed.npz
HLTSRC := $(HLTDIR)/standalone_HLT.py $(HLTDIR)/release_HLT.py $(HLTDIR)/release_tables_HLT.json $(FEDDIR)/standalone_FED.py
example/HLT/hlt_signal.npz: $(HLTSRC) example/FED/fed_signal.npz
	$(PYTHON) $(HLTDIR)/standalone_HLT.py --sample signal -vv --log $(HLTDIR)/standalone_HLT_signal.log --quiet
example/HLT/hlt_mixed.npz: $(HLTSRC) example/FED/fed_mixed.npz
	$(PYTHON) $(HLTDIR)/standalone_HLT.py --sample mixed -vv --log $(HLTDIR)/standalone_HLT.log --quiet
	$(PYTHON) $(HLTDIR)/standalone_HLT.py --all-vertices --tag allvtx --no-save --quiet
	$(PYTHON) $(HLTDIR)/standalone_HLT.py --no-l1fastjet --tag nol1 --no-save --quiet
hlt-validate $(HLTDIR)/validate_HLT.json: $(HLTDIR)/validate_HLT.py $(HLTSRC) example/HLT/hlt_mixed.npz
	$(PYTHON) $(HLTDIR)/validate_HLT.py > $(HLTDIR)/validate_HLT.log
example/HLT/event_HLT.lhe: $(HLTDIR)/tables_HLT.py $(HLTS) $(HLTDIR)/validate_HLT.json example/FED/event_FED.lhe
	$(PYTHON) $(HLTDIR)/tables_HLT.py
$(HLTDIR)/hlt_ledger.tex: example/HLT/event_HLT.lhe
$(HLTDIR)/theory_HLT.pdf: $(HLTDIR)/plot_theory_HLT.py $(HLTS) $(HLTDIR)/validate_HLT.json
	$(PYTHON) $(HLTDIR)/plot_theory_HLT.py -o $@
$(HLTDIR)/pages/hlt_mixed_14_HLT_etaphi.png: $(HLTDIR)/plot_display_HLT.py $(HLTS)
	$(PYTHON) $(HLTDIR)/plot_display_HLT.py
	example/compress_png.sh $(HLTDIR)/pages/hlt_*_etaphi.png
$(HLTDIR)/animate_standalone_HLT_stills.pdf: $(HLTDIR)/animate_standalone_HLT.py $(L1TDIR)/animate_standalone_L1T.py $(HLTS)
	$(PYTHON) $(HLTDIR)/animate_standalone_HLT.py --stills $@ --no-video

clean:
	rm -f $(MAIN).aux $(MAIN).bbl $(MAIN).blg $(MAIN).log $(MAIN).out $(MAIN).toc \
	      $(MAIN).lof $(MAIN).lot $(MAIN).fls $(MAIN).fdb_latexmk $(MAIN).pyg chapter/*.aux chapter/aux/*.aux \
	      cover/cover.aux cover/cover.log cover/cover_timeline.aux cover/cover_timeline.log \
	      cover/cover_timeline_minimal.aux cover/cover_timeline_minimal.log \
	      cover/cover_timeline_spiral.aux cover/cover_timeline_spiral.log \
	      smpost/cover_photo_youtube.aux smpost/cover_photo_youtube.log \
	      smpost/profile_photo_youtube.aux smpost/profile_photo_youtube.log \
	      smpost/thumbnail/*.aux smpost/thumbnail/*.log
	rm -rf _minted-$(MAIN) build

distclean: clean
	rm -f $(MAIN).pdf $(COVER) $(PRERENDER) cover/cover_timeline.pdf cover/cover_timeline_minimal.pdf cover/cover_timeline_spiral.pdf

.PHONY: venv-sim gdml shapes sim-validate sim-intime sim-oot digi-shapes digi-validate quickcover cover-timeline cover-timeline-minimal cover-timeline-spiral cover-video cover-video-short trailer-part1 cover-youtube profile-youtube thumbnails-youtube figures records clean distclean
