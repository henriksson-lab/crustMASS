# Where open-source MS software falls short (Dec 2026)

**Definition of "open" used here:** an OSI license that permits commercial use and redistribution (MIT, Apache, BSD, LGPL, GPL).

The following do **not** count as open:
- free-but-closed tools
- free-for-academics tools
- login-gated binaries
- web services with commercial restrictions
- model weights or libraries under non-commercial terms

Companion to `MS_SOFTWARE_LANDSCAPE.md`. Licence statements come from the Dec 2026 research pass. Check model-weight and library licences individually, because they often differ from the code licence.

## Legend
- **Covered**: a fully open tool at or near the state of the art exists.
- **Weak**: an open tool exists but is clearly behind (speed, quality, maintenance, platform).
- **Gap**: in practice only closed, academic-only or commercial tools exist.

---

## 1. Ranked gaps

| # | Gap | Restricted incumbents | Best open option today | Why it is a gap |
|---|---|---|---|---|
| 1 | **Library-free DIA proteomics engine** (Astral, dia/synchro/midia-PASEF, scanning SWATH, plexDIA) | DIA-NN (academic build limited, Enterprise paid), Spectronaut, CHIMERYS | alphaDIA (Apache, Python + Rust), OpenSWATH (BSD), EncyclopeDIA (Apache) | DIA is now the default acquisition mode. The open tools are slower or less sensitive and lag on new acquisition schemes. plexDIA and QuantUMS-quality quantification have no open equivalent. |
| 2 | **Small-molecule structure and class annotation** (formula → fingerprint → structure, compound class) | SIRIUS CSI:FingerID/CANOPUS (web service; commercial use paid), Compound Discoverer, Mass Frontier | MetFrag (LGPL), MS-FINDER, CFM-ID (low activity), MIST/ICEBERG/DiffMS (research code), DreaMS | The trained models and training data behind CSI:FingerID are what make it valuable, and they are not openly usable. No locally run, production-quality, openly trained annotator exists. |
| 3 | **Open spectral libraries** | NIST 23, Wiley, METLIN (subscription), mzCloud (Thermo terms) | MassBank, MoNA, GNPS (mixed licences per sub-library) | EI/GC-MS is almost entirely NIST/Wiley. Open MS/MS libraries are smaller, noisier and rarely carry RT or CCS. HMDB requires a licence for commercial use. |
| 4 | **Vendor raw-file access** (mzdata 0.70.1 checked: Thermo only via the `thermo` feature, which wraps Thermo's proprietary RawFileReader on .NET 8; Bruker TDF via the `bruker_tdf` feature, which uses timsrust and is open; no TSF/BAF, SCIEX, Waters, Agilent or Shimadzu support) | Thermo RawFileReader (proprietary: no GPL linking, limited redistribution), Bruker TDF-SDK, SCIEX/Waters/Agilent/Shimadzu Windows DLLs | timsrust (MIT, Bruker TDF, good); opentfraw / openreadout (clean-room, immature) | This is the foundation for everything else. Every open pipeline either links a proprietary DLL or needs Windows/Wine msconvert. SCIEX .wiff2, Waters and Agilent have no mature open reader. |
| 5 | **The FragPipe-grade DDA stack beyond basic search** | MSFragger (open/mass-offset, glyco, labile mods), IonQuant (LFQ + match-between-runs), MSBooster, diaTracer (all academic-only); MaxQuant (closed) | Sage (MIT; basic LFQ/TMT, wide-window); FlashLFQ (LGPL); OpenMS ProteomicsLFQ; O-Pair / MetaMorpheus (MIT); DIA-Umpire (old) | No open tool does large-scale 4D match-between-runs with FDR control at MaxQuant/IonQuant quality. Open glyco search and spectrum-centric DIA are behind. |
| 6 | **Integrated, cross-platform GUI application** | MaxQuant + Perseus (closed), FragPipe (needs academic-only parts), Proteome Discoverer, Spectronaut; Skyline, MS-DIAL and Perseus are Windows-centric | OpenMS (lost its KNIME GUI in 3.6), quantms (Nextflow, aimed at bioinformaticians), mzmine (source MIT, but official binaries are login-gated) | Bench scientists use whatever has a GUI. No open, cross-platform, end-to-end desktop tool covers proteomics, and mzmine's open source has no community binary distribution. |
| 7 | **GC-MS and GC×GC** | AMDIS (closed, frozen), ChromaTOF, Compound Discoverer GC, NIST MS Search | MS-DIAL GC, mzmine ADAP-GC, eRah (R) | EI deconvolution and retention-index workflows are weak. Open GC×GC processing barely exists. This is coupled to gap 3 (EI libraries). |
| 8 | **Biopharma: intact-mass deconvolution, peptide mapping, MAM, ADCs, glycoforms** | Byos/Byonic, BioPharma Finder, Genedata, waters_connect | UniDec, FLASHDeconv (OpenMS), TopPIC | Open deconvolution engines exist, but there is no open MAM workflow, glycoform assignment or audit-trailed (21 CFR Part 11) reporting. |
| 9 | **Deep-learning predictors without restrictions** | CHIMERYS/INFERYS (closed); some Prosit/Koina weights under unclear terms | AlphaPeptDeep, MS2PIP, DeepLC, IM2Deep (Apache) | The code is mostly open but Python-only. Model-weight licences vary. No ONNX-exported, permissively licensed model zoo is embeddable in native tools. |
| 10 | **Large-scale MS imaging GUI** | SCiLS Lab | Cardinal (R), METASPACE (web), pyimzML | No fast, open desktop viewer and analyser for multi-GB imzML and timsTOF fleX data. |
| 11 | **Isotope tracing and flux (MFA / INST-MFA)** | INCA (academic-only, MATLAB), VistaFlux | IsoCor 2 (GPL), AccuCor; mfapy / FreeFlux (smaller projects) | Isotope-abundance correction is open (IsoCor, AccuCor), but polished non-stationary flux fitting is not. |
| 12 | **Real-time search and acquisition control** | ProteoScape (Bruker), Thermo real-time search, CHIMERYS | Comet RTS (needs the Thermo instrument API) | Locked to vendor instrument APIs. Hard to open without vendor cooperation. |

---

## 2. Areas already well covered (no need to rebuild)

| Area | Open tools |
|---|---|
| DDA database search (standard) | Sage (MIT), Comet (Apache), MS-GF+, MetaMorpheus (MIT) |
| Rescoring / FDR | Percolator, MS2Rescore, Oktoberfest, PyProphet |
| Targeted SRM/PRM | Skyline (Apache; but Windows-only) |
| Proteomics statistics | MSstats, limma, msqrob2, proDA (Perseus is closed but replaceable) |
| De novo peptide sequencing | Casanovo (Apache), InstaNovo (check weights) |
| Top-down search | TopPIC, FLASHDeconv / FLASHTnT |
| Crosslinking | xiSEARCH + xiFDR (Apache), OpenPepXL, Kojak |
| LC-MS metabolomics feature finding | xcms (GPL), OpenMS (BSD), asari (BSD), MS-DIAL (LGPL/CC-BY), mzmine source (MIT) |
| Spectral similarity / ML embeddings | matchms, MS2DeepScore, Spec2Vec, DreaMS |
| Molecular networking | GNPS2 workflows (open code), mzmine IIMN |
| Lipid annotation and nomenclature | MS-DIAL, Goslin, LipidCreator |
| Metabolomics statistics | MetaboAnalystR (GPL), W4M, ropls |
| Bruker TDF reading | timsrust (MIT), opentims |
| Standards / formats | mzML, mzPeak (Parquet), mzTab-M, mzSpecLib, ProForma, mzQC, SDRF |
| Pipelines | quantms / nf-core (MIT), OpenMS |

---

## 3. Cross-cutting weaknesses of the open ecosystem

1. **Fragmentation.** Most open pipelines chain 5–10 tools in different languages, with disk round-trips and fragile parameter files. Commercial tools win on integration, not algorithms.
2. **Platform.** Several open tools are Windows-first (Skyline, the MS-DIAL GUI), and many depend on .NET or proprietary DLLs.
3. **Scale.** Few open tools handle 1,000+ Astral runs out-of-core, with global FDR and match-between-runs.
4. **Maintenance and bus factor.** Many tools are dormant or one-lab efforts (mokapot, CFM-ID, El-MAVEN, LipidHunter, X!Tandem).
5. **Metabolomics rigour.** There is no open, routine FDR for annotations; Schymanski confidence levels are assigned by hand.
6. **Licence drift.** Previously open tools have moved to gated licensing (mzmine binaries, SIRIUS services, DIA-NN, METLIN). Anything new should be permissively licensed from day one and governed so it cannot be relicensed (e.g. no single-owner CLA).

---

## 4. Implications for massrust

Highest leverage, in order:

1. **Readers.** Build on mzdata and timsrust. Push clean-room Thermo reading (opentfraw/openreadout) to validated quality, cross-checked against RawFileReader output. Store natively as mzPeak.
2. **Open DIA engine.** Make it library-free with ONNX predictors and native support for diaPASEF, synchro-PASEF and Astral. Include plexDIA and good quantification. This closes gap 1, the most important.
3. **Shared 4D feature, alignment and match-between-runs core.** Use it for proteomics LFQ (gap 5) and metabolomics features alike.
4. **Open small-molecule annotation.** Combine formula/isotope scoring, entropy library search, and an openly trained fingerprint/structure model. Its value depends on gap 3, so library curation (MassBank/GNPS cleanup, CC0/CC-BY only) is part of the work.
5. **Cross-platform GUI** (Slint/egui) over the same core, covering gap 6.

Deferred: biopharma MAM (gap 8), GC×GC (gap 7), MSI (gap 10) and flux (gap 11). Each is a sizeable separate product.
