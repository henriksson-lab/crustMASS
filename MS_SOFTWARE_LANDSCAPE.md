# Mass-spectrometry analysis software: landscape overview (Dec 2026)

Compiled 2026-12-09 from five parallel research passes: open-source proteomics, commercial proteomics, open-source metabolomics, commercial metabolomics, and features/formats/instruments.

- Items marked **[v]** were checked against vendor or GitHub pages during the research.
- Unmarked items come from background knowledge. Check them before relying on them.
- Prices are rough estimates, since vendors rarely publish them.
- Version numbers move fast. Where two sources disagreed (e.g. DIA-NN 2.6/2.7 academic vs 2.5/2.8 enterprise), check the vendor page.

---

## 0. Executive summary

- **Proteomics.** DIA dominates discovery work.
  - The two reference DIA engines are **DIA-NN** (now dual-licensed: limited free academic build, paid Enterprise build via Aptila/Thermo **[v]**) and **Spectronaut** (Biognosys, majority-owned by Bruker).
  - **FragPipe** (MSFragger, which is closed and free for academics only) and **MaxQuant** (free, closed) remain the main free DDA suites. **Proteome Discoverer + CHIMERYS** dominates on Orbitrap instruments.
  - Fully open alternatives: **Sage** (Rust, MIT, DDA), **alphaDIA** (Apache, Python with a Rust backend), **OpenMS/quantms** (BSD/MIT), **Comet**, **Percolator**, **Skyline** (Apache), **MSstats**.
- **Metabolomics.**
  - The academic standard is **MZmine + SIRIUS + GNPS2** (FBMN), with **MS-DIAL** as the lipidomics/GC/EAD workhorse and **xcms** as the R reference. **MetaboAnalyst** is the standard for statistics.
  - On the commercial side, the main products are Thermo **Compound Discoverer** (+ mzCloud), Bruker **MetaboScape** (4D/CCS), Agilent **MassHunter** (Explorer 2.0), Waters **Progenesis QI**, and **LipidSearch** / **Lipostar2** for lipids.
- **Licensing is shifting toward "free for academics, paid for industry":**
  - mzmine 4 (MIT source, but binaries gated by login; PRO tier from mzio)
  - SIRIUS web services (Bright Giant)
  - METLIN (subscription)
  - DIA-NN (Enterprise build)
  - MSFragger (Fragmatics)

  Permissive, high-performance engines are scarce. The clearest gap is a **permissive, fast, library-free DIA engine**.
- **Consolidation.** Bruker owns Biognosys and biocrates. Danaher owns SCIEX and Genedata. Siemens owns Dotmatics, which owns Protein Metrics. Waters merged with BD Biosciences & Diagnostic Solutions. Thermo owns Olink.
- **Trends:**
  - deep-learning rescoring and prediction of fragment intensities, RT and CCS are now everywhere
  - transfer learning per dataset
  - Astral and timsTOF data volumes
  - Parquet/columnar output formats (mzPeak, QPX)
  - Rust cores inside Python tools (alphaDIA, MS2Rescore, rustims)
  - LLM assistants in vendor software (SCIEX OS 5.0, mzio mzassist)

---

## 1. Canonical analysis features

### 1a. Proteomics (bottom-up)
| Step | Key algorithms | Reference implementations |
|---|---|---|
| Raw reading | Vendor SDKs, open decoders | msconvert, ThermoRawFileParser, mzdata (Rust), timsrust |
| Centroiding | Vendor centroids; continuous wavelet transform (CWT) / local maxima + apex fit | OpenMS PeakPickerHiRes, pwiz |
| Calibration | Lock mass; post-hoc recalibration from first-pass IDs | MaxQuant, MSFragger, Sage |
| MS1 features | Isotope-envelope tracing in 3D/4D | MaxQuant, Dinosaur, biosaur2, IonQuant, OpenMS |
| Deisotoping / deconvolution | Averagine, THRASH, FLASHDeconv, UniDec | ms_deisotope, OpenMS, TopFD |
| RT alignment | LOESS on shared IDs, iRT, OBI-Warp | MaxQuant MBR, IonQuant, Skyline |
| Ion mobility | 1/K0→CCS (Mason–Schamp), IM-aware extraction, predicted IM | timsrust, alphatims, DIA-NN, MaxQuant 4D |
| DDA search | Fragment index (MSFragger, Sage), XCorr (Comet), open/mass-offset search, chimeric search | MSFragger, Sage, Comet, Andromeda, Mascot, SEQUEST/CHIMERYS |
| Library search | Dot product / entropy; predicted libraries | SpectraST, EasyPQP, DIA-NN, Spectronaut |
| DIA (peptide-centric) | XIC extraction + co-elution scoring + semi-supervised discriminant / NN | DIA-NN, Spectronaut, OpenSWATH+PyProphet, Skyline, EncyclopeDIA, alphaDIA |
| DIA (spectrum-centric) | Pseudo-MS2 deconvolution, then DDA search | DIA-Umpire, MSFragger-DIA, diaTracer, directDIA |
| FDR | Target-decoy; q-values at PSM, peptide and protein levels; picked-protein FDR; entrapment | Percolator, Philosopher, PyProphet |
| Rescoring | SVM / GBDT over predicted RT, MS2 and CCS features | Percolator, MS2Rescore, Oktoberfest, MSBooster, CHIMERYS |
| Protein inference | Parsimony, ProteinProphet, Fido/EPIFANY | ProteinProphet, Philosopher, OpenMS |
| LFQ | MaxLFQ, directLFQ, QuantUMS | MaxQuant, IonQuant, DIA-NN, iq |
| Isobaric (TMT/iTRAQ) | Reporter extraction, impurity correction, SPS-MS3/RTS | PD, MaxQuant, TMT-Integrator, Sage |
| SILAC / plexDIA | Paired isotope features; channel translation | MaxQuant, DIA-NN plexDIA |
| Normalization / imputation | Median, VSN, RT-dependent; Perseus down-shift, MinProb, QRILC | Perseus, MSstats, proDA |
| Statistics | limma, mixed models (MSstats), DEqMS, msqrob2 | MSstats, limma, Perseus |
| QC | ID-free and ID-based metrics; mzQC | RawTools, PTXQC, AutoQC/Panorama, pmultiqc |

### 1b. Untargeted metabolomics / lipidomics
| Step | Key algorithms | Reference implementations |
|---|---|---|
| Feature detection | ROI + CWT (**centWave**), ADAP, MS-DIAL peak spotting, mass tracks (asari) | xcms, MZmine, MS-DIAL, OpenMS FFM, asari |
| Alignment / gap filling | OBI-Warp, LOESS, join aligner/RANSAC | xcms, MZmine, MS-DIAL |
| Adduct, in-source fragment and isotope grouping | Correlation grouping, ion identity networking (IIN) | CAMERA, CliqueMS, RAMClustR, MZmine IIN |
| MS2 library match | Cosine, modified cosine, **spectral entropy** / Flash Entropy, Spec2Vec, MS2DeepScore, DreaMS | MS-DIAL, MZmine, matchms, GNPS2 |
| In-silico ID | Fragmentation trees, CSI:FingerID, CANOPUS, COSMIC, MetFrag, CFM-ID, MS-FINDER, MSNovelist | SIRIUS, MetFrag, MS-FINDER |
| Molecular networking | Modified-cosine graph, FBMN, IIMN, MASST | GNPS2, MZmine |
| Confidence | Schymanski levels 1–5; MSI levels 1–4 | Mostly assigned by hand |
| Drift / batch correction | QC-RLSC LOESS, SERRF, PQN, IS normalization | pmp, statTarget, MetaboAnalyst |
| Statistics / pathways | PCA/PLS-DA, mummichog, enrichment | MetaboAnalyst |
| GC-MS | AMDIS-style deconvolution, RI, EI library search | AMDIS, MS-DIAL, MZmine ADAP-GC, eRah |
| FDR | Weak: decoy libraries (passatutto), COSMIC | SIRIUS |

### 1c. Feature matrix (Y native, P partial or plugin, – none)
| Capability | MaxQuant | FragPipe | DIA-NN | Spectronaut | PD | Skyline | MZmine | MS-DIAL | Compound Discoverer | xcms | SIRIUS | OpenMS | alphaDIA | Sage |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Domain | Prot | Prot | Prot | Prot | Prot | Both (targeted) | Metab | Metab/Lipid | Metab | Metab | Metab ID | Both | Prot | Prot |
| DDA DB search | Y | Y | – | P | Y | – | – | – | – | – | – | Y | – | Y |
| Open search | P | Y | – | – | P | – | – | – | – | – | – | P | – | Y |
| DIA peptide-centric | Y | P | Y | Y | P | Y | – | Y | – | – | – | Y | Y | – |
| DIA spectrum-centric | – | Y | – | Y | Y | – | – | P | – | – | – | P | – | P |
| Predicted libraries | Y | Y | Y | Y | Y | P | – | – | – | – | – | P | Y | – |
| ML rescoring | P | Y | Y | Y | Y | mProphet | – | – | – | – | – | Y | Y | Y |
| LFQ | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | – | Y | Y | Y |
| TMT | Y | Y | – | P | Y | P | – | – | – | – | – | Y | – | Y |
| SILAC / plex | Y | Y | Y | Y | Y | Y | – | – | – | – | – | Y | P | – |
| Ion mobility | Y | Y | Y | Y | P | Y | Y | Y | P | P | P | P | Y | Y |
| Small-molecule ID | – | – | – | – | – | Y | Y | Y | Y | P | Y | Y | – | – |
| Molecular networking | – | – | – | – | – | – | Y | export | P | export | P | P | – | – |
| Platform | Win/Linux | Win/Linux | Win/Linux | Win (+Linux) | Win | Win | Cross | Win (+console) | Win | R | Cross | Cross | Cross | Cross |
| License | Free, closed | Mixed (MSFragger academic) | Academic limited / Enterprise paid | Commercial | Commercial | Apache-2 | MIT source; gated binaries | LGPL source / CC-BY binary | Commercial | GPL | Academic free / commercial | BSD-3 | Apache-2 | MIT |

---

## 2. Proteomics: open-source and free academic

### Search engines
| Tool | Language | License | Modes | Notes |
|---|---|---|---|---|
| MaxQuant (Andromeda, MaxDIA) | C#/.NET | **Free, closed** | DDA, DIA, LFQ, TMT, SILAC, PASEF | MaxLFQ, MBR; the historical standard (20k+ citations); v2.7.x adds SDRF export **[v]** |
| MSFragger (in FragPipe) | Java | Free academic, closed; commercial via Fragmatics **[v]** | DDA, DIA, open, glyco, XL | Fragment index; v4.4 **[v]** |
| **Sage** | **Rust** | **MIT** | DDA, LFQ, TMT; diaPASEF in beta | 327 stars; v0.14.7 stable, v0.15 betas **[v]**; releases have slowed |
| Comet | C++ | Apache-2 | DDA, TMT, real-time search | v2026.03.0 (Oct 2026) **[v]** |
| MS-GF+ | Java | BSD-like | DDA | Maintenance mode |
| X!Tandem | C++ | Artistic | DDA | Legacy |
| MetaMorpheus | C# | MIT | DDA, XL, glyco, top-down, G-PTM-D | v1.1.16 (Nov 2026) **[v]** |
| pFind 3 Studio (pLink, pGlyco, pTop) | C++ | Free, closed | DDA, open | Strong user base in Asia |
| Crux / Tide | C++ | Apache-2 | DDA | Noble lab |

### DIA
| Tool | License | Notes |
|---|---|---|
| **DIA-NN** | Academic build free with limited features; full Enterprise build paid (Aptila / Thermo) **[v]** | De facto DIA standard; QuantUMS, plexDIA, fine-tunable DL models; ~500 stars **[v]** |
| **alphaDIA** | **Apache-2** | Python with a **Rust backend**; transfer learning; v2.7.0 (Dec 2026) **[v]** |
| FragPipe-DIA (diaTracer) | Mixed | Synchro- and slice-PASEF **[v]** |
| OpenSWATH + PyProphet | BSD | OpenMS 3.5 auto-iRT **[v]** |
| EncyclopeDIA | Apache-2 | Chromatogram libraries |
| MaxDIA | Free, closed | |

### Quantification, FDR and rescoring
| Tool | License | Notes |
|---|---|---|
| IonQuant | Academic | MaxLFQ-style with MBR FDR |
| FlashLFQ | LGPL | Fast LFQ for MetaMorpheus |
| OpenMS ProteomicsLFQ / Isobaric | BSD-3 | OpenMS 3.6.0: Parquet, native .d/.raw readers, KNIME plugin removed **[v]** |
| directLFQ, iq | Apache / BSD | Protein roll-up |
| Percolator | Apache-2 | Reference SVM rescoring |
| mokapot | Apache-2 | **Stagnant** (last release v0.10.0, 2023) **[v]**; dropped downstream |
| MS2Rescore 4 | Apache-2 | Own "ristretto" rescorer; Rust features **[v]** |
| Oktoberfest 1.0 / Prosit / Koina | MIT / Apache | Koina serves prediction models |
| MSBooster | Academic | Transfer learning inside FragPipe |
| TPP (Peptide/iProphet/ProteinProphet) | LGPL | Classic |

### De novo
| Tool | License | Notes |
|---|---|---|
| Casanovo | Apache-2 | Transformer; db_search mode; v5.2.2 **[v]** |
| InstaNovo / InstaNovo+ | Apache-2 (check model weights) | Diffusion refinement; v1.2.x **[v]** |
| PrimeNovo, ContraNovo, π-HelixNovo | MIT / Apache | Research code |

### Targeted, statistics and pipelines
| Tool | License | Notes |
|---|---|---|
| **Skyline** | Apache-2 | v26.1 **[v]**; SRM, PRM, DIA, small molecules; Panorama |
| Perseus | Free, closed | MaxQuant downstream |
| MSstats family (incl. MSstats+) | Artistic-2 | Mixed models **[v]** |
| limma, DEqMS, proDA, msqrob2, QFeatures | GPL / Artistic | R |
| **FragPipe 24** | GUI open + academic modules | Most complete free GUI suite; bundles Skyline **[v]** |
| **quantms** (nf-core) | MIT | v1.10.0; DIA split out into quantmsdiann; QPX output **[v]** |
| TPP, SearchGUI/PeptideShaker, Galaxy-P | Open | |

### Libraries
| Library | Language | Purpose |
|---|---|---|
| ProteoWizard msconvert | C++ (vendor DLLs on Windows) | Universal converter |
| ThermoRawFileParser | C# cross-platform | Thermo .raw to mzML |
| timsrust / rustims / sagepy | Rust (+ Python) | timsTOF access, simulation, Sage bindings |
| pyteomics, spectrum_utils, pyOpenMS | Python | I/O, mass calculation, plotting |
| AlphaBase, AlphaRaw, AlphaTims, AlphaPeptDeep (v1.5.1 **[v]**) | Python | MannLabs ecosystem; the original AlphaPept is superseded |
| mzLib, MS2PIP, DeepLC, IM2Deep, psm_utils, DLomix | C# / Python | |

### Specialised areas
| Area | Tools |
|---|---|
| Crosslinking | xiSEARCH/xiFDR (Apache), pLink, MSFragger-XL, MeroX, Kojak, OpenPepXL |
| Top-down | TopPIC suite, FLASHDeconv/FLASHTnT, pTop, ProSight Lite (free) |
| Glyco | MSFragger-Glyco + PTM-Shepherd, pGlyco 3, O-Pair, GlycReSoft |
| Immunopeptidomics | MHCquant2, MS2Rescore immuno models, AlphaPeptDeep HLA, NetMHCpan, MHCflurry |
| Single-cell | DIA-NN plexDIA, scp (Bioconductor), sceptre, QuantQC |
| Metaproteomics / proteogenomics | MetaLab, Unipept, Galaxy-P, PepQuery2 |

---

## 3. Proteomics: commercial

### Vendor consolidation
| Event | Date |
|---|---|
| Bruker takes majority ownership of Biognosys (Spectronaut) | Jan 2023 |
| Thermo buys Olink (affinity proteomics, not MS) | 2023 |
| Danaher buys Genedata | Aug 2024 |
| Siemens buys Dotmatics, owner of Protein Metrics ($5.1B) **[v]** | closed Jul 2025 |
| Waters + BD Biosciences & Diagnostic Solutions **[v]** | closed Feb 2026 |
| Illumina buys SomaLogic (aptamer proteomics, not MS) | 2025 |
| DIA-NN becomes dual-licensed (Aptila Enterprise) | 2024–25 |

### Discovery (DDA, TMT, LFQ)
| Product | Vendor | Tie-in | Notes | Price (est.) |
|---|---|---|---|---|
| **Proteome Discoverer 3.3** + CHIMERYS / INFERYS | Thermo / MSAID | Thermo only | De facto Orbitrap standard; 3.3 adds PRM and Ardia **[v]** | Perpetual ~$10–25k + CHIMERYS subscription |
| **CHIMERYS 5 / MSAID Platform** | MSAID | Thermo-centric | Deconvolutes chimeric spectra with DL; cloud SaaS **[v]** | Subscription |
| **Mascot Server 3.1** | Matrix Science | Neutral | Core-facility anchor; 3.2 release candidate **[v]** | Per CPU, ~£5–30k |
| **PEAKS Studio / Online 13** | Bioinformatics Solutions Inc. | Neutral | Best de novo; DIA; ProteoformX | ~$5–20k |
| **Scaffold 5 / DDA / Q+S / PTM / DIA** | Proteome Software | Neutral (post-search) | Core-facility reporting | ~$3–10k per module |
| ProteinPilot | SCIEX | SCIEX | Legacy | |
| Spectrum Mill | Agilent | Agilent-centric | Niche | |
| Progenesis QI for Proteomics | Waters (Nonlinear) | Neutral import | Legacy, slow development | ~$10–20k |
| PLGS / waters_connect | Waters | Waters | MSᴱ; moving to waters_connect | |

### DIA
| Product | Notes |
|---|---|
| **Spectronaut 20.x / 21** (Biognosys, majority Bruker) | Commercial DIA leader; vendor-neutral; Kuiper engine; v21 at ASMS 2026 **[v]**; ~$10–30k per seat per year (est.) |
| **DIA-NN Enterprise** (Aptila, Thermo) | Fastest; CLI-first; integrated in SCIEX OneOmics |
| PEAKS DIA, Scaffold DIA, CHIMERYS DIA, ProteoScape DIA | Challengers |

### Biopharma (intact mass, peptide mapping, multi-attribute method (MAM), glyco)
| Product | Vendor | Notes |
|---|---|---|
| **Byos / Byonic / Byosphere** 5.12 → 6.x | Protein Metrics (Dotmatics → Siemens) | Biopharma standard; Byonic leads for glyco **[v]** |
| **BioPharma Finder 5.3** | Thermo | Orbitrap intact mass and peptide mapping |
| **Genedata Expressionist 2025.1** | Genedata (Danaher) | GxP MAM; enterprise pricing at six figures |
| waters_connect | Waters | Compliant QC |
| MassHunter BioConfirm 14 | Agilent | |
| SCIEX OS 5.0 (Biologics Explorer) | SCIEX | EAD; AI assistant; Analyst retired in 2027 **[v]** |
| PEAKS AB 3.5, GlycanFinder | BSI | De novo mAb sequencing |
| GlycoScape | Bruker | timsTOF glyco, bundled |

### Targeted, top-down and cloud
| Product | Notes |
|---|---|
| SpectroDive (Biognosys) | SRM/PRM; Skyline (free) dominates this niche |
| ProSight PD / Native / Lite | Top-down standard (Proteinaceous) |
| OmniScape (Bruker) | timsOmni top-down |
| **ProteoScape** (ex-PaSER, TIMScore) | Bruker GPU real-time search; Kuiper; AI de novo **[v]** |
| OneOmics (SCIEX cloud), PEAKS Online, Seer PAS, Ardia | Cloud and server platforms |
| Protein Prospector (UCSF) | Free web tools |

---

## 4. Metabolomics and lipidomics: open-source and free

Status notes **[v]**:
- **mzmine 4.11**: source is MIT, but binaries are login-gated (free for academics, PRO for commercial use).
- **SIRIUS 6.6.4**: web services need an account (free academic, Bright Giant for commercial use).
- **MS-DIAL 5.5**, **OpenMS 3.6.0**, **MetaboAnalyst 6.0**.
- **GNPS → GNPS2**: users are being moved to GNPS2.
- **XCMS Online**: legacy.

### Processing
| Tool | Language | License | Data | Notes |
|---|---|---|---|---|
| **mzmine 4** | Java | MIT source; gated binaries | LC, GC, IMS, MSI | ADAP, IIN, SIRIUS/GNPS export; monthly releases; DreaMS integration |
| **MS-DIAL 5** | C#/.NET | LGPL source / CC-BY binary | LC, GC, IMS, DIA, EAD | Lipid annotation down to C=C position; very active |
| **xcms** | R/Bioconductor | GPL | LC, GC | centWave, obiwarp; Spectra ecosystem |
| OpenMS / pyOpenMS / UmetaFlow | C++ / Python | BSD-3 | LC | FeatureFinderMetabo, SIRIUS adapter |
| asari | Python | BSD-3 | LC | Mass-track approach, no alignment step |
| patRoon | R | GPL-3 | LC (environmental) | Wraps xcms, OpenMS, mzmine, SIRIUS, MetFrag |
| tidymass | R | MIT | LC | Development slowing |
| El-MAVEN | C++ | GPL | LC | Dormant |
| Skyline small molecule | C# | Apache-2 | Targeted | |
| CAMERA, IPO, MetaboAnnotation | R | GPL / Artistic | | CAMERA and IPO are legacy |

### Annotation, ML and networking
| Tool | License | Notes |
|---|---|---|
| **SIRIUS 6** (CSI:FingerID, CANOPUS, ZODIAC, MSNovelist, COSMIC) | Source open; services academic-free / paid commercial | Field standard |
| MS-FINDER, MetFrag, CFM-ID 4 | Open | |
| **matchms**, Spec2Vec, MS2DeepScore 2, MS2Query | Apache-2 | Python ecosystem |
| **DreaMS** | Open | Self-supervised foundation model (Nat Biotech 2025); 201M-spectrum Atlas **[v]** |
| MIST, ICEBERG, DiffMS, MassSpecGym | MIT | ML research and benchmarks |
| RDKit | BSD-3 | Infrastructure |
| **GNPS2**, FBMN, IIMN, MASST family | Free | Molecular networking |

### Statistics, lipids, GC, imaging, flux
| Area | Tools |
|---|---|
| Statistics / pathways | **MetaboAnalyst 6.0** + MetaboAnalystR 4.0, W4M (Galaxy), mummichog, POMA, ropls |
| Lipidomics | MS-DIAL, mzmine lipids, LipidXplorer, Goslin (nomenclature), LipidCreator/LipidSpace, Skyline; LipidHunter and LipiDex dormant |
| GC-MS | AMDIS (frozen), MS-DIAL GC, mzmine ADAP-GC, eRah, NIST MS Search |
| MS imaging | Cardinal 3, **METASPACE**, msIQuant, pyimzML, MSiReader |
| Isotope / flux | IsoCor 2, AccuCor, El-MAVEN, INCA, 13CFLUX |
| Pipelines | Galaxy/W4M, nf-core/metaboigniter, Snakemake (UmetaFlow), RforMassSpectrometry |

### Libraries and databases
- **Open**: MassBank, MoNA, GNPS libraries, HMDB 5 (commercial use needs a license), LIPID MAPS, MetaboLights, Metabolomics Workbench, PubChemLite, COCONUT.
- **Paid**: METLIN (subscription), NIST 23, Wiley.

---

## 5. Metabolomics and lipidomics: commercial

### By vendor
| Vendor | Products | Notes |
|---|---|---|
| **Thermo** | **Compound Discoverer 3.5** (+ LipidSearch node), TraceFinder 5.3, LipidSearch, FreeStyle, **mzCloud** (>16.5M spectra), mzVault, Mass Frontier 8.1 | Leader in untargeted high-resolution accurate-mass (HRAM) work; Thermo .raw only; Windows **[v]** |
| **Agilent** | MassHunter 14 Qual/Quant, **MassHunter Explorer 2.0** (exports to SIRIUS/NIST), Profinder, MPP, PCDL/ChemVista, Lipid Annotator, VistaFlux (availability unclear) | Strong at targeted quantitation **[v]** |
| **SCIEX** | SCIEX OS 5.0 (Analytics, AI assistant), MarkerView (folded into SCIEX OS), LipidView (legacy), Molecule Profiler | Partners with **MS-DIAL and mzmine** for discovery work **[v]** |
| **Waters** | Progenesis QI, waters_connect 4.x (mzML export), TargetLynx, **Lipostar2** (Molecular Discovery) | Pushes data out to third-party tools **[v]** |
| **Bruker** | **MetaboScape 2026b** (4D, CCS, neXus), TASQ, **SCiLS Lab** (MSI standard), **biocrates** kits (MxP Quant 500/1000, WebIDQ) | timsMetabo instrument; most coherent strategy **[v]** |
| **Shimadzu** | LabSolutions Insight / Profiler, method packages (>1,900 metabolites) | Targeted |
| **LECO** | ChromaTOF (Sync, Tile) | GC×GC-TOF |

### Vendor-neutral, services and AI
| Product | Notes |
|---|---|
| Genedata Expressionist | Enterprise and GxP |
| ACD/Labs MS Workbook / Spectrus v2025 | Pharma structure work |
| Mnova MSChrom (Mestrelab / Bruker SciY) | Chemistry labs |
| **mzmine PRO + mzassist** (mzio) | Open core with an AI/MCP layer (Nov 2026) **[v]** |
| SIRIUS commercial (Bright Giant) | |
| Lipostar2 | Free for academics; commercial |
| Metabolon (Splash & Ripple), biocrates | Services and kits |
| Matterworks (Pyxis), ReviveMed (mzLearn), Enveda (MS2Mol, in-house) | AI-native companies |

### Spectral libraries
| Library | Size | Access |
|---|---|---|
| NIST 23 | MS/MS 2.37M spectra / 51.5k compounds; EI ~350k | One-time purchase ~$2–5k |
| Wiley Registry / NIST 2023 | >3M spectra | Perpetual or KnowItAll subscription |
| mzCloud 2.0 | >16.5M, MSⁿ | Free web; bundled with CD |
| METLIN Gen2 | Claims 860k standards | Paid subscription; free MS/MS search retired **[v]** |
| MassBank, GNPS, MoNA | | Free |

---

## 6. File formats and vendor access

| Format | Official access | Open / Rust access |
|---|---|---|
| **Thermo .raw** | RawFileReader (.NET, cross-platform; proprietary, no GPL linking, limits on redistribution) | `thermorawfilereader` crate (hosts .NET) via mzdata `thermo` feature; `opentfraw` (pure Rust, reverse-engineered, unvalidated); `openreadout` (clean-room) |
| **Bruker .d TDF/TSF/BAF, miniTDF** | TDF-SDK (timsdata.dll/.so) | **timsrust**, rustims, opentims, alphatims, openreadout-bruker-tims |
| SCIEX .wiff/.wiff2 | Windows DLLs inside pwiz | No mature Rust reader; use pwiz under Wine/Docker |
| Waters .raw | MassLynx SDK (Windows) | pwiz; openreadout lists it |
| Agilent .d | MassHunter DAC (Windows) | pwiz; openreadout lists it |
| Shimadzu .lcd | DLL in pwiz | Little |
| **mzML** (+ Numpress), mzMLb, MGF, imzML | Open | **mzdata** (v0.70.1, Dec 2026) **[v]** |
| **mzPeak** (Parquet-in-ZIP; JPR Oct 2025; PSI draft) | Open | Rust reference implementation exists; **best candidate native storage** |
| mzIdentML, mzTab, mzTab-M 2.0, mzSpecLib, mzPAF, ProForma 2.0, USI, PROXI, SDRF, mzQC | PSI standards | mzcore (ex-rustyms) covers ProForma and fragments |
| QPX / quantms.io, DIA-NN report.parquet | Parquet | arrow-rs, polars |

Rust building blocks: mzdata, mzpeaks, mzsignal, timsrust, sage, mzcore, thermorawfilereader, openreadout, arrow-rs/parquet, polars/DataFusion, rusqlite, zstd, quick-xml, netcorehost, rayon, ort/candle/burn (ONNX predictors).

---

## 7. Instruments driving software needs
- **Orbitrap Astral / Astral Zoom**: up to 270 Hz MS2, narrow-window DIA, 10⁵–10⁶ spectra per run, TMT 32-plex. Needs I/O efficiency and cohorts of thousands of runs.
- **timsTOF Ultra 2 / timsOmni**: dia-, synchro-, midia- and slice-PASEF. Sparse 4D frames; electron-based fragmentation. ProteoScape does real-time GPU search.
- **SCIEX ZenoTOF 7600+ / 8600**: Zeno trap, EAD (lipid C=C, glyco), ZT Scan DIA with a scanning quadrupole.
- **Waters Xevo MRT** (multi-reflecting TOF, 100k resolution at 100 Hz), Cyclic IMS; MOBILion SLIM (Waters, Nov 2026).
- **Agilent 6560 DTIMS**: primary CCS reference.
- **Multiplexed and single-cell**: plexDIA, timePlex, SCoPE2, label-free single-cell on Astral and timsTOF.

---

## 8. Gaps and opportunities (for a Rust implementation)
1. **Permissive, fast, library-free DIA engine** (Astral- and diaPASEF-aware). DIA-NN is now restricted, Spectronaut is commercial, and alphaDIA is Python.
2. **Vendor readers**: one pluggable reader trait with SDK backends and clean-room backends, cross-validated against each other. SCIEX, Waters and Agilent still need Windows.
3. **Scale**: out-of-core MBR and global FDR across 1,000+ runs; streaming per-run processing with a cheap global merge; zero-copy Arrow and mmap.
4. **Columnar or cloud-native**: native mzPeak, QPX and mzTab-M output; queryable with DuckDB or Polars.
5. **Reproducibility**: deterministic reductions, a single static binary, and embedded provenance (SDRF, mzQC). Integrate with nf-core.
6. **Unified proteomics and metabolomics core**: the shared I/O, centroiding, 4D features, alignment, gap filling, spectral similarity, QC and statistics. No tool does both well today.
7. **Metabolomics rigor**: decoy-based annotation FDR, automatic Schymanski levels, CCS-aware scoring, and unified adduct and in-source-fragment grouping.
8. **ML without Python**: ONNX predictors (Prosit, AlphaPeptDeep, MS2PIP, DeepLC, IM2Deep) via ort/candle, plus on-the-fly transfer learning.
9. **New acquisition schemes as first-class modes**: scanning-quad DIA, synchro/midia-PASEF, EAD/ETD c/z ions, high-plex TMT.
10. **FDR validity**: built-in entrapment diagnostics.
11. **Fast cross-platform 4D viewer**: egui, Slint or WASM.

**Suggested build order:**
1. Readers: mzdata, timsrust, Thermo behind a feature flag, openreadout as fallback.
2. mzPeak storage.
3. 4D feature finder and calibration.
4. DDA search (reuse or extend Sage).
5. Library-free DIA with ONNX predictors and a Percolator-style rescorer.
6. MaxLFQ, directLFQ and QuantUMS-style quantification.
7. Metabolomics layer: centWave/ADAP equivalents, entropy search, IIMN, SIRIUS interop.
8. Outputs: Parquet/QPX, mzTab(-M), mzQC.

---

## 9. Key sources
- DIA-NN: https://github.com/vdemichev/DiaNN
- FragPipe: https://github.com/Nesvilab/FragPipe/releases
- Sage: https://github.com/lazear/sage
- alphaDIA: https://github.com/MannLabs/alphadia
- OpenMS: https://github.com/OpenMS/OpenMS/releases
- quantms: https://github.com/bigbio/quantms
- MS2Rescore: https://github.com/compomics/ms2rescore
- Casanovo: https://github.com/Noble-Lab/casanovo
- Skyline: https://skyline.ms
- mzmine: https://github.com/mzmine/mzmine/releases (licensing: https://mzmine.github.io/mzmine_documentation/services/users.html)
- SIRIUS licensing: https://boecker-lab.github.io/docs.sirius.github.io/account-and-license
- MS-DIAL: https://github.com/systemsomicslab/MsdialWorkbench/releases
- GNPS2 FBMN: https://wang-bioinformatics-lab.github.io/GNPS2_Documentation/fbmn
- MetaboAnalyst: https://metaboanalyst.ca
- DreaMS: https://github.com/pluskal-lab/DreaMS
- Spectronaut 20: https://biognosys.com/resources/spectronaut20-release-notes/
- Proteome Discoverer 3.2: https://docs.thermofisher.com/r/Proteome-Discoverer-Software-3.2-Release-Notes/1786260107v3en-US2364306699
- Siemens–Dotmatics: https://press.siemens.com/global/en/pressrelease/siemens-acquires-dotmatics-extend-ai-powered-software-portfolio-life-sciences
- Compound Discoverer 3.5: https://docs.thermofisher.com/v/u/Compound-Discoverer-3.5-Release-Notes
- MassHunter Explorer: https://www.agilent.com/en/product/software-informatics/mass-spectrometry-software/data-analysis/masshunter-explorer
- SCIEX OS 5.0: https://download.sciex.com/SCIEXOS-5.0-release-notes.pdf
- Bruker–biocrates: https://www.bruker.com/en/news-and-events/news/2025/bruker-announces-acquisition-of-biocrates.html
- mzio mzassist: https://www.selectscience.net/article/mzio-launches-vendor-neutral-ai-control-layer-for-multimodal-mass-spectrometry-data-processing
- METLIN: https://www.re3data.org/repository/r3d100012311
- mzPeak: https://www.psidev.info/mzpeak (paper: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12604042/)
- mzdata: https://docs.rs/crate/mzdata/latest
- timsrust: https://github.com/mannlabs/timsrust
- openreadout: https://github.com/openreadout/openreadout
- opentfraw: https://docs.rs/crate/opentfraw
- Thermo RawFileReader: https://github.com/thermofisherlsms/RawFileReader
