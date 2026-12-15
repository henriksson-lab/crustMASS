# Native reader comparisons

Run `validation/run_readers.sh` with `READER_DATA` pointing to the fixture root.
Set `READER_REQUIRE_DATA=1` to fail when any requested pair is missing. Pass a
name fragment to run a subset. The manifest records per-fixture comparison options.

- Thermo and Bruker TDF fixtures are in `mzdata/test/data`. The TDF check aligns
  individual m/z and mobility points and uses the vendor export's spectrum order.
- Store the Agilent, Waters, Shimadzu, and Bruker TSF ProteoWizard test data
  under `vendor/<vendor>/`. The BAF pair is in
  `Reader_Bruker_Test.data.tar.bz2` at ProteoWizard commit
  `699dd48953f81e4b14a02e5ae018a3f13c3b3b54`. Extract
  `Reader_Bruker_Test.data/CsI_Pos_0_G1_000003*` into `vendor/`. [ProteoWizard vendor fixtures](https://github.com/ProteoWizard/pwiz/tree/master/pwiz/data/vendor_readers)
- For ChemStation, unpack `x_FSFA_HL_GC_O7C_1.D.zip` into `vendor/` and
  run the command below with `rainbow-api==1.5.2` installed. This comparison
  covers m/z, intensity, and times for nonzero points. [MetaboLights MTBLS75](https://www.ebi.ac.uk/metabolights/MTBLS75)

```bash
mkdir -p "$READER_DATA/vendor/chemstation-ref"
python3 validation/chemstation_reference.py \
  "$READER_DATA/vendor/x_FSFA_HL_GC_O7C_1.D" \
  "$READER_DATA/vendor/chemstation-ref/MTBLS75.mzML"
```

Export the SCIEX files with ProteoWizard's vendor-enabled `msconvert --mzML --64`.
The Basic Quant transition reference comes from exporting its paired legacy
`.wiff`. The scheduled MRM-HR reference comes from exporting the deposited
`.wiff2`. [SCIEX training data](https://sciex.com/support/software-support/software-downloads) · [MassIVE MSV000095995](https://massive.ucsd.edu/ProteoSAFe/dataset.jsp?accession=MSV000095995)
