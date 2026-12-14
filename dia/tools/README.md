# Tools

`export_peptdeep.py` exports the AlphaPeptDeep generic MS2, RT and CCS models
(Apache-2.0, MannLabs) to ONNX, writes the modification feature table
(`peptdeep_features.json`), and writes reference predictions made through
peptdeep's own interfaces (`peptdeep_reference.json`). `check_onnx.py`
compares the ONNX models, run with onnxruntime, against those references.

Set up (any directory outside the data):

    uv venv -p 3.11 venv && VIRTUAL_ENV=venv uv pip install peptdeep onnx onnxruntime
    curl -LO https://github.com/MannLabs/alphapeptdeep/releases/download/pre-trained-models/pretrained_models_v3.zip
    venv/bin/python -I export_peptdeep.py pretrained_models_v3.zip <outdir>
    venv/bin/python -I check_onnx.py <outdir>

Tested with peptdeep 1.5.1 and torch 2.15. The weights are loaded with
`torch.load(..., weights_only=True)`. peptdeep 1.5.1 returns zero MS2
predictions for input that is not sorted by peptide length, so the reference
precursors are sorted by length first.

The exported ONNX files are derived from the AlphaPeptDeep weights
(Apache-2.0, Copyright 2020 MannLabs). When distributing them, include
the AlphaPeptDeep license (the `LICENSE.txt` of its repository) in the
output directory.

The Rust test `predict::tests::matches_peptdeep` runs when `MASSDIA_PEPTDEEP`
names the output directory. On this machine the exported models are in
`/husky/otherdataset/ms/models/peptdeep/onnx`.
