#!/bin/bash
# Run massmetab and the reference feature finders on a benchmark dataset.
#
#   metab/tools/bench_run.sh <bench_dir> [pos|neg] [openms_noise]
#
# <bench_dir>/raw/*.raw are the Thermo runs. Writes:
#   <bench_dir>/mzml/<run>.mzML         centroided mzML (examples/to_mzml)
#   <bench_dir>/ours/<run>.tsv          massmetab features (default params)
#   <bench_dir>/ref/openms/<run>.tsv    pyopenms FeatureFinderMetabo per run
#   <bench_dir>/ref/asari/<run>.tsv     asari (default params, all runs
#                                       together), split per run
#   <bench_dir>/ref/asari/project/      asari's own output
#   <bench_dir>/logs/
# Existing outputs are kept; delete them to rerun a step.
# Needs the venv at $VENV (default /husky/temp/metab/venv) with
# asari-metabolomics and pyopenms, and is run from anywhere in the repo.
set -euo pipefail
B=$(realpath "$1")
MODE=${2:-pos}
NOISE=${3:-1e4}
VENV=${VENV:-/husky/temp/metab/venv}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
TOOLS=$REPO/metab/tools
JOBS=${JOBS:-5}

cd "$REPO"
cargo build --release -p massrust-metab --bin massmetab --example to_mzml
BIN=$REPO/target/release
mkdir -p "$B"/{mzml,ours,ref/openms,ref/asari,logs}

for raw in "$B"/raw/*.raw; do
    run=$(basename "$raw" .raw)
    [ -s "$B/mzml/$run.mzML" ] || "$BIN/examples/to_mzml" "$raw" "$B/mzml/$run.mzML"
    [ -s "$B/ours/$run.tsv" ] || "$BIN/massmetab" features "$raw" -o "$B/ours/$run.tsv" 2> "$B/logs/ours_$run.log"
done

ls "$B"/mzml/*.mzML | xargs -P "$JOBS" -I{} bash -c '
    run=$(basename {} .mzML)
    [ -s "'"$B"'/ref/openms/$run.tsv" ] || "'"$VENV"'/bin/python" -I "'"$TOOLS"'/ref_features.py" openms {} \
        "'"$B"'/ref/openms/$run.tsv" --ppm 10 --noise '"$NOISE"' --fwhm 5 2> "'"$B"'/logs/openms_$run.log"'

if [ ! -d "$B/ref/asari/project" ]; then
    rm -rf "$B/ref/asari/tmp"
    "$VENV/bin/asari" process --mode "$MODE" --input "$B/mzml" --output "$B/ref/asari/tmp" > "$B/logs/asari.log" 2>&1
    mv "$B"/ref/asari/tmp/asari_project_* "$B/ref/asari/project"
    rmdir "$B/ref/asari/tmp"
fi
"$VENV/bin/python" -I "$TOOLS/ref_features.py" asari "$B/ref/asari/project" "$B/ref/asari"
