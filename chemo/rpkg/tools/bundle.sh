#!/bin/sh
# Build a self-contained source package: copies the chemo crate into
# src/rust/chemo-core, points the R crate at it and lets cargo build inside
# the package. In the repository, the R crate uses the crate three levels up
# and builds under $CHEMO_R_TARGET.
#
# Usage: tools/bundle.sh [output-dir]      (default /husky/temp/chemo-rbuild)
#        then R CMD check output-dir/chemo_*.tar.gz
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
crate=$(cd "$here/../" && pwd)
out=${1:-/husky/temp/chemo-rbuild}
stage="$out/stage/chemo"
rm -rf "$out/stage"
mkdir -p "$stage"
(cd "$here" && tar --exclude=src/rust/target --exclude='src/*.o' --exclude='src/*.so' -cf - .) | (cd "$stage" && tar -xf -)
mkdir -p "$stage/src/rust/chemo-core"
cp "$crate/Cargo.toml" "$stage/src/rust/chemo-core/"
cp -r "$crate/src" "$stage/src/rust/chemo-core/"
sed -i 's|path = "../../.."|path = "chemo-core"|' "$stage/src/rust/Cargo.toml"
sed -i 's|^CHEMO_R_TARGET ?= .*|CHEMO_R_TARGET ?= ./rust/target|' "$stage/src/Makevars"
cd "$out"
R CMD build --no-build-vignettes "$stage"
ls -l "$out"/chemo_*.tar.gz
