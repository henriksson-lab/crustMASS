#!/bin/bash
# Run reader_validate over every entry of readers.tsv and print a summary.
# Usage: validation/run_readers.sh [name-filter]
set -u
root=$(cd "$(dirname "$0")/.." && pwd)
data=${READER_DATA:-/husky/temp}
features=${READER_FEATURES:-thermo_native,agilent,waters,shimadzu,chemstation,bruker_baf,bruker_tsf,sciex}
filter=${1:-}
(cd "$root/mzdata" && cargo build --quiet --release --example reader_validate --features "$features") || exit 2
bin=$root/mzdata/target/release/examples/reader_validate
resolve() { case "$1" in /*) echo "$1";; mzdata/*) echo "$root/$1";; *) echo "$data/$1";; esac; }
pass=0; fail=0; skip=0
while IFS=$'\t' read -r name native reference options; do
  case "$name" in ''|'#'*) continue;; esac
  [ -n "$filter" ] && [[ "$name" != *"$filter"* ]] && continue
  n=$(resolve "$native"); r=$(resolve "$reference")
  if [ ! -e "$n" ] || [ ! -e "$r" ]; then echo "SKIP $name (data not found)"; skip=$((skip+1)); continue; fi
  # shellcheck disable=SC2086
  line=$("$bin" --show 0 $options "$n" "$r" 2>&1 | grep '^RESULT')
  if [[ "$line" == *status=PASS* ]]; then pass=$((pass+1)); else fail=$((fail+1)); fi
  echo "$name ${line#RESULT }" | sed -E 's# native=[^ ]+ reference=[^ ]+##'
done < "$(dirname "$0")/readers.tsv"
echo "pass=$pass fail=$fail skip=$skip"
[ $fail -eq 0 ]
