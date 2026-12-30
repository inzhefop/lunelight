#!/bin/bash
# lab/try.sh WEIGHTS SIZES TOKENS "options" "options" ...   one summary per set of generation options
w=$1 s=$2 n=$3; shift 3
for o in "$@"; do echo "== $o"; $(dirname $0)/g lune-generate models/lunelight/$w.bin $s --tokens $n $o | tail -2; done
