#!/bin/sh
# lab/build.sh NAME: compiles lab/NAME.metal and lab/NAME.mm into build/lab/. Run from the repo root.
set -e; mkdir -p build/lab; rm -f build/lab/$1 build/lab/$1.metallib
xcrun -sdk macosx metal -std=metal4.1 -mmacosx-version-min=27.3 -O3 -Wno-unused -I kernels lab/$1.metal -o build/lab/$1.metallib
clang++ -std=c++23 -fobjc-arc -O2 -mcpu=native lab/$1.mm -framework Metal -framework Foundation -o build/lab/$1
