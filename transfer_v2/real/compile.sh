#!/bin/bash
set -eo pipefail
out="$TMP2/photo-assets"
mkdir -p "$out"
/usr/local/cuda/bin/nvcc -std=c++17 -O3 --use_fast_math -Xcompiler -fPIC --shared -arch=sm_90 --cudart static real/raster.cu -o "$out/raster.tmp.so"
mv "$out/raster.tmp.so" "$out/raster.so"
sha256sum real/raster.cu "$out/raster.so"
