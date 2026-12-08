<!--
SPDX-FileCopyrightText: 2026 IEIT SYSTEMS Co., Ltd
SPDX-FileCopyrightText: Copyright (c) 2015-2016 Advanced Micro Devices, Inc. All rights reserved.
SPDX-License-Identifier: MIT
-->

# VEGA GEMM Benchmark

The GEMM benchmark tests the VEGA-GPU model with a matrix-multiplication
workload. The kernel is adapted from the AMD gem5 square example
(`gem5/gem5-resources` `src/gpu/square/`). This README is adapted from the
gem5-resources "square" example README; the kernel source `GEMM.cpp` retains
the original AMD MIT license header.

Compiling the GEMM kernel, compiling the VEGA_X86 gem5, and running the GEMM
benchmark on gem5 depends on the gcn-gpu docker image, built from the
`util/dockerfiles/gcn-gpu/Dockerfile` on the
[gem5 stable branch](https://github.com/gem5/gem5).

## Compiling GEMM

Run from the repository root after building the platform and m5 library as described in the [project README](../../../../../README.md). The build targets gfx900 and gfx902.

```sh
cycle_dir="$PWD/simulators/Gem5/cycle_sim"
image='ghcr.io/gem5/gcn-gpu:v24-0@sha256:9c1c322bf4571a9f9d0b3f20c742ebf4b1e16e6193d7d5224ed97579923c2daf'
docker run --rm -u "$(id -u):$(id -g)" -v "$cycle_dir:/cycle" -w /cycle/kernel/GEMM "$image" make
```

The build produces `kernel/GEMM/bin/GEMM` under `cycle_sim/`.

## Running GEMM on VEGA_X86/gem5.opt

Using the variables from the build example:

```sh
docker run --rm -u "$(id -u):$(id -g)" -v "$cycle_dir:/cycle" -w /cycle "$image" \
  platform/build/VEGA_X86/gem5.opt platform/configs/example/apu_se.py \
  -n 3 -u 64 --num-tccs 1 --num-dirs 1 --cpu-type=X86TimingSimpleCPU --WB_L2 --mem-type=HBM_1000_4H_1x128 --mem-size=1GB --vreg-file-size=16384 --sreg-file-size=800 \
  -c /cycle/kernel/GEMM/bin/GEMM --options="-M 1280 -N 1280 -K 2560 -block_size 16"
```

## Kernel options

The GEMM kernel accepts these command-line options (passed via gem5
`--options=`):

- `-M <val>`        rows of A / rows of C           (default: 1280)
- `-N <val>`        cols of A / rows of B           (default: 1280)
- `-K <val>`        cols of B / cols of C           (default: 2560)
- `-block_size <val>` GPU thread block size         (default: 16)
- `-transA <0|1>`   transpose matrix A              (default: 0)
- `-transB <0|1>`   transpose matrix B              (default: 0)
- `-alpha <val>`    scalar for the A*B product      (default: 1.0)
- `-beta <val>`     scalar for C (reserved)         (default: 0.0)
- `-h`              print this help message

## Licensing

The kernel source `GEMM.cpp` is adapted from the AMD gem5 square example and
retains the original AMD MIT license header (see the SPDX header at the top of
this file and in `GEMM.cpp`). Full provenance is recorded in
`THIRD_PARTY_LICENSES.md`.
