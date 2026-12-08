<!--
SPDX-FileCopyrightText: 2026 IEIT SYSTEMS Co., Ltd
SPDX-FileCopyrightText: Copyright (c) 2015-2016 Advanced Micro Devices, Inc. All rights reserved.
SPDX-License-Identifier: MIT
-->

# VEGA AllReduce Benchmark

The AllReduce benchmark tests the VEGA-GPU model with a tree-reduction
workload over a fixed 1024-element vector. The kernel is adapted from the AMD
gem5 square example (`gem5/gem5-resources` `src/gpu/square/`). This README is
adapted from the gem5-resources "square" example README; the kernel source
`AllReduce_cc.cpp` retains the original AMD MIT license header.

Compiling the AllReduce kernel, compiling the VEGA_X86 gem5, and running the
AllReduce benchmark on gem5 depends on the gcn-gpu docker image, built from
the `util/dockerfiles/gcn-gpu/Dockerfile` on the
[gem5 stable branch](https://github.com/gem5/gem5).

## Compiling AllReduce

Run from the repository root after building the platform and m5 library as described in the [project README](../../../../../README.md). The build targets gfx900 and gfx902.

```sh
cycle_dir="$PWD/simulators/Gem5/cycle_sim"
image='ghcr.io/gem5/gcn-gpu:v24-0@sha256:9c1c322bf4571a9f9d0b3f20c742ebf4b1e16e6193d7d5224ed97579923c2daf'
docker run --rm -u "$(id -u):$(id -g)" -v "$cycle_dir:/cycle" -w /cycle/kernel/AllReduce_cc "$image" make
```

The build produces `kernel/AllReduce_cc/bin/AllReduce_cc` under `cycle_sim/`.

## Running AllReduce on VEGA_X86/gem5.opt

Using the variables from the build example:

```sh
docker run --rm -u "$(id -u):$(id -g)" -v "$cycle_dir:/cycle" -w /cycle "$image" \
  platform/build/VEGA_X86/gem5.opt platform/configs/example/apu_se.py \
  -n 3 -u 64 --num-tccs 1 --num-dirs 1 --cpu-type=X86TimingSimpleCPU --WB_L2 --mem-type=HBM_1000_4H_1x128 --mem-size=1GB --vreg-file-size=16384 --sreg-file-size=800 \
  -c /cycle/kernel/AllReduce_cc/bin/AllReduce_cc
```

The kernel reduces a fixed 1024-element vector (all ones) and prints the
resulting sum.

## Licensing

The kernel source `AllReduce_cc.cpp` is adapted from the AMD gem5 square
example and retains the original AMD MIT license header (see the SPDX header
at the top of this file and in `AllReduce_cc.cpp`). Full provenance is
recorded in `THIRD_PARTY_LICENSES.md`.
