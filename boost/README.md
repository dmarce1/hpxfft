# Standalone HPX transpose

This directory is available under the [Boost Software License 1.0](LICENSE_1_0.txt).
It contains a double-precision transpose implementation and runtime helpers.
It does not contain FFTW or perform a Fourier transform. Include `transpose.hpp`
in one translation unit only. The example registers one receive mailbox per
locality and verifies every element of ten alternating in-place transposes.
Use the same order on each locality. Two slots on two localities and three
on four are safe only for equal, unsplit square blocks and the repeated XOR
order shown. Use one slot with readiness messages on other layouts.

Run these commands in this directory with an MPI-only HPX 2 build,
TCP and allocator caching disabled, and its matching MPI compiler and launcher.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DHPX_DIR="$HPX_DIR"
cmake --build build --parallel 2
mpiexec -np 2 build/check_transpose --hpx:localities=2 --hpx:threads=2
mpiexec -np 4 build/check_transpose --hpx:localities=4 --hpx:threads=2
```

The adapter uses [HPX for_loop](https://docs.hpx.dev/latest/html/libs/core/algorithms/api/algorithms_for_loop_hpx_experimental_for_loop.html)
to execute row copies. The integrated library uses its own FFTW task adapter.
The Queen Bee FFT timings refer to the integrated library.

All files needed by this example are in this directory. Copy it with its
license for standalone use. The caller must enforce slot eligibility, keep
calls on each plan sequential, use matching shapes and execution order and
wait until all ranks have registered their mailboxes. The integrated FFT
planner checks these constraints when it builds a plan.
