# 3D FFTW comparison on Queen Bee 4

Each point compares the HPX backend in this checkout against the unmodified
FFTW 3.3.11 release with MPI and POSIX threads. The driver compiles twice.
Both builds use double precision, SSE2, AVX and AVX2 codelets, and
`-O3 -DNDEBUG -march=x86-64-v3`. HPX 2 requires the MPI parcelport enabled
and TCP disabled. The stock executable links directly to stock static
libraries. The HPX executable uses FFTW from this checkout.

For an optional low-memory HPX comparison on glibc, export
`HPXFFTW_LOW_MEMORY=1` before submitting the sweep. This invokes
`boost/fftw-hpx-low-memory` for HPX ranks only. Keep the launcher file
executable when staging sources and record this setting alongside the
measurements. The default runs both binaries directly.

For a 512³ transform across four Queen Bee 4 nodes with 32 workers on
cores 0–31 of each node, see the [NUMA launch settings](qb4-32.md).
The runtime helper applies placement automatically for the measured 16-,
32- and 64-core masks. The driver supplies the global input size in bytes to
`configure_runtime` so small inputs can use the two-domain policy described
in the [placement checks](qb4-32.md). Set `HPXFFTW_KEEP_NUMA_DEFAULTS=1` for a control run.
Use `HPXFFTW_REPORT_NUMA=1` to log each successful policy change.

## Experiment

- The grids are 64³, 128³, 256³ and 512³. Their complex fields occupy
  4 MiB, 32 MiB, 256 MiB and 2 GiB respectively.
- Each pair uses the same nodes and Open MPI binding. Run one process per
  node on the first 1, 2 or 4 allocated nodes, using 1, 4, 16, 32 or 64
  cores per process. A process is one HPX locality or one stock MPI rank.
  For 1–32 workers, Open MPI binds the rank to cores on a single socket.
  For 64 workers, Open MPI leaves the one process on the exclusive node
  unbound so it can span both sockets. The analyzer checks that each
  rank has exactly the requested core count and both backends have the
  same CPU masks. Both runtimes may create auxiliary threads. Unused
  cores stay reserved.
- Each fresh process builds an in-place forward C2C plan with
  `FFTW_ESTIMATE`, retaining normal slab order. The code checks slab bounds
  and thread counts. A shifted impulse tests the sign and axis order.
  Each repetition refills the input, synchronizes the ranks, times execution
  only, and validates the entire spectrum against the analytic result.
- Each launch has one warmup and seven timed repetitions (five for 512³).
  The metric is the median of the slowest rank's elapsed time per
  repetition. The CSV also includes minimum and maximum times. Startup,
  allocation, planning, input generation, validation and the driver's
  reductions are outside the timed region.
- Each rank reads Linux `getrusage(RUSAGE_SELF).ru_maxrss`. The report
  gives the largest rank peak and the sum of all rank peaks, in MiB.
  This includes runtime and planning memory. Peaks need not occur at the
  same instant. Shared pages may be counted by multiple ranks. The sums
  are an estimate of aggregate memory demand.
- The two implementations alternate first position between pairs.
  The experiment tests strong scaling at fixed sizes. Results specifically
  describe these plans, bindings and hardware.

## Interpreting memory changes

Use the released HPX 2.0.0 or later with the worker shutdown fix. Some
development snapshots used the same version number. The HPX driver now
reduces elapsed time, validation status, sum of rank peaks and maximum
rank peak together after each FFT. A separate synchronization still
precedes each timed region. The timed loop uses direct HPX actions
and one reusable counter, reduction result and semaphore per rank. Each
non-root rank waits for rank zero to release it before starting the
next phase. This avoids allocating HPX promise components for each
repetition. Only the failure bit returns to the other ranks after the
statistics reduction. The clock boundaries and full output check are
unchanged. The setup and shutdown collectives remain outside the loop.
Stock retains its original MPI reductions. The driver requests global
shutdown on locality zero after all localities finish FFTW cleanup.
Compare the first, last and late-run high-water marks separately. HPX,
MPI and allocator caches can touch previously unused memory during
execution. The [packet target](../README.md#execution-and-memory) is
per square-layout message. The default readiness handshake limits how many
packets can arrive early. Use `HPXFFTW_RENDEZVOUS=0` for an independent
comparison of early sends against the default. To compare packet sizes, pass the same
`HPXFFTW_STRIP_KIB` to every locality.

For the HPX executable, the [runtime helper](../README.md#long-runs-on-linux)
skips UCX's aligned THP pool allocations on Linux mlx5 systems. Stock
keeps its usual MPI settings. For an A/B check with the same HPX binary,
run once with `HPXFFTW_KEEP_UCX_DEFAULTS=1` and once with it unset.
Leave the three `UCX_*_MLX5_ALLOC` variables unset in both launches.
To isolate allocator retention on the same binary, alternate launches
with `HPXFFTW_KEEP_MALLOC_DEFAULTS=1` and with it unset, leaving
`MALLOC_ARENA_MAX`, `MALLOC_ARENA_TEST` and `GLIBC_TUNABLES` unset.
The [glibc arena limit](https://www.gnu.org/software/libc/manual/html_node/Memory-Allocation-Tunables.html)
applies within each rank.
To isolate the change in arena count, set `MALLOC_ARENA_MAX=8` for one
launch and `MALLOC_ARENA_MAX=2` for the other. Keep the same CPU mask
and use the same pool configuration in both. Compare per-rank
resident memory samples, anonymous huge pages and the sum of rank peaks.
For late growth, record monotonic time and page faults outside the timed
region to distinguish recurring changes by elapsed time from those by
transform count.

To isolate the send pool increment on Queen Bee, compare
`UCX_RC_MLX5_TX_BUFS_GROW=1024` with `UCX_RC_MLX5_TX_BUFS_GROW=64`
using the same binary. Keep the send buffer limit and queue length
unchanged. Check `ucx_info -f` on the target for the site defaults,
including inherited RC and IB settings.

To isolate the MPI serialization threshold, use the same build and CPU
masks and set `HPX_PARCEL_MPI_ZERO_COPY_SERIALIZATION_THRESHOLD` to 8192
or 1024 or 512 on all localities. Count MPI sends and bytes separately from the
timing measurements, including the control traffic between transforms.
Measure grids large enough to use external chunks at both thresholds.

## Measuring the HPX queues and stack policy

Compare the same executable with `HPXFFTW_KEEP_HPX_QUEUES=1` set on all
ranks and with the variable unset. Keep the thread and arena settings
identical. Use the default scheduler in both cases. Compare peak RSS after
the first transform and after many repetitions. Record memory in use and
free space in the allocator separately. A rise in peak RSS alone does not
identify an allocation leak.

For a stack-only comparison on mlx5, alternate
`HPX_STACKS_UNBIND_ON_RESET=1` and `HPX_STACKS_UNBIND_ON_RESET=0`
with the same pool and arena count. Measure both the increase in the
summed rank peaks and current memory from [Linux smaps](https://man7.org/linux/man-pages/man5/proc_pid_smaps.5.html)
outside the timed region. Sum Rss over all mappings, including shared
libraries, before grouping pages by type. Sample at the same transform
numbers for both builds. Per-process peaks can occur at different times
and sampled residency can miss short-lived allocations.

## Measuring allocator retention

HPX 2.0.0 can retain up to 1,000 entries per worker and allocator
specialization in its thread-local caches. A long run may keep touching
new pages even after the transpose arrays have stopped growing. This project
requires a separate HPX prefix with allocator caching disabled.
In release `c8a2b59c`, the CMake header list omits the fallback allocator
alias when caching is off. The [small CMake patch](hpx-2.0.0-allocator.patch)
makes that header available in both configurations. The
[sender patch](hpx-2.0.0-sender.patch) avoids reserving a second copy of
the zero-copy payload in each cached connection. The
[handler patch](hpx-2.0.0-handlers.patch) takes a snapshot of the active
handler pointers at each progress poll, avoiding repeated allocation
of registry keys. It leaves message coalescing enabled. The
[thread index patch](hpx-2.0.0-thread-index.patch) lets the FFT scheduler
keep live IDs inside each queue for small task sets. The benchmark uses the
[runtime settings](../README.md#controlling-runtime-memory) from the example.

Start from a fresh private copy of that HPX release. Set `HPX_SRC` to
the copy and `HPX_PREFIX` to a new install directory. From this project
root, run the following commands with the same compiler, MPI and other
dependency options as the cached build.

```bash
patch -d "$HPX_SRC" -p1 < hpx/benchmark/hpx-2.0.0-allocator.patch
patch -d "$HPX_SRC" -p1 < hpx/benchmark/hpx-2.0.0-sender.patch
patch -d "$HPX_SRC" -p1 < hpx/benchmark/hpx-2.0.0-handlers.patch
patch -d "$HPX_SRC" -p1 < hpx/benchmark/hpx-2.0.0-thread-index.patch
cmake -S "$HPX_SRC" -B build-hpx-direct -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$HPX_PREFIX" -DCMAKE_INSTALL_LIBDIR=lib \
  -DHPX_WITH_CXX_STANDARD=20 -DHPX_WITH_MALLOC=system -DHPX_WITH_THREAD_STACK_MMAP=ON \
  -DHPX_WITH_DISTRIBUTED_RUNTIME=ON -DHPX_WITH_NETWORKING=ON \
  -DHPX_WITH_PARCELPORT_MPI=ON -DHPX_WITH_PARCELPORT_TCP=OFF \
  -DHPX_WITH_PARCELPORT_MPI_MULTITHREADED=ON \
  -DMPI_CXX_COMPILER="$(command -v mpicxx)" \
  -DHPX_ALLOCATOR_SUPPORT_WITH_CACHING=OFF
cmake --build build-hpx-direct --parallel 8
cmake --install build-hpx-direct
export HPX_DIR="$HPX_PREFIX/lib/cmake/HPX"
```

Rebuild the benchmark in a fresh directory with that HPX installation.
Check the loaded libraries with `ldd` before comparing runs. Keep both
configurations isolated. Track current anonymous memory as well as
high-water marks and compare the last part of a long run. Caching can
change both execution time and page reuse, so compare on the target
system when evaluating runtime changes.

## Running

Use a fresh scratch directory containing the full project as `src/`, including
the checked-out FFTW submodule at `src/fftw/`, and the
[FFTW release archive](https://www.fftw.org/fftw-3.3.11.tar.gz) as
`fftw-3.3.11.tar.gz`. The build verifies the archive digest. The
[Queen Bee script](queenbee.sh) uses the existing GCC and Open MPI stack.
If the benchmark directory contains an installed `stack/lib/cmake/HPX`,
the launcher prefers it over the environment's HPX installation.
Set `QB_ENV`, `QB_HPX_DIR` and `BACKTRACE_ROOT` to override cluster paths.

Submit the two stages separately under the shared Queen Bee login and
node ledger. Verify queue and capacity before each job, bind each hold to
its Slurm job ID and release only after checking the terminal state.
The run requires the build to have completed successfully.

```bash
sbatch -A loni_graphshpx -p single -N 1 -n 1 -c 24 -t 00:20:00 \
  -J fft-build -o build-%j.log src/hpx/benchmark/queenbee.sh build
sbatch -A loni_graphshpx -p workq -N 4 --exclusive --ntasks-per-node=64 \
  -c 1 -t 00:30:00 -J fft-compare -o run-%j.log src/hpx/benchmark/queenbee.sh run
```

The job writes `results-JOBID/` containing process bindings, launch
outcomes, node names, linked libraries and validated raw samples.
Process a local copy with Python 3.8 or later.

```bash
python3 src/hpx/benchmark/summarize.py results-JOBID
```

The paired `summary.csv` has one row per complete configuration. A
speedup above 1 means HPX executed faster. A memory ratio above 1 means
HPX used more aggregate peak RSS. The script rejects incomplete or
duplicate sample sets and reports missing pairs.

For a short functional check outside Slurm on an idle system, put the
same source and archive in a scratch directory, set `HPX_DIR`, run
`src/hpx/benchmark/build.sh`, then run
`LOCAL_CHECK=1 BENCH_DIR=check src/hpx/benchmark/sweep.sh` and
`python3 src/hpx/benchmark/summarize.py --local-check check`.
These small single-host checks are separate from the Queen Bee measurements.
