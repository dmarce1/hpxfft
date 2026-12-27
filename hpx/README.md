# Using FFTW with HPX 2

The [top-level build instructions](../README.md) produce `libfftw3` and
`libfftw3_hpx`. Link a C++20 application with the CMake target
`FFTW3::fftw3_hpx`. It includes both libraries and HPX. The public
[header](fftw3-hpx.h) has C linkage and requires no MPI communicator.
Choose one precision per build. Use the normal FFTW prefixes `fftw_`,
`fftwf_` (`ENABLE_FLOAT`) or `fftwl_` (`ENABLE_LONG_DOUBLE`).

## Controlling runtime memory

Link against the cache-disabled HPX build described below. The first two
patches expose the fallback allocator header and limit the initial send
buffer reservation for uncompressed, chunked parcels. The preprocessing
pass includes the external FFT payload in its size estimate. Reserving that
much inline capacity on each connection duplicates the address space needed
for the send. The vector can still grow for real inline bytes. The patch
leaves batching, payload size, chunk ownership and message count unchanged.

The [message handler patch](benchmark/hpx-2.0.0-handlers.patch) keeps
coalescing enabled. During background polling, HPX holds shared pointers
to the active handlers while flushing them outside the registry lock.
The snapshot stores up to eight pointers inline and grows as needed.
It skips absent handlers and avoids copying address keys and action names
on every poll. It preserves the order of flushes and the handler lifetimes.

The [thread index patch](benchmark/hpx-2.0.0-thread-index.patch) lets a
staging policy supply the container of live HPX thread IDs. Our FFT pool
uses an ordered flat set with four entries stored directly in each queue.
The usual leaf task needs no separate hash node or bucket allocation.
A larger burst grows the vector. Inserting and removing entries in a
large live set can take linear time. Other scheduling policies keep the
HPX hash set. For workloads with many blocked tasks, compare the default
scheduler using `HPXFFTW_KEEP_HPX_QUEUES=1`. An unpatched HPX 2.0.0 build
also keeps its original hash set.

This follows the small-container approach described in the
[LLVM Programmer’s Manual](https://www.llvm.org/docs/ProgrammersManual.html#llvm-adt-smallset-h).
The patch changes a scheduler template. Rebuild HPX and consumers
together in a separate prefix, without replacing installed headers in
place. The optimized configuration still disables HPX allocator caching.

For applications that own HPX startup, use the same settings as the tests
and benchmark. The C API cannot change a running scheduler.

```cpp
#include <hpx/hpx_init.hpp>
#include <fftw3-hpx-runtime.hpp>

// In main, before MPI initialization, worker threads or hpx::init
hpx::init_params params;
params.cfg = {"hpx.run_hpx_main!=1"};
fftw_hpx::configure_runtime(params);
```

[configure_runtime](../boost/fftw3-hpx-runtime.hpp) limits background work to two
workers, starts with empty queues of reusable tasks, retains one task per
stack size per queue and requests prompt cleanup of terminated tasks. It
does not change the FFT worker count. Override the defaults with the HPX
environment variables shown in the header. Tune these at application startup
if other workloads share the same scheduler. The limit applies to idle
tasks. It does not constrain live tasks or promise a fixed process RSS.

On Linux with mlx5 and one to four ranks reported by Open MPI, the
helper requests four preposted MPI receives and a 512-byte zero-copy
serialization threshold. The receive buffers use 2 KiB per rank in HPX
2.0.0, down from 16 KiB. A cached sender also reserves less memory.
Set `HPX_HAVE_PARCELPORT_MPI_MAX_HEADER_RECEIVES` to tune the receive
count. A value of zero restores the HPX automatic window. With larger
or unknown world sizes or on other systems, the helper leaves that
window alone and uses a 1 KiB threshold. Small metadata stays inline. An intermediate-size
payload may require more MPI calls when sent as separate chunks. Set
`HPX_PARCEL_MPI_ZERO_COPY_SERIALIZATION_THRESHOLD` to tune this in bytes
on every locality. The helper preserves either threshold environment variable and
settings already in `params.cfg`. For a command-line override, use
`--hpx:ini=hpx.parcel.mpi.zero_copy_serialization_threshold=8192`.

On matching Linux mlx5 hosts the helper also interleaves future pages on
complete NUMA domains inside the inherited CPU mask. For small, fixed-size
jobs, pass the largest global FFT input size in bytes as a second argument
to `configure_runtime`. On the measured four-rank, full-node layout,
inputs up to 32 MiB use one domain per socket. Inputs up to 256 MiB
use one glibc arena when the launcher requests automatic arena selection.
Omit the size for unknown or mixed workloads. See the
[Queen Bee policy and opt-out](benchmark/qb4-32.md) for constraints and
how this affects non-FFT allocations on the calling thread and its children.

### Task storage

For the default pool, the helper uses HPX's local priority FIFO scheduler
with a [different queue for staged work](../boost/queues.cpp). A staged task is a
description waiting for HPX to turn it into a thread. Each destination
queue uses one explicit producer token. A short lock protects submissions
to that queue. Workers can still take work concurrently. The queue
stores tasks in blocks of four, starts its block index at four entries
and omits the lookup table for implicit producers. The index can grow
when a burst requires additional blocks.

For complex transforms with at least 16 independent batches, each
handling up to 256 KiB of input, the planner avoids a nested split
into two to four tasks per batch. The outer batches still run in
parallel and need no separate HPX stacks for child waits. An application
that sets a custom FFTW loop callback before planning retains the
original partitioning.

The [loop launcher](../integration/hpx.cpp) uses an HPX scheduling hint for
each leaf block that fits in the current pool. Repeated transforms can
reuse the worker's queue storage and cached data for the same slice.
The calling worker executes its own block inline when it has one and
takes the last block otherwise. Idle workers can still steal tasks.
Nested transforms that may suspend, loops with more blocks than workers
and indices too wide for HPX hints use normal scheduling. A caller-provided
FFTW thread callback still controls its own scheduling.

The original [concurrent queue](https://github.com/cameron314/concurrentqueue#high-level-design)
can hold separate blocks for every worker that submits to each destination.
As the submitting task moves among workers, those blocks can multiply even
when the amount of work per transform is fixed. The shared token lets a new
submitter reuse the same storage. The queue can still grow for a larger
backlog. FFT scratch storage, messages, work stealing and the MPI parcelport
are unchanged.

HPX 2 normally reserves 128 entries for pending work and another 128
for completed threads on each queue. Both lock-free backends now start
with four entries and can still grow when the backlog exceeds the reserve.
HPX keeps its usual ordering and stealing rules. The default pool gives
each worker its own normal and bound queues and creates high-priority
queues on the first 32 workers, or all workers for smaller pools.
This reduces the number of queues that can retain idle coroutine stacks.
All workers remain available for normal FFT tasks. Applications that
rely on high-priority work across more than 32 workers should specify
their preferred high-priority queue count.

This choice applies to all work on the default pool. Existing resource
partitioner callbacks take precedence. Explicit scheduler, NUMA or
high-priority queue settings in the initialization parameters or command
line also keep HPX's own queue selection, as does an explicit
`--hpx:config` file. Set `HPXFFTW_KEEP_HPX_QUEUES=1` before calling the
helper to retain the original queues, including when site configuration
sets these options indirectly. Applications that initialize HPX themselves
without the helper keep their existing pools.

### Long runs on Linux

For sustained, memory-sensitive jobs using glibc, the optional
`fftw-hpx-low-memory` launcher disables the per-thread malloc cache and
limits the process to at most two arenas. Put it between the MPI launcher and
the application, for instance
`mpiexec -n 4 fftw-hpx-low-memory ./solver --hpx:localities=4`.
It leaves the policy unchanged when any of `GLIBC_TUNABLES`,
`MALLOC_ARENA_MAX`, `MALLOC_ARENA_TEST` or `HPXFFTW_KEEP_MALLOC_DEFAULTS`
is set. The settings affect all code running in the rank. They can cost
time in allocation-heavy applications. Compare with a plain launch for
your workload.

[glibc's allocation tunables](https://sourceware.org/glibc/manual/2.30/html_node/Memory-Allocation-Tunables.html)
take effect at process startup. Changing those environment variables
inside the library would be too late. The HPX library itself never
relaunches the application or changes glibc's thread cache.


On systems with automatic [transparent huge pages](https://docs.kernel.org/admin-guide/mm/transhuge.html),
a long run can acquire additional resident pages even with a fixed FFT plan.

On Linux hosts with `/sys/module/mlx5_ib`, `configure_runtime` sets defaults
for the UCX mlx5 transport pools before MPI starts. It sets
`UCX_RC_MLX5_ALLOC`, `UCX_UD_MLX5_ALLOC` and `UCX_DC_MLX5_ALLOC` to
`huge,md,mmap,heap`, preserving each existing environment variable.
This skips the [UCX aligned THP allocation method](https://github.com/openucx/ucx/blob/v1.16.0/src/uct/base/uct_mem.c)
whose sparse alignment padding can acquire huge pages on Queen Bee.
The FFT arrays keep the normal system policy. The environment changes
apply to the process and its children. They do not change the MPI
parcelport, the transpose or UCX transport selection.

The helper requests 64 send buffers per allocation for UCX RC mlx5.
[UCX 1.16](https://github.com/openucx/ucx/blob/v1.16.0/src/uct/ib/base/ib_iface.c)
normally starts with 1,024. The pairwise transpose has one active peer
per rank. A smaller increment saves space when the first short send
creates a pool. The pool can still grow, and send queue lengths, buffer
limits and message sizes are unchanged. An explicit
`UCX_RC_MLX5_TX_BUFS_GROW`, `UCX_RC_TX_BUFS_GROW` or
`UCX_IB_TX_BUFS_GROW` takes precedence. Applications that also have
large numbers of concurrent sends can choose a larger increment.

Call the helper on each rank before creating threads. If MPI is already
running, set the variables in the launcher instead. To retain site
defaults, export `HPXFFTW_KEEP_UCX_DEFAULTS=1` before calling the helper.
Any value, including an empty string, opts out.

When HPX uses the system allocator on a Linux mlx5 host with glibc,
the helper also requests at most two malloc arenas per rank. This
limits the number of separate heaps retaining freed space. The setting
is process-wide and does not restrict HPX workers. Call the helper
before creating threads. To keep your own arena policy, set
`HPXFFTW_KEEP_MALLOC_DEFAULTS=1`. The helper also skips the request if
`MALLOC_ARENA_MAX`, `MALLOC_ARENA_TEST` or `GLIBC_TUNABLES` is set.
For a mixed workload with heavy concurrent allocation, check contention
on the target machine before adopting these startup settings.

On Linux mlx5 hosts with mmap-backed HPX stacks, the helper also sets
[stack recycling](https://github.com/TheHPXProject/hpx/blob/master/docs/sphinx/manual/launching_and_configuring_hpx_applications.rst)
to reuse pages without an advice call. The UCX registration cache can
otherwise allocate extra bookkeeping during repeated stack resets.
This policy applies to all HPX coroutine stacks in the runtime and can
retain more resident memory for applications that use deep stacks.
Export `HPX_STACKS_UNBIND_ON_RESET=1` to restore HPX's normal advice.
The scheduler, allocator and stack controls are independent.

To disable transparent huge pages more broadly, put the optional launcher immediately before
the application on each rank. For example, after building and installing
the double-precision package and building the example below, run

```sh
mpiexec --bind-to none -n 3 build/install/bin/fftw-hpx-small-pages \
  build/example/hpxfftw3_example --hpx:localities=3 --hpx:threads=3 --hpx:bind=none \
  --hpx:ini=hpx.parcel.mpi.enable=1 --hpx:ini=hpx.parcel.bootstrap=mpi
```

The launcher disables transparent huge pages for that process and its
descendants before HPX startup. It leaves the machine policy unchanged
and exits with an error if Linux refuses the request. The default launch
keeps the system page policy. Compare both modes on the target workload.
Smaller pages can reduce late RSS growth at a cost in transform time.

## Try the installed package

From the repository root, after `cmake --install build`, run

```sh
cmake -S hpx/example -B build/example -DCMAKE_BUILD_TYPE=Release \
  -DFFTW3_DIR="$PWD/build/install/lib/cmake/fftw3" \
  -DHPX_DIR="$HOME/local/hpx-2.0.0-mpi-nocache-fft-index/lib/cmake/HPX"
cmake --build build/example
mpiexec --bind-to none -n 3 build/example/hpxfftw3_example \
  --hpx:localities=3 --hpx:threads=3 --hpx:bind=none \
  --hpx:ini=hpx.parcel.mpi.enable=1 --hpx:ini=hpx.parcel.bootstrap=mpi
```

The [example](example/main.cpp) checks every coefficient of a 3D impulse
transform. It starts `hpx_main` on all localities with
`hpx.run_hpx_main!=1`. The command above uses Open MPI on a single host.
Select process binding for the target machine when running at scale.

## Calling the library

1. Start HPX in the application. From an HPX task on each participating
   locality, call `fftw_init_threads()` before any FFTW planning. It returns
   zero outside HPX. Select a local task budget with
   `fftw_plan_with_nthreads(static_cast<int>(hpx::get_os_thread_count()))`.
   Standard local FFTW plans now schedule work on the application’s HPX
   pool. Use the usual `fftw_execute` and `fftw_destroy_plan` for them.
2. For distributed transforms, query the local sizes, allocate local arrays
   and create an `fftw_hpx_plan`. Every initial HPX locality must create
   plans in the same order with matching transform, shape, batch count,
   direction, kinds and layout flags. A planning error on any site returns
   a null plan everywhere. As in FFTW, measurement can overwrite data
   while planning. Fill inputs after planning or use `FFTW_ESTIMATE`.
3. Call `fftw_hpx_execute(plan)` on every locality in the same order.
   It returns zero on success and -1 on error. Reuse the plan with its
   original arrays. Execution is synchronous and each plan owns mutable
   workspace, so do not execute a plan concurrently with itself. Serialize
   planning and destruction on each locality. Transport failures require
   application-level recovery.
4. Call `fftw_hpx_destroy_plan(plan)`, free the arrays and call
   `fftw_cleanup_threads()` before finalizing HPX. The library never
   starts or stops the runtime. With one `hpx_main` per locality, complete
   an application-wide reduction after cleanup and have locality zero
   call `hpx::finalize()` once. The [example](example/main.cpp) shows the
   sequence. Rebuild against the released HPX 2.0.0 or a later 2.x with
   [the scheduler shutdown fix](https://github.com/TheHPXProject/hpx/pull/7864).
   An early snapshot that reports 2.0.0 can strand tasks on workers that
   have already left the scheduler.

## Data layout

Size queries are local. They return -1 on invalid arguments and otherwise
return the larger of the normal and transposed local element counts.
A locality may own zero rows and must still participate. Use FFTW allocation
functions, especially with SIMD enabled.

| Operation | Dimensions given to size query | Allocation unit |
| --- | --- | --- |
| Complex DFT | Logical dimensions | `fftw_complex` |
| Real to real, including cosine and sine transforms | Logical dimensions | `double` |
| Real to complex or complex to real | Replace the final length `L` with `L/2+1` using integer division | One complex or two real values |
| Standalone matrix transpose | Matrix dimensions | `double` |

For rank two and higher, `fftw_hpx_local_size_transposed` returns
`local_n0, start0, local_n1, start1`. The normal row-major layout is
`[local_n0][n1][n2]...` starting at global row `start0`.
The transposed layout is `[local_n1][n0][n2]...` starting at `start1`.
Remainder rows go to the lowest locality IDs. Always pass the original
logical dimensions to the plan. For real DFTs, pad each real row to
`2*(L/2+1)` real values, including out-of-place transforms. For
`plan_many_*`, each grid point holds `howmany` contiguous values.
Use `fftw_hpx_local_size_many_transposed` with the same batch count.

Use `FFTW_HPX_TRANSPOSED_OUT` on a forward transform and
`FFTW_HPX_TRANSPOSED_IN` on its inverse to eliminate two redistributions
per round trip. Only the complex side of a real DFT can be transposed.
Complex and real-to-real multidimensional plans accept either or both flags.
All transforms follow FFTW's unnormalized convention.

For a 1D complex DFT use `fftw_hpx_local_size_1d(n, sign, &ni, &i0, &no, &o0)`.
The input and output have separate contiguous intervals. A forward plan's
output interval matches the inverse input. Multiply the returned capacity by
the batch count for rank-one `plan_many_dft`. Distributed 1D transforms use
a six-step factorization and require a composite length. One locality can
use any positive length. For one-dimensional real data use local FFTW.
There are no MPI communicator, custom block, distributed wisdom, or
new-array execution APIs for HPX plans.

### Pruned real transforms for a padded convolution

`<fftw3-hpx-pruned.hpp>` provides `fftw_hpx::PrunedPlan` for double precision
in 2D and 3D. It uses the existing collective transpose and local FFTW plans.
Use matching parameters on all localities, after initializing FFTW threads.
The unpadded width is `n`, the even padded width is `m`, and the requested
halo has `g` cells on each side. Choose `m >= n + 2*g` and sufficiently
large to avoid wraparound in the application.

```cpp
fftw_hpx::PrunedPlan plan(d, n, m, g);
// Allocate plan.doubles() doubles with fftw_alloc_real on each locality.
// Collectively check allocations, then call plan.bind(arena) on every
// locality and collectively check its return value before using the plan.
plan.load(source, scale);
plan.forward();
// Apply the convolution multiplier to the transposed spectrum at arena.
plan.inverse();
double const *output = plan.spatial();
```

The caller owns the arena. The dense source has the local x rows of
`n^d`, last dimension fastest. The plan translates it by `g` along every
axis, so its first point has coordinates `(g,g)` or `(g,g,g)`. The spectrum
has the usual transposed r2c layout for `m^d`, including the phase from
this translation. The inverse is unnormalized. The output x partition
uses width `w = n + 2*g`. Read the first `w` values of each row and, in 3D,
the first `w` rows of each plane. The row pitch is `m + 2` doubles, and
the 3D plane pitch is `m * (m + 2)`. Query local counts and starts with
`fftw_hpx_local_size_2d` for leading widths `n` and `w`. Empty owners
participate in both transposes.

As in [FLUPS, §3.2](https://arxiv.org/pdf/2006.09300#page=7), padding
is introduced one axis at a time. The forward transpose carries just
`n` x planes and the inverse returns `w`. Moving compact rows from the
end during expansion and from the start during cropping lets the
transposed spectrum reuse the same arena as the spatial slabs.

## Execution and memory

The implementation uses FFTW's threaded Guru64 plans for local batches.
Transposes exchange blocks over the HPX MPI parcelport. On power-of-two locality
counts, XOR pairing puts all sites in the same round for local work and
in concurrent pairs for each other round. Other counts use modular
pairing. Local blocks bypass the transport. A contiguous send references
the input directly. For strided blocks the plan owns one reusable send
buffer sized to the largest packed message across all its transpose
stages. Each transfer sends only its active prefix, and the plan waits
for completion before overwriting the buffer.

On two or four localities, small square transposes can skip the readiness
exchange. All transpose stages must use equal slabs of identical packet
size, with one packet per peer. Set `HPXFFTW_PEER_KIB` before planning
to bound the extra receive storage per plan per locality. The default
is 1024 KiB. Zero selects a single slot. For a double-complex 64³ grid
the extra cost is 1 MiB per locality on two nodes or 512 KiB on four.
On both layouts this removes one HPX action per peer per transpose. All
localities must agree on the resulting slot count.

Two localities alternate two slots. Each send beyond the first two depends
on receipt of a reply sent after the peer consumed the previous contents
of that slot. Four localities reserve one slot per XOR mask. Before a mask
repeats, the other two exchanges carry the dependency back to the sender.
This works because the XOR of the two intervening masks equals the first.
It does not depend on network delivery order. See the background on
[all-to-all communication](https://doi.org/hbn5wv) and
[HPX zero-copy transfers](https://stellar-group.org/wp-content/uploads/2018/04/Applied-Computing-HPX-ZeroCopy.pdf).

Other layouts share one receive slot. A short HPX direct action advertises
that the receiver has released the previous packet. The sender packs
while waiting for permission and then posts the data. Only the second
completion wakes the waiting task in this mode. In both cases the HPX MPI
parcel write callback signals local send completion, including for a
non-owning input view. Both sides wait for their own write and incoming
packet before overwriting the source. Synchronous execution defers HPX
thread interruption to protect borrowed input during transfers and copies.

This protocol avoids two remote channel acknowledgments per strip and
reuses the same synchronization objects across iterations. The planning
sequence identifies the destination mailbox. No process addresses cross
the network. An action keeps its mailbox alive through notification,
even if the executing task immediately destroys its plan. After an
execution error discard the plan as part of application recovery.
Further execution of a failed plan returns -1.

Set `HPXFFTW_RENDEZVOUS=0` on all localities before planning to allow
early sends via HPX channels and omit readiness tokens. The default is `1`. Other values
and inconsistent settings fail collectively. The FFT data volume is
identical in both modes. Benchmark both when communication latency
dominates.

The rendezvous transport allocates one receive array per plan, sized to
the largest incoming packet times the slot count. When a parcel arrives, the HPX
input archive resolves the local mailbox and deserializes the array into
that storage. The plan ID and element count precede the active data. For multiple
slots, the low two bits of the encoded count identify the slot. The action retains a reference to the mailbox until delivery.
The array is reused across peers, strip lengths and executions, and is
released with the mailbox. Holding several plans at once reserves a
receive array for each, even if the caller alternates between them.

The optional eager channel can have several packets in flight. It uses
the `serialize_buffer` allocator to reuse arrays by exact length and
keeps up to one idle array per locality for each active size. The last
plan using a size releases the idle arrays for that size.

For square layouts the lower-numbered locality normally splits a large
block along its rows. The higher-numbered peer splits the matching
columns. In rendezvous mode, equal slabs use square tiles when the
packet budget permits an exact tiling with the same number of full
packets. The lower rank visits each tile in row order, and its partner
visits the transposed position. Each received block replaces exactly
the rectangle just sent. For a 512³ complex double transform across four
localities, each peer exchanges sixteen 32 × 32 tiles of 512 complex
values per entry. The default target is 8 MiB per packet. The minimum
unit in the strip schedule is one complete peer row of tuples, which can
be larger than this target.
Set `HPXFFTW_STRIP_KIB` to a nonnegative integer on all localities
before planning. Zero sends a whole block per peer. Different settings
across localities cause collective plan creation to fail. Smaller strips
trade additional messages for smaller live arrays. The FFT payload
volume is unchanged. A packet limit is not a limit on process RSS.

For equal leading axes the row and column partitions match, including
uneven and empty slabs. The plan uses the output itself as its transpose
destination. It replaces each peer's columns after that send completes
and swaps the diagonal block in place. This removes the full intermediate
slab. The same rule uses the packed dimensions for real FFTs and the
two factors for a distributed 1D FFT.

For square in-place exchanges with a power-of-two number of nonempty
localities, the default transport overlaps diagonal swaps with the
first transfer. Tiled transposes divide those swaps across up to eight
transfers with the first peer. Each unpack except the last for a peer
also packs its next tile, reusing the completed send buffer. When a
whole square peer block fits in one message and the partitions are
equal, the same optimization combines copies across consecutive peers
unless the send borrows a single input row. The remaining layouts keep
separate packing and unpacking passes.

A rectangular transpose retains the intermediate slab where needed.
Each peer splits its own input by rows under the same strip budget.
Its partner receives those rows as columns. If one side finishes first,
it participates with empty packets for the remaining rounds.
Plans can also reuse a separate input with `FFTW_DESTROY_INPUT` when its
capacity and the order of operations permit. A normal single-locality
DFT uses a direct FFTW plan.

Packing, unpacking and diagonal swaps run as stackless HPX tasks, as
do local vector loops whose children have a single-thread planning
budget. Their bodies do not suspend. Nested loops retain normal HPX
stacks so they can wait for child tasks. Only the final completion
signals the waiting caller. FFTW threading callbacks retain precedence.

Packing, unpacking and local transposes use the HPX loop launcher with
the thread budget captured at planning time. Workers normally copy
disjoint row ranges. When rows are at least 512 KiB wide and there are
fewer rows than both workers and columns, tasks split along the columns
instead. Each worker copies whole tuples into its own range. This uses
the same packet storage and network messages. For an in-place diagonal
block each task swaps distinct pairs and processes both short and long
triangular rows. The work budget is 32 KiB per task for blocks up to
256 KiB, 128 KiB through 2 MiB and 256 KiB above that size. For 16 or more independent
leaf jobs with fewer jobs than workers, hints spread the jobs across
the pool. This applies to both FFT batches and transpose loops. It
avoids concentrating all the FFTs on the first workers when an input
slab has fewer rows than the pool has workers. The caller handles its
own interval. A worker count of one always takes the serial path.

## Build dependencies

This checkout starts from FFTW commit `a7b679c5`. Git omits generated
codelets. [prepare-codelets.sh](prepare-codelets.sh) checks the SHA-256
of the [FFTW 3.3.11 release](https://www.fftw.org/download.html) and imports
the missing generated sources without overwriting existing files. Pass
a local archive as its only argument to build offline.

On MrCharlie use the local MPI installation and the MPI parcelport only.
The release build uses HPX 2.0.0 at commit `c8a2b59c`. To build it from
a local release checkout with its dependencies available, set `HPX_SRC`
to a fresh copy of that checkout. Apply the four patches once.
Keep the cache-disabled build separate and use it for both the library and
its clients. Run these commands from the hpxfftw3 root.

```sh
patch -d "$HPX_SRC" -p1 < hpx/benchmark/hpx-2.0.0-allocator.patch
patch -d "$HPX_SRC" -p1 < hpx/benchmark/hpx-2.0.0-sender.patch
patch -d "$HPX_SRC" -p1 < hpx/benchmark/hpx-2.0.0-handlers.patch
patch -d "$HPX_SRC" -p1 < hpx/benchmark/hpx-2.0.0-thread-index.patch
cmake -S "$HPX_SRC" -B build-hpx-nocache -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$HOME/local/hpx-2.0.0-mpi-nocache-fft-index" \
  -DHPX_ALLOCATOR_SUPPORT_WITH_CACHING=OFF -DCMAKE_INSTALL_LIBDIR=lib \
  -DHPX_WITH_CXX_STANDARD=20 -DHPX_WITH_MALLOC=system -DHPX_WITH_THREAD_STACK_MMAP=ON \
  -DHPX_WITH_DISTRIBUTED_RUNTIME=ON -DHPX_WITH_NETWORKING=ON \
  -DHPX_WITH_PARCELPORT_MPI=ON -DHPX_WITH_PARCELPORT_TCP=OFF \
  -DHPX_WITH_PARCELPORT_MPI_MULTITHREADED=ON \
  -DMPI_CXX_COMPILER=/usr/bin/mpicxx -DMPIEXEC_EXECUTABLE=/usr/bin/mpiexec \
  -DHPX_WITH_FETCH_ASIO=ON -DHPX_WITH_FETCH_STDEXEC=ON \
  -DHPX_WITH_TESTS=OFF -DHPX_WITH_EXAMPLES=OFF -DHPX_WITH_TOOLS=OFF
cmake --build build-hpx-nocache --parallel 12
cmake --install build-hpx-nocache
```

## Algorithm references

- [HPX runtime initialization and shutdown](https://docs.hpx.dev/latest/pdf/HPX.pdf#page=142)
  and [message progress and rendezvous](https://mpi-performance-guidelines.github.io/progress.html).

- [HPX executors and stackless leaf work](https://docs.hpx.dev/latest/html/manual/executors.html)
  and [FFTW parallel transforms](https://www.fftw.org/parallel/parallel-fftw.html).

- [FFTW distributed transposes](https://fftw.org/fftw3.pdf#page=69)
  and [AccFFT packing and unpacking](https://users.flatironinstitute.org/~dmalhotra/files/pubs/accfft.pdf#page=6).
- [HPX zero-copy serialization](https://stellar-group.org/wp-content/uploads/2018/04/Applied-Computing-HPX-ZeroCopy.pdf)
  and [heFFTe workspace reuse](https://icl-utk-edu.github.io/heffte/classheffte_1_1fft3d.html).
- FFTW's [transposed distributions](https://www.fftw.org/fftw3_doc/Transposed-distributions.html)
  and upstream [rank-one solver](../fftw/mpi/dft-rank1.c).
- Strack et al., [Experiences Porting Distributed Applications to Asynchronous Tasks](https://arxiv.org/abs/2405.00015).
- [A HPX Communication Benchmark: Distributed FFT using Collectives](https://arxiv.org/abs/2504.03657).
- [HPX zero-copy serialization](https://stellar-group.org/wp-content/uploads/2018/04/Applied-Computing-HPX-ZeroCopy.pdf)
  describes the lifetime of borrowed send buffers.
- [Accelerating Multi-Process Communication for Parallel 3-D FFT](https://netlib.org/utk/people/JackDongarra/PAPERS/acc-fft-sc21.pdf)
  covers communication and computation overlap.
