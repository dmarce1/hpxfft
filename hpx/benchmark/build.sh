#!/usr/bin/env bash
# Run in an isolated build directory with the release tarball beside it.
set -euo pipefail
umask 077
src=$(cd "$(dirname "$0")/../.." && pwd)
root=$PWD
archive="$root/fftw-3.3.11.tar.gz"
workers=${SLURM_CPUS_PER_TASK:-${JOBS:-8}}
export MPICC=${MPI_C_COMPILER:-mpicc}
export CC=${CC:-gcc} CXX=${CXX:-g++}
flags="-O3 -DNDEBUG -march=x86-64-v3"
echo "5630c24cdeb33b131612f7eb4b1a9934234754f9f388ff8617458d0be6f239a1  $archive" | sha256sum --check --status
test -r "${HPX_DIR:?}/HPXConfig.cmake"
grep -Fx 'set(HPX_WITH_PARCELPORT_MPI ON)' "$HPX_DIR/HPXCacheVariables.cmake"
grep -Fx 'set(HPX_WITH_PARCELPORT_TCP OFF)' "$HPX_DIR/HPXCacheVariables.cmake"
grep -Fx 'set(HPX_ALLOCATOR_SUPPORT_WITH_CACHING OFF)' "$HPX_DIR/HPXCacheVariables.cmake"
grep 'set(HPX_VERSION_STRING ' "$HPX_DIR/HPXConfig.cmake"
# Early snapshots also advertised 2.0.0 but stranded tasks at shutdown.
if [[ -f "$HPX_DIR/../../../include/hpx/thread_pools/scheduling_loop.hpp" ]] && grep -Fq 'set(HPX_VERSION_STRING "2.0.0")' "$HPX_DIR/HPXConfig.cmake"; then
    grep -q 'leave_scheduling_loop' "$HPX_DIR/../../../include/hpx/thread_pools/scheduling_loop.hpp" || {
        echo "Use released HPX 2.0.0 or newer with scheduler fix #7864" >&2
        exit 1
    }
fi
"$CC" --version | head -1
"$CXX" --version | head -1
"$MPICC" -show
echo "$flags"
if [[ ! -f stock/lib/libfftw3_mpi.a ]]; then
    tar -xzf "$archive"
    mkdir -p stock-build
    (
        cd stock-build
        "$root/fftw-3.3.11/configure" --prefix="$root/stock" --disable-fortran \
            --disable-doc --disable-shared --enable-static --enable-mpi \
            --enable-threads --disable-openmp --enable-sse2 --enable-avx --enable-avx2 \
            CFLAGS="$flags" > configure.log 2>&1
        make -j "$workers" > build.log 2>&1
        make install > install.log 2>&1
    )
fi
extra=()
if [[ -n ${BACKTRACE_ROOT:-} ]]; then
    extra+=("-DLibbacktrace_INCLUDE_DIR=$BACKTRACE_ROOT/include"
            "-DLibbacktrace_LIBRARY=$BACKTRACE_ROOT/lib/libbacktrace.so")
fi
cmake -S "$src/hpx/benchmark" -B "$root/bin" \
    -DCMAKE_BUILD_TYPE=Release -DHPX_DIR="$HPX_DIR" -DSTOCK_PREFIX="$root/stock" -DFFTW_ARCHIVE="$archive" \
    -DCMAKE_C_FLAGS_RELEASE="$flags" -DCMAKE_CXX_FLAGS_RELEASE="$flags" \
    -DMPI_C_COMPILER="$MPICC" -DMPI_CXX_COMPILER="${MPI_CXX_COMPILER:-mpicxx}" \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON "${extra[@]}" > config.log 2>&1
cmake --build bin --parallel "$workers" > compile.log 2>&1
for exe in bin/bench_stock bin/bench_hpx; do
    ldd "$exe"
    sha256sum "$exe"
done
