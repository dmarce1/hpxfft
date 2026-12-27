#!/usr/bin/env bash
# Submit one build stage, then one exclusive CPU measurement stage.
set -eo pipefail
umask 077
ulimit -c 0
cd "${SLURM_SUBMIT_DIR:?}"
source "${QB_ENV:-/work/dmarce1/octotiger-radiation-20261010/environment.sh}"
export BACKTRACE_ROOT=${BACKTRACE_ROOT:-/work/dmarce1/cosmictiger_geometric_ab_20261114/deps}
# Prefer a project-local HPX release if installed beside the benchmark.
if [[ -z ${QB_HPX_DIR:-} && -f "$PWD/stack/lib/cmake/HPX/HPXConfig.cmake" ]]; then
    QB_HPX_DIR=$PWD/stack/lib/cmake/HPX
fi
export HPX_DIR="${QB_HPX_DIR:-$HPX_DIR}"
export PATH="$HPX_DIR/../../../bin:$PATH:/usr/local/bin"
export LD_LIBRARY_PATH="$HPX_DIR/../../../lib:$BACKTRACE_ROOT/lib:${LD_LIBRARY_PATH:-}"
export TMPDIR=/tmp APEX_DISABLE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset HPX_NUM_WORKER_THREADS HPX_NUM_THREADS
set -u
echo "Slurm $SLURM_JOB_ID $SLURM_JOB_NODELIST $(date -Is)"
lscpu | head -26 || true
"$MPIEXEC_EXECUTABLE" --version
if [[ "$1" == build ]]; then
    src/hpx/benchmark/build.sh
    sha256sum bin/bench_{stock,hpx} > binaries.sha256
    exit 0
fi
[[ "$1" == run && "$SLURM_JOB_NUM_NODES" == 4 && "$SLURM_CPUS_ON_NODE" -ge 64 ]]
sha256sum -c binaries.sha256
export OMPI_MCA_plm=slurm
export BENCH_DIR="results-$SLURM_JOB_ID"
mkdir -p "$BENCH_DIR"
scontrol show hostnames "$SLURM_JOB_NODELIST" > "$BENCH_DIR/nodes"
scontrol show job "$SLURM_JOB_ID" > "$BENCH_DIR/allocation.txt"
ldd bin/bench_hpx > "$BENCH_DIR/link-hpx.txt"
ldd bin/bench_stock > "$BENCH_DIR/link-stock.txt"
exec src/hpx/benchmark/sweep.sh
