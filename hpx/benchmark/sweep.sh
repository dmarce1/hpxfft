#!/usr/bin/env bash
# One fresh MPI job per case. A failed execution is never included in the data.
set -euo pipefail
dest=${BENCH_DIR:?}
script_dir=$(cd "$(dirname "$0")" && pwd)
launcher=${MPIEXEC_EXECUTABLE:-mpiexec}
mkdir -p "$dest"
test ! -e "$dest/status.csv" || { echo "Use a fresh BENCH_DIR" >&2; exit 2; }
echo 'backend,n,ranks,threads,exit_code,complete' > "$dest/status.csv"
echo 'backend,n,ranks,threads,rep,seconds,sum_peak_rss_kib,max_peak_rss_kib' > "$dest/samples.csv"
local_check=${LOCAL_CHECK:-0}
if (( local_check )); then
    sizes="16 64"
    budgets="1 2"
    places="1 2"
else
    sizes="64 128 256 512"
    budgets="1 4 16 32 64"
    places="1 2 4"
    [[ -s "$dest/nodes" ]]
fi

run_case() {
    local backend=$1 n=$2 ranks=$3 threads=$4
    local tag="${backend}-${n}-${ranks}-${threads}" rc=0 complete=0
    local binding=core
    local -a mapping hpx prefix=()
    export BENCH_N=$n BENCH_RANKS=$ranks BENCH_THREADS=$threads BENCH_REPS=7
    if (( local_check )); then
        BENCH_REPS=2
        mapping=(--map-by "slot:PE=$threads")
    else
        if (( n >= 512 )); then BENCH_REPS=5; fi
        local hosts
        hosts=$(head -n "$ranks" "$dest/nodes" | paste -sd, -)
        if (( threads == 64 )); then
            # Open MPI 5 rejects a core binding that spans both packages.
            # Each exclusive node has one process and all 64 cores available.
            mapping=(--host "$hosts" --map-by ppr:1:node)
            binding=none
        else
            mapping=(--host "$hosts" --map-by "ppr:1:node:PE=$threads")
        fi
    fi
    hpx=()
    if [[ $backend == hpx ]]; then
        if [[ ${HPXFFTW_LOW_MEMORY:-0} == 1 ]]; then
            prefix=("$script_dir/../../boost/fftw-hpx-low-memory")
        fi
        hpx=(--hpx:localities="$ranks" --hpx:threads="$threads"
             --hpx:use-process-mask --hpx:bind=balanced)
    fi
    echo "$(date -Is) $tag"
    timeout --kill-after=10s 180s "$launcher" -np "$ranks" "${mapping[@]}" \
        --bind-to "$binding" --report-bindings "$script_dir/placement.sh" "${prefix[@]}" "$PWD/bin/bench_$backend" "${hpx[@]}" \
        >"$dest/$tag.log" 2>&1 || rc=$?
    if (( rc == 0 )) && awk -F, -v b="$backend" -v n="$n" -v p="$ranks" -v t="$threads" \
        -v reps="$BENCH_REPS" '/^FFT_BENCH,/ {
          ++k; if (NF != 9 || $2 != b || $3 != n || $4 != p || $5 != t ||
                     $6 != k || !($7 > 0) || $8 < $9 || $9 <= 0) bad=1
        } END {exit bad || k != reps}' "$dest/$tag.log"; then
        sed -n 's/^FFT_BENCH,//p' "$dest/$tag.log" >> "$dest/samples.csv"
        complete=1
    else
        tail -20 "$dest/$tag.log" >&2
    fi
    echo "$backend,$n,$ranks,$threads,$rc,$complete" >> "$dest/status.csv"
    (( complete == 1 ))
}

i=0
failures=0
for n in $sizes; do
    for p in $places; do
        for t in $budgets; do
            # Alternate which implementation runs first within each pair.
            order='stock hpx'
            if (( i % 2 )); then order='hpx stock'; fi
            for backend in $order; do
                if ! run_case "$backend" "$n" "$p" "$t"; then
                    failures=$((failures+1))
                    if (( failures >= 3 )); then exit 1; fi
                fi
            done
            i=$((i+1))
        done
    done
done
echo "$(date -Is) $i pairs attempted with $failures failed launches"
(( failures == 0 ))
