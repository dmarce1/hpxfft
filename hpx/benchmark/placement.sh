#!/bin/bash
# Capture the process's inherited binding before HPX binds its worker threads.
set -eu
read -r node < /proc/sys/kernel/hostname
while read -r key value; do
    if [[ "$key" == Cpus_allowed_list: ]]; then
        printf 'FFT_PLACE %s %s %s\n' "${OMPI_COMM_WORLD_RANK:?}" "${node%%.*}" "$value"
        exec "$@"
    fi
done < /proc/self/status
exit 1
