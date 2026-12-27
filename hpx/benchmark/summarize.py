#!/usr/bin/env python3
"""Pair successful launches and summarize time and memory without imputing missing data."""
import argparse
import csv
import math
from pathlib import Path
from statistics import median


def read_samples(directory, local):
    samples = {}
    with (directory / 'samples.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):
            key = tuple(int(row[k]) for k in ('n', 'ranks', 'threads'))
            impl = row['backend']
            rep = int(row['rep'])
            metrics = tuple(float(row[k]) for k in
                            ('seconds', 'sum_peak_rss_kib', 'max_peak_rss_kib'))
            if impl not in ('stock', 'hpx') or not all(math.isfinite(x) and x > 0 for x in metrics):
                raise ValueError(f'Bad sample: {row}')
            observations = samples.setdefault((*key, impl), {})
            if rep in observations:
                raise ValueError(f'Duplicate sample: {row}')
            observations[rep] = metrics

    results = {}
    for key, observations in samples.items():
        n, p, _, _ = key
        count = 2 if local else 5 if n == 512 else 7
        if set(observations) != set(range(1, count + 1)):
            raise ValueError(f'Incomplete repetition set: {key}')
        times, sums, peaks = zip(*observations.values())
        if not max(peaks) <= max(sums) <= p * max(peaks):
            raise ValueError(f'Inconsistent process memory: {key}')
        results[key] = (median(times) * 1000, min(times) * 1000, max(times) * 1000,
                        max(sums) / 1024, max(peaks) / 1024)
    return results


def placement(directory, key, backend, local):
    n, ranks, threads = key
    seen = {}
    log = directory / f'{backend}-{n}-{ranks}-{threads}.log'
    for line in log.read_text(errors='replace').splitlines():
        if not line.startswith('FFT_PLACE '):
            continue
        _, rank, host, mask = line.split()
        cpus = set()
        for span in mask.split(','):
            start, end = int(span.split('-')[0]), int(span.split('-')[-1])
            cpus.update(range(start, end + 1))
        if (len(cpus) < threads or int(rank) in seen or
                (not local and len(cpus) != threads)):
            raise ValueError(f'Invalid CPU mask or duplicate rank in {log}')
        seen[int(rank)] = (host, cpus)
    if set(seen) != set(range(ranks)):
        raise ValueError(f'Missing placement records in {log}')
    if not local:
        nodes = (directory / 'nodes').read_text().splitlines()[:ranks]
        if len({host for host, _ in seen.values()}) != ranks or \
                {host for host, _ in seen.values()} != {node.split('.')[0] for node in nodes}:
            raise ValueError(f'Expected one rank per requested node in {log}')
    return seen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--local-check', action='store_true')
    args = parser.parse_args()
    results = read_samples(args.directory, args.local_check)
    fields = ['n', 'localities', 'threads_per_locality', 'total_workers', 'field_mib']
    for impl in ('stock', 'hpx'):
        fields += [impl + '_' + k for k in
                   ('median_ms', 'min_ms', 'max_ms', 'sum_peak_mib', 'max_rank_mib')]
    fields += ['hpx_speedup_vs_stock', 'hpx_over_stock_sum_rss', 'hpx_minus_stock_mib']
    sizes, ranks, threads = (([16, 64], [1, 2], [1, 2]) if args.local_check else
                             ([64, 128, 256, 512], [1, 2, 4], [1, 4, 16, 32, 64]))
    expected = {(n, p, t) for n in sizes for p in ranks for t in threads}
    missing = []
    with (args.directory / 'summary.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        for key in sorted(expected):
            n, p, t = key
            stock = results.get((*key, 'stock'))
            hpx = results.get((*key, 'hpx'))
            if not stock or not hpx:
                missing.append(key)
                continue
            if placement(args.directory, key, 'stock', args.local_check) != \
                    placement(args.directory, key, 'hpx', args.local_check):
                raise ValueError(f'Process bindings differ for {key}')
            ratios = [stock[0] / hpx[0], hpx[3] / stock[3], hpx[3] - stock[3]]
            writer.writerow([n, p, t, p*t, 16 * n**3 / (1024**2)] +
                            [f'{x:.6f}' for x in (*stock, *hpx, *ratios)])
    print(f'{len(expected) - len(missing)} of {len(expected)} complete pairs')
    if missing:
        raise SystemExit(f'Incomplete pairs: {missing}')


if __name__ == '__main__':
    main()
