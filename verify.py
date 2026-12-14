"""Recompute the public timing results from per-request and per-kernel samples."""
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent


def records(name):
    with (ROOT / 'measurements' / name).open(encoding='utf8') as f:
        yield from (json.loads(line) for line in f)


def table(name):
    with (ROOT / 'phase34_tables' / name).open(encoding='utf8', newline='') as f:
        return list(csv.DictReader(f))


def check(row, **values):
    for field, actual in values.items():
        if not math.isclose(actual, float(row[field]), rel_tol=1e-10, abs_tol=1e-10):
            raise ValueError(f"{field}: {actual} != {row[field]} in {row}")


def quantile(xs, p):
    return sorted(xs)[math.ceil(p * len(xs)) - 1]


def key(row):
    return int(row['round']), row['split'], row['arm']


def verify_service():
    groups = defaultdict(list)
    for row in records('timing.jsonl'):
        groups[key(row)].append(row)
    matrix = table('matrix.csv')
    if len(matrix) != 12 or len(groups) != 12 or set(groups) != set(map(key, matrix)):
        raise ValueError('Expected 12 distinct measurement windows')
    print('Round Split    Arm          tok/s  TTFT95  ITL95  ITLmax (seconds)')
    for row in matrix:
        rnd, split, arm = key(row)
        rows = groups[key(row)]
        if len(rows) != 40 or {r['id'] for r in rows} != set(range(40)):
            raise ValueError(key(row))
        wall = max(r['end'] for r in rows) - min(r['send'] for r in rows)
        tokens = sum(r['n'] for r in rows)
        latencies, gaps = [], []
        for r in rows:
            pts = r['points']
            if [i for i, _ in pts] != list(range(1, r['n'] + 1)):
                raise ValueError(f"Missing stream events: {key(row)}, {r['id']}")
            latencies.append(pts[0][1] - r['send'])
            gaps.extend(b[1] - a[1] for a, b in zip(pts, pts[1:]))
        rate = tokens / wall
        ttft = quantile(latencies, .95)
        itl = quantile(gaps, .95)
        check(row, n=len(rows), tokens=tokens, seconds=wall, tok_s=rate, req_s=len(rows)/wall,
              ttft50=quantile(latencies, .5), ttft95=ttft, itl50=quantile(gaps, .5),
              itl95=itl, itl_max=max(gaps), observed_gaps=len(gaps))
        print(f'{rnd:>5} {split:8} {arm:12} {rate:5.2f} {ttft:7.3f} {itl:6.3f} {max(gaps):7.3f}')


def verify_microbench():
    points = {(p['name'], p['m']): p for p in records('microbench.jsonl')}
    results = table('microbench.csv')
    if len(points) != 92 or len(results) != 92:
        raise ValueError('Expected 92 benchmark points')
    for row in results:
        point = points.pop((row['projection'], int(row['m'])))
        times = point['samples_ms']
        choice = row['chosen']
        native, chosen = median(times['native']), median(times[choice])
        check(row, k=point['k'], n=point['n'], native_ms=native, chosen_ms=chosen,
              speedup=native/chosen, **point['checks'][choice])


if __name__ == '__main__':
    verify_service()
    verify_microbench()
    print('PASS: 12 windows, 480 request timings, 92 kernel benchmark points')
