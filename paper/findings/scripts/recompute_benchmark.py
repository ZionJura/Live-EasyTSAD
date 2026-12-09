#!/usr/bin/env python3
"""Read-only benchmark profile recomputation."""
import collections, json, pathlib
p = pathlib.Path('leaderboard/public/benchmark.json')
d = json.loads(p.read_text())
results = d['results']
protocols = collections.Counter(r['schema'] for r in results)
metrics = collections.Counter(k for r in results for k in r.get('metrics', {}))
coverage_sets = collections.defaultdict(set)
for r in results:
    coverage_sets[r['method']].add(r['dataset'])
coverage = {k: len(v) for k,v in coverage_sets.items()}
print(json.dumps({
    'revision': d['revision'], 'methods': len(d['methods']),
    'datasets': len(d['datasets']), 'results': len(results),
    'protocols': protocols, 'metrics': metrics,
    'coverage_counts': collections.Counter(coverage.values()),
    'hydra_coverage': coverage.get('HYDRA', 0),
    'methods_ge_9': sum(v >= 9 for v in coverage.values()),
    'methods_le_6': sum(v <= 6 for v in coverage.values()),
}, ensure_ascii=False, default=dict, indent=2))
