#!/usr/bin/env python3
"""Recompute fig5 counts from leaderboard/public/benchmark.json in read-only mode."""
from collections import Counter, defaultdict
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "leaderboard/public/benchmark.json"
def main():
    data = json.loads(SOURCE.read_text(encoding="utf-8"))
    by_method = defaultdict(set)
    protocols = Counter()
    for row in data["results"]:
        by_method[row["method"]].add(row["dataset"])
        protocols[row["schema"]] += 1
    coverage = {
        "datasets_total": len(data["datasets"]), "methods_total": len(data["methods"]), "results_total": len(data["results"]),
        "coverage_12": sum(len(v) == 12 for v in by_method.values()),
        "coverage_ge_9": sum(len(v) >= 9 for v in by_method.values()),
        "coverage_le_6": sum(len(v) <= 6 for v in by_method.values()),
        "coverage_12_methods": sorted(k for k,v in by_method.items() if len(v) == 12),
        "protocols": dict(sorted(protocols.items())),
    }
    print(json.dumps(coverage, indent=2, ensure_ascii=False))
if __name__ == "__main__":
    main()
