"""Read-only audit of retained benchmark and Verify artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path, PurePosixPath

from EasyTSAD.Runtime.Privacy import portable

from .verify_artifacts import AuditError, incomplete, inside
from .verify_benchmark import audit_benchmark
from .verify_formal import EMPTY_SCORE, audit_formal

EXIT_STATUS = {"passed": 0, "failed": 1, "incomplete": 2, "legacy": 2}


ARTIFACTS = {
    "RESULTS.json": "verify", "result.json": "verify",
    "manifest.json": "benchmark", "metrics.json": "benchmark",
}


def _select(target: Path) -> tuple[str, Path]:
    if target.is_dir():
        found = [name for name in ("RESULTS.json", "result.json", "manifest.json", "metrics.json")
                 if (target / name).is_file()]
        if not found:
            raise incomplete("directory contains no recognized benchmark or Verify artifact")
        if len(set(ARTIFACTS[name] for name in found)) > 1:
            raise incomplete("directory contains both benchmark and Verify artifacts; select a file")
        name = found[0]
        return ARTIFACTS[name], inside(target, PurePosixPath(name))
    kind = ARTIFACTS.get(target.name)
    if kind is None:
        raise incomplete("select a run directory or a recognized benchmark or Verify JSON file")
    if not target.is_file():
        raise incomplete(f"missing file: {target}")
    return kind, target


def audit(target: Path) -> dict:
    report = {"target": str(target.absolute()), "kind": ARTIFACTS.get(target.name, "unknown"),
              **EMPTY_SCORE, "passed": False, "issues": []}
    try:
        kind, path = _select(target.resolve())
        report["kind"] = kind
        report.update(audit_formal(path) if kind == "verify" else audit_benchmark(path.parent))
    except AuditError as exc:
        report.update(status=exc.status, issues=[str(exc)])
    except (OSError, RuntimeError) as exc:
        report.update(status="incomplete", issues=[f"cannot audit target: {exc}"])
    return portable(report)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "target", nargs="?", type=Path, default=Path.cwd(), metavar="TARGET",
        help="run directory or manifest.json, metrics.json, RESULTS.json, or result.json (default: current directory)",
    )
    parser.add_argument("--json", action="store_true", help="emit the audit as JSON")


def command(args: argparse.Namespace) -> int:
    report = audit(args.target)
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=True, allow_nan=False))
    else:
        print(f"{report['status']}: {report['kind']} ({report['target']})")
        for issue in report["issues"]:
            print(f"- {issue}")
        for row in report.get("rows", []):
            print(f"- {row['id']}: {row['status']} (score: {row['total']})")
            for issue in row["issues"]:
                print(f"  {issue}")
    return EXIT_STATUS[report["status"]]


def main() -> int:
    parser = argparse.ArgumentParser(prog="harness verify", description=__doc__)
    add_arguments(parser)
    return command(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
