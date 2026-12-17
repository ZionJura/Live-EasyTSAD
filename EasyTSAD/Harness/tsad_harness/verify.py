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
        if target.is_dir() and (target / "dual_gate_manifest.json").is_file():
            from .verify_formal import audit_dual_gate
            report.update(audit_dual_gate(target.resolve()))
            return portable(report)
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
    parser.add_argument("--official-source", type=Path)
    parser.add_argument("--reproduced-source", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--infra-patches", type=Path)
    parser.add_argument("--official-probe", type=Path, help="source entry relative to official directory")
    parser.add_argument("--reproduced-probe", type=Path, help="source entry relative to reproduced directory")
    parser.add_argument("--total-threshold", type=float, default=80)
    parser.add_argument("--min-static", type=float)
    parser.add_argument("--min-dynamic", type=float)


def command(args: argparse.Namespace) -> int:
    if args.official_source or args.reproduced_source or args.official_probe or args.reproduced_probe:
        if not all((args.official_source, args.reproduced_source)):
            raise ValueError("both sources are required")
        report = run_dual_gate_audit(args.official_source, args.reproduced_source, args.target,
                                     args.official_probe, args.reproduced_probe, config=args.config,
                                     infra_patches=args.infra_patches, total_threshold=args.total_threshold,
                                     min_static=args.min_static, min_dynamic=args.min_dynamic)
        report['target'] = str(args.target)
    else:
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




def run_dual_gate_audit(official_source, reproduced_source, output_dir, official_probe=None, reproduced_probe=None,
                        *, config=None, infra_patches=None, seed=42, length=256, total_threshold=80,
                        min_static=None, min_dynamic=None, llm_review=None, allow_injected_callbacks=False,
                        **dynamic_options):
    """Snapshot sources, execute score(values) in isolated subprocesses, and audit evidence.

    Directory sources require an entry path via the corresponding probe argument.
    Callable probes are test-only and require allow_injected_callbacks=True.
    """
    import hashlib
    import shutil
    from .verify_static import verify_static
    from .verify_dynamic import verify_dynamic
    from .verify_formal import audit_dual_gate
    from .verify_artifacts import score_value

    thresholds = {'total': total_threshold, 'min_static': min_static, 'min_dynamic': min_dynamic}
    if any(v is not None and not score_value(v) for v in thresholds.values()):
        raise ValueError('thresholds must be finite scores between 0 and 100')
    output = Path(output_dir).resolve()
    sources = {'official': Path(official_source).resolve(), 'reproduced': Path(reproduced_source).resolve()}
    for source in sources.values():
        if output == source or source.is_dir() and output.is_relative_to(source):
            raise ValueError('output must be outside the source tree')
    output.mkdir(parents=True, exist_ok=True)
    paths, entries = {}, {}
    probes = {'official': official_probe, 'reproduced': reproduced_probe}
    for role, source in sources.items():
        files = sorted(source.rglob('*.py')) if source.is_dir() else [source]
        if not files:
            raise ValueError(f'{role} source has no Python files')
        probe = probes[role]
        if callable(probe):
            if not allow_injected_callbacks:
                raise ValueError('injected callbacks require explicit test-only opt-in')
        else:
            entry = (source / probe).resolve() if source.is_dir() and probe is not None else source
            if source.is_dir() and (probe is None or not entry.is_relative_to(source)):
                raise ValueError(f'{role} source directory requires an entry inside that directory')
            if entry not in files:
                raise ValueError(f'{role} probe entry is not a retained source file')
            prefix = f'inputs/{role}/upstream' if (role == 'official' and source.is_dir() and source.name == 'upstream') else f'inputs/{role}'
            rel = entry.relative_to(source) if source.is_dir() else Path(entry.name)
            entries[role] = f'{prefix}/{rel.as_posix()}'
        prefix = f'inputs/{role}/upstream' if (role == 'official' and source.is_dir() and source.name == 'upstream') else f'inputs/{role}'
        for f in files:
            rel = f.relative_to(source) if source.is_dir() else Path(f.name)
            paths[f'{prefix}/{rel.as_posix()}'] = f
    if any(callable(p) for p in probes.values()) and not all(callable(p) for p in probes.values()):
        raise ValueError('both probes must use the same execution mode')
    for role, path in [('config', config), ('infra_patches', infra_patches)]:
        if path:
            if not Path(path).is_file():
                raise ValueError(f'{role} file does not exist')
            paths[f'inputs/{role}/{Path(path).name}'] = Path(path)
    adapters = {}
    for role in ('official', 'reproduced'):
        key = role + '_adapter_path'
        if dynamic_options.get(key):
            adapter = Path(dynamic_options[key]).resolve(strict=True)
            name = f'inputs/adapters/{role}/{adapter.name}'
            adapters[role] = name
            paths[name] = adapter
    for name, source in paths.items():
        dest = output / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)
    static_inputs = {'official': 'inputs/official', 'reproduced': 'inputs/reproduced'}
    for role, path in [('config', config), ('infra_patches', infra_patches)]:
        if path and Path(path).is_file():
            static_inputs[role] = f'inputs/{role}/{Path(path).name}'
    static = verify_static(output / static_inputs['official'], output / static_inputs['reproduced'],
                           output / static_inputs['config'] if config else None,
                           output / static_inputs['infra_patches'] if infra_patches and 'infra_patches' in static_inputs else None,
                           llm_review)
    static_path = output / 'verify/static_verification.json'
    static_path.parent.mkdir(parents=True, exist_ok=True)
    static_path.write_text(json.dumps(static, indent=2, sort_keys=True, allow_nan=False) + '\n')
    for role, name in adapters.items():
        dynamic_options[role + '_adapter_path'] = output / name
    dynamic = verify_dynamic(*(probes[role] if callable(probes[role]) else output / entries[role]
                               for role in ('official', 'reproduced')), seed=seed, length=length, **dynamic_options)
    for role, entry in entries.items():
        dynamic['dynamic_input_binding'][role + '_source_path'] = entry
    if not static['score_valid'] or not dynamic['score_valid']:
        raise ValueError('audit requires comparable evidence for every rubric branch')
    s, d = static['formal_static_score'], dynamic['formal_dynamic_score']
    total = round(.4 * s + .6 * d, 4)
    passed = total > total_threshold and (min_static is None or s >= min_static) and (min_dynamic is None or d >= min_dynamic)
    result = {'static': s, 'dynamic': d, 'total': total, 'passed': passed, 'thresholds': thresholds}
    documents = {'verify/static_verification.json': static, 'verify/behavioral_verification.json': dynamic,
                 'dual_gate_result.json': result}
    for name, value in documents.items():
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')
    names = list(documents) + list(paths)
    manifest = {'schema_version': 1, 'static_inputs': static_inputs, 'dynamic_sources': entries,
                'dynamic_adapters': adapters,
                'files': {name: hashlib.sha256((output / name).read_bytes()).hexdigest() for name in names}}
    (output / 'dual_gate_manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
    return audit_dual_gate(output, allow_injected_callbacks=allow_injected_callbacks)


if __name__ == "__main__":
    raise SystemExit(main())
