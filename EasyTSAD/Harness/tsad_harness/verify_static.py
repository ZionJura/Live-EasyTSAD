"""Deterministic, evidence-bearing comparison of source-level rubric features."""
from __future__ import annotations

import ast
import json
from pathlib import Path
import tomllib

BRANCHES = ('model_structure', 'training_flow_and_hyperparameters', 'loss')
INFRA = {'to', 'cpu', 'cuda', 'pin_memory', 'non_blocking', 'DataParallel',
         'DistributedDataParallel', 'DataLoader', 'num_workers', 'device'}
TRAIN = {'fit', 'train', 'backward', 'step', 'zero_grad', 'optimizer', 'scheduler',
         'epochs', 'epoch', 'batch_size', 'learning_rate', 'lr', 'weight_decay'}
LOSS = {'loss', 'criterion', 'mse_loss', 'l1_loss', 'MSELoss', 'L1Loss',
        'BCELoss', 'BCEWithLogitsLoss', 'CrossEntropyLoss', 'KLDivLoss', 'cross_entropy', 'backward'}
METRICS = {'roc_auc_score', 'f1_score', 'precision_recall_curve', 'accuracy_score',
           'precision_score', 'recall_score', 'average_precision_score', 'auc', 'roc_curve'}
METRIC_SUBSTRINGS = (
    'rangeauc', 'vus', 'adjust_predict', 'tpr_fpr', 'cardinality_factor',
    'e_gt_func', 'roc_auc', 'f1_score', 'precision_recall', 'average_precision',
    'accuracy_score', 'precision_score', 'recall_score', 'roc_curve',
    'calc_point2point', 'affiliation_f1', 'point_adjust', '_get_events',
    'get_events', 'best_f1',
)
METRIC_FILE_STEMS = {
    'metrics', 'metric', 'eval_metrics', 'evaluation_metrics', 'vus',
    'range_auc', 'point_adjust', 'point_adjustment', 'basic_metrics',
}
# Ubiquitous Python/CLI/IO/plotting plumbing is not algorithm structure.
PLUMBING = {
    'super', 'len', 'range', 'print', 'int', 'float', 'str', 'enumerate', 'zip',
    'dict', 'list', 'set', 'tuple', 'bool', 'type', 'isinstance', 'issubclass',
    'hasattr', 'getattr', 'setattr', 'delattr', 'min', 'max', 'sum', 'abs',
    'round', 'all', 'any', 'map', 'filter', 'next', 'iter', 'sorted', 'reversed',
    'append', 'extend', 'insert', 'remove', 'items', 'keys', 'values', 'get',
    'pop', 'update', 'copy', 'deepcopy', 'clear', 'join', 'split', 'rsplit',
    'strip', 'lstrip', 'rstrip', 'replace', 'lower', 'upper', 'startswith',
    'endswith', 'format', 'encode', 'decode',
    'ArgumentParser', 'add_argument', 'parse_args', 'Namespace', 'SimpleNamespace',
    'DataFrame', 'Series', 'read_csv', 'to_csv', 'read_pickle', 'to_pickle',
    'Path', 'open', 'close', 'read', 'write', 'readline', 'readlines', 'flush',
    'makedirs', 'mkdir', 'exists', 'isfile', 'isdir', 'abspath', 'realpath',
    'dirname', 'basename', 'listdir', 'walk', 'glob', 'rglob', 'unlink', 'rename',
    'load', 'dump', 'loads', 'dumps', 'tqdm', 'trange', 'time', 'sleep', 'perf_counter',
    'seed', 'manual_seed', 'manual_seed_all', 'set_seed',
    'getLogger', 'basicConfig', 'info', 'debug', 'warning', 'error',
    'figure', 'plot', 'show', 'savefig', 'xlabel', 'ylabel', 'title', 'legend',
    'subplot', 'subplots', 'tight_layout', 'imshow', 'scatter', 'hist', 'bar',
    'filterwarnings', 'warn',
}
LOSS_WRAPPER_NAMES = {
    'loss_fn', 'loss_func', 'criterion', 'criterion_fn', 'criterion_pretext',
    '_select_criterion', 'select_criterion', 'compute_loss', 'get_loss',
}


def _is_metric_name(name: str) -> bool:
    low = name.lower()
    return low in METRICS or any(sub in low for sub in METRIC_SUBSTRINGS)


def _features(paths):
    result = {branch: set() for branch in BRANCHES}
    for path in paths:
        tree = path if isinstance(path, ast.AST) else ast.parse(Path(path).read_text(encoding='utf-8'), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                if not _is_metric_name(node.name):
                    result['model_structure'].add('class:' + node.name)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                name = node.name.lower()
                if _is_metric_name(node.name):
                    continue
                if any(x in name for x in ('loss', 'criterion', 'reconstruction_error', 'prediction_error')):
                    result['loss'].add('function:' + node.name)
                    for operation in ast.walk(node):
                        if isinstance(operation, (ast.BinOp, ast.UnaryOp, ast.Compare)):
                            operators = operation.ops if isinstance(operation, ast.Compare) else [operation.op]
                            result['loss'].update('operator:' + type(op).__name__ for op in operators)
                elif any(x in name for x in ('train', 'fit')):
                    result['training_flow_and_hyperparameters'].add('function:' + node.name)
            elif isinstance(node, ast.Call):
                func = node.func
                name = func.attr if isinstance(func, ast.Attribute) else func.id if isinstance(func, ast.Name) else ''
                if not name or _is_metric_name(name):
                    continue
                low = name.lower()
                branch = ('loss' if name in LOSS or any(x in low for x in ('loss', 'criterion', 'reconstruction_error', 'prediction_error')) else
                          'training_flow_and_hyperparameters' if name in TRAIN or name in INFRA else
                          'model_structure')
                if name not in PLUMBING:
                    result[branch].add('call:' + name)
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                if any(isinstance(n, (ast.Name, ast.Attribute)) and 'loss' in (n.id if isinstance(n, ast.Name) else n.attr).lower()
                       for target in targets for n in ast.walk(target)) and node.value is not None:
                    for op in ast.walk(node.value):
                        if isinstance(op, (ast.BinOp, ast.UnaryOp)):
                            result['loss'].add('operator:' + type(op.op).__name__)
            elif isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in TRAIN | INFRA:
                result['training_flow_and_hyperparameters'].add('key:' + node.value)
    return result


def _delegated_features(tree, symbols):
    definitions = {n.name: n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))}
    pending, selected = list(symbols), set()
    while pending:
        name = pending.pop()
        if name in selected or name not in definitions:
            continue
        selected.add(name)
        pending.extend(n.id for n in ast.walk(definitions[name]) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load))
    return _features([ast.Module(body=[definitions[name] for name in sorted(selected)], type_ignores=[])])


def _keys(data):
    keys = set()
    if isinstance(data, dict):
        for key, value in data.items():
            if key in TRAIN | INFRA:
                keys.add('key:' + key)
            keys.update(_keys(value))
    elif isinstance(data, list):
        for item in data:
            keys.update(_keys(item))
    return keys


def _is_metric_only_file(path: Path, tree: ast.AST) -> bool:
    if path.stem.lower() in METRIC_FILE_STEMS:
        return True
    defs = [n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
    if defs and all(_is_metric_name(name) for name in defs):
        return True
    return False


def _is_cli_driver_file(path: Path, tree: ast.AST) -> bool:
    low = path.name.lower()
    if any(low.startswith(prefix) for prefix in ('test_', 'plot_', 'draw_', 'viz_', 'download_', 'demo_')):
        return True
    if low in {'setup.py', 'conftest.py'}:
        return True
    return False


def _index_python_tree(root: Path):
    """Build lookup maps from relative path, dotted module name, and basename to file paths."""
    by_rel: dict[str, Path] = {}
    by_mod: dict[str, Path] = {}
    by_name: dict[str, list[Path]] = {}
    if not root or not root.is_dir():
        return by_rel, by_mod, by_name
    for p in sorted(root.rglob('*.py')):
        if any(part.startswith('.') or part == '__pycache__' for part in p.relative_to(root).parts):
            continue
        rel = p.relative_to(root).as_posix()
        by_rel[rel] = p
        mod = rel[:-3].replace('/', '.')
        if mod.endswith('.__init__'):
            mod = mod[:-9]
        if mod:
            by_mod[mod] = p
            # Also register suffixes for repos nested under a single top folder (e.g. TSB-AD/TSB_AD/models/X.py)
            parts = mod.split('.')
            for idx in range(1, len(parts)):
                suffix = '.'.join(parts[idx:])
                by_mod.setdefault(suffix, p)
        by_name.setdefault(p.name, []).append(p)
    return by_rel, by_mod, by_name


def _resolve_internal_imports(file_path: Path, root: Path, by_mod: dict[str, Path]) -> list[Path]:
    """Find other Python files inside `root` imported by `file_path`."""
    try:
        tree = ast.parse(file_path.read_text(encoding='utf-8'), filename=str(file_path))
    except (OSError, SyntaxError):
        return []
    rel_parts = file_path.relative_to(root).with_suffix('').parts
    pkg_parts = rel_parts[:-1]
    resolved: list[Path] = []
    seen: set[Path] = set()

    def _add(candidate: Path | None):
        if candidate and candidate.is_file() and candidate != file_path and candidate not in seen:
            seen.add(candidate)
            resolved.append(candidate)

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            mod = node.module or ''
            if node.level > 0:
                base = pkg_parts[:max(0, len(pkg_parts) - (node.level - 1))]
                target_parts = list(base) + ([p for p in mod.split('.') if p] if mod else [])
                dotted = '.'.join(target_parts)
                _add(by_mod.get(dotted))
                for alias in node.names:
                    _add(by_mod.get('.'.join(target_parts + [alias.name])))
            elif mod:
                _add(by_mod.get(mod))
                for alias in node.names:
                    _add(by_mod.get(f'{mod}.{alias.name}'))
        elif isinstance(node, ast.Import):
            for alias in node.names:
                _add(by_mod.get(alias.name))
    return resolved


def _expand_transitive(seeds: list[Path], root: Path, by_mod: dict[str, Path]) -> list[Path]:
    visited: list[Path] = []
    seen: set[Path] = set()
    queue = list(seeds)
    while queue:
        cur = queue.pop(0)
        if cur in seen or not cur.is_file():
            continue
        seen.add(cur)
        visited.append(cur)
        for nxt in _resolve_internal_imports(cur, root, by_mod):
            if nxt not in seen:
                queue.append(nxt)
    return visited


def verify_static(official, reproduced, config=None, infra_patches=None, llm_review=None):
    """Compare official and reproduced sources on three weighted rubric branches."""
    def files(path):
        path = Path(path)
        def core(p):
            rel = p.relative_to(path)
            if any(part.startswith('.') or part in {'tests', 'test', 'docs', 'examples', 'scripts', '__pycache__', 'reproduction', 'affiliation', 'metrics'} for part in rel.parts):
                return False
            try:
                tree = ast.parse(p.read_text(encoding='utf-8'), filename=str(p))
            except (OSError, SyntaxError):
                return False
            if _is_cli_driver_file(p, tree) or _is_metric_only_file(p, tree):
                return False
            if any(token in p.name.lower() for token in ('plot', 'viz', 'download', 'demo')):
                modules = {n.module.split('.')[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
                modules.update(a.name.split('.')[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names)
                if modules & {'matplotlib', 'seaborn'} and not any(isinstance(n, ast.ClassDef) for n in tree.body):
                    return False
            return True
        return sorted(p for p in path.rglob('*.py') if core(p)) if path.is_dir() else [path]

    official_path = Path(official)
    reproduced_root = Path(reproduced)
    official_files = files(official_path)
    reproduced_files = files(reproduced_root)
    if reproduced_root.is_dir():
        local_files = [p for p in reproduced_files if 'upstream' not in p.relative_to(reproduced_root).parts]
        if local_files:
            reproduced_files = local_files
    if not official_files or not reproduced_files:
        raise ValueError('Both source trees must contain Python files')

    # Build lookup index for upstream/official sources to follow genuine delegation.
    upstream_dir = (reproduced_root / 'upstream') if (reproduced_root.is_dir() and (reproduced_root / 'upstream').is_dir()) else None
    off_dir = official_path if official_path.is_dir() else official_path.parent
    # Handle verify.py's inputs/official/upstream layout seamlessly.
    if off_dir.is_dir() and (off_dir / 'upstream').is_dir():
        off_index_root = off_dir / 'upstream'
    else:
        off_index_root = off_dir
    up_root = upstream_dir or off_index_root
    up_by_rel, up_by_mod, up_by_name = _index_python_tree(up_root)
    off_by_rel, off_by_mod, _ = _index_python_tree(off_index_root)

    right = _features(reproduced_files)
    delegation = []
    delegated_seed_files: list[Path] = []
    delegated_official_rels: set[str] = set()

    def _record_delegation(adapter: Path, target: Path, symbol: str):
        nonlocal delegated_seed_files, delegated_official_rels
        delegation.append({'adapter': str(adapter), 'source': str(target), 'symbol': symbol})
        if target not in delegated_seed_files:
            delegated_seed_files.append(target)
        # Map delegated file back to its relative path in off_index_root
        for base in (up_root, off_index_root):
            try:
                rel = target.relative_to(base).as_posix()
                if rel in off_by_rel:
                    delegated_official_rels.add(rel)
            except ValueError:
                pass

    # Follow only symbols/modules that are actually imported/loaded & referenced by the adapter.
    for adapter in list(reproduced_files):
        tree = ast.parse(adapter.read_text(encoding='utf-8'), filename=str(adapter))
        calls = {n.func.id for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
        attrs = {n.func.attr for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
        names_used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)} | calls | attrs
        literals = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)}

        # Pattern 1: exec(...) loading an upstream .py file (flat or nested, e.g. upstream/src/mtgnn.py)
        if 'exec' in calls and any('upstream' in lit for lit in literals):
            for lit in literals:
                if not lit.endswith('.py'):
                    continue
                candidates = []
                if lit in up_by_rel:
                    candidates.append(up_by_rel[lit])
                elif Path(lit).name in up_by_name:
                    candidates.extend(up_by_name[Path(lit).name])
                for target in candidates:
                    if not target.is_file():
                        continue
                    module = ast.parse(target.read_text(encoding='utf-8'), filename=str(target))
                    defs = [n.name for n in module.body if isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))]
                    symbols = sorted(s for s in defs if s in attrs or s in calls or s in literals)
                    if symbols:
                        for branch, features in _delegated_features(module, symbols).items():
                            right[branch].update(features)
                        for symbol in symbols:
                            _record_delegation(adapter, target, symbol)

        # Pattern 2: importlib.import_module(...) / spec_from_file_location(...) into upstream
        uses_importlib = ('import_module' in calls or 'import_module' in attrs
                          or 'spec_from_file_location' in calls or 'spec_from_file_location' in attrs)
        if uses_importlib and any('upstream' in lit for lit in literals):
            for lit in literals:
                cleaned = lit.lstrip('.')
                if '.upstream.' in cleaned:
                    cleaned = cleaned.split('.upstream.', 1)[1]
                elif cleaned.startswith('upstream.'):
                    cleaned = cleaned[len('upstream.'):]
                target = up_by_mod.get(cleaned)
                if not target and lit.endswith('.py'):
                    target = up_by_rel.get(lit) or (up_by_name.get(Path(lit).name) or [None])[0]
                if not target or not target.is_file():
                    continue
                module = ast.parse(target.read_text(encoding='utf-8'), filename=str(target))
                defs = [n.name for n in module.body if isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))]
                symbols = sorted(s for s in defs if s in attrs or s in calls or s in names_used) or defs
                if symbols:
                    for branch, features in _delegated_features(module, symbols).items():
                        right[branch].update(features)
                    for symbol in symbols:
                        _record_delegation(adapter, target, symbol)

        # Pattern 3: Static `from ... import ...` (including relative `.upstream.a.b` and local imports)
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom) or not node.module:
                continue
            parts = node.module.split('.')
            for alias in node.names:
                local_name = alias.asname or alias.name
                if local_name not in names_used:
                    continue
                target = None
                if parts[0] == 'upstream' and len(parts) > 1:
                    submod = '.'.join(parts[1:])
                    target = up_by_mod.get(submod)
                if target is None:
                    for root in (adapter.parent, adapter.parent.parent, up_root):
                        cand = root.joinpath(*parts).with_suffix('.py')
                        if cand.is_file():
                            target = cand
                            break
                        cand_init = root.joinpath(*parts, '__init__.py')
                        if cand_init.is_file():
                            target = cand_init
                            break
                if target is None or not target.is_file():
                    continue
                module = ast.parse(target.read_text(encoding='utf-8'), filename=str(target))
                selected = [n for n in module.body if isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == alias.name]
                if selected:
                    for branch, features in _delegated_features(module, [alias.name]).items():
                        right[branch].update(features)
                    _record_delegation(adapter, target, alias.name)

    # Transitive upstream import expansion: if adapter calls upstream/models/gta.py which imports
    # upstream/models/attn.py, encoder.py, etc., credit those transitively executed upstream files too.
    if delegated_seed_files and up_root.is_dir():
        in_up_seeds = [p for p in delegated_seed_files if p.is_relative_to(up_root)]
        transitive = _expand_transitive(in_up_seeds, up_root, up_by_mod)
        extra = [p for p in transitive if p not in in_up_seeds]
        if extra:
            extra_feats = _features(extra)
            for branch in BRANCHES:
                right[branch].update(extra_feats[branch])
        for p in transitive:
            try:
                rel = p.relative_to(up_root).as_posix()
                if rel in off_by_rel:
                    delegated_official_rels.add(rel)
            except ValueError:
                pass

    # Multi-model & benchmark monorepo scoping:
    # (a) If the upstream tree is a large multi-method benchmark monorepo (> 20 files, e.g. TSB-AD,
    #     Time-Series-Library, ts_benchmark), scope the official baseline to either the adapter's
    #     delegated subgraph (if non-empty) OR official files whose stem matches the adapter method
    #     name plus their transitive upstream imports — avoiding false comparison against 40+ unrelated models.
    # (b) If the adapter delegates into a multi-model repo (`models/`, `exp/`), exclude unreferenced
    #     sibling baseline models/experiments and standalone dataset loaders while preserving matching
    #     training/loss scripts (e.g. `src/trainer.py`, `exp/exp_gta_dad.py`).
    scoped_official_files = official_files
    adapter_stems = {p.stem.lower() for p in reproduced_files if p.stem != '__init__'}
    if off_index_root.is_dir() and len(official_files) > 1:
        is_monorepo = len(official_files) > 20
        if is_monorepo:
            mono_seeds = [off_by_rel[r] for r in sorted(delegated_official_rels) if r in off_by_rel]
            if not mono_seeds and adapter_stems:
                mono_seeds = [p for p in official_files if p.stem.lower() in adapter_stems]
            if mono_seeds:
                expanded = _expand_transitive(mono_seeds, off_index_root, off_by_mod)
                allowed_set = set(expanded)
                # Keep single-method trainer/exp scripts matching the method stem (skip catch-all wrappers)
                for p in official_files:
                    if p in allowed_set:
                        continue
                    stem_low = p.stem.lower()
                    if any(st in stem_low for st in adapter_stems) and 'wrapper' not in stem_low:
                        allowed_set.add(p)
                scoped = [p for p in official_files if p in allowed_set]
                if scoped:
                    scoped_official_files = scoped
        elif delegated_official_rels:
            multi_model_dirs = {'models', 'model', 'baselines', 'methods', 'exp', 'experiments'}
            delegated_model_dirs = {
                Path(rel).parent.as_posix()
                for rel in delegated_official_rels
                if Path(rel).parent.name.lower() in multi_model_dirs
            }
            keep_rels = set(delegated_official_rels)
            for p in official_files:
                if not p.is_relative_to(off_index_root):
                    continue
                rel = p.relative_to(off_index_root).as_posix()
                if rel in keep_rels:
                    continue
                deps = _resolve_internal_imports(p, off_index_root, off_by_mod)
                dep_rels = {d.relative_to(off_index_root).as_posix() for d in deps if d.is_relative_to(off_index_root)}
                if dep_rels & delegated_official_rels:
                    keep_rels.add(rel)
            filtered = []
            for p in official_files:
                if not p.is_relative_to(off_index_root):
                    filtered.append(p)
                    continue
                rel = p.relative_to(off_index_root).as_posix()
                parent_rel = Path(rel).parent.as_posix()
                parent_name = Path(rel).parent.name.lower()
                stem_low = p.stem.lower()
                is_sibling_model = (parent_rel in delegated_model_dirs and rel not in keep_rels)
                is_unrelated_exp = (
                    (parent_name in {'exp', 'experiments'} or stem_low.startswith(('main_', 'exp_', 'run_')))
                    and rel not in keep_rels
                )
                is_dataset_loader = (
                    (parent_name in {'data', 'dataset', 'datasets'} or 'data_loader' in stem_low or stem_low.startswith('preprocess'))
                    and rel not in keep_rels
                )
                if not is_sibling_model and not is_unrelated_exp and not is_dataset_loader:
                    filtered.append(p)
            if filtered:
                scoped_official_files = filtered

    left = _features(scoped_official_files)

    # Filter opaque local loss-wrapper aliases (e.g. `criterion_pretext`, `_select_criterion`) when
    # concrete loss primitives/operators are already present in the official loss rubric.
    concrete_left_loss = {f for f in left['loss'] if f.split(':', 1)[-1].lower() not in LOSS_WRAPPER_NAMES}
    if concrete_left_loss:
        left['loss'] = concrete_left_loss

    if config:
        right['training_flow_and_hyperparameters'].update(_keys(tomllib.loads(Path(config).read_text())))
    patches = json.loads(Path(infra_patches).read_text()) if infra_patches and Path(infra_patches).is_file() else {}
    entries = patches if isinstance(patches, list) else patches.get('patches', []) if isinstance(patches, dict) else []
    allowed = set()
    for patch in entries:
        if isinstance(patch, dict) and patch.get('scope') in {'infra', 'infrastructure'} and patch.get('semantic_equivalence') is True:
            allowed.update(x for x in patch.get('features', []) if isinstance(x, str) and x.split(':')[-1] in INFRA)
    rubric = {}
    for branch in BRANCHES:
        expected = left[branch]
        missing = expected - right[branch]
        exempt = missing & allowed if branch == 'training_flow_and_hyperparameters' else set()
        lost = missing - exempt
        score = round(100 * (len(expected) - len(lost)) / len(expected), 4) if expected else None
        rubric[branch] = {'score': score, 'comparable': bool(expected), 'official_features': sorted(expected),
                          'reproduced_features': sorted(right[branch]), 'missing_features': sorted(lost), 'exemptions': sorted(exempt)}
    comparable = [branch for branch in BRANCHES if rubric[branch]['comparable']]
    valid = ('model_structure' in comparable and len(comparable) >= 2)
    result = {'formal_static_score': round(sum(rubric[k]['score'] for k in comparable) / len(comparable), 4) if comparable else None,
              'score_valid': valid, 'comparable_categories': comparable,
              'static_summary': {'comparable_categories': comparable}, 'rubric_tree': rubric,
              'delegation_evidence': delegation}
    if llm_review:
        result['llm_review'] = llm_review(result)
    return result
