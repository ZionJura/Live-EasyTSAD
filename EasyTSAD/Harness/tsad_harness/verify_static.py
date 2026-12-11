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


def _features(paths):
    result = {branch: set() for branch in BRANCHES}
    for path in paths:
        tree = path if isinstance(path, ast.AST) else ast.parse(Path(path).read_text(encoding='utf-8'), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                result['model_structure'].add('class:' + node.name)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                name = node.name.lower()
                if any(x in name for x in ('loss', 'criterion', 'reconstruction_error', 'prediction_error')) and name not in METRICS:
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
                if not name:
                    continue
                low = name.lower()
                if low in METRICS:
                    continue
                branch = ('loss' if name in LOSS or any(x in low for x in ('loss', 'criterion', 'reconstruction_error', 'prediction_error')) else
                          'training_flow_and_hyperparameters' if name in TRAIN or name in INFRA else
                          'model_structure')
                # Builtins and ubiquitous plumbing are not structural features.
                if name not in {'super', 'len', 'range', 'print', 'int', 'float', 'str', 'enumerate', 'zip'}:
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
    out = set()
    for key, value in data.items():
        out.add('key:' + key)
        if isinstance(value, dict):
            out.update(_keys(value))
    return out


def verify_static(official, reproduced, config=None, infra_patches=None, llm_review=None):
    """Compare official features with reproduced features; missing branches are invalid."""
    def files(value):
        path = Path(value)
        def core(p):
            name = p.stem.lower()
            if name.startswith(('plot', 'download', 'demo', 'test', 'example', 'eval_utils')) or name in {'setup', 'gdrivedl'}:
                return False
            if name == 'utils':
                tree = ast.parse(p.read_text(encoding='utf-8'), filename=str(p))
                modules = {n.module.split('.')[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
                modules.update(a.name.split('.')[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names)
                if modules & {'matplotlib', 'seaborn'} and not any(isinstance(n, ast.ClassDef) for n in tree.body):
                    return False
            return True
        return sorted(p for p in path.rglob('*.py') if core(p)) if path.is_dir() else [path]
    official_files, reproduced_files = files(official), files(reproduced)
    reproduced_root = Path(reproduced)
    if reproduced_root.is_dir():
        local_files = [p for p in reproduced_files if 'upstream' not in p.relative_to(reproduced_root).parts]
        if local_files:
            reproduced_files = local_files
    if not official_files or not reproduced_files:
        raise ValueError('Both source trees must contain Python files')
    left, right = _features(official_files), _features(reproduced_files)
    delegation = []
    # Follow only imported symbols that are actually called by the adapter.
    for adapter in list(reproduced_files):
        tree = ast.parse(adapter.read_text(encoding='utf-8'), filename=str(adapter))
        calls = {n.func.id for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
        attrs = {n.func.attr for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
        literals = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
        if 'exec' in calls and 'upstream' in literals:
            for name in literals:
                if not name.endswith('.py') or '/' in name:
                    continue
                target = adapter.parent / 'upstream' / name
                if target.is_file():
                    module = ast.parse(target.read_text(encoding='utf-8'), filename=str(target))
                    symbols = sorted(n.name for n in module.body if isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and n.name in attrs)
                    if symbols:
                        for branch, features in _delegated_features(module, symbols).items():
                            right[branch].update(features)
                        delegation.extend({'adapter': str(adapter), 'source': str(target), 'symbol': symbol} for symbol in symbols)
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom) or not node.module:
                continue
            parts = node.module.split('.')
            for alias in node.names:
                if (alias.asname or alias.name) not in calls:
                    continue
                for root in (adapter.parent, adapter.parent.parent):
                    target = root.joinpath(*parts).with_suffix('.py')
                    if not target.is_file():
                        continue
                    module = ast.parse(target.read_text(encoding='utf-8'), filename=str(target))
                    selected = [n for n in module.body if isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == alias.name]
                    if selected:
                        for branch, features in _delegated_features(module, [alias.name]).items():
                            right[branch].update(features)
                        delegation.append({'adapter': str(adapter), 'source': str(target), 'symbol': alias.name})
                    break
    if config:
        right['training_flow_and_hyperparameters'].update(_keys(tomllib.loads(Path(config).read_text())))
    patches = json.loads(Path(infra_patches).read_text()) if infra_patches and Path(infra_patches).is_file() else {}
    # Only an explicit scope and explicit feature list can exempt recognized infrastructure calls.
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
        score = 100 * (len(expected) - len(lost)) / len(expected) if expected else None
        rubric[branch] = {'score': round(score, 4) if score is not None else None,
                          'official_features': sorted(expected), 'reproduced_features': sorted(right[branch]),
                          'missing': sorted(lost), 'exemptions': sorted(exempt)}
    comparable = [key for key in BRANCHES if rubric[key]['score'] is not None]
    valid = len(comparable) == len(BRANCHES)
    result = {'formal_static_score': round(sum(rubric[k]['score'] for k in comparable) / len(comparable), 4) if comparable else None,
              'score_valid': valid, 'comparable_categories': comparable,
              'static_summary': {'comparable_categories': comparable}, 'rubric_tree': rubric,
              'delegation_evidence': delegation}
    if llm_review:
        result['llm_review'] = llm_review(result)
    return result
