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
        'BCELoss', 'BCEWithLogitsLoss', 'cross_entropy', 'score', 'anomaly_score'}


def _features(paths):
    result = {branch: set() for branch in BRANCHES}
    for path in paths:
        tree = ast.parse(Path(path).read_text(encoding='utf-8'), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                result['model_structure'].add('class:' + node.name)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                name = node.name.lower()
                if any(x in name for x in ('loss', 'score', 'criterion')):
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
                branch = ('loss' if name in LOSS or any(x in low for x in ('loss', 'criterion', 'score')) else
                          'training_flow_and_hyperparameters' if name in TRAIN or name in INFRA else
                          'model_structure')
                # Builtins and ubiquitous plumbing are not structural features.
                if name not in {'super', 'len', 'range', 'print', 'int', 'float', 'str', 'enumerate', 'zip'}:
                    result[branch].add('call:' + name)
            elif isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in TRAIN | INFRA:
                result['training_flow_and_hyperparameters'].add('key:' + node.value)
    return result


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
        return sorted(path.rglob('*.py')) if path.is_dir() else [path]
    official_files, reproduced_files = files(official), files(reproduced)
    if not official_files or not reproduced_files:
        raise ValueError('Both source trees must contain Python files')
    left, right = _features(official_files), _features(reproduced_files)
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
              'static_summary': {'comparable_categories': comparable}, 'rubric_tree': rubric}
    if llm_review:
        result['llm_review'] = llm_review(result)
    return result
