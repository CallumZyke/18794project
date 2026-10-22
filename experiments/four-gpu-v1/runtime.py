"""Runtime integrity helpers. This module never reads benchmark annotation files."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import time

ROOT = Path('/tmp/mvp-repro-20261021')
REPO = ROOT / 'repo'
WORK = Path(__file__).resolve().parent
MODEL = ROOT / 'models/Qwen3-VL-8B-Instruct'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        while chunk := f.read(8 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def read(name):
    return json.loads((WORK / name).read_text())


def write(name, value, exclusive=True):
    with (WORK / name).open('x' if exclusive else 'w') as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.write('\n'); f.flush(); os.fsync(f.fileno())


def status(phase, **kwargs):
    temporary = WORK / 'status.tmp'
    temporary.write_text(json.dumps(dict(phase=phase, timestamp=time.time(), pid=os.getpid(), **kwargs), indent=2) + '\n')
    temporary.replace(WORK / 'status.json')


def verify_frozen():
    expected = os.environ.get('MVP_PREREG_SHA256')
    if not expected or sha(WORK / 'preregistration.json') != expected:
        raise ValueError('Missing or changed launch-bound preregistration')
    p = read('preregistration.json')
    for name, digest in p['implementation_sha256'].items():
        path = WORK / name
        if Path(name).is_absolute() or '..' in Path(name).parts or sha(path) != digest:
            raise ValueError('Frozen implementation/input changed: ' + name)
    return p


def verify_sources():
    c = read('source_contract.json')
    allowed = {'git_commit', 'source_sha256', 'upstream_args', 'world_size', 'packages', 'python',
               'contract_sha256', 'model_revision', 'dataset_revision', 'accepted_baseline',
               'original_manifest_sha256', 'original_rank_manifest_sha256',
               'original_rank_journal_sha256', 'model_config_sha256'}
    if set(c) != allowed:
        raise ValueError('Source contract does not match closed metadata schema')
    actual = {}
    for name, expected in c['source_sha256'].items():
        if Path(name).is_absolute() or '..' in Path(name).parts:
            raise ValueError('Invalid source path')
        actual[name] = sha(REPO / name)
        if actual[name] != expected:
            raise ValueError('Original source changed: ' + name)
    for name, expected in c['model_config_sha256'].items():
        if sha(MODEL / name) != expected:
            raise ValueError('Model configuration changed: ' + name)
    for package, expected in c['packages'].items():
        if importlib.metadata.version(package) != expected:
            raise ValueError('Runtime package changed: ' + package)
    return actual


def whitelist(result):
    keys = ('point', 'output', 'region', 'coverage', 'stage')
    def pred(p):
        return {k: p[k] for k in keys}
    return {'all_predictions': [pred(p) for p in result['all_predictions']],
            'groups': [[pred(p) for p in group] for group in result['groups']],
            'full_image_prediction': pred(result['full_image_prediction']),
            'final_prediction': pred(result['final_prediction'])}
