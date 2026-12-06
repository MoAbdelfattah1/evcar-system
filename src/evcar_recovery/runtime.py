"""Reconstruct the preserved execution setup from a shared base and exact overlays."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import shutil

RESOURCE_ROOT=Path(__file__).resolve().parent/'_runtime'

def reconstruct_runtime(setup: str, destination: Path) -> dict:
    destination=Path(destination)
    if destination.exists():raise ValueError('The execution destination must be a new directory.')
    manifest=json.loads((RESOURCE_ROOT/'manifest.json').read_text())
    if setup not in manifest['setups']:raise ValueError('Unknown execution setup.')
    spec=manifest['setups'][setup]
    shutil.copytree(RESOURCE_ROOT/manifest['base'],destination,ignore=shutil.ignore_patterns('__pycache__','*.pyc','*.pyo'))
    for name in spec['overlays']:
        layer=RESOURCE_ROOT/'overlays'/name
        for path in layer.rglob('*'):
            if path.is_file() and '__pycache__' not in path.parts and path.suffix not in {'.pyc','.pyo'}:
                target=destination/path.relative_to(layer)
                target.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(path,target)
        for relative in manifest['layers'][name].get('deleted_paths',[]):
            (destination/relative).unlink()
    expected=spec['files']
    actual={str(p.relative_to(destination)):hashlib.sha256(p.read_bytes()).hexdigest() for p in destination.rglob('*') if p.is_file()}
    missing=sorted(set(expected)-set(actual));extra=sorted(set(actual)-set(expected))
    changed=sorted(k for k in set(expected)&set(actual) if expected[k]['sha256']!=actual[k])
    if missing or extra or changed:raise ValueError('Execution reconstruction failed its exact-file integrity check.')
    return {'files_verified':len(expected),'exact_file_match':True,'setup':setup,'scientific_code_changed':False}
