"""Load and validate an evaluation manifest and its local assets."""
import json
from pathlib import Path
from .paths import read, rows, resolve, sha

FORBIDDEN = {'labels', 'targets', 'known_positive_tasks', 'native_reference_facts',
             'reference_Final', 'teacher_route', 'required_tools', 'native_reference'}


def public_only(value):
    if isinstance(value, dict):
        bad = set(value) & FORBIDDEN
        if bad:
            raise ValueError('Reference information in model input: ' + ', '.join(sorted(bad)))
        for child in value.values():
            public_only(child)
    elif isinstance(value, list):
        for child in value:
            public_only(child)
    elif isinstance(value, str) and value.lstrip().startswith(('{', '[')):
        try:
            child = json.loads(value)
        except (ValueError, TypeError):
            return
        public_only(child)


def load_bundle(manifest_path, verify_assets=True):
    path = Path(manifest_path).resolve()
    manifest = read(path)
    if manifest.get('format_version') != 1:
        raise ValueError('Expected format_version=1; see docs/REPRODUCIBILITY.md')
    root = resolve(manifest.get('data_root', '.'), path.parent)
    source = resolve(manifest['episodes'], root)
    episodes = rows(source)
    if len(episodes) != manifest['scene_count'] or not episodes:
        raise ValueError('Scene count mismatch or empty split')
    ids = [e['case_id'] for e in episodes]
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate scene IDs')
    assets = manifest.get('assets', [])
    for item in assets:
        p = resolve(item['path'], root)
        if not p.is_file():
            raise FileNotFoundError(p)
        if verify_assets and sha(p) != item['sha256']:
            raise ValueError('Asset checksum mismatch: ' + item['path'])
    for episode in episodes:
        for key in ('selector_input', 'executor_template'):
            if key in episode:
                p = resolve(episode[key], root)
                public_only(read(p))
        for key in ('executor_template', 'runtime_config'):
            if key in episode and read(resolve(episode[key], root))['case_id'] != episode['case_id']:
                raise ValueError('Scene binding mismatch: ' + key)
    return manifest, root, episodes
