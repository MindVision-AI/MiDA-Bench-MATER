"""Release-relative resources; datasets and model weights are always external."""
import hashlib
import json
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
SOURCE_ROOT = PACKAGE.parent
ROOT = SOURCE_ROOT if (SOURCE_ROOT / 'configs/runtime/native.json').is_file() else PACKAGE / 'resources'


def decode(text):
    def unique(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError('Duplicate JSON key: ' + key)
            result[key] = value
        return result
    return json.loads(text, object_pairs_hook=unique,
                      parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))


def read(path):
    return decode(Path(path).read_text())


def rows(path):
    # Apply the same duplicate-key and non-finite-number checks to JSONL.
    text = Path(path).read_text()
    return [decode(line) for line in text.splitlines() if line.strip()]


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def resolve(path, root):
    p = Path(path).expanduser()
    return p.resolve() if p.is_absolute() else (Path(root) / p).resolve()
