"""Where TORmer keeps the files it generates: the folder out/ of the project (two levels above this file)."""
import hashlib
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, 'out')
DATA_FILES = ('train.bin', 'val.bin', 'test.json', 'test_cf.json', 'tokenizer.json')


def digest(path: str) -> str:
    """The first 16 hex digits of a file's SHA-256."""
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()[:16]


def data_checksums() -> dict[str, str]:
    """The checksums of the data that datagen.py writes to out/ (roadmap 2.2): two runs had the same data when these agree."""
    return {f: digest(os.path.join(OUT, f)) for f in DATA_FILES if os.path.exists(os.path.join(OUT, f))}
