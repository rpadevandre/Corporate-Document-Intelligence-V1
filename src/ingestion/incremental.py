import hashlib
import json
from pathlib import Path


def _file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def load_manifest(index_dir: Path) -> dict:
    path = index_dir / "manifest.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_manifest(index_dir: Path, manifest: dict):
    index_dir.mkdir(parents=True, exist_ok=True)
    path = index_dir / "manifest.json"
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def build_current_manifest(input_dir: Path) -> dict:
    manifest = {}
    for p in input_dir.rglob("*"):
        if p.is_file():
            manifest[str(p)] = _file_hash(p)
    return manifest


def changed_paths(previous: dict, current: dict) -> set[str]:
    changed = set()
    all_keys = set(previous.keys()) | set(current.keys())
    for k in all_keys:
        if previous.get(k) != current.get(k):
            changed.add(k)
    return changed
