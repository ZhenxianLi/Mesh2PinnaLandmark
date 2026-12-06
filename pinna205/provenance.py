"""Record of where every derived file comes from: script, code version, inputs and their hashes."""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import subprocess
from pathlib import Path

from .config import DERIVED_DIR, REPO_ROOT


def file_hash(path, algo: str = "sha256", chunk: int = 1 << 20) -> str:
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def code_version() -> str:
    """Commit of the repository, with a mark when the working tree differs from it."""
    try:
        head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=REPO_ROOT, capture_output=True,
                               text=True).stdout.strip()
        return head + ("+changes" if dirty else "")
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "no commit"


def now() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def write_repo_json(path, doc: dict, volatile=("generated", "code")) -> bool:
    """Write `doc` to a file of the repository, unless the file holds the same content apart from the `volatile`
    keys, so that rerunning a step leaves the tree unchanged. Returns whether the file was written."""
    path = Path(path)
    new = json.loads(json.dumps(doc))
    if path.exists():
        old = json.loads(path.read_text())
        if {k: v for k, v in old.items() if k not in volatile} == {k: v for k, v in new.items() if k not in volatile}:
            return False
    path.write_text(json.dumps(doc, indent=1) + "\n")
    return True


def record(script: str, inputs: dict, outputs: dict, notes: dict | None = None,
           log: Path | None = None) -> dict:
    """Append one entry to the provenance log of the derived data and return it."""
    log = Path(log or DERIVED_DIR / "provenance.json")
    entry = {"time": now(), "script": script, "code": code_version(), "inputs": inputs, "outputs": outputs,
             "notes": notes or {}}
    entries = json.loads(log.read_text()) if log.exists() else []
    entries.append(entry)
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(json.dumps(entries, indent=1))
    return entry
