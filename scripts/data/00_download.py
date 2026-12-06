"""Download the public data of the benchmark into the raw data directory and record what was fetched.

    python scripts/data/00_download.py [--with-hrirs]

Sources, all under CC BY 4.0:
  - Fantini et al. (2024): lateral pinna depth images and 205 landmarks per pinna,
    Zenodo, DOI 10.5281/zenodo.12698286
  - Brinkmann et al. (2019): HUTUBS head meshes, anthropometric measures and documentation,
    DepositOnce, DOI 10.14279/depositonce-8487
  - with --with-hrirs: the HUTUBS measured and simulated HRIRs (1.36 GB)
The MATLAB code of Fantini et al. (MIT licence), which defines the depth images, is downloaded as the archive of
its pinned commit and unpacked into raw/pinna-anthropometry-extraction/ (FANTINI_CODE_DIR); the hash of its
content must match the pinned commit, also for a copy that is already there. The repository holds no copy.
A file whose size and MD5 checksum already match is not fetched again.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

from pinna205.config import FANTINI_CODE_DIR, RAW_DIR
from pinna205.provenance import file_hash, now

ZENODO = "https://zenodo.org/records/12698286/files/{}?download=1"
DEPOSIT = "https://api-depositonce.tu-berlin.de/server/api/core/bitstreams/{}/content"
ZENODO_DOI = "10.5281/zenodo.12698286"
HUTUBS_DOI = "10.14279/depositonce-8487"

# (target, url, size in bytes, md5, doi, name at the source)
FILES = [
    ("zenodo_12698286/README.md", ZENODO.format("README.md"), 1585,
     "dcfd5338e22fea6be2c9cd30b547f018", ZENODO_DOI, "README.md"),
    ("zenodo_12698286/landmarks.mat", ZENODO.format("landmarks.mat"), 520496,
     "34b6260920783567f7575329252bde04", ZENODO_DOI, "landmarks.mat"),
    ("zenodo_12698286/pinna_images.mat", ZENODO.format("pinna_images.mat"), 18060552,
     "9434fc777862cde4d23768251bc53ccd", ZENODO_DOI, "pinna_images.mat"),
    ("zenodo_12698286/anthropometry.mat", ZENODO.format("anthropometry.mat"), 43982,
     "6e57e6b78ce039cda46e595af28e8b47", ZENODO_DOI, "anthropometry.mat"),
    ("zenodo_12698286/anthropometry_documentation.pdf", ZENODO.format("anthropometry_documentation.pdf"),
     7369954, "00d3caae65ba2eef8690c04ab8c60060", ZENODO_DOI, "anthropometry_documentation.pdf"),
    ("hutubs/Documentation.pdf", DEPOSIT.format("8f6e24a2-1c75-4f84-a50f-74a34bb480c7"), 1707195,
     "50c4f23ef2d5f795a0ed627f56fa3f75", HUTUBS_DOI, "Documentation.pdf"),
    ("hutubs/3D_head_meshes.zip", DEPOSIT.format("7153f32e-f630-4b5e-9674-445f9797887d"), 148990757,
     "05987c3bb3574dc4a00aa529764ec404", HUTUBS_DOI, "3D head meshes.zip"),
    ("hutubs/Anthropometric_measures.zip", DEPOSIT.format("21612c81-9b16-477f-af01-0eb775acb253"), 21708,
     "4bdaeabe61d698db59c302410199f52c", HUTUBS_DOI, "Antrhopometric measures.zip"),
]
HRIRS = ("hutubs/HRIRs.zip", DEPOSIT.format("9f8b8874-c567-43fa-9085-eac010599a66"), 1364765192,
         "b89af6937801bb9ed1c3f45ef5492346", HUTUBS_DOI, "HRIRs.zip")
CODE_REPO = "https://github.com/DavideFantini/pinna-anthropometry-extraction"
# the pinned commit, the archive of its files, and the tree_hash of those files
CODE_COMMIT = "c64bbab4c1201acd1733f47c64ddddd3002ba0ef"
CODE_ARCHIVE = f"{CODE_REPO}/archive/{CODE_COMMIT}.zip"
CODE_TREE_SHA256 = "6afd20c1d6cc52d79b25695d0f5977fd9217ea97d976d2942116105b10e67b26"


def tree_hash(root) -> str:
    """SHA-256 over the relative paths and contents of the files below `root`, .git excluded."""
    h = hashlib.sha256()
    for p in sorted(q for q in root.rglob("*") if q.is_file() and ".git" not in q.relative_to(root).parts):
        h.update(p.relative_to(root).as_posix().encode() + b"\0")
        h.update(hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()


def fetch(target, url, size, md5) -> str:
    path = RAW_DIR / target
    if path.exists() and path.stat().st_size == size and file_hash(path, "md5") == md5:
        return "present"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "pinna205-download"})
    h = hashlib.md5()
    with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
        for block in iter(lambda: r.read(1 << 20), b""):
            f.write(block)
            h.update(block)
    if tmp.stat().st_size != size or h.hexdigest() != md5:
        raise RuntimeError(f"{target}: got {tmp.stat().st_size} bytes, md5 {h.hexdigest()}; expected {size}, {md5}")
    tmp.rename(path)
    return "downloaded"


def download(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "pinna205-download"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def unpack_archive(data: bytes, dest: Path) -> None:
    """Unpack a repository archive (one top-level folder) into `dest`, without that folder."""
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        names = [n for n in zf.namelist() if not n.endswith("/")]
        tops = {PurePosixPath(n).parts[0] for n in names}
        if len(tops) != 1:
            raise RuntimeError(f"expected one top-level folder in the archive, found {sorted(tops)[:5]}")
        for n in names:
            rel = PurePosixPath(*PurePosixPath(n).parts[1:])
            if not rel.parts or rel.is_absolute() or ".." in rel.parts:
                raise RuntimeError(f"unsafe path in the archive: {n}")
            out = dest.joinpath(*rel.parts)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(zf.read(n))


def fetch_code(dest: Path = FANTINI_CODE_DIR, url: str = CODE_ARCHIVE, expected: str = CODE_TREE_SHA256) -> str:
    """The MATLAB code of the pinned commit in `dest`: downloaded when absent, checked by its tree hash."""
    if not dest.exists():
        tmp = dest.with_name(dest.name + ".part")
        shutil.rmtree(tmp, ignore_errors=True)
        unpack_archive(download(url), tmp)
        got = tree_hash(tmp)
        if got != expected:
            raise RuntimeError(f"{url}: tree hash {got}, expected {expected}; unpacked files left in {tmp}")
        tmp.rename(dest)
        return "downloaded"
    got = tree_hash(dest)
    if got != expected:
        raise RuntimeError(f"{dest}: tree hash {got} differs from commit {CODE_COMMIT} ({expected}); "
                           "remove the folder to download it again")
    return "present"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--with-hrirs", action="store_true")
    a = ap.parse_args()
    files = FILES + ([HRIRS] if a.with_hrirs else [])
    manifest_path = RAW_DIR / "MANIFEST.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"files": {}}
    for target, url, size, md5, doi, source_name in files:
        print(f"{target} ({size / 1e6:.1f} MB) ...", end=" ", flush=True)
        status = fetch(target, url, size, md5)
        print(status, flush=True)
        if status == "downloaded" or target not in manifest["files"]:
            manifest["files"][target] = {"source_name": source_name, "url": url, "doi": doi, "size": size,
                                         "md5": md5, "sha256": file_hash(RAW_DIR / target), "fetched": now()}
    print(f"code of Fantini et al., commit {CODE_COMMIT[:7]} ...", end=" ", flush=True)
    print(fetch_code(), flush=True)
    manifest["code"] = {"repository": CODE_REPO, "commit": CODE_COMMIT, "archive": CODE_ARCHIVE,
                        "tree_sha256": CODE_TREE_SHA256, "path": FANTINI_CODE_DIR.relative_to(RAW_DIR).as_posix(),
                        "licence": "MIT"}
    manifest_path.write_text(json.dumps(manifest, indent=1))
    print(f"manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
